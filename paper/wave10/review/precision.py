"""Compare floating-point inputs for a KS or Jets generator across two CPU builds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
from hashlib import sha256

import numpy as np


def sample():
    # The functions in regenerate.py run without executing their CLI.
    m=runpy.run_path(str(Path(__file__).with_name("regenerate.py")))
    torch=m["torch"]
    torch.set_num_threads(1)
    ds=310017
    torch.manual_seed(ds)
    cpu=torch.device("cpu")
    pde=m["build_env"]("ks1d_burnin")
    train=m["collect_trajectories"](pde,400,20,cpu,num_sensors=8,noise_std=.02,burnin_steps=40)
    _,noise=m["_sample_forcing_and_noise"](pde,"ks1d_burnin",256,500,.02,8,"stationary",cpu,740000+ds)
    observed=dict(train_initial=train["u"][:,0],train_field=train["u"],train_action=train["a"],
                  train_observation=train["y_sparse"],evaluation_noise=noise,
                  rng_after_train=torch.random.get_rng_state())
    for i in range(8):
        v=m["_streams"]("ks",ds,train,pde,5_000_000+100*ds+i,256,192)
        for k,x in (("indices",v[0]),("feedback",v[4]),("exploration",v[5])):
            observed[f"teacher_{k}_{i}"]=x
    # Same shape and seed as the evaluation noise, with and without the
    # normal transform. Also retain the post-draw integer state.
    a=torch.Generator().manual_seed(740000+ds)
    u=torch.rand(noise.shape,generator=a)
    b=torch.Generator().manual_seed(740000+ds)
    g=torch.randn(noise.shape,generator=b)
    observed.update(uniform_draw=u,normal_draw=g,uniform_state=a.get_state(),normal_state=b.get_state())
    if not torch.equal(.02*g,noise):
        raise ValueError("Unrecognized noise law")
    arrays={k:x.contiguous().cpu().numpy() for k,x in observed.items()}
    info=dict(torch=str(torch.__version__),numpy=np.__version__,cpu=torch.backends.cpu.get_cpu_capability(),
              seed=ds,fields=m["ident"](m["hashes"](train)),noise=m["tensor_id"](noise),
              code=sha256(Path(__file__).with_name("regenerate.py").read_bytes()).hexdigest())
    return arrays,info


def jets_sample(index):
    """Capture the Gaussian draws entering the smoothed vorticity starts."""
    m=runpy.run_path(str(Path(__file__).with_name("regenerate.py")))
    torch=m["torch"]
    torch.set_num_threads(1)
    if index not in range(320):
        raise ValueError("Choose a refit block in 0 through 319")
    ds=m["REFITS"][index]
    cls=m["ControlledNS2DPhaseJetsSwitch"]
    sample_start=cls.sample_initial_state
    cpu=torch.device("cpu")
    observed={}
    white,initial,states=[],[],[]
    def capture(pde,batch_size,device,param_scale=1.):
        if type(pde) is not cls or device!=cpu or pde.resolution!=64 or param_scale!=1.:
            raise ValueError("Different initial field law")
        state=torch.random.get_rng_state()
        generator=torch.Generator().set_state(state)
        raw=torch.randn(batch_size,1,64,64,generator=generator)
        field=sample_start(pde,batch_size,device,param_scale)
        if not torch.equal(torch.random.get_rng_state(),generator.get_state()):
            raise ValueError("Different number of draws")
        white.append(raw)
        initial.append(field)
        states.append(state)
        return field
    cls.sample_initial_state=capture
    try:
        receipt,ids=m["simulate"](("jets",ds))
    finally:
        del cls.sample_initial_state
    pde=m["build_env"]("ns2d_jets_switch",resolution=64)
    # The ID, OOD and drift splits each draw an additional 256 fields
    # for decorrelated goals. They affect the stream but are not the starts.
    if len(white)!=57 or any(len(w)!=32 for w in white):
        raise ValueError("Unexpected draw layout")
    chosen=(*range(17),*range(25,33),*range(41,49))
    white=torch.cat([white[k] for k in chosen])
    initial=torch.cat([initial[k] for k in chosen])
    states=[states[k] for k in chosen]
    if len(initial)!=1056 or not all(m["tensor_id"](v)==h for v,h in zip(initial,ids,strict=True)):
        raise ValueError("Unmatched original start order")
    fp,noise=m["_sample_forcing_and_noise"](pde,"ns2d_jets_switch",256,500,.02,36,
                                            "multi_jump",cpu,740000+ds)
    if m["tensor_id"](noise)!=receipt["bank"]["noise"] or m["tensor_id"](fp)!=receipt["bank"]["forcing"]:
        raise ValueError("Unmatched evaluation inputs")
    observed.update(gaussian=white,initial=initial,states=torch.stack(states),
                    filter_spec=torch.exp(-.15*pde.k2)*(pde.k2>0).float(),forcing=fp,evaluation_noise=noise)
    arrays={k:x.contiguous().cpu().numpy() for k,x in observed.items()}
    if not np.array_equal(rebuild(torch,arrays["gaussian"],arrays["filter_spec"]),arrays["initial"]):
        raise ValueError("Different smoothing computation")
    info=dict(torch=str(torch.__version__),numpy=np.__version__,cpu=torch.backends.cpu.get_cpu_capability(),
              seed=ds,inputs=m["ident"](receipt),bank=receipt["input_id"],
              code=sha256(Path(__file__).with_name("regenerate.py").read_bytes()).hexdigest())
    return arrays,info


def rebuild(torch,gaussian,spec):
    """Keep the generator's 32-start batch arithmetic, including the validation batch."""
    parts=[]
    for batch in torch.from_numpy(gaussian).split(32):
        w=torch.fft.rfft2(batch)
        smooth=torch.fft.irfft2(w*torch.from_numpy(spec),s=(64,64))
        norm=smooth.std(dim=(-2,-1),keepdim=True).clamp(min=1e-6)
        parts.append((smooth/norm)*1.5)
    return torch.cat(parts).numpy()


def crossed(arrays,other):
    import torch
    white=other["gaussian"]
    matched=rebuild(torch,white,other["filter_spec"])
    local=rebuild(torch,white,arrays["filter_spec"])
    return dict(fixed_gaussian_and_filter=differences(other["initial"],matched),
                fixed_gaussian=differences(other["initial"],local),
                change_gaussian_locally=differences(local,arrays["initial"]))


def differences(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid comparison")
    d=a.astype(float)-b.astype(float)
    return dict(entries=d.size,changed=int((a!=b).sum()),max_absolute=float(np.max(np.abs(d))),
                relative_l2=float(np.sqrt(np.sum(d*d)/np.sum(a.astype(float)**2))) if np.any(a) else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    op=p.add_mutually_exclusive_group(required=True)
    op.add_argument("--save",type=Path,help="New local NPZ with synthetic training and noise inputs")
    op.add_argument("--compare",type=Path,help="NPZ made by --save on a second system")
    p.add_argument("--out",type=Path,help="New JSON file containing only discrepancy statistics")
    p.add_argument("--jets-block",type=int,help="Use one additional Jets draw in place of KS")
    args=p.parse_args()
    if bool(args.out)!=bool(args.compare):
        p.error("--compare requires --out and --save uses no --out")
    arrays,info=sample() if args.jets_block is None else jets_sample(args.jets_block)
    if args.save:
        with args.save.open("xb") as f:
            np.savez_compressed(f,**arrays,meta=np.array(json.dumps(info)))
        return
    with np.load(args.compare,allow_pickle=False) as other:
        source=json.loads(str(other["meta"]))
        if set(other.files)!={*arrays,"meta"} or source["code"]!=info["code"] or source["seed"]!=info["seed"]:
            raise ValueError("Incomparable source, seed or array inventory")
        stats={k:differences(other[k],v) for k,v in arrays.items()}
        if args.jets_block is not None:
            stats.update(crossed(arrays,other))
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(dict(reference=source,local=info,comparison=stats),f,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")
    print("Compared",len(stats),"arrays")


if __name__=="__main__":
    main()
