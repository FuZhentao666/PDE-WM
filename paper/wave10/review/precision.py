"""Compare floating-point inputs for a single KS generator across two CPU builds."""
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
    args=p.parse_args()
    if bool(args.out)!=bool(args.compare):
        p.error("--compare requires --out and --save uses no --out")
    arrays,info=sample()
    if args.save:
        with args.save.open("xb") as f:
            np.savez_compressed(f,**arrays,meta=np.array(json.dumps(info)))
        return
    with np.load(args.compare,allow_pickle=False) as other:
        source=json.loads(str(other["meta"]))
        if set(other.files)!={*arrays,"meta"} or source["code"]!=info["code"] or source["seed"]!=info["seed"]:
            raise ValueError("Incomparable source, seed or array inventory")
        stats={k:differences(other[k],v) for k,v in arrays.items()}
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(dict(reference=source,local=info,comparison=stats),f,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")
    print("Compared",len(stats),"arrays")


if __name__=="__main__":
    main()
