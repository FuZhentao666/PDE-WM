"""Paired forcing schedules and three closed-loop clocks in the original Jets plant."""
from __future__ import annotations

from pathlib import Path
import os
import time

import torch

from pde_wm.wave10 import fir, load_filter, observer
from pde_wm.wave10.bank import energy, effort, finite
from pde_wm.wave10.common import atomic, base, environment, hashes, ident, load, tensor_id
from pde_wm.wave10.forcing import feedback, geometry
from pde_wm.wave10.physical import _device
from pde_wm.wave10.replication import BLOCKS as SOURCES
from pde_wm.wave10.teaching import layout
from pde_wm.wave10.telemetry import event_codes, list_finite, signed_first
from scripts.run_wave9_long_closed_loop import _sample_forcing_and_noise

STUDY = Path(os.getenv("WAVE10_PERSISTENCE_OUTPUT","outputs/wave10_persistence"))
META = dict(env="ns2d_jets", spatial_dim=2, spatial_shape=(64,64), num_sensors=36, noise_std=.02)
N, H = 256, 500
HORIZONS = (16,20,50,100,200,500)
CLOCKS = (1,2,4)
CELLS = ("stationary","phase","amplitude","joint")
ARMS = ("zero","contrast","state","direct","fir","load_filter")
BLOCKS = tuple((d,t,131071003+397*i,141073009+397*i) for i,(d,t) in enumerate(SOURCES))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def branches(fp):
    """Preserve the two native phase channels jointly. Amplitude is channel 2."""
    require(fp.ndim == 3 and fp.shape[2] == 3 and fp.shape[1] >= 1, "Wrong schedule")
    constant = fp[:,:1].expand_as(fp)
    phase = torch.cat([fp[:,:,:2],constant[:,:,2:]],dim=2)
    amp = torch.cat([constant[:,:,:2],fp[:,:,2:]],dim=2)
    return torch.stack([constant,phase,amp,fp],0)


def inputs(ds, seed, n=N, horizon=H):
    pde = environment(META)
    sw = environment(dict(META, env="ns2d_jets_switch"))
    require(type(sw).step is type(pde).step and type(sw).sample_initial_state is type(pde).sample_initial_state
            and torch.equal(pde.ctrl_curls,sw.ctrl_curls) and (pde.dt,pde.substeps,pde.reynolds)==(.01,5,100.),
            "The two tasks no longer share a physical plant")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ds)
        init = pde.sample_initial_state(n, torch.device("cpu"))
        torch.random.default_generator.manual_seed(seed+17)
        original = pde.sample_forcing_params(n, torch.device("cpu"))
    fp, noise = _sample_forcing_and_noise(sw,sw.name,n,horizon,.02,36,"multi_jump",torch.device("cpu"),seed)
    require(torch.equal(fp[:,0],original), "The first drive is not the native stationary draw")
    changed = (fp != fp[:,:1]).any(2)
    require(changed.any(1).all() and (changed.int().argmax(1)>=7).all() and
            (changed.int().argmax(1)<=12).all(), "Incorrect first switch")
    return init, fp, noise


def evidence(init, fp, noise, seed):
    info = hashes(dict(initial=init, forcing=fp, noise=noise, coordinates=layout(META)))
    return dict(inputs=info, input_id=ident(info), starts=[tensor_id(t) for t in init],
                seed=seed, switches=(fp!=fp[:,:1]).any(2).int().argmax(1).tolist(),
                schedules={k:tensor_id(f) for k,f in zip(CELLS,branches(fp))})


def controllers(d, t, device):
    """Only the trained heads are accessed. Evaluation traces never enter this code."""
    readers, info = [], {}
    anchor = load(base("jets",d)/"anchor.pt")
    require(ident(hashes(anchor["anchor"]))==anchor["id"], "Anchor changed")
    for label in ARMS[1:]:
        read = {"fir":fir.restore_observer,"load_filter":load_filter.restore_observer}.get(
            label, observer.restore_observer)
        coverage = "forcing" if label == "load_filter" else "extended"
        net, spec = read("jets", d, t, label, coverage, "default", device)
        ref = 42 if label in ("fir","load_filter") else t
        expected = dict(env="jets",ds=d,seed=ref,objective=label,coverage=coverage,
                        sensors="default",anchor_id=anchor["id"],protocol=1)
        if ref != 42:
            expected["updates"] = 800
        require(all(spec[k]==v for k,v in expected.items()), "Unexpected checkpoint")
        require(ident(hashes(net.state_dict()))==spec["state_id"], "Changed fitted map")
        info[label] = dict(**expected, **{k:spec[k] for k in ("state_id","path","stream_id")})
        readers.append(observer.Causal(net))
    return readers,info


@torch.no_grad()
def simulate(pde, bank, readers, device="cuda"):
    init, fp, noise = bank
    n, horizon = fp.shape[:2]
    require(len(readers)==len(ARMS)-1 and init.shape==(n,1,64,64) and noise.shape==(n,horizon+1,36),
            "Incomplete paired panel")
    operators, geom = geometry(pde, device)
    pos = layout(META).to(device)
    pde = pde.to(device)
    u = init.to(device).repeat(len(CELLS)*len(ARMS),1,1,1)
    drive = branches(fp).to(device).flatten(0,1)
    noise = noise.to(device).repeat(len(CELLS),1,1)
    size = n*len(CELLS)
    prev = u.new_zeros((len(u),8))
    mask = u.new_ones((len(readers)*size,36))
    total = u.new_zeros(len(u))
    limit = 100.*energy(u).clamp_min(1.)
    track, prefix = {}, []
    started = time.monotonic()
    for k in range(horizon):
        y, masks = pde.observe_sparse(u[size:], 36, noise_std=0.,sensor_coords=pos,dropout_mask=mask,
                                     noise_override=noise[:,k].repeat(len(readers),1))
        if k <= 12:
            prefix.append(y)
        commands = [torch.zeros_like(prev[:size])]
        high, invalid = [], []
        for j, estimator in enumerate(readers):
            cut = slice(j*size,(j+1)*size)
            est, read = estimator.update(k,y[cut],masks[cut],prev[size:][cut])
            act = -feedback(read, "forcing_span", operators) if ARMS[j+1]=="load_filter" else (
                -.25*read.clamp(-1.2,1.2))
            commands.append(act)
            values = torch.cat([est,read,estimator.memory[0]],dim=1)
            bad = ~finite(values)
            high.append(bad | (values.abs()>100.).any(1))
            invalid.append(bad)
        actions = torch.cat(commands)
        # No external forcing is passed into the controllers.
        u = pde.step(u,actions,forcing_params=drive[:,k].repeat(len(ARMS),1))
        field, fee = energy(u),effort(actions)
        total = total + (field+fee)
        code = event_codes(None,None,None,actions,u,total)
        code[size:][torch.cat(invalid)] = 3
        code[size:][~finite(y)] = 1
        flags = torch.cat([high[0].new_zeros(size),*high])
        physical = ~finite(u) | ~torch.isfinite(total) | (field>limit)
        data = dict(action=actions,field=field,fee=fee,total=total,physical=physical,latent=flags,code=code)
        for name, value in data.items():
            track.setdefault(name,[]).append(value)
        prev = actions
        if device=="cuda" and (k+1)%50==0:
            torch.cuda.synchronize()
            print("Periods",k+1,"seconds",round(time.monotonic()-started,2),flush=True)
    result = {name:torch.stack(seq,1).cpu().reshape(len(ARMS),len(CELLS),n,horizon,*seq[0].shape[1:])
              for name,seq in track.items()}
    result["measurements"] = torch.stack(prefix,1).cpu().reshape(len(readers),len(CELLS),n,-1,36)
    return result, geom


def audit(trace, bank, horizons=HORIZONS):
    """Check the common history before the first drive change, and rebuild each end point."""
    initial, fp, noise = bank
    n,h = fp.shape[:2]
    a,c = len(ARMS),len(CELLS)
    x = trace["action"]
    field, fee = trace["field"],trace["fee"]
    require(x.shape==(a,c,n,h,8) and field.shape==fee.shape==(a,c,n,h)
            and trace["measurements"].shape==(a-1,c,n,min(13,h),36), "Wrong trace shape")
    require(x[0].count_nonzero()==0, "Changed untreated policy")
    for i,lim in enumerate((0.,.3,.3,.3,.3,1.2)):
        require((~torch.isfinite(x[i])|(x[i].abs()<=lim+1.e-6)).all(), "Action budget exceeded")
    k = (fp!=fp[:,:1]).any(2).int().argmax(1)
    require(((k>=7)&(k<=12)).all(), "Unmatched first jump")
    for key in ("action","measurements","field","total","fee","physical","latent","code"):
        t = trace[key]
        before = torch.arange(t.shape[3])[None,:] < k[:,None]+int(key in ("action","measurements","fee"))
        ok = t==t[:,:1]
        if ok.ndim==5:
            ok = ok.all(-1)
        require((ok | ~before[None,None]).all(), f"Diverged before switching in {key}")
    def agree(b,d):
        return torch.allclose(b,d,rtol=2e-6,atol=2e-7,equal_nan=True)
    require(agree(.01*x.square().mean(-1),fee), "Incorrect effort")
    total = torch.zeros_like(field[...,0])
    for j in range(h):
        total = total + (field[...,j]+fee[...,j])
        require(torch.allclose(total,trace["total"][...,j],rtol=0,atol=0,equal_nan=True),
                "Cumulative score does not close")
    phys = ~torch.isfinite(trace["total"])|~torch.isfinite(field)|(field>100.*energy(initial).clamp_min(1.)[:,None])
    require(torch.equal(phys,trace["physical"]) and not trace["latent"][0].any(),"Alarm discrepancy")
    invalid = ~torch.isfinite(trace["total"]) | ~torch.isfinite(field) | ~torch.isfinite(x).all(-1)
    numeric = (trace["code"]!=0)
    # A finite command can follow a nonfinite observation after clipping.
    require((~invalid | numeric).all() and ((trace["code"]>=0)&(trace["code"]<=8)).all(),
            "Missing or unknown numerical event")
    table = {}
    for i,arm in enumerate(ARMS):
        for j,cell in enumerate(CELLS):
            flag = signed_first(numeric[i,j])
            module = trace["code"][i,j,torch.arange(n),(flag-1).clamp_min(0)]
            row = dict(first_nonfinite=flag.tolist(), first_module=module.tolist(),
                       first_physical=signed_first(phys[i,j]).tolist(),
                       first_latent=signed_first(trace["latent"][i,j]).tolist() if i else None,
                       action_id=tensor_id(x[i,j]), by_horizon={})
            for end in horizons:
                require(0<end<=h,"Missing control horizon")
                row["by_horizon"][str(end)] = dict(
                    cost=list_finite(trace["total"][i,j,:,end-1]),
                    state=list_finite(field[i,j,:,:end].double().sum(1)),
                    effort=list_finite(fee[i,j,:,:end].double().sum(1)))
            table[cell+"/"+arm] = row
    return table


def run(out,d,t,ds,seed,refine,proof):
    require((d,t,ds,seed) in BLOCKS and refine in CLOCKS,"Unknown design cell")
    name = _device("cuda")
    bank = inputs(ds,seed)
    readers, sources = controllers(d,t,"cuda")
    require(dict(**evidence(*bank,seed),sources=sources)==proof, "Changed bank or checkpoint")
    pde = environment(META,refine)
    require((pde.dt,pde.substeps)==(.01/refine,5*refine),"Wrong resolution")
    trace, geom = simulate(pde, bank, readers)
    table = audit(trace,bank)
    hashes_by_name = hashes(trace)
    atomic(out/"trace.pt",dict(trace=trace, inputs=proof["input_id"],sources=sources,refine=refine))
    return dict(device=name, dt=pde.dt, substeps=pde.substeps, seconds_per_decision=pde.dt*pde.substeps,
                proof=ident(proof), input_id=proof["input_id"], sources=sources, geometry=geom,
                sha256=hashes_by_name, rows=table, peak_bytes=torch.cuda.max_memory_allocated())
