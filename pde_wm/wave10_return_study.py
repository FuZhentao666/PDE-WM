"""Feedback direction and gain on independently refitted load observers.

Shared resources from the internal replication are training products only.
This study never reads an earlier test bank, cost record or evaluation output.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import wave10_moments as moments, wave10_phase as ph, wave10_poles as poles
from .wave10 import observer, fir, load_filter, replication
from .wave10.bank import energy,effort,finite,step
from .wave10.common import atomic,hashes,ident,load,tensor_id
from .wave10.forcing import feedback
from .wave10.harmonics import attached
from .wave10.physical import _device
from .wave10.teaching import file_for
from .wave10.telemetry import event_codes,list_finite,signed_first,summarize
from .wave10_enstrophy import bound,check
from scripts.run_wave9_long_closed_loop import _sample_forcing_and_noise

STUDY = Path(os.getenv("WAVE10_RETURN_OUTPUT","outputs/wave10_return"))
SENSOR = "cosine_grid"
BLOCKS = tuple((d,t,83_102_801+211*i,93_112_901+211*i)
               for i,(d,t) in enumerate(replication.BLOCKS))
PILOT = ((42,101,42,740042),)
TYPES = ("train","fit","stress","refine","utility")
MODELS = {"C":("contrast","extended"),"G":("direct","forcing")}
ABBREV = {"W":"nominal","E":"supervised"}
STRESS = ("g80","g101","g105","g120","low_out_high_return","high_out_low_return","lead","perp")
UTILITY = ("base","g80","g90","constant14","onehalf","high_out_low_return")
# All conventional predictors are trained at the same cosine sites.
BASELINES = {
    **{f"{kind}_{mode}_{int(100*g)}":(kind,mode,g)
       for kind in ("C","F") for mode in ("history","forcing_span") for g in (.25,.5)},
    **{f"{kind}_{int(100*g)}":(kind,"forcing_span",g)
       for kind in ("G","L") for g in (.5,1.,1.5)}
}


def inputs(env,ds,n,horizon,split):
    if split=="pilot":
        if (ds,n,horizon)!=(42,16,500):
            raise ValueError("Bad pilot cohort")
        return ph.inputs(env,ds,n,horizon,"development")
    seed = {d:v for _,_,d,v in BLOCKS}
    if split!="independent" or ds not in seed or (n,horizon)!=(256,500):
        raise ValueError("Unregistered test draw")
    meta = ph.metadata(env)
    pde = ph.environment(meta)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ds)
        x = pde.sample_initial_state(n,torch.device("cpu"))
    fp,noise = _sample_forcing_and_noise(pde,meta["env"],n,horizon,meta["noise_std"],
                                   meta["num_sensors"],"multi_jump",torch.device("cpu"),seed[ds])
    return x,fp,noise,seed[ds]


def weights_file(env,d):
    return STUDY/"fitted"/f"{env}_{d}"/"linear.pt"


def net_file(env,ds,seed,objective,coverage,sensors):
    if sensors!=SENSOR or (objective,coverage) not in MODELS.values():
        raise ValueError("Unexpected training product")
    return STUDY/"fitted"/f"{env}_{ds}"/f"{objective}_{coverage}_{sensors}_{seed}.pt"


@contextmanager
def separate_output():
    """Redirect only the auxiliary GRU destination in this single-task process."""
    path = observer.observer_path
    try:
        observer.observer_path = net_file
        yield
    finally:
        observer.observer_path = path


def neural(out,env,train_ds,seed,objective,coverage,device):
    if train_ds not in replication.REPLICA_DATA or (objective,coverage) not in MODELS.values():
        raise ValueError("Use the historical fitted networks for the pilot")
    with separate_output():
        return observer.train(out,env=env,ds=train_ds,seed=seed,objective=objective,coverage=coverage,
                              sensors=SENSOR,updates=800,protocol=1,device=device)


def second_moment(env,d,r):
    rows,ids = [],[]
    for j in range(8):
        sample = load(file_for(env,d,j))
        meta,fields = sample["meta"],sample["fields"]
        key = meta["stream_id"]
        if (meta["env"]!=env or meta["ds"]!=d or meta["split"]!="train_100" or
            key!=ident(hashes(fields)) or (meta["n"],meta["horizon"])!=(256,192)):
            raise ValueError("Wrong teacher data")
        y = attached(env,d,j,SENSOR,key)
        ids.append(key)
        rows.append((y,fields["action"],fields["valid"]))
    y,a,valid = [torch.cat(v) for v in zip(*rows)]
    valid[:,-1] = False
    x,n = moments.covariance(y,a,valid,r)
    return x,n,ident(ids),hashes(dict(clean=y,executed=a,valid=valid))


def fit(env,d):
    """Fit the nominal filter first, then read the separately supervised matrices.

    The pre-existing internal load observer is restored without modifying it.
    The current-field and forcing FIR fits have different supervised targets.
    """
    dest = weights_file(env,d)
    if dest.exists():
        return linear(env,d)[1]
    pde,ops,_ = ph.operators(env,0)
    r = ops["arrays"][0]["response"]
    z,_ = ph.harmonic_decoder(pde,ph.metadata(env))
    sigma = ph.metadata(env)["noise_std"]
    xx,windows,stream,signals = second_moment(env,d,r)
    priors,_,correction = moments.nominal_filters(xx,z,ops["native"],sigma)
    w = priors["nominal"].float().contiguous()
    e,model = load_filter.restore_observer(env,d,42,"load_filter","forcing",SENSOR,"cpu")
    readout = (e.weight.double()@e.directions.double()).float().contiguous()
    if (model["stream_id"]!=stream or model["rows"]!=windows or not torch.equal(e.response,r) or
        model["sensor_id"]!=tensor_id(ops["arrays"][0]["coords"])):
        raise ValueError("Supervision or sensor mismatch")
    tensors = {"W":w,"E":readout}
    reports = {}
    for tag,coverage in (("F","extended"),("L","forcing")):
        if tag=="F" and d==42:
            net,info = fir.restore_observer(env,d,42,"fir","extended",SENSOR,"cpu")
            if info["stream_id"]!=stream or info["anchor_id"]!=model["anchor_id"]:
                raise ValueError("Changed pilot ridge reference")
        else:
            data,_,_,gid,aid,sd = observer.labels(env,d,coverage,SENSOR)
            if gid!=stream or aid!=model["anchor_id"] or sd!=sigma:
                raise ValueError("Unpaired regression baseline")
            if tag=="L" and (model["training_labels_id"]!=tensor_id(data["work"]) or
                              signals!=hashes(dict(clean=data["clean"],executed=data["action"],valid=data["valid"]))):
                raise ValueError("Mismatched forcing targets")
            net,info = fir.fit(data,sd)
        old = net.state_dict()
        reports[tag] = dict(rows=info["rows"],id=ident(hashes(old)),target=coverage)
        tensors.update({tag+"."+k:v for k,v in old.items()})
    meta = dict(env=env,train_ds=d,anchor_id=model["anchor_id"],stream=stream,windows=windows,
                moment=tensor_id(xx),inputs=signals,source=model["state_id"],sensor=model["sensor_id"],
                target=model["training_labels_id"],correction=correction,baselines=reports,
                weights=hashes(tensors),response=tensor_id(r))
    meta["id"] = ident(meta)
    atomic(dest,dict(coeff=tensors,meta=meta))
    return meta


def linear(env,d):
    obj = load(weights_file(env,d))
    meta,weights = obj["meta"],obj["coeff"]
    if ((meta["env"],meta["train_ds"])!=(env,d) or meta["weights"]!=hashes(weights) or
        ident({k:v for k,v in meta.items() if k!="id"})!=meta["id"]):
        raise ValueError("Damaged linear fit")
    return weights,meta


def baselines(env,d,t,device,meta,weights):
    nets,ids = {},{}
    for key,(obj,cov) in MODELS.items():
        if d==42:
            net,info = observer.restore_observer(env,d,t,obj,cov,SENSOR,device)
        else:
            with separate_output():
                net,info = observer.restore_observer(env,d,t,obj,cov,SENSOR,device)
        spec = dict(env=env,ds=d,seed=t,objective=obj,coverage=cov,sensors=SENSOR,updates=800,
                    protocol=1,device="cuda",stream_id=meta["stream"],anchor_id=meta["anchor_id"])
        if any(info[k]!=v for k,v in spec.items()):
            raise ValueError("Changed observer calibration")
        nets[key],ids[key] = net,info["state_id"]
    for key in ("L","F"):
        net = fir.FIR(ph.metadata(env)["num_sensors"],8)
        state = {k[2:]:v for k,v in weights.items() if k.startswith(key+".")}
        net.load_state_dict(state,strict=True)
        ids[key] = ident(hashes(state))
        if ids[key]!=meta["baselines"][key]["id"]:
            raise ValueError("Changed FIR reference")
        nets[key] = net.eval().requires_grad_(False).to(device)
    return {k:observer.Causal(nets[j]) for k,(j,_,_) in BASELINES.items()},ids


def keys(stage):
    if stage not in ("stress","refine","utility"):
        raise ValueError("Unknown intervention panel")
    names = UTILITY if stage=="utility" else STRESS
    return ["zero"]+[k+"_"+s for k in ABBREV for s in names]+(list(BASELINES) if stage=="utility" else [])


def interventions(stage,weights,r,P):
    regular = stage=="utility"
    summary = {}
    use = {}
    for kind,method in ABBREV.items():
        all_cases,settings = poles.design(r,weights[kind],P)
        if kind=="W":
            use["zero"] = all_cases["zero"]
        for key in UTILITY if regular else STRESS:
            use[kind+"_"+key] = (r,1.4*weights[kind]) if key=="constant14" else all_cases[key]
        info = dict(method=method,threshold=settings["threshold"],leading=settings["leading"],
                    orthogonal=settings["orthogonal"],cases={})
        for label,(a,b) in use.items():
            if label.startswith(kind+"_"):
                L = poles.lag_matrices(a.numpy(),b.numpy(),P.numpy())
                eigen = np.linalg.eigvals(poles.companion(L))
                info["cases"][label] = dict(response=tensor_id(a),weight=tensor_id(b),
                        rho=float(np.max(abs(eigen))),determinant=float(np.linalg.det(np.eye(8)-L.sum(0))),
                        dc_max_real=float(np.linalg.eigvals(L.sum(0)).real.max()))
        summary[kind] = info
    return use,summary


@torch.no_grad()
def execute(pde,ops,stage,x,fp,noise,maps,peers,device):
    count,n,h = len(keys(stage)),len(x),fp.shape[1]
    if list(maps)+list(peers)!=keys(stage):
        raise ValueError("Unknown policy or permutation")
    r,w = [torch.stack(ts).to(device) for ts in zip(*maps.values())]
    front = len(maps)*n
    sensors = ops["arrays"][0]["coords"]
    m = len(sensors)
    if noise.shape!=(n,h+1,m) or fp.shape!=(n,h,3) or x.shape!=(n,1,64,64):
        raise ValueError("Inconsistent held-out geometry")
    u = x.to(device).repeat(count,1,1,1)
    reference = ops["forcing_span"]
    fp,noise = fp.to(device),noise.to(device)
    prev = u.new_zeros(count*n,8)
    charge = u.new_zeros(count*n)
    limit = 100.*energy(u).clamp_min(1.)
    mem = None
    start = time.monotonic()
    data = {}
    for t in range(h):
        y,_ = pde.observe_sparse(u,m,noise_std=0.,sensor_coords=sensors,noise_override=noise[:,t].repeat(count,1))
        a0,q0,mem = poles.control_step(t,y[:front].reshape(len(maps),n,m),prev[:front].view(len(maps),n,8),
                                      mem,r,w,reference)
        acts,readings = [a0.flatten(0,1)],[q0.flatten(0,1)]
        hidden = [u.new_zeros(front)]
        for i,(tag,learner) in enumerate(peers.items()):
            kind,where,gain = BASELINES[tag]
            sl = slice(front+i*n,front+(i+1)*n)
            estimate,q = learner.update(t,y[sl],torch.ones_like(y[sl]),prev[sl])
            if kind in ("L","G"):
                # A common pre-constraint gain for all load estimators.
                q = gain*q
                a = -feedback(q,where,ops)
            else:
                # The original field-readout policy has post-constraint scaling.
                b = q.clamp(-1.2,1.2) if where=="history" else feedback(q,where,ops)
                a = -gain*b
            acts.append(a)
            readings.append(q)
            ref = learner.memory[0].abs().amax(1)
            hidden.append(torch.maximum(ref,estimate.abs().amax(1)))
        a,q,internal = torch.cat(acts),torch.cat(readings),torch.cat(hidden)
        u = step(pde,u,a,fp[:,t].repeat(count,1))
        field,fee = energy(u),effort(a)
        cost = field+fee
        charge = charge+cost
        code = event_codes(y,None,None,a,u,charge)
        code[(code!=1)&(~finite(q)|~internal.isfinite())] = 3
        metrics = dict(y=y,readout=q,action=a,field=field,effort=fee,cost=cost,cumulative=charge,
                       module=code,physical_flag=~finite(u)|~charge.isfinite()|(field>limit),
                       readout_flag=~finite(q)|(q.abs()>100).any(1),action_norm=a.norm(dim=1),internal=internal,
                       latent_flag=~internal.isfinite()|(internal>100),
                       saturation=(a.abs()>=1.2-1.e-5).float().mean(1))
        for k,v in metrics.items():
            data.setdefault(k,[]).append(v)
        prev = a
        if t%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("step",t,round(time.monotonic()-start,3),flush=True)
    return {k:torch.stack(tensors,1).cpu() for k,tensors in data.items()}


@torch.no_grad()
def simulate(out,*,stage,env,train_ds,seed,ds,n,horizon,refine,device,split,expected=None):
    name = _device(device)
    weights,meta = linear(env,train_ds)
    pde,ops,geometry = ph.operators(env,0,refine,device)
    r,P = ops["arrays"][0]["response"].cpu(),ops["forcing_span"].cpu()
    if (meta["response"]!=tensor_id(r) or meta["sensor"]!=geometry["arrays"]["0"]["ids"]
            or refine!=(4 if stage=="refine" else 2)):
        raise ValueError("Different sensor or time discretization")
    maps,settings = interventions(stage,weights,r,P)
    networks,ids = baselines(env,train_ds,seed,device,meta,weights) if stage=="utility" else ({},{})
    x,fp,noise,eval_seed = inputs(env,ds,n,horizon,split)
    paths = hashes(dict(initial=x,noise=noise,forcing=fp))
    starts = [tensor_id(q) for q in x]
    if expected is not None and expected!=dict(inputs=paths,starts=starts,seed=eval_seed,input_id=ident(paths)):
        raise ValueError("Changed eligibility record")
    if not bool((fp[:,:,2].abs()<=1.5).all()):
        raise ValueError("Load exceeds the physical bound")
    trace = execute(pde,ops,stage,x,fp,noise,maps,networks,device)
    z = trace["field"][:n]
    common = dict(env=env,ds=ds,n=n,horizon=horizon,input_id=ident(paths),zero=tensor_id(z),dt=pde.dt,
                  substeps=pde.substeps,period=pde.dt*pde.substeps,device=device)
    bank = dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),
                eval_seed=eval_seed,zero=z,offset=0)
    rows = {}
    cap = bound(pde)["step"]
    for i,key in enumerate(keys(stage)):
        part = {k:v[n*i:(i+1)*n] for k,v in trace.items()}
        m = summarize(part,bank)
        if key in maps and key!="zero":
            m.update(poles.diagnostics(part,settings[key[0]]["leading"]))
        else:
            m.update(action_sha256=tensor_id(part["action"]),first_readout=signed_first(part["readout_flag"]).tolist(),
                     norm_by_start=list_finite(part["action_norm"].mean(1)))
        growth = check(part["field"].numpy(),energy(x).numpy(),cap)
        m.update(first_excess=growth["first"].tolist())
        rows[key] = m
    atomic(out/"trace.pt",dict(trace=trace,inputs=paths,labels=list(rows)))
    return dict(common=common,rows=rows,device_name=name,geometry=geometry,inputs=paths,starts=starts,
                evaluation_seed=eval_seed,fit=meta,learned=ids,settings=settings,growth_bound=cap,
                coefficients={k:weights[k].tolist() for k in ABBREV})
