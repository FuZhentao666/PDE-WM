"""Reintegrate the full Turb withdrawal cohort with strictly fixed physical inputs."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .bank import case, energy, effort, f_at, finite, step
from .common import ROOT, atomic, environment, ident, load, tensor_id
from .physical import _device
from .switching import CUTS, TARGETS, truncate, validate
from .telemetry import event_codes, summarize


def recipes(phase,envs,datasets,seeds):
    from .recipes import job,recipe
    if tuple(envs)!=("turb",) or set(datasets)!={42,202709} or tuple(seeds)!=(101,102,103):
        raise ValueError("Retain the complete affected development group")
    device="cpu" if phase=="withdraw_cpu" else "cuda"
    n=16 if device=="cpu" else 64
    for source in recipe("switch",envs,datasets,seeds):
        if source["target"]!=TARGETS[0]:
            continue
        for refine in ((1,2,4) if device=="cpu" else (2,4)):
            for offset in range(0,64,n):
                yield job("withdrawal_refine","Separate numerical sensitivity from a new controller.",
                          env="turb",ds=source["ds"],seed=source["seed"],schedule="multi_jump",horizon=500,
                          n=n,offset=offset,refine=refine,device=device,source=source["experiment_id"],protocol=1)


@torch.no_grad()
def run(out,*,env,ds,seed,schedule,horizon,n,offset,refine,device,source,protocol):
    if env!="turb" or ds not in (42,202709) or schedule!="multi_jump" or protocol!=1:
        raise ValueError("Unregistered task")
    name=_device(device)
    status=json.loads((ROOT/"jobs"/source/"status.json").read_text())
    cfg=status["configuration"]
    if (status["status"]!="complete" or cfg["target"]!=TARGETS[0]
            or (env,ds,seed,schedule,horizon)!=(cfg["env"],cfg["ds"],cfg["seed"],cfg["schedule"],cfg["horizon"])):
        raise ValueError("Withdrawal source mismatch")
    parent=load(Path(status["artifact_path"])/"switch.pt")
    ctrl=parent["trace"]["action"].reshape(len(CUTS),64,horizon,-1)
    if (tuple(parent["cuts"])!=CUTS or tensor_id(ctrl[-1])!=status["metrics"]["source_actions"]
            or not torch.equal(ctrl.flatten(0,1),truncate(ctrl[-1],CUTS))):
        raise ValueError("Changed withdrawal trajectory")
    sl=slice(offset,offset+n)
    actions=ctrl[:,sl].flatten(0,1).contiguous()
    bank=case(env,ds,schedule,"dev",n=n,horizon=horizon,offset=offset)
    if bank["input_id"]!=status["metrics"]["input_id"]:
        raise ValueError("Forcing or initial state changed")
    pde=environment(bank["meta"],refine).to(device)
    if pde.dt*pde.substeps!=bank["period"]:
        raise ValueError("Controller period changed")
    u=bank["initial"].to(device).repeat(len(CUTS),1,1,1)
    fp=bank["forcing"].to(device)
    act=actions.to(device)
    start=time.monotonic()
    cap=100.*energy(u).clamp_min(1.)
    total=u.new_zeros(len(u))
    traces={}
    for k in range(horizon):
        a=act[:,k].contiguous()
        u=step(pde,u,a,f_at(fp,k).repeat(len(CUTS),1),bank["param"])
        field,fee=energy(u),effort(a)
        cost=field+fee
        total=total+cost
        row=dict(field=field,effort=fee,cost=cost,cumulative=total,
                 physical_flag=~finite(u)|~total.isfinite()|(field>cap),module=event_codes(None,None,None,a,u,total))
        for key,v in row.items():
            traces.setdefault(key,[]).append(v)
        if k%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print(k,refine,time.monotonic()-start,flush=True)
    tracks={key:torch.stack(v,1).cpu() for key,v in traces.items()}
    tracks["action"]=actions
    refs={key:{k:v[lo:lo+n] for k,v in tracks.items()} for key,lo in (("zero",0),("target",n*(len(CUTS)-1)))}
    validate(tracks,refs,CUTS,n)
    bank.update(zero=tracks["field"][:n],dt=pde.dt,substeps=pde.substeps)
    bank["pair_id"]=ident(dict(inputs=bank["input_id"],zero=tensor_id(bank["zero"]),
                               range=[offset,offset+n],dt=pde.dt,device=device))
    rows={}
    for i,cut in enumerate(CUTS):
        rows[str(cut)]=summarize({k:v[i*n:(i+1)*n] for k,v in tracks.items()},bank)
    atomic(out/"refined.pt",dict(trace=tracks,pair_id=bank["pair_id"],cuts=CUTS))
    return dict(rows=rows,device_name=name,input_id=bank["input_id"],evaluation_seed=bank["eval_seed"],
                zero_id=tensor_id(bank["zero"]),source_actions=tensor_id(ctrl[-1]),
                source_id=status["metrics"]["source_id"],executed=tensor_id(actions))
