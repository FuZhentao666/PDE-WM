"""Nested band-limited inputs and open-loop replay of archived signed commands."""
from __future__ import annotations

import os
from pathlib import Path
import time

import torch

from . import wave10_galerkin as model, wave10_signed_replay as parent
from .wave10.common import atomic, environment, hashes, ident, load, sha, tensor_id
from .wave10.physical import _device
from .wave10.telemetry import list_finite, signed_first
from .wave10_galerkin import require

STUDY=Path(os.getenv("WAVE10_RESOLUTION_OUTPUT","outputs/wave10_resolution"))
CASES={"low":(64,21,1),"wide":(128,42,1),"fine":(128,42,2)}
PHYSICS={"turb":(1000.,.1,40),"jets":(100.,.05,10)}
OFFSETS=tuple(range(0,256,4))
TAGS=parent.TAGS
N,H=len(OFFSETS),parent.H
ENDS=(20,50,100,200,500)


def setting(env,scheme):
    n,k,ratio=CASES[scheme]
    re,period,steps=PHYSICS[env]
    return dict(grid=n,cutoff=k,reynolds=re,period=period,substeps=steps*ratio,
                dt=period/(steps*ratio),dtype="complex128")


def subset(a,b,offsets=OFFSETS):
    """Use the full-cycle donors, including donor 255 for recipient zero."""
    require(a.shape==b.shape==(5*256,H,8) and torch.equal(a,b) and torch.isfinite(a).all(),
            "Different or nonfinite parent commands")
    u=a[256:512]
    require(torch.equal(a,torch.cat((torch.zeros_like(u),u,-u,u.roll(1,0),-u.roll(1,0)))),
            "Wrong original sign or donor")
    require(u.abs().max()<=1.20001,"Earlier control bounds changed")
    return a.reshape(5,256,H,8)[:,list(offsets)].contiguous()


def lost_energy(initial,box):
    y=model.embed(box,64)
    kept=torch.fft.irfft2(y,s=(64,64),norm="forward")
    return ((initial-kept).square().sum((-2,-1))/initial.square().sum((-2,-1))).tolist()


def panel(p,status):
    env,ds=p["env"],p["ds"]
    m=status["metrics"]
    file=parent.STUDY/"jobs"/p["experiment_id"]/Path(status["artifact_path"]).name/"trace.pt"
    v=load(file)
    act=[v["series"][k]["action"] for k in parent.SCHEMES]
    selected=subset(*act)
    x,fp,noise=parent.inputs(env,ds)
    certificate=parent.evidence(x,fp,noise,ds)
    require(v["labels"]==TAGS and v["inputs"]==m["bank"]==certificate and
            m["source"]["state_id"]==p["checkpoint"],"Different parent assignment")
    action_ids={tag:tensor_id(val) for tag,val in zip(TAGS,act[0].chunk(5))}
    for i in parent.SCHEMES:
        require(all(m["rows"][f"{i}_{k}"]["action_sha256"]==h for k,h in action_ids.items()),
                "Unbound parent action histories")
    q=environment(parent.ph.metadata(env))
    re,period,_=PHYSICS[env]
    require(q.kf==4 and q.resolution==64 and q.reynolds==re and q.dt*q.substeps==period,
            "Physical assignment changed")
    g=q.ctrl_curls.double()
    x=x[list(OFFSETS),0].double()
    f=fp[list(OFFSETS)].double()
    u,c=model.project(x),model.project(g)
    basis=torch.cat([c,model.forcing_basis()])
    drive=model.selectors(f)
    evidence=dict(parent=p["experiment_id"],input_id=certificate["input_id"],
                  trace_sha256=sha(file),action_ids=action_ids,selected=tensor_id(selected),
                  starts=[certificate["starts"][k] for k in OFFSETS],
                  checkpoint=p["checkpoint"],action_source=m["source"]["path"],
                  series=hashes(dict(initial=u,drive=drive,basis=basis)),
                  dropped_state=lost_energy(x,u),dropped_actuator=lost_energy(g,c))
    return (u,basis,drive,selected),evidence


@torch.no_grad()
def solve(bank,env,scheme,device="cuda",heartbeat=False):
    u,basis,drive,action=bank
    spec=setting(env,scheme)
    n,k=spec["grid"],spec["cutoff"]
    bsize,h=drive.shape[:2]
    require(action.shape==(len(TAGS),bsize,h,8) and drive.shape==(bsize,h,4),"Wrong inputs")
    flow=model.FourierFlow(n,k,spec["reynolds"],spec["dt"],device)
    w=model.embed(u,n).to(device).repeat(len(TAGS),1,1)
    mapping=model.spatial_map(basis,n,device)
    # Build every drive in double precision, retaining the recorded float32 actions verbatim.
    coeff=torch.cat([action.double().flatten(0,1),drive.repeat(5,1,1)],-1)
    coeff=coeff.transpose(0,1).contiguous().to(device)
    fields,tails=[],[]
    start=time.monotonic()
    for j in range(h):
        f=model.linear_combination(coeff[j],mapping,n)
        for _ in range(spec["substeps"]):
            w=flow.step(w,f)
        e,t=flow.energy(w)
        fields.append(e)
        tails.append(t)
        if heartbeat and (j+1)%25==0:
            torch.cuda.synchronize()
            print("Decisions",j+1,"seconds",round(time.monotonic()-start,2),flush=True)
    return {key:torch.stack(v,1).cpu().reshape(len(TAGS),bsize,h) for key,v in
            (("field",fields),("tail",tails))}


def audit(bank,trace,scheme,ends=ENDS):
    initial,_,drive,actions=bank
    bsize,h=drive.shape[:2]
    field,tail=trace["field"],trace["tail"]
    fee=.01*actions.double().square().mean(-1)
    require(set(trace)=={"field","tail"} and field.shape==tail.shape==fee.shape==(5,bsize,h)
            and field.dtype==tail.dtype==torch.float64,"Missing double precision field costs")
    require(fee[0].count_nonzero()==0 and torch.equal(fee[1],fee[2]) and torch.equal(fee[3],fee[4]),
            "Inconsistent effort")
    ok=field.isfinite()
    require((field[ok]>=0).all() and (tail[ok]>=0).all() and
            (tail[ok]<=field[ok]*(1.+1.e-12)).all(),"Invalid spectral energies")
    if scheme=="low":
        require(tail[ok].count_nonzero()==0,"Unexpected high modes")
    cap=100.*model.FourierFlow(64,21,100.,.01).energy(model.embed(initial,64))[0].clamp_min(1.)
    cumulative=(field+fee).cumsum(-1)
    bad=~ok|~cumulative.isfinite()
    severe=bad|(field>cap[:,None])
    records={}
    for j,k in enumerate(TAGS):
        values={}
        for t in ends:
            require(0<t<=h,"Missing horizon")
            def total(z):
                return list_finite(z[j,:,:t].sum(-1))
            values[str(t)]=dict(cost=list_finite(cumulative[j,:,t-1]),state=total(field),
                                high=total(tail),effort=total(fee))
        records[k]=dict(first_nonfinite=signed_first(bad[j]).tolist(),
                        first_physical=signed_first(severe[j]).tolist(),by_horizon=values)
    return records


def run(out,c,bank,proof):
    name=_device("cuda")
    trace=solve(bank,c["env"],c["scheme"],heartbeat=True)
    metrics=audit(bank,trace,c["scheme"])
    digest=ident(proof)
    atomic(out/"trace.pt",dict(trace=trace,source=digest,scheme=c["scheme"]))
    return dict(rows=metrics,device_name=name,source=digest,sha256=hashes(trace),
                peak_bytes=torch.cuda.max_memory_allocated())
