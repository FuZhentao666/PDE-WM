"""Conditional E4 diagnostic with per-substep external and actuator power.

No feedback from the diagnostic quantities into a controller. The double
precision solver is the native predictor-corrector with a new upper limit on
dyadic refinements. All sums are per unit area in the discrete grid norm.
"""
from __future__ import annotations

from copy import deepcopy
from collections import defaultdict
import json
import os
from pathlib import Path

import torch

from .wave10 import experiment
from .wave10.bank import energy,case
from .wave10.common import ROOT,load,hashes,ident,restore,atomic,tensor_id
from .wave10.telemetry import summarize,list_finite,signed_first
from .wave10_step_audit import inputs,inner
from .wave10_substeps import requirements,LIMIT
from .wave10_enstrophy import bound,check

STUDY=Path(os.environ.get("WAVE10_FLUX_OUTPUT","outputs/wave10_flux"))
MAXIMUM=1024
POLICIES={
    "base":("adaptive",1.),"quarter":("adaptive",.25),"half":("adaptive",.5),
    "three_quarters":("adaptive",.75),"fixed":("fixed",1.),"projection":("projection",1.)
}
BUDGET=("input","drive","dissipation","nonlinear","rounding")
PARTS=("estimated","error","motion")
METHODS=("ph","linear","gru")


def resolution(pde,w):
    """Evaluate the exact same strict rule as before with a higher ceiling."""
    if w.shape[1:]!=(1,64,64) or w.dtype!=torch.float64:
        raise ValueError("Expected full double-precision grid")
    psi=torch.fft.rfft2(w)*pde.inv_k2
    u=torch.fft.irfft2(1j*pde.ky*psi)
    v=torch.fft.irfft2(-1j*pde.kx*psi)
    speed=(u.square()+v.square()).flatten(1).amax(1).sqrt()
    levels,exceeds=requirements(speed,pde.dt,21,pde.reynolds,.5)
    d=pde.dt*21**2/pde.reynolds
    b=pde.dt*2.**.5*21*speed
    ratio=((d*d*b.square()+.25*b.pow(4))/(4*d)).pow(1./3.)/.5
    if not torch.equal(exceeds,ratio>LIMIT):
        raise ValueError("Previous ceiling disagreement")
    eligible=exceeds&torch.isfinite(ratio)
    levels[eligible]=2**torch.ceil(torch.log2(ratio[eligible].clamp(max=MAXIMUM))).long()
    return levels,ratio>MAXIMUM,exceeds


def modal_inner(a,b):
    """Parseval inner product, rfft2 default normalization of a real scalar grid."""
    v=(a.conj()*b).real
    # DC and Nyquist columns occur once. Rows are a full complex axis.
    return (v.sum((-3,-2,-1))+v[...,1:-1].sum((-3,-2,-1)))/4096.**2


def integrate(pde,w,force,command):
    """Preserve the floating-point update order, measure the evaluated stages."""
    if w.dtype!=torch.float64 or w.shape[1:]!=(1,64,64):
        raise ValueError("The work ledger requires the planar double-precision plant")
    forcing=torch.fft.rfft2(force)
    lin=-(1./pde.reynolds)*pde.k2
    h=pde.dt
    denom=1.-.5*h*lin
    numer=1.+.5*h*lin
    terms=w.new_zeros(len(w),4)
    for _ in range(pde.substeps):
        old=torch.fft.rfft2(w)
        k1=pde._advection_and_force_hat(w,forcing)
        pred=torch.fft.irfft2((numer*old+h*k1)/denom,s=(64,64))
        k2=pde._advection_and_force_hat(pred,forcing)
        new=(numer*old+.5*h*(k1+k2))/denom
        z=torch.fft.irfft2(new,s=(64,64))
        mid=.5*(w+z)
        ms=.5*(old+new)
        terms[:,0]+=h*inner(mid,command)
        terms[:,1]+=h*inner(mid,force-command)
        terms[:,2]+=h*modal_inner(ms,lin*ms)
        terms[:,3]+=h*modal_inner(ms,.5*(k1+k2)-forcing)
        w=z
    return w,terms


class WorkClock:
    def __init__(self):
        self.solver=None
        self.models={}
        self.logs=defaultdict(list)

    @torch.no_grad()
    def __call__(self,pde,state,action,fp,param=None):
        if param is not None or fp is None or state.device.type!="cpu" or pde.resolution!=64:
            raise ValueError("Expected the two switched E4 flows")
        if self.solver is None:
            self.solver=deepcopy(pde).double()
        current=self.solver
        w,a,f=state.double(),action.double(),fp.double()
        levels,limit,previous=resolution(current,w)
        force=inputs(current,w,a,f)
        command=torch.einsum("ba,ahw->bhw",a.clamp(-1.5,1.5),current.ctrl_curls)[:,None]
        result=torch.empty_like(w)
        terms=w.new_empty(len(w),4)
        for k in levels.unique().tolist():
            if k not in self.models:
                m=deepcopy(current)
                m.dt/=k
                m.substeps*=k
                if m.dt*m.substeps!=pde.dt*pde.substeps:
                    raise ValueError("Time changed")
                self.models[k]=m
            indices=torch.nonzero(levels==k).flatten()
            z,t=integrate(self.models[k],w[indices],force[indices],command[indices])
            result[indices],terms[indices]=z,t
        step_size=pde.dt*pde.substeps
        entries=dict(level=levels,cap=limit,previous_cap=previous,
                     current=step_size*inner(w,command),
                     drive_current=step_size*inner(w,force-command))
        for i,key in enumerate(BUDGET[:-1]):
            entries[key]=terms[:,i]
        for k,v in entries.items():
            self.logs[k].append(v)
        return result.to(state.dtype)


@torch.no_grad()
def account(clock,t,model):
    """Two exact decompositions use executed action, with no model counterfactual."""
    parts={k:torch.stack(rows,1) for k,rows in clock.logs.items()}
    pde=clock.solver
    action=t["action"].double()
    u=t["state_energy"].double()
    field=t["field"].double()
    if not torch.allclose(u[:,1:],field[:,:-1],rtol=0.,atol=0.,equal_nan=True):
        raise ValueError("Timestamps do not match")
    # The residual includes roundoff at the entry and exit of each period.
    parts["rounding"]=field-u-sum(parts[k] for k in BUDGET[:-1])
    if model is None:
        estimate=torch.zeros_like(field)
    else:
        n,h=field.shape
        values=[]
        for start in range(0,h,10):
            idx=slice(start,min(start+10,h))
            x=model.decode(t["posterior"][:,idx].flatten(0,1))
            c=torch.einsum("ba,ahw->bhw",action[:,idx].flatten(0,1).clamp(-1.5,1.5),pde.ctrl_curls)
            values.append(inner(x,c[:,None]).reshape(n,-1))
        estimate=torch.cat(values,1)*pde.dt*pde.substeps
    parts["estimated"]=estimate
    parts["error"]=parts["current"]-estimate
    parts["motion"]=parts["input"]-parts["current"]
    return parts


def totals(parts,field,fee,initial,charge,h):
    """Express the time-summed score through repeated input contributions."""
    weight=torch.arange(h,0,-1,dtype=torch.float64)
    terms={k:(parts[k][:,:h]*weight).sum(1) for k in (*BUDGET,*PARTS)}
    terms["initial"]=initial.double()*h
    terms["effort"]=fee[:,:h].double().sum(1)
    total=field[:,:h].double().sum(1)+terms["effort"]
    terms["accumulation"]=charge[:,h-1].double()-total
    budget=terms["initial"]+terms["effort"]+sum(terms[k] for k in BUDGET)
    scale=1.+abs(total)+abs(terms["initial"])+sum(abs(terms[k]) for k in BUDGET)
    error=(budget-total).abs()/scale
    if ((error>5.e-10)&torch.isfinite(error)).any():
        raise ValueError("Weighted power identity failed")
    terms["relative_error"]=error
    return {k:list_finite(v) for k,v in terms.items()}


def zero_path(env,schedule):
    return STUDY/"zero"/f"{env}_{schedule}.pt"


def run(out,*,env,ds,source,seed,schedule,method,treatment,device):
    ref=json.loads((ROOT/"jobs"/source/"status.json").read_text())
    c,b=ref["configuration"],ref["metrics"]
    if (ref["status"]!="complete" or (env,ds,method,seed,schedule)!=(c["env"],c["ds"],c["method"],c["seed"],c["schedule"])
        or c["n"]!=32 or c["horizon"]!=500 or c["mode"]!="adaptive" or c["policy"]!="original" or
        c.get("scale",1.)!=1. or c.get("refine",1)!=1 or env not in ("turb","jets") or ds!=42 or device!="cpu"):
        raise ValueError("Unmatched parent trajectory")
    bank=case(env,42,schedule,"e4",1)
    if (b["input_id"]!=bank["input_id"] or b["pair_id"]!=bank["pair_id"] or
        not (bank["forcing"][:,:,2].abs()<=1.5).all()):
        raise ValueError("Incorrect plant draws")
    model,state=None,None
    zero=zero_path(env,schedule)
    mode,scale="adaptive",1.
    if method!="zero":
        if method not in METHODS or c["steps"]!=20:
            raise ValueError("Unknown policy")
        mode,scale=POLICIES[treatment]
        model,info,_=restore(env,42,method,seed,True)
        state=ident(hashes(model.state_dict()))
        if state!=b["checkpoint_state"]:
            raise ValueError("Changed historical weights")
        z=load(zero)
        if z["parent"]!=bank["pair_id"] or tensor_id(z["field"])!=z["id"]:
            raise ValueError("Different untreated system")
    elif treatment!="zero":
        raise ValueError("Unknown untreated policy")
    # Each process evaluates a single policy and immediately restores the
    # controller entry point. Neither action nor belief update sees the clock.
    clock=WorkClock()
    original=experiment.step
    try:
        experiment.step=clock
        t,_=experiment.simulate(bank,model,mode=mode,scale=scale,policy="original",
                                steps=c["steps"],length=c.get("length",6),detail=True)
    finally:
        experiment.step=original
    if len(clock.logs["level"])!=500:
        raise ValueError("Wrong control horizon")
    if method=="zero":
        if t["action"].count_nonzero():
            raise ValueError("Nonzero reference")
        z=dict(field=t["field"],parent=bank["pair_id"],id=tensor_id(t["field"]))
        if zero.exists() and load(zero)["id"]!=z["id"]:
            raise ValueError("Conflicting reference")
        if not zero.exists():
            atomic(zero,z)
    bank["zero"]=z["field"]
    bank["pair_id"]=ident(dict(parent=z["parent"],clock="strict",maximum=MAXIMUM,zero=z["id"]))
    m=summarize(t,bank)
    parts=account(clock,t,model)
    init=energy(bank["initial"])
    cap=bound(clock.solver)["step"]
    diagnostic=check(t["field"].numpy(),init.numpy(),cap)
    balance={h:totals(parts,t["field"],t["effort"],init,t["cumulative"],int(h)) for h in m["by_horizon"]}
    m["nominal_dt"]=m.pop("pde_dt")
    m["nominal_substeps"]=m.pop("pde_substeps")
    m.update(source=source,parent=z["parent"],zero=z["id"],checkpoint=state,mode=mode,scale=scale,
             action_sha256=tensor_id(t["action"]),maximum=MAXIMUM,clock="strict",bound=cap,
             first_excess=diagnostic["first"].tolist(),first_limit=signed_first(parts["cap"]).tolist(),
             first_previous_limit=signed_first(parts["previous_cap"]).tolist(),
             steps=parts["level"].sum(1).tolist(),max_level=parts["level"].amax(1).tolist(),
             balance=balance,hashes=hashes(parts),initial=list_finite(init))
    atomic(out/"trace.pt",dict(trace=t,budget=parts,pair_id=bank["pair_id"],inputs=bank["input_id"]))
    return m
