"""Recondition the integrator on the exact first finite excess interval.

The original simulator is never modified. The controlled, local repeats
use the same state, action and force, with the same period. Causally prior
path divergence cannot account for a difference on such a repeat.
"""
from __future__ import annotations

from collections import defaultdict
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import wave10_enstrophy as law
from .wave10.bank import case,energy,step
from .wave10.common import ROOT,atomic,environment,hashes,ident,load,tensor_id
from .wave10.telemetry import list_finite

FACTORS = (1,2,4,8,16)


def inputs(pde,state,action,fp):
    """Exact phase-forcing arithmetic in ControlledNS2DPhaseForced.step."""
    phi_y = fp[:,0].view(len(state),1,1)
    phi_x = fp[:,1].view(len(state),1,1)
    amp = fp[:,2].view(len(state),1,1)
    k = float(pde.kf)
    drive = -amp*k*(torch.cos(k*pde.y_grid+phi_y)+.5*torch.cos(k*pde.x_grid+phi_x))
    ctrl = torch.einsum("ba,ahw->bhw",action.clamp(-1.5,1.5),pde.ctrl_curls)
    return (drive+ctrl).unsqueeze(1)


def rms(x):
    return x.double().flatten(1).square().mean(1).sqrt()


def inner(a,b):
    return (a.double().flatten(1)*b.double().flatten(1)).mean(1)


def inspect(pde, state, force, stages=False):
    """Execute the native method and split measured work at the midpoint.

    Let N_h be the implemented, output-masked advection. Spatial production
    is <w_bar,N_h(w_bar)>. Temporal production is the change upon replacing
    N_h(w_bar) by the predictor-corrector average used by the code.
    """
    norm = torch.fft.rfft2
    inv = lambda x: torch.fft.irfft2(x,s=(pde.resolution,pde.resolution))
    forcing = norm(force)
    lin = -(1./pde.reynolds)*pde.k2
    denom = 1.-.5*pde.dt*lin
    numer = 1.+.5*pde.dt*lin
    zero = torch.zeros_like(forcing)
    w = state
    values = defaultdict(list)
    for _ in range(pde.substeps):
        old = norm(w)
        f1 = pde._advection_and_force_hat(w,forcing)
        predictor = inv((numer*old+pde.dt*f1)/denom)
        f2 = pde._advection_and_force_hat(predictor,forcing)
        new = (numer*old+.5*pde.dt*(f1+f2))/denom
        nxt = inv(new)
        if stages:
            # Evaluate the diagnostic split in double precision on the
            # actual float32 endpoint pair. No feedback into the solver.
            mid = .5*(w.double()+nxt.double())
            avg = inv(.5*(f1.to(torch.complex128)+f2.to(torch.complex128))-forcing.to(torch.complex128))
            nl = inv(pde._advection_and_force_hat(mid,zero.to(torch.complex128)))
            visc = inv(norm(mid)*lin.double())
            values["work"].append(pde.dt*inner(mid,force))
            values["viscous"].append(pde.dt*inner(mid,visc))
            values["spatial"].append(pde.dt*inner(mid,nl))
            values["temporal"].append(pde.dt*inner(mid,avg-nl))
        w = nxt
    return w,{k:torch.stack(v,1).sum(1) for k,v in values.items()}


def same(a,b):
    return bool(((a==b)|(a.isnan()&b.isnan())).all())


def local(pde,x,a,fp,original_next,keep,trace=False):
    if not keep.any():
        return {},{}
    f = inputs(pde,x,a,fp)
    if not torch.isfinite(f[keep]).all():
        raise ValueError("Invalid command on finite excess interval")
    old = rms(x[keep])
    force = rms(f[keep])
    cap = pde.dt*pde.substeps*force
    out = dict(index=keep.nonzero().flatten().tolist(),before=list_finite(old),force=list_finite(force),
               inputs=hashes(dict(state=x[keep],action=a[keep],forcing=fp[keep])),levels={})
    end,history = {},{}
    from copy import deepcopy
    for refine in FACTORS:
        model = deepcopy(pde)
        model.dt /= refine
        model.substeps *= refine
        z, terms = inspect(model,x,f,stages=refine==1)
        if refine==1:
            if not same(z[keep],original_next[keep]):
                raise ValueError("Local repeat did not reproduce full state bitwise")
            if not same(z[keep],step(pde,x,a,fp)[keep]):
                raise ValueError("Independent stage implementation differs from solver")
        z = z[keep]
        end[refine] = z
        growth = rms(z)-old
        info = dict(growth=list_finite(growth),state=tensor_id(z),
                    actual_excess=list_finite(growth-cap),finite=torch.isfinite(z.flatten(1)).all(1).tolist())
        if refine==1:
            before = .5*old.square()
            after = .5*rms(z).square()
            change = after-before
            total = sum(terms.values())[keep]
            norm = 1.+abs(change)+sum(abs(t[keep]) for t in terms.values())
            budget = dict(**{k:list_finite(v[keep]) for k,v in terms.items()},change=list_finite(change),
                          residual=list_finite(change-total),scaled=list_finite(abs(change-total)/norm))
            out["budget"] = budget
        if trace:
            history[str(refine)] = z.clone()
        out["levels"][str(refine)] = info
    for i in FACTORS[:-1]:
        neighbor = rms(end[i].double()-end[i*2].double())
        out["levels"][str(i)]["rms_to_next"] = list_finite(neighbor)
    return out,history


@torch.no_grad()
def run(out,*,source,group,env,ds,seed,schedule,device):
    if device!="cpu" or ds!=42 or env not in ("jets","turb"):
        raise ValueError("Only the historical CPU planar trajectories are eligible")
    meta = json.loads((ROOT/"jobs"/source/"status.json").read_text(encoding="utf-8"))
    c,m = meta["configuration"],meta["metrics"]
    if meta["status"]!="complete" or (c["schedule"],c["seed"],c["env"])!=(schedule,seed,env):
        raise ValueError("Misidentified closed-loop trace")
    ref = load(Path(meta["artifact_path"])/"trace.pt")
    bank = case(env,ds,schedule,"e4",c.get("refine",1))
    track = ref["trace"]
    if (ref["pair_id"]!=bank["pair_id"] or m["pair_id"]!=bank["pair_id"] or
        tensor_id(track["action"])!=m["action_sha256"] or (bank["forcing"][:,:,2].abs()>law.MAX_LOAD).any()):
        raise ValueError("Replay conditions changed")
    pde = environment(bank["meta"],bank["refine"])
    params = law.bound(pde)
    initial = bank["initial"]
    n = len(initial)
    check = law.check(track["field"].numpy(),energy(initial).numpy(),params["step"],m.get("valid_action_prefix"))
    start = torch.tensor(check["first"],dtype=torch.long)
    fp = bank["forcing"]
    record = dict(source=source,phase=group,configuration=c,pair_id=bank["pair_id"],inputs=bank["input_id"],
                  actions=m["action_sha256"],first=start.tolist(),n=n,count=int((start>0).sum()),bound=params["step"],
                  original_events=m["first_nonfinite"],physical=m["first_physical"],device="cpu",windows={})
    if not (start>0).any():
        return record
    t0 = time.monotonic()
    storage = {}
    # Retain a native batch of 32 at both comparison periods to avoid a
    # different FFT plan or a different matrix shape in the control sum.
    for j in (0,1):
        storage[j] = dict(x=torch.zeros_like(initial),a=torch.zeros(n,8),p=torch.zeros_like(fp[:,0]),
                          z=torch.zeros_like(initial))
    x = initial
    for t in range(int(start.max())):
        a = track["action"][:,t].contiguous()
        f = fp[:,t]
        z = step(pde,x,a,f)
        involved = start>=t+1
        if not same(energy(z)[involved],track["field"][involved,t]):
            raise ValueError(f"Prefix did not replay exactly at step {t+1}")
        for j,box in storage.items():
            hits = start==t+1+j
            for k,v in zip(("x","a","p","z"),(x,a,f,z)):
                box[k][hits] = v[hits]
        x = z
        if t%50==0:
            print("replay",t,round(time.monotonic()-t0,3),flush=True)
    for j,box in storage.items():
        label = "breach" if not j else "previous"
        metrics,_ = local(pde,box["x"],box["a"],box["p"],box["z"],start>j)
        record["windows"][label] = metrics
    atomic(out/"windows.pt",dict(boxes=storage,first=start,pair_id=bank["pair_id"]))
    return record
