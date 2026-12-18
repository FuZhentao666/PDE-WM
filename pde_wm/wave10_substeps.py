"""State-dependent substep sensitivity on the unmodified historical controller.

The choice of substeps is made from the pre-action field alone. A later alarm
never triggers a retry or a change of the recorded cost. Each worker handles
a single model, schedule and precision condition.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import torch

from .wave10 import experiment
from .wave10.bank import case,energy
from .wave10.common import ROOT,atomic,hashes,ident,load,restore,tensor_id
from .wave10.telemetry import summarize
from .wave10_enstrophy import bound,check
from .wave10_step_audit import inputs

STUDY = Path(os.environ.get("WAVE10_SUBSTEPS_OUTPUT","outputs/wave10_substeps"))
LIMIT = 64
RULES = ("regular","strict")
# Complete the time-step x arithmetic comparison. The original fixed float32
# histories already exist, so they never need a second training or rollout.
PRECISION = ("fixed64","regular32","strict32")


def requirements(speed,dt,cut,reynolds,margin):
    """Conservative frozen-velocity upper bound for every retained wave number."""
    if margin not in (1.,.5):
        raise ValueError("Invalid margin")
    d = dt*cut**2/reynolds
    b = dt*(2.**.5)*cut*speed
    ratio = ((d*d*b.square()+.25*b.pow(4))/(4*d)).pow(1./3.)/margin
    # The dyadic schedule is fixed before each plant advance. Record when
    # the cost cap is hit. Failed histories retain any nonfinite outputs.
    capped = ratio > LIMIT
    safe = torch.where(torch.isfinite(ratio),ratio.clamp(1.,LIMIT),torch.ones_like(ratio))
    return (2**torch.ceil(torch.log2(safe)).long()),capped


class LocalClock:
    def __init__(self,rule):
        if rule not in RULES+PRECISION:
            raise ValueError(rule)
        self.fixed = rule=="fixed64"
        self.single = rule.endswith("32")
        self.precision = "fp32" if self.single else "fp64_to_fp32"
        self.margin = None if self.fixed else (.5 if rule.startswith("strict") else 1.)
        self.choices,self.hit = [],[]
        self.solver = None
        self.models = {}

    @torch.no_grad()
    def __call__(self,pde,state,action,fp,param=None):
        if self.solver is None:
            self.solver = deepcopy(pde).double()
        model = self.solver
        if param is not None or fp is None or state.device.type!="cpu" or model.resolution!=64:
            raise ValueError("A switched planar task with the original parameters is required")
        x = state.double()
        psi = torch.fft.rfft2(x)*model.inv_k2
        u = torch.fft.irfft2(1j*model.ky*psi)
        v = torch.fft.irfft2(-1j*model.kx*psi)
        speed = (u.square()+v.square()).flatten(1).amax(1).sqrt()
        if self.fixed:
            levels = torch.ones_like(speed,dtype=torch.int64)
            limit = torch.zeros_like(speed,dtype=torch.bool)
        else:
            levels,limit = requirements(speed,model.dt,21,model.reynolds,self.margin)
        self.choices.append(levels)
        self.hit.append(limit)
        # Select resolution in float64 for both treatments. Only the plant
        # advance changes precision. Controller and decision clock are fixed.
        if self.single:
            x,model = state,pde
        force = inputs(model,x,action.to(x.dtype),fp.to(x.dtype))
        result = torch.empty_like(x)
        for k in levels.unique().tolist():
            if k not in self.models:
                current = deepcopy(model)
                current.dt /= k
                current.substeps *= k
                if current.dt*current.substeps!=model.dt*model.substeps:
                    raise ValueError("Changed control period")
                self.models[k] = current
            indices = torch.nonzero(levels==k).flatten()
            result[indices] = self.models[k]._integrate(x[indices],force[indices],model.reynolds)
        return result.to(state.dtype)


def zero_path(env,schedule,rule):
    return STUDY/"zero"/f"{env}_{schedule}_{rule}.pt"


def run(out,*,source,env,method,ds,seed,schedule,rule,device):
    if env not in ("jets","turb") or rule not in RULES+PRECISION or ds!=42 or device!="cpu":
        raise ValueError("Unrecognized time sensitivity")
    ref = json.loads((ROOT/"jobs"/source/"status.json").read_text(encoding="utf-8"))
    c,m = ref["configuration"],ref["metrics"]
    if (ref["status"]!="complete" or (env,method,seed,schedule)!=(c["env"],c["method"],c["seed"],c["schedule"])
            or c.get("refine",1)!=1 or c.get("scale",1.)!=1. or c["horizon"]!=500):
        raise ValueError("Unmatched reference")
    bank = case(env,ds,schedule,"e4",1)
    if m["input_id"]!=bank["input_id"] or m["pair_id"]!=bank["pair_id"]:
        raise ValueError("Changed benchmark inputs")
    model,weights = None,None
    if method!="zero":
        model,info,_ = restore(env,42,method,seed,True)
        weights = ident(hashes(model.state_dict()))
        if weights!=m["checkpoint_state"]:
            raise ValueError("Checkpoint changed")
    zero = zero_path(env,schedule,rule)
    if method!="zero":
        untreated = load(zero)
        if (untreated["input_id"]!=bank["input_id"] or untreated["rule"]!=rule or
                tensor_id(untreated["field"])!=untreated["zero"]):
            raise ValueError("Incorrect untreated reference")
    # Worker-local dependency injection preserves the published controller
    # and optimizer. Never use this function from a multi-threaded dispatcher.
    clock = LocalClock(rule)
    original = experiment.step
    try:
        experiment.step = clock
        trace,_ = experiment.simulate(bank,model,mode=c.get("mode","adaptive"),steps=c.get("steps",20),
                                      policy=c.get("policy","original"),length=c.get("length",6),detail=True)
    finally:
        experiment.step = original
    if len(clock.choices)!=500:
        raise ValueError("Incorrect number of physical periods")
    if method=="zero":
        if trace["action"].count_nonzero():
            raise ValueError("Unexpected zero command")
        field = trace["field"]
        receipt = dict(field=field,zero=tensor_id(field),rule=rule,input_id=bank["input_id"])
        if zero.exists() and load(zero)["zero"]!=receipt["zero"]:
            raise ValueError("Existing zero trajectory differs")
        if not zero.exists():
            atomic(zero,receipt)
    else:
        field = untreated["field"]
    history = torch.stack(clock.choices,1)
    clipped = torch.stack(clock.hit,1)
    trace.update(refinement=history,ceiling=clipped)
    bank["zero"] = field
    bank["pair_id"] = ident(dict(parent=bank["pair_id"],zero=tensor_id(field),rule=rule,precision=clock.precision))
    q = summarize(trace,bank)
    # The general summary records the underlying nominal grid. Replace any
    # apparent fixed time step by the actual per-path histogram and digest.
    q.pop("pde_dt")
    q.pop("pde_substeps")
    cap = bound(clock.solver)["step"]
    diagnostics = check(trace["field"].numpy(),energy(bank["initial"]).numpy(),cap)
    q.update(source=source,checkpoint=weights,reference_action=m["action_sha256"],
             action_sha256=tensor_id(trace["action"]),zero=tensor_id(field),rule=rule,margin=clock.margin,
             nominal_dt=bank["dt"],nominal_substeps=bank["substeps"],precision=clock.precision,
             factor_hash=tensor_id(history),limit_steps=clipped.sum(1).tolist(),
             steps=(history.sum(1)*bank["substeps"]).tolist(),max_factor=history.amax(1).tolist(),
             histogram={str(k):int((history==k).sum()) for k in (1,2,4,8,16,32,64)},
             first_excess=diagnostics["first"].tolist(),bound=cap,finite_steps=diagnostics["checked"].tolist(),
             privileged=c.get("mode")=="projection")
    atomic(out/"trace.pt",dict(trace=trace,inputs=bank["input_id"],pair_id=bank["pair_id"]))
    return q
