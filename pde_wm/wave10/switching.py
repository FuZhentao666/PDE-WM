"""Finite-horizon interventions on a deployed causal controller.

Commit to zero after a given number of executed actions. Replaying a saved
prefix is equivalent to closing the original loop up to that time, which is
checked pathwise. This file never uses the counterfactual to choose an action.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .bank import case, effort, energy, f_at, finite, step
from .common import ROOT, atomic, environment, ident, load, tensor_id
from .physical import _device
from .telemetry import event_codes, list_finite, summarize


CUTS = (0, 10, 50, 100, 250, 500)
TARGETS = ("contrast_extended_0.25_history", "state_extended_0.25_history",
           "contrast_offline_0.25_history")


def truncate(actions, stops):
    if (len(actions.shape) != 3 or stops[0] != 0 or stops[-1] != actions.shape[1]
            or not all(a < b for a,b in zip(stops, stops[1:]))):
        raise ValueError("Cuts must span the entire trajectory in increasing order")
    t = torch.arange(actions.shape[1], device=actions.device)
    return torch.cat([torch.where((t < stop)[None,:,None], actions, 0.) for stop in stops])


def validate(traces, source, stops, n):
    """Compare every counterfactual prefix, the untreated path, and the entire treated path."""
    if traces["field"].shape != (len(stops)*n, stops[-1]):
        raise ValueError("Unbalanced prefix experiment")
    for key in ("action", "field", "cumulative"):
        for i, cut in enumerate(stops):
            observed = traces[key][i*n:(i+1)*n, :cut or stops[-1]]
            original = source["target" if cut else "zero"][key][:, :cut or stops[-1]]
            if not torch.all((observed == original) | (observed.isnan() & original.isnan())):
                raise ValueError(f"Prefix mismatch {key} at cut {cut}")
            if torch.count_nonzero(traces["action"][i*n:(i+1)*n,cut:]):
                raise ValueError("A nonzero action followed withdrawal")


@torch.no_grad()
def run(out, *, env, ds, seed, schedule, source, target, n, horizon, cuts, device="cuda", protocol=1,cohort="dev"):
    if cohort=="confirm":
        allowed=("contrast_extended_0.25_history","contrast_extended_0.5_history")
        stops=(0,10,20,50,100,200,250,500)
    elif cohort=="dev":
        allowed,stops=TARGETS,CUTS
    else:
        raise ValueError("Unregistered cohort")
    if tuple(cuts) != stops or protocol != 1 or target not in allowed or horizon != 500:
        raise ValueError("Unregistered withdrawal")
    name = _device(device)
    status = json.loads((ROOT/"jobs"/source/"status.json").read_text())
    cfg = status["configuration"]
    check = dict(env=env, ds=ds, seed=seed, n=n, horizon=horizon, device=device,
                 schedule=schedule, work_audit=True, protocol=1)
    if status["status"] != "complete" or any(cfg[k] != v for k,v in check.items()):
        raise ValueError("Missing or mismatched source")
    pack = load(Path(status["artifact_path"])/"panel.pt")
    block = len(pack["labels"])
    if len(cuts)%block or pack["labels"][0]!="zero" or cfg.get("cohort","dev")!=cohort:
        raise ValueError("Replay uses whole copies of the original controller batch")
    reference = {}
    for label, i in (("zero", 0), ("target", pack["labels"].index(target))):
        reference[label] = {k: v[i*n:(i+1)*n] for k,v in pack["trace"].items()}
    bank = case(env, ds, schedule, cohort=cohort, n=n, horizon=horizon)
    b = len(cuts)
    pde = environment(bank["meta"]).to(device)
    u = bank["initial"].to(device).repeat((b,)+(1,)*(bank["initial"].ndim-1))
    threshold = 100.*energy(u).clamp_min(1.)
    fp = bank["forcing"]
    if fp is not None:
        fp = fp.to(device)
    actions = truncate(reference["target"]["action"], cuts)
    steps = actions.to(device)
    cumulative = u.new_zeros(len(u))
    t0 = time.monotonic()
    series = {}
    for k in range(horizon):
        f = f_at(fp, k)
        a = steps[:, k].contiguous()
        if block==b:
            u = step(pde, u, a, None if f is None else f.repeat(b, 1), bank["param"])
        else:
            from .panel import advance
            u = advance(pde,u,a,None if f is None else f.repeat(b,1),bank["param"],n*block)
        field, fee = energy(u), effort(a)
        cost = field + fee
        cumulative = cumulative + cost
        row = dict(cost=cost, field=field, effort=fee, cumulative=cumulative,
                   physical_flag=~finite(u) | ~cumulative.isfinite() | (field>threshold),
                   module=event_codes(None, None, None, a, u, cumulative))
        for key,v in row.items():
            series.setdefault(key, []).append(v)
        if k % 100 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            print(k, time.monotonic()-t0, flush=True)
    trace = {k:torch.stack(v,1).cpu() for k,v in series.items()}
    trace["action"] = actions
    validate(trace, reference, cuts, n)
    bank["zero"] = trace["field"][:n]
    bank["pair_id"] = ident(dict(parent=bank["pair_id"], zero=tensor_id(bank["zero"]),
                                 backend=device, sensors="default"))
    if pack["pair_id"] != bank["pair_id"] or pack["pair_id"] != status["metrics"]["rows"][target]["pair_id"]:
        raise ValueError("Counterfactual environment or zero reference changed")
    rows = {}
    for i, cut in enumerate(cuts):
        rows[str(cut)] = summarize({k:v[i*n:(i+1)*n] for k,v in trace.items()}, bank)
    atomic(out/"switch.pt", dict(trace=trace, pair_id=bank["pair_id"], cuts=cuts))
    work = load(Path(status["artifact_path"])/"work.pt")
    if work["pair_id"]!=bank["pair_id"] or work["labels"]!=pack["labels"][1:]:
        raise ValueError("The work audit was not made on the action source")
    j = work["labels"].index(target)
    saving = work["trace"]["saving"][j*n:(j+1)*n]
    if saving.shape != (n,horizon):
        raise ValueError("Mismatched immediate savings")
    immediate = {"0":[0.]*n}
    for a,b in zip(cuts,cuts[1:]):
        immediate[str(b)] = list_finite(saving[:,a:b].sum(1))
    return dict(rows=rows, immediate=immediate, evaluation_seed=bank["eval_seed"],
                source_actions=tensor_id(reference["target"]["action"]),
                validated_steps=n*sum(cuts), zero_id=tensor_id(bank["zero"]), device_name=name,
                source_id=status["metrics"]["observer"][target]["state_id"], input_id=bank["input_id"])
