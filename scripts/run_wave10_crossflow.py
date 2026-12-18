"""Pair pure-input and recorded commands on the same nonlinear phase paths.

This is a descriptive counterfactual with reused starts. It runs only after
the corresponding batch ledger is closed. It cannot create a new hypothesis
test, select a controller, or change a registered phase result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align, run_wave10_parity as phase

runner = align.runner
JOBS = Path(os.getenv("WAVE10_CROSSFLOW_OUTPUT","outputs/wave10_crossflow"))/"jobs"
PARENT = align.STUDY/"geometry"
ORIGINS = {"development":"c1e89172c233db91ec9b04a91746d03d25005658",
           "independent":"1ed890d59dc8c98c4b16c446d6a4826bce6a84a0"}


def source():
    previous = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = align.source()
    finally:
        runner.HERE = previous
    h = hashlib.sha256(info["source_sha256"].encode())
    for path in ("pde_wm/wave10_parity.py","pde_wm/wave10_batch_stats.py","scripts/run_wave10_alignment.py",
                 "scripts/run_wave10_parity.py","scripts/verify_wave10_frozen_phase.py",
                 "scripts/verify_wave10_phase_law.py","scripts/decompose_wave10_phase.py",
                 "scripts/wave10_stokes_replay.py","scripts/verify_wave10_stokes.py"):
        h.update(path.encode()+b"\0"+align.digest(ROOT/path).encode())
    info["source_sha256"] = h.hexdigest()
    return info


def require(value, message):
    if not value:
        raise ValueError(message)


def recipe(split):
    from pde_wm.wave10.common import ident
    for parent in phase.recipe(split):
        c = dict(kind="crossflow",hypothesis="Cross fixed recorded and pure-input commands with advective and Stokes dynamics.",
                 parent=parent["experiment_id"],origin=ORIGINS[split],protocol=1,
                 **{k:parent[k] for k in ("env","ds","jet","split","n","horizon","device","refine","checkpoint")})
        yield dict(**c,experiment_id=f"crossflow_{split}_{c['env']}_{c['ds']}_j{c['jet']}_"+ident(c)[:16])


def require_closed(split):
    # Only inspect statuses before this gate finishes. Both phase families
    # must close prior to any supplemental use of the independent records.
    kinds = ("parity","moments") if split=="independent" else ("parity",)
    for kind in kinds:
        for c in phase.recipe(split,kind):
            root = PARENT/c["experiment_id"]
            require((root/"status.json").exists() and not (root/"active").exists(),"Open phase study")
            with (root/"status.json").open(encoding="utf-8") as f:
                status = next((s.split('"')[3] for s in f if s.startswith('  "status":')),None)
            require(status=="complete","Unclosed phase record")
    if split=="independent":
        phase.input_record()


def layout(c):
    from pde_wm.wave10_parity import layout as parent
    indices,original = parent(c["jet"],c["split"]=="development")
    core,_ = parent(c["jet"],False)
    names = ["zero"]+[f"pure{g}" for g in indices]+[f"same{g}" for g in core]+[k for k in original if k.startswith("lag")]
    require(len(set(names))==len(names)==len(original),"Mismatched batch extent")
    return names


def load_parent(c):
    from pde_wm.wave10.common import load,sha
    item = next(t for t in phase.recipe(c["split"]) if t["experiment_id"]==c["parent"])
    root = PARENT/c["parent"]
    r = runner.read(root/"status.json")
    require(r["configuration"]==item and r["status"]=="complete" and r["exit_code"]==0 and
            r["git_commit"]==c["origin"] and not (root/"active").exists(),"Phase parent changed")
    directory = root/Path(r["artifact_path"]).name
    require(runner.read(directory/"run.json")==r,"Phase trial record differs")
    trace = directory/"trace.pt"
    return r["metrics"],load(trace),sha(trace)


def equal(a,b):
    import torch
    return a.shape==b.shape and bool(torch.all((a==b)|(a.isnan()&b.isnan())))


def replay_commands(c, model, fp, noise, pde, matrices, old, headers):
    import torch
    from pde_wm import wave10_phase as ph
    from pde_wm.wave10.common import tensor_id
    from pde_wm.wave10.forcing import coefficients
    from pde_wm.wave10.load_filter import TAPS
    from scripts.decompose_wave10_phase import kernel,pure
    model = model.double()
    weights = {k:kernel(model,k) for k in range(1,TAPS+1)}
    z = ph.harmonic_decoder(pde,ph.metadata(c["env"]))[0]
    phase_values = coefficients(fp.double())
    noise = noise.double()
    ops = {k:matrices[k].double() for k in ("H","native","full","forcing_span")}
    n = c["n"]
    actions = []
    shared = {}
    for tag in layout(c):
        if tag.startswith("pure"):
            command = -pure("g"+tag[4:],c["jet"],phase_values,noise,z,weights,ops).float()
            require(command.isfinite().all() and float(command.abs().max())<=1.200001,"Invalid proposal")
        else:
            original = "g"+tag[4:] if tag.startswith("same") else tag
            i = old["labels"].index(original)
            command = old["trace"]["action"][i*n:(i+1)*n]
            require(tensor_id(command)==headers[original]["action_sha256"],"Comparator action changed")
            shared[tag] = original
        actions.append(command)
    return torch.cat(actions),shared


def simulate(c, pde, actions, x, fp, device):
    import torch
    from pde_wm.wave10.bank import energy,effort
    from pde_wm.wave10.panel import advance
    from pde_wm.wave10.telemetry import event_codes
    n,h = c["n"],c["horizon"]
    count = len(layout(c))
    require(actions.shape==(count*n,h,8),"Expected every command")
    pde = pde.to(device)
    u = x.to(device).repeat(count,1,1,1)
    actions,fp = actions.to(device),fp.to(device)
    cap = 100.*energy(u).clamp_min(1.)
    charge = u.new_zeros(len(u))
    series = {}
    chunk = 11*n if c["split"]=="development" else None
    for t in range(h):
        a = actions[:,t].contiguous()
        u = advance(pde,u,a,fp[:,t].repeat(count,1),None,chunk)
        field,fee = energy(u),effort(a)
        cost = field+fee
        charge = charge+cost
        code = event_codes(None,None,None,a,u,charge)
        values = dict(field=field,effort=fee,cost=cost,cumulative=charge,module=code,
                      physical_flag=~torch.isfinite(u).flatten(1).all(1)|~charge.isfinite()|(field>cap))
        for k,v in values.items():
            series.setdefault(k,[]).append(v)
        if device=="cuda" and t%50==0:
            torch.cuda.synchronize()
            print("Period",t,flush=True)
    return dict(action=actions.cpu(),**{k:torch.stack(v,1).cpu() for k,v in series.items()})


def compare(series, names, old, shared, n):
    """Record mismatches rather than retrying an unfavorable comparison."""
    import torch
    receipts = {}
    for label,original in shared.items():
        i,j = names.index(label),old["labels"].index(original)
        bad = {}
        for k in ("action","field","effort","cost","cumulative","physical_flag"):
            a,b = series[k][i*n:(i+1)*n],old["trace"][k][j*n:(j+1)*n]
            neq = a!=b
            if a.is_floating_point():
                neq &= ~(a.isnan()&b.isnan())
            bad[k] = int(neq.sum())
        receipts[label] = bad
    return receipts


def worker(c,out):
    import torch
    from pde_wm import wave10_phase as ph, wave10_parity as parity
    from pde_wm.wave10.common import atomic,hashes,ident,tensor_id
    from pde_wm.wave10.physical import _device
    from pde_wm.wave10.load_filter import restore_observer
    from pde_wm.wave10.telemetry import summarize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    require(c in list(recipe(c["split"])),"Unassigned counterfactual")
    require_closed(c["split"])
    m,old,trace_id = load_parent(c)
    e,j,n,h = c["env"],c["jet"],c["n"],c["horizon"]
    device = c["device"]
    name = _device(device)
    x,fp,noise,seed = ph.inputs(e,c["ds"],n,h,c["split"])
    inputs = hashes(dict(initial=x,forcing=fp,noise=noise))
    require(inputs==m["inputs"]==old["inputs"] and seed==m["evaluation_seed"],"Changed exogenous inputs")
    model,info = restore_observer(e,42,42,"load_filter","forcing","cosine_grid","cpu")
    require(info["state_id"]==m["source"]["state_id"]==c["checkpoint"],"Changed coefficients")
    pde,ops,design,arms = parity.operators(e,j,2,"cpu",c["split"]=="development")
    require(arms==old["labels"] and design==m["design"],"Changed geometry")
    actions,shared = replay_commands(c,model,fp,noise,pde,ops,old,m["rows"])
    series = simulate(c,pde,actions,x,fp,device)
    labels = layout(c)
    mismatches = compare(series,labels,old,shared,n)
    reference = series["field"][:n]
    common = dict(m["common"],zero=tensor_id(reference))
    bank = dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),eval_seed=seed,
                offset=0,zero=reference)
    rows = {}
    for i,tag in enumerate(labels):
        sl = slice(n*i,n*(i+1))
        row = summarize({k:v[sl] for k,v in series.items()},bank)
        row.update(action_sha256=tensor_id(series["action"][sl]),field_sha256=tensor_id(series["field"][sl]))
        rows[tag] = row
    atomic(out/"trace.pt",dict(trace=series,labels=labels,inputs=inputs))
    runner.dump(out/"metrics.json",dict(common=common,rows=rows,device_name=name,inputs=inputs,
                evaluation_seed=seed,parent_trace=trace_id,comparators=shared,mismatches=mismatches))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",choices=("development","independent"))
    ap.add_argument("--worker",type=Path)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--cards",type=int,nargs="+")
    ap.add_argument("--stall",type=int,default=10800)
    ap.add_argument("--retries",type=int,default=1)
    ap.add_argument("--shard",type=int,nargs=2,default=(0,1))
    ap.add_argument("--plan",action="store_true")
    args = ap.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    i,total = args.shard
    if not 0<=i<total or not args.phase:
        ap.error("Invalid phase or worker assignment")
    tasks = list(recipe(args.phase))[i::total]
    if args.plan:
        return print(json.dumps(tasks,indent=2))
    if not args.cards or min(args.cards)<0 or len(set(args.cards))!=len(args.cards):
        ap.error("Use distinct dedicated accelerators")
    require_closed(args.phase)
    runner.JOBS = JOBS
    runner.HERE = Path(__file__).resolve()
    runner.source = source
    args.slots = len(args.cards)
    print(runner.timestamp(),runner.NODE,args.phase,len(tasks),flush=True)
    if runner.dispatch(tasks,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
