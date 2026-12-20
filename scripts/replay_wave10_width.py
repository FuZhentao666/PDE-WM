"""Controlled panel-size replay for the 320 complete Jets precision blocks. No training."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    home = Path(os.getenv("WAVE10_PRECISION", "outputs/wave10_precision"))
    os.environ.update(WAVE10_OUTPUT=str(home), WAVE10_DATA=str(home/"data"))

from pde_wm.wave10.recipes import job
from scripts import run_wave10_precision as parent

s, run, ident, digest, need = parent.s, parent.runner, parent.ident, parent.digest, parent.need
DOC = ROOT/"docs/WAVE10_PANEL_WIDTH.md"
LOCK = ROOT/"results/wave10_archive/planning/panel_width_lock.json"
JOBS = Path(os.getenv("WAVE10_WIDTH", "outputs/wave10_width"))/"jobs"
HERE = Path(__file__).resolve()
ORDERS = ("RNF", "RFN", "NRF", "NFR", "FRN", "FNR")
INDEX = dict(R=(0,1,2,3,4), N=(0,1,2,3), F=(0,4,1,2))
CALLS = {name:[s.POLICIES[i-1] for i in ids[1:]] for name,ids in INDEX.items()}
PREV = run.read(parent.LOCK)
PERIODS = 13*s.N*s.H


def roster():
    protocol = digest(DOC)
    return [job("panel_width", "Check sensitivity to joint GPU integration of four versus five arms.",
                env=s.ENV, ds=c["ds"], seed=c["seed"], evaluation=c["evaluation"], device="cuda",
                block=i, n=s.N, horizon=s.H, schedule=s.SCHEDULE, order=ORDERS[i%6],
                calls=CALLS, parent=c["experiment_id"],
                preregistration=dict(study="panel_width", protocol=protocol))
            for i,c in enumerate(parent.roster("evaluate"))]


def source():
    # This checks all sources of the parent numerical loop against its original lock.
    meta = parent.source()
    need(meta["source_sha256"]==PREV["source_sha256"], "Parent kernel changed")
    extra = [digest(p) for p in (DOC, HERE, parent.LOCK, parent.HERE)]
    return dict(git_commit=meta["git_commit"],source_sha256=ident([meta["source_sha256"],extra]))


def pins():
    tasks = roster()
    need(len({r["experiment_id"] for r in tasks})==len({r["parent"] for r in tasks})==320
         and ident(parent.roster("prepare")+parent.roster("evaluate"))==PREV["config_sha256"]
         and PREV["protocol_sha256"]==digest(parent.DOC), "Unmatched registration")
    return dict(**source(), protocol=digest(DOC), parent=ident(PREV),
                config_sha256=ident(tasks), jobs=len(tasks), periods_per_complete=PERIODS)


def validate():
    lock = run.read(LOCK)
    need(pins()==lock, "Use the registered panel-width code and assignments")
    a,b=JOBS.resolve(),s.FOLDER.resolve()
    need(not a.is_relative_to(b) and not b.is_relative_to(a.parent), "Separate replay directory required")
    return lock


def settled():
    proof = parent.clearance(PREV)
    for i,(left,right) in enumerate(zip(parent.roster("prepare"),parent.roster("evaluate"),strict=True)):
        p,m=(parent.completed(c,PREV)["metrics"] for c in (left,right))
        need(proof[i]==ident(p)==m["prepare_id"], "Unlinked preparation")
    print("Parent assignments checked",2*len(proof),flush=True)


def verify_call(label,report,inputs,seed):
    names = [s.ARMS[i] for i in INDEX[label][1:]]
    labels = [name+"_extended_0.25_history" for name in names]
    need(report["input_id"]==inputs["input_id"] and report["coordinate_id"]==inputs["coordinate_id"]
         and report["evaluation_seed"]==seed and
         list(report["rows"])==["zero",*labels] and
         report["observer"]=={k:inputs["fits"][v] for k,v in zip(labels,names,strict=True)},
         "Mismatched inputs, policy order or checkpoint")


def worker(c,dest):
    import torch
    from pde_wm.wave10 import panel
    from pde_wm.wave10.common import sha, base, load, hashes
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    validate()
    s.verify_paths()
    j=c["block"]
    need(type(j) is int and 0<=j<320 and c==roster()[j] and
         (JOBS/c["experiment_id"]).resolve()==dest.parent.resolve() and dest.name.startswith("attempt_"),
         "Unassigned comparison")
    previous=parent.completed(parent.roster("evaluate")[j],PREV)
    m=previous["metrics"]
    need(previous["experiment_id"]==c["parent"] and m["prepare_id"]==parent.clearance(PREV)[j],
         "Wrong parent")
    record=dict(origin=ident(m),order=c["order"],aborted=bool(m["numerical_abort"]),panels={},periods=0)
    if not m["numerical_abort"]:
        d=parent.JOBS/c["parent"]/Path(previous["artifact_path"]).name
        need(sha(d/"panel.pt")==m["trace_sha256"] and sha(d/"panel.json")==m["scores_sha256"],
             "Parent panel changed")
        a=load(base(s.ENV,c["ds"])/"anchor.pt")
        need(ident(hashes(a["anchor"]))==a["id"] and all(v["anchor_id"]==a["id"] for v in m["fits"].values()),
             "Parent basis changed")
        for label in c["order"]:
            print("Starting",label,flush=True)
            out=dest/label
            out.mkdir()
            start=time.monotonic()
            report=panel.run(out,env=s.ENV,ds=c["ds"],schedule=s.SCHEDULE,seed=c["seed"],
                             n=s.N,horizon=s.H,arms=CALLS[label],cohort="confirm",device="cuda")
            elapsed=time.monotonic()-start
            verify_call(label,report,m,c["evaluation"])
            run.dump(out/"panel.json",report)
            record["panels"][label]=dict(trace=sha(out/"panel.pt"),scores=sha(out/"panel.json"),
                                          device=report["device_name"],seconds=elapsed)
            record["periods"]+=s.N*s.H*len(INDEX[label])
    verify_receipt(record,c,m)
    run.dump(dest/"metrics.json",record)


def verify_receipt(record,c,m):
    abort=bool(m["numerical_abort"])
    need(record["origin"]==ident(m) and record["order"]==c["order"] and record["aborted"] is abort
         and record["periods"]==(0 if abort else PERIODS)
         and list(record["panels"])==([] if abort else list(c["order"])),"Incomplete width assignment")
    def fingerprint(h):
        return isinstance(h,str) and len(h)==64 and all(x in "0123456789abcdef" for x in h)
    for value in record["panels"].values():
        need(0<value["seconds"]<float("inf") and value["device"]
             and all(fingerprint(value[k]) for k in ("trace","scores")), "Invalid panel receipt")


def completed(c,lock):
    replay=parent.completed(c,lock,JOBS)
    original=parent.completed(parent.roster("evaluate")[c["block"]],PREV)
    verify_receipt(replay["metrics"],c,original["metrics"])
    return replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pins",action="store_true")
    p.add_argument("--plan",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--retries",type=int,default=1)
    a=p.parse_args()
    if a.worker:
        return worker(run.read(a.worker),a.out)
    if a.pins:
        return print(json.dumps(pins(),indent=2))
    tasks=roster()
    if a.plan:
        return print(json.dumps(tasks,indent=2))
    lock=validate()
    need(a.cards and min(a.cards)>=0 and len(set(a.cards))==len(a.cards) and
         a.stall>0 and a.retries>=0,"Invalid resource settings")
    settled()
    if a.pilot:
        tasks=tasks[:2]
    else:
        for c in tasks[:2]:
            completed(c,lock)
    a.slots=len(a.cards)
    run.JOBS,run.source,run.HERE=JOBS,source,HERE
    print(run.timestamp(),run.NODE,len(tasks),flush=True)
    if run.dispatch(tasks,a):
        raise SystemExit(1)
    for c in tasks:
        completed(c,lock)
    print("Verified",len(tasks),"width comparisons")


if __name__=="__main__":
    main()
