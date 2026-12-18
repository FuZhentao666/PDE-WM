"""Run the four-event intervention on lower-cost and finer time steps."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align

runner=align.runner
DOC=ROOT/"docs/WAVE10_SIGNED_REPLAY_PREREGISTRATION.md"
LOCKS=ROOT/"results/wave10_archive/planning"
PIN=LOCKS/"signed_replay_lock.json"
PREVIOUS=Path(os.getenv("WAVE10_RETURN_OUTPUT","outputs/wave10_return"))/"preflight.json"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def source():
    old=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=align.source()
    finally:
        runner.HERE=old
    h=hashlib.sha256(info["source_sha256"].encode())
    for file in (DOC,ROOT/"scripts/run_wave10_alignment.py",ROOT/"pde_wm/wave10_parity.py",
                 ROOT/"pde_wm/wave10_signed_replay.py",ROOT/"pde_wm/wave10_signed_costs.py"):
        h.update(file.relative_to(ROOT).as_posix().encode()+b"\0"+align.digest(file).encode())
    return dict(info,source_sha256=h.hexdigest())


def tasks():
    from pde_wm import wave10_signed_replay as study
    from pde_wm.wave10.common import ident
    doc=align.digest(DOC)
    for ds,seed in study.EVALUATION.items():
        for env in study.ph.TASKS:
            c=dict(kind="signed_replay",env=env,ds=ds,evaluation=seed,training=42,device="cuda",
                   jet=0,sensor="cosine_grid",n=study.N,horizon=study.H,refine=list(study.SCHEMES),
                   arms=list(study.TAGS),checkpoint=study.ph.FROZEN_IDS[env],preregistration=doc,
                   hypothesis="Both signs save over one percent on the same starts under both integration schemes")
            yield dict(**c,experiment_id=f"signed_replay_{env}_{ds}_"+ident(c)[:16])


def pins():
    digest=hashlib.sha256()
    plan=list(tasks())
    for c in plan:
        digest.update(json.dumps(c,separators=(",",":"),sort_keys=True).encode()+b"\n")
    return dict(**source(),protocol_sha256=align.digest(DOC),config_sha256=digest.hexdigest(),jobs=len(plan))


def verify_pins():
    require(PIN.is_file() and runner.read(PIN)==pins(),"Published signed replay assignment required")


def validate(earlier,banks):
    from pde_wm import wave10_signed_replay as s
    from pde_wm.wave10.common import ident
    require(set(earlier)==set(s.ph.TASKS) and
            set(banks)=={f"{e}_{d}" for e in s.ph.TASKS for d in s.EVALUATION},"Missing flow or block")
    for e,v in earlier.items():
        seen=set(v)
        require(len(v)==len(seen) and len(v)>=2*32*s.N,"Invalid earlier field list")
        for d,seed in s.EVALUATION.items():
            row=banks[f"{e}_{d}"]
            t=row["starts"]
            require(len(t)==s.N and len(set(t))==s.N and not seen.intersection(t) and row["seed"]==seed
                    and row["input_id"]==ident(row["inputs"]) and
                    set(row["inputs"])=={"initial","forcing","noise"},"Overlapping or inconsistent input")
            seen.update(t)


def parent():
    from pde_wm.wave10.common import ident
    from pde_wm import wave10_signed_replay as s
    v=runner.read(PREVIOUS)
    digest=v.pop("sha256")
    require(ident(v)==digest and v["publication"]==runner.read(LOCKS/"return_lock.json"),
            "Inconsistent preflight chain")
    earlier={}
    for e in s.ph.TASKS:
        fields=v["earlier"][e].copy()
        for i in range(32):
            fresh=v["banks"][f"{e}_{83_102_801+211*i}"]["starts"]
            require(len(fresh)==s.N,"Incomplete earlier cohort")
            fields.extend(fresh)
        earlier[e]=sorted(fields)
    return digest,earlier


def preflight():
    import torch
    from pde_wm import wave10_signed_replay as s
    from pde_wm.wave10.common import ident
    torch.set_num_threads(1)
    verify_pins()
    digest,earlier=parent()
    records={}
    for c in tasks():
        e,d=c["env"],c["ds"]
        records[f"{e}_{d}"]=s.evidence(*s.inputs(e,d),d)
    validate(earlier,records)
    body=dict(publication=pins(),parent=digest,earlier=earlier,banks=records)
    cert=dict(**body,sha256=ident(body))
    file=s.STUDY/"preflight.json"
    if file.is_file():
        require(runner.read(file)==cert,"Existing certificate conflict")
    else:
        file.parent.mkdir(exist_ok=True,parents=True)
        runner.dump(file,cert)
    print("Signed eligibility",cert["sha256"],{k:len(v) for k,v in earlier.items()},len(records))


def banks():
    from pde_wm import wave10_signed_replay as s
    from pde_wm.wave10.common import ident
    v=runner.read(s.STUDY/"preflight.json")
    digest=v.pop("sha256")
    p,old=parent()
    require(digest==ident(v) and v["parent"]==p and v["earlier"]==old and v["publication"]==runner.read(PIN),
            "Missing or altered signed eligibility")
    validate(v["earlier"],v["banks"])
    return v["banks"]


def worker(c,out):
    import torch
    from pde_wm import wave10_signed_replay as study
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_pins()
    require(c in list(tasks()),"Unassigned configuration")
    e,d=c["env"],c["ds"]
    proof=banks()[f"{e}_{d}"]
    runner.dump(out/"metrics.json",study.run(out,e,d,proof))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=10800)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--pins",action="store_true")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--plan",action="store_true")
    a=p.parse_args()
    if a.worker:
        return worker(runner.read(a.worker),a.out)
    if a.pins:
        return print(json.dumps(pins(),indent=2))
    if a.preflight:
        return preflight()
    from pde_wm import wave10_signed_replay as study
    i,n=a.shard
    require(0<=i<n,"Invalid subset")
    plan=list(tasks())[i::n]
    if a.plan:
        return print(json.dumps(plan,indent=2))
    verify_pins()
    banks()
    require(a.cards and min(a.cards)>=0 and len(set(a.cards))==len(a.cards),"Allocate distinct accelerators")
    a.slots=len(a.cards)
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=study.STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,len(plan),flush=True)
    if runner.dispatch(plan,a):
        raise SystemExit(1)


if __name__=="__main__":
    main()
