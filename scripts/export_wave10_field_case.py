"""Gate all ten technical traces, retaining trial-level evidence without machine paths."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import field_check as check
from paper.wave10.review import field_trial as sim
from scripts import run_wave10_field_case as run
from scripts.wave10_review_storage import write_arrays

PIN="acdacbaa5b54e8544bae524221197bc015056d95"
BANK="8a9c93457f3435e3a54a99030072e66be6d3f4e247a0fae7d9a0a9c107babc27"
DEST=ROOT/"results/wave10_archive/field_case"
read,need=run.read,sim.need


def plan():
    return dict(git_commit=PIN,source=run.identity(),jobs=list(run.jobs()),input_id=run.IDENTITY,
                input_file=BANK,selected=sim.SLOT)


def closed(folder,job):
    d=folder/"jobs"/job["experiment_id"]
    a=read(d/"status.json")
    location=sorted(d.glob("attempt_*"))
    need(location and [p.name for p in location]==[f"attempt_{i:03d}" for i in range(len(location))]
         and a==read(location[-1]/"status.json") and a["attempt"]==location[-1].name
         and a["configuration"]==job and a["status"]=="complete" and a["exit_code"]==0
         and a["git_commit"]==PIN and not a["smoke"] and not (d/"running").exists(),
         "Incomplete assignment")
    earlier=[]
    for p in location[:-1]:
        s=read(p/"status.json")
        need(s["configuration"]==job and s["git_commit"]==PIN and s["status"]=="failed"
             and s["exit_code"]!=0 and not s["smoke"],"Unknown prior attempt")
        earlier.append({k:s[k] for k in ("attempt","failure_reason","started","ended","exit_code")})
    receipt=read(location[-1]/"receipt.json")
    need(receipt["pid"]==a["pid"] and receipt["job"]==job and receipt["git_commit"]==PIN
         and receipt["sha256"]==a["sha256"] and receipt["seconds"]==a["runtime"]
         and not receipt["smoke"],"Mismatched receipt")
    data=location[-1]/"trace.npz"
    need(run.digest(data)==a["sha256"],"Trace file changed")
    record={k:a[k] for k in ("git_commit","started","ended","configuration","runtime","status","exit_code","card")}
    record.update(original_sha256=a["sha256"],versions=receipt["versions"],earlier_attempts=earlier)
    return data,record


def hash_fields(arrays):
    return {k:sim.digest(a) for k,a in arrays.items()}


def inspect(folder):
    p=read(folder/"manifest.json")
    need(p["plan"]==plan() and p["digits"]=={"fields":BANK,"trials":run.digest(folder/"trials.npz")}
         and run.digest(folder/"fields.npz")==BANK and p["new_tests"]==0,
         "Unexpected source or bank")
    data=sim.inputs(folder/"fields.npz")
    combined=check.load(folder/"trials.npz")
    check.schema(combined,130,500)
    check.validate_initial(data,combined)
    offset=0
    for r,job in zip(p["records"],run.jobs(),strict=True):
        size=len(job["starts"])
        chunk={k:x[offset:offset+size] for k,x in combined.items()}
        offset+=size
        need(job==r["configuration"] and r["git_commit"]==PIN and r["exit_code"]==0 and
             r["status"]=="complete" and r["hashes"]==hash_fields(chunk) and
             ((r["card"] is None)==(job["device"]=="cpu")) and
             math.isfinite(r["runtime"]) and r["runtime"]>0,"Changed assignment or fields")
    need(offset==130 and p["decisions"]==65000 and p["candidates"]==325000,"Partial audit")
    return p,data,combined


def export(folder,out):
    cfg=plan()
    need(read(folder/"plan.json")==cfg and run.digest(folder/"fields.npz")==BANK,"Changed plan")
    src=sim.inputs(folder/"fields.npz")
    need(sorted(p.name for p in (folder/"jobs").glob("field_*"))==
         sorted(c["experiment_id"] for c in cfg["jobs"]),"Wrong assignment list")
    # Validate every receipt and digest before opening any endpoint.
    items=[closed(folder,c) for c in cfg["jobs"]]
    records=[]
    blocks=[]
    for path,row in items:
        data=check.load(path)
        check.schema(data,len(row["configuration"]["starts"]),500)
        row["hashes"]=hash_fields(data)
        records.append(row)
        blocks.append(data)
    combined={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    check.validate_initial(src,combined)
    check.result(combined)
    out.parent.mkdir(parents=True,exist_ok=True)
    need(not out.exists(),"New export folder required")
    with TemporaryDirectory(dir=out.parent) as d:
        dst=Path(d)/"ready"
        dst.mkdir()
        shutil.copyfile(folder/"fields.npz",dst/"fields.npz")
        write_arrays(dst/"trials.npz",combined)
        meta=dict(plan=cfg,records=records,digits=dict(fields=BANK,trials=run.digest(dst/"trials.npz")),
                  decisions=65000,candidates=325000,new_tests=0)
        run.save(dst/"manifest.json",meta)
        inspect(dst)
        dst.rename(out)
    print("Verified every assignment and 65,000 commands in the independent technical audit.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=run.HOME)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.check:
        info,_,raw=inspect(a.out)
        check.result(raw)
        print("Verified",len(info["records"]),"technical jobs")
    else:
        export(a.root,a.out)
