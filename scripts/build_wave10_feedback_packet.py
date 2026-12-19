"""Verify panel-specific denominators, reduce H500 feedback records and check the CPU-only reader."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import export_wave10_return as export
from scripts.wave10_review_storage import write_arrays,write_packet
from paper.wave10.review import feedback as audit

SOURCE=ROOT/"paper/wave10/review"
check=audit.check


def assignments(pilot):
    return export.study.PILOT if pilot else export.study.BLOCKS


def collect(archive,pilot=False):
    labels=assignments(pilot)
    n=16 if pilot else 256
    b=len(labels)
    store={}
    doc=json.loads((archive/"poles/coefficients.json").read_bytes())
    geometry=doc["records"]
    check(export.ident(geometry)==doc["sha256"] and set(geometry)==set(audit.TASKS),"Changed operator file")
    for task in audit.TASKS:
        for name in ("response","projector"):
            store[task+"_"+name]=np.asarray(geometry[task][name],dtype="<f4")
        g=geometry[task]["geometry"]
        check(export.tensor_id(torch.from_numpy(store[task+"_projector"]))==g["projector"] and
              export.tensor_id(torch.from_numpy(store[task+"_response"]))==g["arrays"]["0"]["response"],
              "Altered numerical geometry")
        m=audit.SENSORS[task]
        store[task+"_coefficients"]=np.empty((b,2,6*m,8),dtype="<f4")
        for s in audit.STAGES:
            p=task+"_"+s
            shape=(b,len(audit.names(s)),n)
            store[p+"_charges"]=np.empty((*shape,3),dtype="<f4")
            store[p+"_events"]=np.empty((*shape,7),dtype="<i2")
    seen=set()
    coefs={}
    for r in export.verify(archive/"return",not pilot):
        c,m=r["configuration"],r["metrics"]
        stage=c["stage"]
        if stage not in audit.STAGES or (c["split"]=="pilot")!=pilot:
            continue
        task=c["env"]
        pair=task+"_"+stage
        g=geometry[task]["geometry"]
        check(c["n"]==n and c["refine"]==(4 if stage=="refine" else 2) and
              set(m["rows"])==set(audit.names(stage)) and
              m["geometry"]["arrays"]["0"]["response"]==g["arrays"]["0"]["response"] and
              m["geometry"]["projector"]==g["projector"],"Changed scheme or geometry")
        j=labels.index((c["train_ds"],c["seed"],c["ds"],c["evaluation"]))
        check((pair,j) not in seen,"Repeated assignment")
        seen.add((pair,j))
        coeff=np.array([m["coefficients"][t] for t in audit.TAGS],dtype="<f4")
        digest=hashlib.sha256(coeff.tobytes()).hexdigest()
        check(coefs.setdefault((task,j),digest)==digest,"Changed readout")
        store[task+"_coefficients"][j]=coeff
        zero=m["rows"]["zero"]["by_horizon"]["500"]["raw_cost"]
        for l,arm in enumerate(audit.names(stage)):
            row=m["rows"][arm]
            v=row["by_horizon"]["500"]
            check(v["zero_cost"]==zero and v["n"]==n,"Wrong within-panel reference")
            charges=np.column_stack([v[f] for f in audit.VALUE]).astype(float)
            check(np.array_equal(charges,charges.astype("<f4"),equal_nan=True),"Inexact cost conversion")
            store[pair+"_charges"][j,l]=charges
            diagnostics=["norm_by_start"]
            if arm[0] in audit.TAGS:
                diagnostics+=["leading_rms","leading_mean","leading_abs"]
            missing=~np.all(np.isfinite(np.asarray([row[k] for k in diagnostics],float)),axis=0)
            flags=[row["first_"+k] for k in audit.FLAGS[:-1]]
            flags.append(row["first_lock"] if arm[0] in audit.TAGS else [-1]*n)
            flags.append(missing)
            times=np.column_stack(flags)
            check(times.shape==(n,7) and np.array_equal(times,times.astype("<i2")),"Incomplete alarm data")
            store[pair+"_events"][j,l]=times
    check(len(seen)==6*b and len(coefs)==2*b,"Missing interventions")
    return store


def table(path,name):
    with (path/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def published(path,values,pilot=False):
    labels=[a[0] for a in assignments(pilot)]
    comparisons,poles,signs=values
    costs={}
    for name in ("groups","effects"):
        for r in table(path,name):
            if r["h"]!="500":
                continue
            key=(r["env"],r["stage"],r["arm"],r.get("other",""))
            for metric in r:
                tag=(*key,metric)
                if tag not in comparisons:
                    continue
                check(tag not in costs,"Repeated contrast")
                cells=tuple(r[metric+suffix] for suffix in ("","_lo","_hi"))
                if pilot:
                    check(cells[1:]==("",""),"Pilot reported an interval")
                    cells=(cells[0],)*3
                costs[tag]=cells
    check(set(costs)==set(comparisons),"Missing descriptive statistics")
    linear={}
    for r in table(path,"poles"):
        key=(r["env"],r["stage"],str(labels.index(int(r["train_ds"]))),r["arm"])
        check(key not in linear,"Duplicate linearization")
        linear[key]=tuple(r[k] for k in ("unit_gain","rho","determinant","dc_max_real"))
    check(set(linear)==set(poles),"Missing pole check")
    if pilot:
        return costs,linear,{},{}
    observations={k:[""]*32 for k in signs}
    for r in table(path,"events"):
        i=labels.index(int(r["train_ds"]))
        for k in audit.EVENTS:
            flags=observations[r["env"],k]
            check(flags[i]=="" and r[k] in ("0","1"),"Repeated or missing block")
            flags[i]=r[k]
    tests={}
    for r in table(path,"tests"):
        k=(r["env"],r["event"])
        check(k not in tests,"Repeated test")
        tests[k]=tuple(r[a] for a in ("wins","p","adjusted","reject"))
    check(set(tests)==set(observations) and len(tests)==16,"Wrong test count")
    return costs,linear,observations,tests


def build(root,out,pilot=False):
    archive=root/"wave10_archive"
    data=collect(archive,pilot)
    result=audit.process(data,pilot)
    ref=published(archive/"return",result,pilot)
    with TemporaryDirectory() as scratch:
        d=Path(scratch)
        for name,header,values in zip(("costs","poles","signs","tests"),
                (audit.COLUMNS,audit.MODES,audit.VOTES,audit.PVALUES),ref,strict=True):
            audit.write(d/(name+".csv"),header,values)
        if pilot:
            audit.compare_csv(d/"costs.csv",result[0],audit.COLUMNS,5)
            audit.compare_csv(d/"poles.csv",result[1],audit.MODES,4)
            print("Checked published pilot",len(result[0]),"descriptive entries and",len(result[1]),"poles")
            return
        write_arrays(d/"feedback.npz",data)
        for source,target in (("feedback.py","feedback.py"),("FEEDBACK.md","README.md")):
            (d/target).write_bytes((SOURCE/source).read_bytes().replace(b"\r\n",b"\n"))
        inventory=dict(sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in d.iterdir()},
            charges=audit.VALUE,events=(*audit.FLAGS,"missing_diagnostics"),blocks=assignments(False),
            arms={s:audit.names(s) for s in audit.STAGES})
        (d/"inventory.json").write_bytes((json.dumps(inventory,indent=2,sort_keys=True)+"\n").encode())
        audit.main(d,None)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix(".zip.preparing")
        write_packet(d,tmp)
        with ZipFile(tmp) as z:
            check(z.testzip() is None and len(z.namelist())==8,"Incomplete packet")
        tmp.replace(out)
    print(out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"output/review/feedback-audit.zip")
    parser.add_argument("--pilot",action="store_true",help="Use only at an intermediate checkout with a pilot-only release")
    params=parser.parse_args()
    build(params.results,params.out,params.pilot)
