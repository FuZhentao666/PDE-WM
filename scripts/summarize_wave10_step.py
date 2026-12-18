"""Publish same-state refinements and replay the vorticity failure analysis."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_step_audit as stage
from scripts.audit_wave10_enstrophy import DEST,FILE,encode,decode
from scripts.export_wave10_phase import open_gzip,raw,read,require
from scripts.extract_wave10_traces import job
from pde_wm import wave10_enstrophy as law,wave10_phase as ph,wave10_corner_mode as modal
from pde_wm.wave10.common import load, hashes, sha
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_step_audit import FACTORS

ORIGIN = ("2842d8641ef244e7fa2a84a2ad2155c88e1d16bc",
          "8d2b5efec84a7e0b4351cc0d9a198000229e732ef1894f46ae4f7957c1bfa201")
ARCHIVE = "steps.jsonl.gz"
META = "step_manifest.json"


def validate(r,c):
    require(r["configuration"]==c and r["experiment_id"]==c["experiment_id"],"Unknown step configuration")
    require((r["git_commit"],r["source_sha256"])==ORIGIN,"Wrong integration version")
    require(r["runtime"]>0 and r["device"]=="cpu" and r["node"] and r["pid"] and r["launch"],"Job metadata missing")


def task(root,c):
    path = root/"jobs"/c["experiment_id"]
    r = read(path/"status.json")
    validate(r,c)
    require(r["status"]=="complete" and not (path/"active").exists(),"Open step record")
    folder = path/Path(r["artifact_path"]).name
    m = r["metrics"]
    require(r==read(folder/"run.json") and m==read(folder/"metrics.json") and c==read(path/"config.json"),
            "Changed step result")
    previous = []
    for p in sorted(path.glob("attempt_*")):
        if p!=folder:
            failed = read(p/"run.json")
            validate(failed,c)
            require(failed["status"]=="failed" and failed["failure_reason"],"Unreported attempt")
            previous.append(failed)
    initial,tr = job(m["configuration"])
    require(initial["pair_id"]==m["pair_id"] and initial["action_sha256"]==m["actions"],"Altered history")
    if m["count"]:
        windows = load(folder/"windows.pt")
        require(windows["pair_id"]==m["pair_id"] and windows["first"].tolist()==m["first"],"Wrong stored interval")
        for j,key in enumerate(("breach","previous")):
            box = windows["boxes"][j]
            sel = windows["first"]>j
            if sel.any():
                receipt = hashes(dict(action=box["a"][sel],state=box["x"][sel],forcing=box["p"][sel]))
                require(receipt==m["windows"][key]["inputs"],"Step input changed")
        r["window_sha256"] = sha(folder/"windows.pt")
    # Use a dummy last column so this shares the 501-column lossless f32 format.
    source = np.column_stack((tr["courant"],np.zeros(32,dtype=np.float32)))
    r.update(earlier_attempts=previous,courant=encode(source),dataset_seed=42,evaluation_seed=9600,
             training_seed=c["seed"],environment=c["env"],hypothesis=c["hypothesis"],
             checkpoint=initial.get("checkpoint"),history_action_sha256=initial["action_sha256"])
    return r


def export(root,out):
    ledger = list(stage.tasks())
    out.mkdir(parents=True,exist_ok=True)
    h = hashlib.sha256()
    with open_gzip(out/ARCHIVE) as f:
        for j,c in enumerate(ledger):
            v = raw(task(root,c))
            f.write(v)
            h.update(v)
            if j%25==0:
                print(j,flush=True)
    stage.runner.dump(out/META,dict(origin=ORIGIN,jobs=len(ledger),uncompressed_sha256=h.hexdigest()))


def records(out):
    meta = read(out/META)
    require(tuple(meta["origin"])==ORIGIN and meta["jobs"]==152,"Incomplete job declaration")
    h = hashlib.sha256()
    with gzip.open(out/FILE,"rb") as f,gzip.open(out/ARCHIVE,"rb") as g:
        for expected,original,line in zip(stage.tasks(),f,g,strict=True):
            h.update(line)
            r,base = json.loads(line),json.loads(original)
            validate(r,expected)
            for old in r["earlier_attempts"]:
                validate(old,expected)
                require(old["status"]=="failed","Attempt history missing")
            m = r["metrics"]
            require(r["status"]=="complete" and m["configuration"]==base["configuration"] and
                    m["source"]==expected["source"] and m["phase"]==base["phase"] and m["pair_id"]==base["pair_id"]
                    and m["actions"]==base["action"]==r["history_action_sha256"],"Unpaired fixed-state record")
            field = decode(base["field"])
            x = law.check(field[:,1:],field[:,0],m["bound"],base["exposure"])
            require(x["first"].tolist()==m["first"] and int((x["first"]>0).sum())==m["count"],
                    "Breach set changed")
            yield r,base,field
    require(h.hexdigest()==meta["uncompressed_sha256"],"Damaged step evidence")


def summarize_record(r,base,field):
    m = r["metrics"]
    c = m["configuration"]
    env = c["env"]
    pde = ph.environment(ph.metadata(env),c.get("refine",1))
    require(abs(m["bound"]-law.bound(pde)["step"])<1.e-6,"Unexpected growth bound")
    head = dict(source=m["source"],phase=m["phase"],environment=env,schedule=c["schedule"],method=c["method"],
                seed=c["seed"],refine=c.get("refine",1),scale=c.get("scale",1.))
    cour = decode(r["courant"])[:,:-1]
    hit = np.asarray(m["first"])
    stop = np.where(hit>0,hit,base["exposure"])
    full = modal.corner(pde,cour)
    ix = np.arange(500)<stop[:,None]
    first = law.first((full["ratio"]>1.)&ix)
    ever = first>0
    paths = []
    for j in range(len(cour)):
        times = full["ratio"][j,:stop[j]]
        v = times[np.isfinite(times)]
        paths.append(dict(**head,path=j,first_breach=int(hit[j]),first_corner=int(first[j]),
                          nonfinite=base["first_nonfinite"][j],n=int(stop[j]),effective=int(len(v)),
                          peak_ratio=None if not len(v) else float(v.max()),
                          predicted=int(ever[j]),label=int(hit[j]>0),limit=float(full["courant_limit"])))
    local = []
    if not m["count"]:
        require(not m["windows"],"Unexpected windows without breach")
        return paths,local
    for t,label in enumerate(("breach","previous")):
        win = m["windows"][label]
        if not win:
            require(not (hit>t).any(),"Missing step")
            continue
        require(win["index"]==np.flatnonzero(hit>t).tolist() and set(win["levels"])==set(map(str,FACTORS)),
                "Changed interval assignment")
        for j,i in enumerate(win["index"]):
            idx = int(hit[i])-t-1
            pre,end = np.sqrt(2.*field[i,idx:idx+2].astype(float))
            before = win["before"][j]
            load = win["force"][j]
            require(load*pde.dt*pde.substeps<m["bound"],"Invalid input magnitude")
            delta = win["levels"]["1"]["growth"][j]
            require(np.isclose(pre,before,rtol=1.e-6,atol=1.e-6) and
                    np.isclose(before+delta,end,rtol=1.e-6,atol=1.e-6),"Wrong reference state")
            b = {k:v[j] for k,v in win["budget"].items()}
            require(all(v is not None for v in b.values()),"Missing finite budget")
            total = b["work"]+b["viscous"]+b["spatial"]+b["temporal"]
            require(np.isclose(b["change"],.5*delta*(2*before+delta),rtol=1.e-8,atol=1.e-8) and
                    np.isclose(b["change"],total+b["residual"],rtol=1.e-9,atol=1.e-9),
                    "Non-telescoping energy budget")
            item = dict(**head,window=label,path=i,step=idx+1,before=before,force_rms=load,**b)
            for k in ("temporal","spatial","work","viscous"):
                item[k+"_share"] = b[k]/b["change"] if abs(b["change"])>1.e-12 else None
            for f in FACTORS:
                row = win["levels"][str(f)]
                suffix = "_"+str(f)
                v = row["growth"][j]
                if v is not None:
                    require(np.isclose(v-load*pde.dt*pde.substeps,row["actual_excess"][j],atol=1.e-10),
                            "Changed input allowance")
                item["growth"+suffix] = v
                item["excess"+suffix] = row["actual_excess"][j]
                item["invalid"+suffix] = int(not row["finite"][j] or v is None)
                if f!=FACTORS[-1]:
                    item["to_next"+suffix] = row["rms_to_next"][j]
                diagnostic = modal.corner(pde,cour[i,idx],f)
                item["corner"+suffix] = float(diagnostic["ratio"])
                item["log_amp"+suffix] = float(diagnostic["period_log_gain"])
            local.append(item)
    return paths,local


def groups(rows,local):
    batches = defaultdict(list)
    labels = ["phase","environment","method","refine","scale"]
    if local:
        labels += ["window"]
    for x in rows:
        batches[tuple(x[k] for k in labels)].append(x)
    output = []
    for key,xs in sorted(batches.items()):
        item = dict(zip(labels,key),n=len(xs))
        if local:
            for k in ("temporal_share","spatial_share","work_share","viscous_share","change","scaled","before"):
                values = np.array([r[k] for r in xs],float)
                item[k+"_median"] = float(np.median(values)) if np.isfinite(values).all() else None
                item[k+"_maxabs"] = float(abs(values).max()) if np.isfinite(values).all() else None
            for f in FACTORS:
                suffix = "_"+str(f)
                for label in ("growth","excess","corner","log_amp")+(("to_next",) if f!=FACTORS[-1] else ()):
                    k = label+suffix
                    values = np.array([r[k] for r in xs],float)
                    item[k+"_median"] = float(np.median(values)) if np.isfinite(values).all() else None
                item["invalid"+suffix] = sum(x["invalid"+suffix] for x in xs)
                item["above"+suffix] = sum(x["excess"+suffix] is not None and x["excess"+suffix]>0 for x in xs)
                item["corner_above"+suffix] = sum(x["corner"+suffix]>1. for x in xs)
        else:
            for a,b,k in ((1,1,"tp"),(0,0,"tn"),(1,0,"fp"),(0,1,"fn")):
                item[k] = sum(v["predicted"]==a and v["label"]==b for v in xs)
            lag = [v["first_breach"]-v["first_corner"] for v in xs if v["predicted"] and v["label"]]
            item.update(lead_median=float(np.median(lag)) if lag else None,
                        nonfinite=sum(r["nonfinite"]>0 for r in xs),corner_limit=xs[0]["limit"])
        output.append(item)
    return output


def report(out):
    paths,steps = [],[]
    earlier = 0
    for r,base,field in records(out):
        a,b = summarize_record(r,base,field)
        paths.extend(a)
        steps.extend(b)
        earlier += len(r["earlier_attempts"])
    require(len(paths)==4864,"Missing path history")
    summary = groups(steps,True)
    for name,rows in (("step_intervals",steps),("step_summary",summary),
                      ("corner_paths",paths),("corner_summary",groups(paths,False))):
        write_csv(out/(name+".csv"),rows)
    print("history",len(paths),"first excess",sum(v["label"] for v in paths),"intervals",len(steps),"prior",earlier)
    for item in summary:
        if item["phase"]=="e4_check" and item["window"]=="breach":
            print(item["environment"],item["method"],item["n"],"time",item["temporal_share_median"],
                  "excess by r",*[item[f"above_{f}"] for f in FACTORS])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=stage.STUDY)
    parser.add_argument("--out",type=Path,default=DEST)
    parser.add_argument("--extract",action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.extract:
        export(a.root,a.out)
    else:
        report(a.out)
