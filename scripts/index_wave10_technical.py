"""Inventory replays and repaired streams separately from the original evidence ledger."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.wave10_stream_jobs import digest,require,read

PREVIOUS="61c10245b23a0876aa636b8830f4f49bb8113abb"
PILOT="72cebc6bfe763c19bad119544445160dc3bebb04"
MASKS=("87bad15309bbf4d6ec222701859a71f19484cb7d",)*5+("ff6259c25c98efbb8b25e2680b4b0cb76eca87c7",)
PINS={"inspection":PILOT,"mask":None,"host_pilot":PILOT,
      "actuation":"7f6490de5a794786ae775a638d59a73f54eb1a3c","independent_host":"e1c32d2ab2e7f7c327fe85bc4d75c6dd74faff68",
      "crossed_fixed":"15564ddc813f5fe3f5db05279fb37e9cf50da8a6","crossed_online":"15564ddc813f5fe3f5db05279fb37e9cf50da8a6",
      "cg_epochs":"58073c302a2b4b12e343dbdc664922eb5ed60aa5","dev_streams":"b98f51f57fd735d57c3f6e7b68cef286de9b2b1d",
      "crossing":"9029a637b0ea268dd958bb780e6226d8502b7660","separation":"18a96e5296a28508b2cf9bf7a4f5dc5def1bb093",
      "panel_width":"c943d7433baf6e400a1e0f9a1783b9e0750b64c8",
      "field_flux":"acdacbaa5b54e8544bae524221197bc015056d95","field_gradient":"acdacbaa5b54e8544bae524221197bc015056d95",
      "rehearsal":"2fe14a218a48d946a949a998bd6c27cf6af71ab7"}
SIZES={"inspection":327,"mask":6,"host_pilot":6,"actuation":327,"independent_host":192,
       "crossed_fixed":135,"crossed_online":135,"cg_epochs":216,"dev_streams":16,
       "crossing":192,"separation":192,"panel_width":320,"rehearsal":1,"field_flux":8,"field_gradient":2}
GPU={"actuation","dev_streams","crossing","separation","panel_width","field_flux"}
AUDIT="71441a87eb74a4e3b37925409fa922ca824c09340b69b1f8186b8c00119c91f4"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compressed(path):
    with gzip.open(path,"rb") as file:
        return json.load(file)


def row(kind,task,revision,source,seconds,payload,original=None,retries=0):
    require(kind in SIZES and task and math.isfinite(seconds) and seconds>0 and
            (revision==PINS[kind] if kind!="mask" else revision in MASKS) and
            type(retries) is int and retries>=0,"Unbound runtime or source")
    return dict(check_id=kind+"/"+task,study=kind,parent=original or task,
                device="cuda" if kind in GPU else "cpu",git_commit=revision,process_seconds=seconds,
                status="complete",recorded_prior_failures=retries,record=digest(payload),artifact="wave10_archive/"+source)


def inspect(a):
    path=a/"checks/inspections.json"
    require(sha(path)==AUDIT,"Changed timing archive")
    p=read(path)
    items=p["inspection"]
    require(len(items)==327 and len(p["prior"])==len(p["masks"])==6,"Missing inspection")
    result=[]
    for i,r in enumerate(items):
        task=r["task"]
        require(r["stage"]=="inspection" and r["platform"]=="cpu","Not an inspection")
        result.append(row("inspection",task,p["inspection_version"],"checks/inspections.json",
                          r["runtime_s"],r,retries=int(i<6)))
        if i<6:
            failure=p["prior"][i]
            m=p["masks"][i]
            require(failure==dict(revision=PREVIOUS,stage="inspection",task=task,reason="ValueError('Input mismatch')")
                    and m["task"]==task and m["revision"]==MASKS[i] and m["index"]==i,"Inspection history changed")
            mask=a/"actuation/masks"/f"pilot{i}.npz"
            if mask.exists():
                require(sha(mask)==m["file"],"Changed pilot masks")
            result.append(row("mask",task,m["revision"],"checks/inspections.json",m["seconds"],m))
    require(len({r["task"] for r in items})==327,"Duplicate inspection")
    return result


def instrument(a,partial):
    out=inspect(a)
    start=read(a/"checks/inspections.json")["inspection"]
    original=[r["task"] for r in start]
    if not partial or (a/"actuation/replay.json.gz").is_file():
        name="actuation/replay.json.gz"
        ledger=compressed(a/name)
        audit=read(a/"actuation/audit.json")["observations"]
        for key,kind in (("host_plant","host_pilot"),("accelerator_plant","actuation")):
            items=ledger[key]
            require([r["task"] for r in items]==original[:SIZES[kind]] and audit[key]["digest"]==digest(items)
                    and math.isclose(math.fsum(r["runtime_s"] for r in items),audit[key]["process_seconds"]),
                    "Unpaired replay or clock")
            for parent,r in zip(start,items):
                require(r["job_id"]==parent["job_id"] and r["stage"]=="replay","Unverified model or trace")
                out.append(row(kind,r["task"],PINS[kind],name,r["runtime_s"],r))
        if not partial:
            require(all((a/"actuation/masks"/f"pilot{i}.npz").exists() for i in range(6)),"Missing masks")
    for folder,kinds in (("host_feedback",("independent_host",)),("feedback_pair",("crossed_fixed","crossed_online"))):
        name=folder+("/feedback.json.gz" if len(kinds)==1 else "/pairs.json.gz")
        if partial and not (a/name).is_file():
            continue
        records=compressed(a/name)
        summary=read(a/folder/"audit.json")
        require(digest(records)==summary.get("records",summary.get("series_sha256")),"Unbound CPU records")
        for kind in kinds:
            if len(kinds)==1:
                jobs=records
                target=summary["sum_of_process_seconds"]
                expected=original[135:]
            else:
                mode=kind.split("_")[-1]
                jobs=records[mode]
                target=summary["worker_seconds"][mode]
                expected=original[:135]
            require(set(jobs)==set(expected) and math.isclose(
                math.fsum(v["receipt"]["seconds"] for v in jobs.values()),target),"Different CPU panel list")
            for task in expected:
                r=jobs[task]["receipt"]
                require(r["task"]==task and r["device"]=="cpu" and r["threads"]==1,"Wrong CPU binding")
                out.append(row(kind,task,r["commit"],name,r["seconds"],r))
    return out


def enumerate_checks(a,partial):
    out=instrument(a,partial)
    for kind in ("cg_epochs","dev_streams"):
        name=kind+"/rerun.json.gz"
        if partial and not (a/name).is_file():
            continue
        data=compressed(a/name)
        meta=read(a/kind/"summary.json")
        require(meta["records"]==digest(data) and meta["added_tests"]==0,"Changed repair archive")
        for key,d in data["items"].items():
            stamp=d["result"]["receipt"]
            v=d["result"]["data"]
            require(stamp["job"]==key and digest(v)==stamp["metrics"] and d["attempts"][-1]["exit"]==0,
                    "Changed repair result")
            parent=v["parent"] if kind=="cg_epochs" else v["parent_train"]+"+"+v["parent_panel"]
            out.append(row(kind,key,stamp["commit"],name,stamp["seconds"],stamp,parent,len(d["attempts"])-1))
        require(math.isclose(meta["workers_seconds"],math.fsum(
            r["process_seconds"] for r in out if r["study"]==kind)),"Wrong repair clock")
    for kind,base in (("crossing","veto"),("separation","margin")):
        name=kind+"/manifest.json"
        if partial and not (a/name).is_file():
            continue
        data=read(a/name)
        trials=data["records"] if kind=="crossing" else data["jobs"]
        for r in trials:
            task=r["binding"]["task"]
            clk=r["elapsed"] if kind=="crossing" else r["seconds"]
            ver=r["commit"] if kind=="crossing" else r["version"]
            require(base in task,"Unexpected parent")
            out.append(row(kind,task,ver,name,clk,r))
    if not partial or (a/"panel_width/manifest.json").is_file():
        from scripts import export_wave10_width as width
        for i,(entry,_,_) in enumerate(width.records(a/"panel_width")):
            config=entry["configuration"]
            require(config["block"]==i and entry["device"]=="cuda","Unmatched grouping replay")
            name=f"panel_width/blocks_{i//width.SHARD*width.SHARD:03d}.jsonl.gz"
            out.append(row("panel_width",entry["experiment_id"],entry["git_commit"],name,entry["runtime"],
                           entry,config["parent"],len(entry["earlier_attempts"])))
    if not partial or (a/"rehearsal/assignment.json").is_file():
        from scripts import check_wave10_rehearsal as rehearsal
        case,_,_=rehearsal.verify_run(a/"rehearsal")
        require((a/"jets_precision/manifest.json").is_file(),"Missing Jets parent")
        out.append(row("rehearsal",case["experiment_id"],case["git_commit"],"rehearsal/assignment.json",
                       case["runtime"],case,case["configuration"]["parent"],len(case["earlier_attempts"])))
    if not partial or (a/"field_case/manifest.json").is_file():
        from scripts import export_wave10_field_case as case_export
        case,_,_=case_export.inspect(a/"field_case")
        parents=[]
        for scheme in ("low","wide","fine"):
            with gzip.open(a/"charge"/("turb_"+scheme+".jsonl.gz"),"rt",encoding="ascii") as f:
                block=[record for line in f if (record:=json.loads(line))["configuration"]["block"]==12]
            require(len(block)==1 and block[0]["metrics"]["input_id"]==case["plan"]["input_id"],
                    "Unmatched field replay origin")
            parents.append(block[0]["experiment_id"])
        for item in case["records"]:
            c=item["configuration"]
            kind="field_flux" if c["device"]=="cuda" else "field_gradient"
            out.append(row(kind,c["experiment_id"],item["git_commit"],"field_case/manifest.json",
                           item["runtime"],item,"+".join(parents),len(item["earlier_attempts"])))
    return sorted(out,key=lambda r:r["check_id"])


def summary(rows,partial=False):
    groups=Counter(r["study"] for r in rows)
    require(len({r["check_id"] for r in rows})==len(rows) and all(n==SIZES[k] for k,n in groups.items())
            and (partial or groups==SIZES),"Partial, duplicate or missing checks")
    totals={}
    for k in sorted(groups):
        subset=[r for r in rows if r["study"]==k]
        totals[k]=dict(jobs=len(subset),device=subset[0]["device"],
                       recorded_prior_failures=sum(r["recorded_prior_failures"] for r in subset),
                       seconds=math.fsum(r["process_seconds"] for r in subset))
    hardware={}
    for kind in ("cpu","cuda"):
        subset=[r for r in rows if r["device"]==kind]
        hardware[kind]=dict(jobs=len(subset),process_hours=math.fsum(r["process_seconds"] for r in subset)/3600)
    if not partial:
        require((len(rows),hardware["cpu"]["jobs"],hardware["cuda"]["jobs"])==(2075,1020,1055),
                "Total instrumentation differs")
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    body=buf.getvalue().encode("ascii")
    index=dict(complete=groups==SIZES,checks=len(rows),new_independent_tests=0,
               groups=totals,devices=hardware,ledger="wave10_archive/checks/assignments.csv",
               sha256=hashlib.sha256(body).hexdigest())
    return index,body


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--partial",action="store_true",help="Report coverage without writing, allowing absent studies")
    mode.add_argument("--attach",action="store_true",help="Add the separate technical index to the main manifest")
    p.add_argument("--out",type=Path,help="Write a fresh comparison copy of the complete inventory")
    args=p.parse_args()
    a=args.results/"wave10_archive"
    if args.out and (args.attach or args.partial):
        p.error("Use a separate invocation for the standalone copy")
    index,body=summary(enumerate_checks(a,args.partial),args.partial)
    if not args.partial:
        doc=args.results/"wave10_manifest.json"
        manifest=read(doc)
        require(manifest["integrated"]["total_including_follow_up"]==41928,"Missing registered assignments")
        dest=args.out or a/"checks"
        if args.attach or args.out:
            dest.mkdir(exist_ok=True,parents=True)
            (dest/"assignments.csv").write_bytes(body)
            (dest/"summary.json").write_text(json.dumps(index,indent=2,allow_nan=False)+"\n",encoding="ascii",newline="\n")
        if args.attach:
            manifest["technical"]=index
            tmp=doc.with_suffix(".json.technical")
            with tmp.open("x",encoding="utf8",newline="\n") as f:
                json.dump(manifest,f,indent=2,allow_nan=False)
                f.write("\n")
            tmp.replace(doc)
        elif not args.out:
            require(manifest.get("technical")==read(dest/"summary.json")==index and
                    (dest/"assignments.csv").read_bytes()==body,"Technical index differs")
    print(json.dumps(index,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
