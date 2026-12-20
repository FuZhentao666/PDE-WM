"""Offline verification of development costs, training references and attempt bookkeeping."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import math
import re

if __package__:
    from . import risk_tables as rt
    from . import risk_registration as rr
else:
    import risk_tables as rt
    import risk_registration as rr


def check_attempt(j,revision):
    seq=j["attempts"]
    code=rr.digest(j["config"])
    end=None
    rt.require(len(seq)>0 and j["job"].endswith("_"+code[:10]),"job receipt")
    for k,a in enumerate(seq):
        rt.require(a["configuration"]==code and a["job"]==j["job"] and
                   a["attempt"]==f"attempt_{k:03d}" and a["git"]==revision,"chain mismatch")
        begin=datetime.fromisoformat(a["start"])
        rt.require(end is None or begin>=end,"concurrent retry")
        end=datetime.fromisoformat(a["end"])
        rt.require(begin<=end and math.isfinite(a["seconds"]) and a["seconds"]>0 and a["pid"]>0,
                   "time or PID")
        if k+1==len(seq):
            rt.require(a["state"]=="complete" and "abnormal" not in a,"unfinished job")
            for name in ("summary","records"):
                rt.require(re.fullmatch("[0-9a-f]{64}",a[name]),"artifact hash")
        else:
            rt.require(a["state"]=="failed" and a["abnormal"]["code"]!=0 and "error" not in a
                       and "type" in a and "diagnostic_sha256" in a,"missing failure")
        rt.require((a["device"]=="cpu" and int(a["card"])<0) or
                   (a["device"]=="BW1000_H" and 0<=int(a["card"])<8),"device")


def totals(obj,source):
    """Only the training panels can be compared with the preregistered training hashes."""
    panels=obj["groups"]
    rt.require(source["assets"]==obj["assets"],"changed risk heads")
    for name,expected in source["training"].items():
        p=panels[name]
        actual=dict(revision=p["revision"],plan=p["plan"],
                    artifacts=[j["attempts"][-1]["records"] for j in p["jobs"]])
        rt.require(actual==expected,"changed teacher data")
    units=defaultdict(list)
    devices=defaultdict(list)
    physical={}
    for name,p in panels.items():
        rt.require(not name.startswith("v10/"),"unexpected group")
        jobs=p["jobs"]
        ok=any(x.split()[0]=="0" for x in p["exits"].values())
        if name=="v2/trial":
            rt.require(not ok and p["aborted_before_launch"] and p["requested"]==8 and not jobs,
                       "launch failure dropped")
            continue
        rt.require(len(jobs)==p["requested"] and jobs and ok,"job roster")
        seen=set()
        for i,j in enumerate(jobs):
            c=j["config"]
            check_attempt(j,p["revision"])
            code=rr.digest(c)
            rt.require(j["job"]==f"{name.split('/')[1]}_{i:04d}_{code[:10]}" and code not in seen,
                       "duplicate or misplaced job")
            seen.add(code)
            for a in j["attempts"]:
                dev=a["device"]
                devices[dev,int(a["card"]) if dev!="cpu" else -1].append(a)
            units[name,c["env"],c.get("proposal",""),c["stage"]].append(j)
            if j["bank"] is not None:
                b=j["bank"]
                rt.require(b["used"]>=c["n"] and b["seed"]==c["noise"],"physical parent")
                physical[name,j["job"]]=[c["env"],b["used"],c["initial"],c["noise"],j["input_id"]]
                rt.require(j["periods"]>0 and j["rk4"]%j["periods"]==0,"field work")
    return units,devices,physical


def cost(js):
    a=[t for j in js for t in j["attempts"]]
    populated={j["periods"] is not None for j in js}
    rt.require(len(populated)==1 and len({x["device"] for x in a})==1,"mixed units")
    return dict(completed=len(js),attempts=len(a),failures=len(a)-len(js),device=a[0]["device"],
                periods=sum(j["periods"] for j in js) if True in populated else "",
                rk4_steps=sum(j["rk4"] for j in js) if True in populated else "",
                seconds=sum(x["seconds"] for x in a),peak_mib=max(x.get("peak_bytes",0) for x in a)/2**20,
                record_bytes=sum(j["output_bytes"] for j in js))


def table(folder,name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def verify(root):
    folder=Path(root)/"work"
    p=Path(root)/"registration"
    lock=rr.checked(p/"lock.json",rr.LOCK)
    source=rr.checked(p/"sources.json",lock["sources"])
    obj=json.loads(gzip.decompress((folder/"receipts.json.gz").read_bytes()))
    units,devices,physical=totals(obj,source)
    rt.require(len(physical)==376 and len(obj["groups"])==49,"missing panels")
    for q in table(folder,"development_inputs"):
        key=q["group"],q["job"]
        rt.require(physical.pop(key)==[q["env"],int(q["n"]),int(q["initial"]),int(q["noise"]),q["id"]]
                   and int(q["matches"])==len(q["matched_assignments"].split("|"))>0
                   and q["matched_assignments"],"missing bank record")
    rt.require(not physical,"missing assignments")
    for row in table(folder,"work"):
        key=tuple(row[k] for k in ("group","env","proposal","stage"))
        for k,v in cost(units.pop(key)).items():
            rt.require(str(rt.fmt(v))==row[k],"accounting mismatch "+str(key)+" "+k)
    rt.require(not units,"missing times")
    for q in table(folder,"calibration"):
        n=int(q["n"])
        rt.require(n==int(q["groups"])==192 and int(q["rows"])==n*13 and q["finite"]=="1"
                   and int(q["rank"])==math.ceil((1-float(q["alpha"]))*(n+1)),"calibration rank")
    out=[]
    for (kind,card),seq in sorted(devices.items()):
        out.append(dict(device=kind,card=card if card>=0 else "all",attempts=len(seq),
                  completed=sum(a["state"]=="complete" for a in seq),hours=sum(a["seconds"] for a in seq)/3600,
                  peak_allocated_mib=max(a.get("peak_bytes",0) for a in seq)/2**20,
                  peak_reserved_mib=max(a.get("peak_reserved",0) for a in seq)/2**20))
    rt.require(sum(r["completed"] for r in out)==436 and sum(r["attempts"] for r in out)==437,
               "attempts not reconciled")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    rows=verify(args.root)
    rt.write_table(args.out/"devices.csv",rows)
    print("validated 49 development groups and 437 attempts")
