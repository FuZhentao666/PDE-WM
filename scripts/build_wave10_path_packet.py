"""Build and verify the offline endpoint packet used to audit the intervention results."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import check_wave10_signs as core
from scripts.export_wave10_persistence import records as schedules
from scripts.export_wave10_signed_replay import records as replays
from paper.wave10.review import paths as reader
from pde_wm.wave10.records import read_records

READER=ROOT/"paper/wave10/review"
require=reader.require


def withdrawal(results,data):
    configs={}
    for env in reader.TASKS:
        seen=set()
        for shard in range(8):
            blocks={d:[] for d in list(core.ASSIGNMENTS)[4*shard:4*shard+4]}
            for row in read_records(results,[f"replica_{env}_{shard}"]):
                cfg=row["configuration"]
                key=cfg["experiment_id"]
                require(cfg["env"]==env and key==row["experiment_id"] and key not in configs,"Ambiguous study")
                configs[key]=cfg
                blocks[cfg["ds"]].append(row)
            for d,records in blocks.items():
                paths,saving,intervals=core.check_batch(env,d,records,seen)
                for t in reader.CUTS:
                    # The full treatment also has a monitored observer. The
                    # withdrawal program itself just re-executes commands.
                    tr=paths["contrast"] if t==500 else paths[t]
                    require(np.array_equal(tr.cost[500],paths[t].cost[500],equal_nan=True),"Changed terminal path")
                    data[f"cut_{env}_{t}"][d]=np.column_stack((
                        tr.cost[50],tr.cost[500],tr.first_alarm,intervals[t]))
    require(core.matrix_digest(configs)==core.CONFIG_SHA256,"Changed 3,520 block assignments")


def take(row,field):
    times=[]
    for k in ("first_physical","first_nonfinite","first_latent"):
        val=row[k]
        times.append(val if val is not None else [-1]*256)
    y=np.column_stack([np.asarray(row["by_horizon"][str(h)][field],dtype=float)
                       for h in reader.HORIZONS]+times)
    require(y.shape==(256,8),"Missing endpoints")
    return y


def extract(results):
    a=results/"wave10_archive"
    data=defaultdict(dict)
    withdrawal(results,data)
    for r in schedules(a/"persistence"):
        cfg=r["configuration"]
        ds,clock=cfg["ds"],cfg["refine"]
        for cell in reader.CELLS:
            for arm in reader.RULES:
                field=f"phase_{clock}_{cell}_{arm}"
                require(ds not in data[field],"Repeated schedule")
                data[field][ds]=take(r["metrics"]["rows"][cell+"/"+arm],"cost")
    for r in replays(a/"signed_replay"):
        cfg=r["configuration"]
        env,ds=cfg["env"],cfg["ds"]
        for k in (2,4):
            for arm in reader.SIGNS:
                field=f"sign_{env}_{k}_{arm}"
                require(ds not in data[field],"Repeated signed trial")
                data[field][ds]=take(r["metrics"]["rows"][f"{k}_{arm}"],"raw_cost")
    out={}
    for name,group in sorted(data.items()):
        table=name.split("_")[0]
        spec={"cut":(511013,137),"phase":(131071003,397),"sign":(103271003,317)}
        start,step=spec[table]
        require(sorted(group)==[start+step*i for i in range(32)],"Unexpected block registry")
        out[name]=np.asarray([group[d] for d in sorted(group)],dtype="<f8")
    return out


def lookup(a,filename,cols):
    out={}
    with (a/(filename+".csv")).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            key=tuple(r[k] for k in cols.split())
            require(key not in out,"Duplicate summary")
            out[key]=r
    return out


def reference(a):
    entries={}
    def add(key,r):
        require(key not in entries,"Duplicate reference")
        if "wins" in r:
            entries[key]=dict(wins=int(r["wins"]),adjusted=float(r["bonferroni_p"]))
        else:
            entries[key]=dict(missing=int(r["missing_blocks"]),**{k:r[k] for k in ("mean","ci_low","ci_high")})
    w=lookup(a,"replication/sign_tests","environment left right")
    terms=lookup(a,"replication/withdrawal_effects","environment start stop metric")
    for e in reader.TASKS:
        for q in ("majority","early","middle"):
            add("cut_"+e+"_"+q,w[e,"reversal" if q=="majority" else "withdrawal",q])
        for i,j in (("0","500"),("50","250")):
            for k in ("immediate","total","downstream"):
                add(f"cut_{e}_{i}_{j}_{k}",terms[e,i,j,k+"_pp"])
    p=lookup(a,"persistence/policy","refine cell arm horizon metric")
    q=lookup(a,"persistence/intervention","axis fixed arm change metric")
    for k in ("1","2","4"):
        for arm in reader.RULES[1:]:
            for cell in reader.CELLS:
                name=f"phase_{k}_{cell}_{arm}_"
                for h in reader.HORIZONS:
                    add(name+str(h),p[k,cell,arm,str(h),"gain"])
                for u,v in (("adverse","adverse"),("bad_reference","invalid_zero"),("bad_controller","invalid_control")):
                    add(name+u,p[k,cell,arm,"500",v])
            add(f"phase_{k}_{arm}_phase_effect",q["forcing",k,arm,"phase_minus_stationary","gain_pp"])
    v=lookup(a,"signed_replay/sign_tests","environment source")
    p=lookup(a,"signed_replay/policy","environment refine arm horizon metric")
    q=lookup(a,"signed_replay/overlap","environment source horizon metric")
    for e in reader.TASKS[1:]:
        for s in ("own","swap"):
            tag=f"sign_{e}_{s}_"
            for k in ("2","4"):
                for side in ("plus","minus"):
                    add(tag+k+"_"+side,p[e,k,s+"_"+side,"500","gain"])
            for m in ("half","quarter","intersection"):
                add(tag+m,q[e,s,"500",m])
            add(tag+"blocks",v[e,s])
    return entries


def build(results,out):
    samples=extract(results)
    expected=reference(results/"wave10_archive")
    rows=reader.compute(samples)
    require(len(expected)==len(rows)==554,"Incomplete endpoints")
    # Number of invalid paths is supplementary. The group-level summaries
    # supply missing block counts as well as all interval endpoints and votes.
    original=[dict(r,**expected[r["endpoint"]]) for r in rows]
    reader.check(rows,original)
    with TemporaryDirectory() as td:
        folder=Path(td)
        for name,target in (("paths.py","paths.py"),("PATHS.md","README.md")):
            src=(READER/name).read_bytes().replace(b"\r\n",b"\n")
            require(not any(s in src.lower() for s in (b"github.",b"users/",b"users\\",b"@gmail",b"bw-worker")),
                    "Potentially identifying metadata")
            (folder/target).write_bytes(src)
        np.savez_compressed(folder/"paths.npz",**samples)
        reader.save(folder/"published.csv",original)
        info={f:sha256((folder/f).read_bytes()).hexdigest() for f in ("published.csv","paths.npz")}
        (folder/"checks.json").write_bytes((json.dumps(info,indent=2)+"\n").encode())
        reader.audit(folder)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix(".zip.preparing")
        with ZipFile(tmp,"w") as z:
            for file in sorted(folder.iterdir()):
                meta=ZipInfo(file.name,(2000,1,1,0,0,0))
                meta.create_system=3
                meta.external_attr=0o100644<<16
                z.writestr(meta,file.read_bytes(),compress_type=ZIP_DEFLATED)
        with ZipFile(tmp) as z:
            require(z.testzip() is None and len(z.namelist())==5,"Incomplete bundle")
        tmp.replace(out)
    print("Verified",len(rows),"endpoints across",len(samples),"arrays")
    print(out.stat().st_size,sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/paths-audit.zip")
    args=p.parse_args()
    build(args.results,args.out)
