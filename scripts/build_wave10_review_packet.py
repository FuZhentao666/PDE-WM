"""Build an offline, metadata-minimized primary comparison packet after full verification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import wave10_report_tables as book
from pde_wm.wave10.records import read_records
from paper.wave10.review import recompute as check

READER=ROOT/"paper/wave10/review"
require=book.require
PHASES={"internal_gpu_main":"cross","replica_main":"block"}
VARIABLE=("contrast","state","direct")
SCALING={"ks":.5,"turb":.25,"jets":.25}


def numbers(row,zero,latent):
    group=row["by_horizon"]["500"]
    require(np.array_equal(np.asarray(zero,float),np.asarray(group["zero_cost"],float),equal_nan=True),
            "Changed untreated denominator")
    require((row["first_latent"] is not None)==latent,"Unexpected latent monitor")
    a=np.column_stack([np.asarray(group["raw_cost"],float),row["first_physical"],row["first_nonfinite"],
                       row["first_latent"] if latent else np.full(256,-1)])
    require(a.shape==(256,4),"Wrong start count")
    return a


def collect(records):
    arrays={}
    pairs={}
    observed=set()
    for r in records:
        c=r["configuration"]
        if c["kind"]!="panel":
            continue
        which=PHASES.get(c.get("preregistration",{}).get("phase"))
        if which is None:
            continue
        e,d,t=c["env"],c["ds"],c["seed"]
        scale=SCALING[e]
        require(c["device"]=="cuda" and c["horizon"]==500 and c["n"]==256 and c["refine"]==1 and
                c["intensity"]==1. and c.get("sensors","default")=="default" and
                c["schedule"]==("stationary" if e=="ks" else "multi_jump"),"Wrong scientific condition")
        labels=book.TRAIN if which=="cross" else (dict(book.BLOCKS)[d],)
        require(t in (*labels,42) and (which,e,d,t) not in observed and
                (which!="cross" or d in book.DATASETS),"Repeated or unassigned fit")
        observed.add((which,e,d,t))
        m=r["metrics"]
        rows=m["rows"]
        zero=rows["zero"]["by_horizon"]["500"]["raw_cost"]
        expected=("fir",) if t==42 else VARIABLE
        for name in ("zero",*expected):
            spec=[name,"extended",scale,"history"]
            key="zero" if name=="zero" else "_".join(map(str,spec))
            if name!="zero":
                require(c["arms"].count(spec)==1 and m["observer"][key]["seed"]==t,"Changed observer")
            row=rows[key]
            proof=(row["input_id"],row["pair_id"],m["zero_id"],m["coordinate_id"],row["evaluation_seed"])
            require(pairs.setdefault((which,e,d),proof)==proof and proof[0]==m["input_id"],"Unmatched inputs")
            values=numbers(row,zero,name!="zero")
            j=(which,e,d,name,42 if name=="zero" else t)
            if j in arrays:
                require(name=="zero" and np.array_equal(arrays[j],values,equal_nan=True),"Duplicate fit")
            else:
                arrays[j]=values
    require(len(observed)==3*(5*9+32*2) and len(pairs)==3*(5+32),"Incomplete treatment matrix")
    require(len({item[0] for item in pairs.values()})==len(pairs),"Repeated input identity")
    result={}
    for which in ("cross","block"):
        data=book.DATASETS if which=="cross" else tuple(d for d,_ in book.BLOCKS)
        for e in check.ENVS:
            for name in ("contrast",*check.REFS):
                def selection(d):
                    if name in check.FIXED:
                        return (42,)
                    return book.TRAIN if which=="cross" else (dict(book.BLOCKS)[d],)
                values=np.array([[arrays[which,e,d,name,t] for t in selection(d)] for d in data],dtype="<f8")
                check.parse(values,which,name)
                result[f"{which}_{e}_{name}"]=values
    return result


def extract(results):
    manifest=json.loads((results/"wave10_manifest.json").read_bytes())
    require(manifest["status"]=="final" and manifest["jobs"]==32642 and not manifest["failed"] and
            manifest["running_count"]==0,"Incomplete campaign")
    stems=[Path(k).name.split(".")[0] for k in manifest["files"]]
    stems=[k for k in stems if k.startswith("replica_") or k.endswith("_gpu_main")]
    require(len(stems)==39,"Missing primary shards")
    return collect(read_records(results,stems))


def pack(results,out):
    expected=list(book.overview(book.Study.load(results)))
    arrays=extract(results)
    with TemporaryDirectory() as d:
        dst=Path(d)
        for name in ("recompute.py","README.md"):
            raw=(READER/name).read_bytes().replace(b"\r\n",b"\n")
            require(not any(t in raw.lower() for t in (b"github.",b"users/",b"users\\",b"@gmail")),
                    "Review files contain identifying paths")
            (dst/name).write_bytes(raw)
        np.savez_compressed(dst/"outcomes.npz",**arrays)
        check.write(dst/"reference.csv",expected)
        meta={"columns":["cost","first_physical","first_nonfinite","first_latent"],
              "datasets":book.DATASETS,"training":book.TRAIN,"blocks":book.BLOCKS,"starts_per_block":256,
              "hash":"sha256","sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (dst/"outcomes.npz",dst/"reference.csv")}}
        (dst/"inventory.json").write_bytes((json.dumps(meta,indent=2)+"\n").encode())
        _,groups=check.audit(dst)
        study=book.Study.load(results)
        for row in groups:
            q=study.groups[book.panel(row["env"],row["arm"])]
            for a,b in (("gain_pct","mean_gain_pct"),("worst10_pct","worst10_pct"),
                        ("cvar10_pct","cvar10_pct"),("raw_cost","mean_cost"),
                        ("adverse_rate","negative_or_nonfinite_rate")):
                book.close(row[a],q[b],"Independent risk summary")
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix(".zip.preparing")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(dst.iterdir()):
                data=zipfile.ZipInfo(p.name,(2000,1,1,0,0,0))
                data.create_system=3
                data.external_attr=0o100644<<16
                z.writestr(data,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None and len(z.namelist())==5,"Packet failure")
        tmp.replace(out)
    print("Compared all primary and risk rows",out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/primary-audit.zip")
    a=p.parse_args()
    pack(a.results,a.out)
