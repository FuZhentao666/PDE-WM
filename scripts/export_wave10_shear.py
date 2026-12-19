"""Validate raw traces for the entire rotation experiment and export a compact ledger."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_shear as s
from pde_wm.wave10.common import hashes,ident,load,sha
from pde_wm.wave10_galerkin import require
from scripts import run_wave10_shear as reg, check_wave10_phase_signs as check
from scripts.export_wave10_phase import open_gzip,raw

DEST=ROOT/"results/wave10_archive/shear"
VERSION=("b1ea54466e3d0fb0cbd7cdce34669450e4c89cff","3ea8ce13198f6c4e62cafe87109580d8597b739e6a6acf904302b7ebf952d6f5")


def read(p):
    return check.parse(p.read_bytes())


def plan(lock):
    jobs=list(reg.tasks())
    require((lock["git_commit"],lock["source_sha256"])==VERSION and
            len(jobs)==lock["jobs"]==24 and ident(jobs)==lock["config_sha256"] and
            lock["labels"]==ident(s.labels()) and reg.digest(reg.DOC)==lock["protocol_sha256"],
            "Incorrect shear lock or assignment list")
    return {key:[c for c in jobs if c["scheme"]==key] for key in s.SCHEMES}


def metadata(r,c,lock):
    check.check_attempts(r,c,lock)
    m=r["metrics"]
    require(all(r[k] is None for k in ("training_seed","dataset_seed","checkpoint")) and
            r["evaluation_seed"]==s.SEED and r["environment"]==c["env"] and
            r["hypothesis"]==c["hypothesis"] and check.sha(r["trace_sha256"]) and check.sha(m["trace"]) and
            m["labels"]==lock["labels"] and m["periods"]==s.H*m["branches"] and
            m["branches"]==len(s.labels())*3 and m["closure"]<=1.e-9 and m["kkt"]<1.e-9,
            "Inconsistent execution receipt")
    shape=(3,len(s.labels()))
    alarms=[]
    for flag in ("first_physical","first_monitor","first_nonfinite"):
        v=np.asarray(m[flag])
        require(v.shape==shape and np.issubdtype(v.dtype,np.integer) and
                np.isin(v,[-1,*range(1,s.H+1)]).all(),"Wrong first failure")
        alarms.append(v)
    require(set(m["by_horizon"])==set(map(str,s.ENDS)),"Incomplete prefixes")
    previous=np.zeros(shape)
    for h in s.ENDS:
        d={k:np.asarray(x,float) for k,x in m["by_horizon"][str(h)].items()}
        require(all(x.shape==shape for x in d.values()),"Wrong row count")
        bad=(alarms[2]>0)&(alarms[2]<=h)
        good=~bad&~bad[:,:1]
        cost=d["cost"]
        require((np.isfinite(cost)|bad).all() and np.all((cost>=previous)|bad) and
                all(np.isfinite(v[good]).all() for v in d.values()),"Missing clean scores")
        require(np.all(d["effort"][:,0]==0.) and (d["effort"][good]>=0.).all()
                and (d["effort"][good]<=s.R*s.B*s.B*h+1.e-12).all() and
                np.all(d["high"][good]<=d["state"][good]+1.e-8) and
                np.all((d["saturated"][good]>=0)&(d["saturated"][good]<=1)),
                "Inconsistent actuation or spectrum")
        s.compare(cost[good],(d["state"]+d["effort"])[good],"Total charge",2.e-9)
        s.compare(d["effort"][good],(s.R*h*d["rms_action"]**2)[good],"Effort",2.e-10)
        s.compare((cost[:,:1]-cost)[good],sum(d[t] for t in s.TERMS)[good],"Saving components",2.e-8)
        previous=cost


def independent(trace,m):
    """Reconstruct savings, effort and sensor-time checks without using the term split."""
    y=trace.numpy()
    u=y[...,s.RAW.index("action")]
    state=y[...,s.RAW.index("energy")]
    # Displacement from the closed-form convolution of the executed commands.
    powers=s.Q**np.arange(len(trace))
    d=np.column_stack([np.convolve(-a,powers)[:len(trace)] for a in
                       u.reshape(len(trace),-1).T]).reshape(u.shape)
    take=np.array([p in ("reset","robust") for _,p,_ in s.labels()])
    v=s.Q*d[:,:,take]
    require(np.all(np.abs(v[np.isfinite(v)])<=s.B+5.e-11),"Independent reset violation")
    for key in m["by_horizon"]:
        h=int(key)
        with np.errstate(invalid="ignore",over="ignore"):
            fee=s.R*np.einsum("tij,tij->ij",u[:h],u[:h],optimize=False)
            physical=state[:h].astype(np.longdouble).sum(0)
            charge=physical+fee
            saved=charge[:,:1]-charge
        paths=m["by_horizon"][str(h)]
        other=sum(np.array(paths[f],float) for f in s.TERMS)
        clean=np.isfinite(saved)&np.isfinite(other)
        s.compare(saved[clean],other[clean],"Independent displacement ledger",3.e-8)
        clean=np.isfinite(charge)
        s.compare(charge[clean],np.array(paths["cost"],float)[clean],"Independent cost",1.e-9)


def extract(item):
    c,lock=item
    torch.set_num_threads(1)
    folder=s.STUDY/"jobs"/c["experiment_id"]
    r=read(folder/"status.json")
    attempt=folder/Path(r["artifact_path"]).name
    require(not (folder/"active").exists() and read(folder/"config.json")==c and
            read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],
            "Inconsistent attempt")
    previous=[]
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            old=read(p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json"))
            old.pop("launch",None)
            previous.append(old)
    bank=s.inputs(c["axis"],c["amplitude"],c["physics"]["side"])
    require(c["inputs"]==hashes(bank),"Changed input bank")
    file=attempt/"trace.pt"
    trace=load(file)
    with np.errstate(invalid="ignore",over="ignore"):
        trial=s.audit(trace,c["amplitude"],bank["noise"].numpy())
    require(trial=={k:r["metrics"][k] for k in trial},"Changed raw trace or score")
    independent(trace,trial)
    r.pop("launch",None)
    r.update(earlier_attempts=previous,hypothesis=c["hypothesis"],environment=c["env"],
             dataset_seed=None,training_seed=None,evaluation_seed=c["evaluation"],
             checkpoint=None,trace_sha256=sha(file))
    metadata(r,c,lock)
    return raw(r)


def records(folder=DEST):
    doc=read(folder/"manifest.json")
    lock=read(reg.PIN)
    jobs=plan(lock)
    require(doc["lock"]==lock and doc["jobs"]==24 and set(doc["shards"])==set(jobs),
            "Wrong set of numerical experiments")
    for key,group in jobs.items():
        digest=hashlib.sha256()
        with gzip.open(folder/(key+".jsonl.gz"),"rb") as f:
            for line,c in zip(f,group,strict=True):
                digest.update(line)
                r=check.parse(line)
                metadata(r,c,lock)
                yield r
        require(doc["shards"][key]==dict(jobs=len(group),sha256=digest.hexdigest()),"Changed shear ledger")


def export(out,workers):
    lock=read(reg.PIN)
    groups=plan(lock)
    for jobs in groups.values():
        for c in jobs:
            folder=s.STUDY/"jobs"/c["experiment_id"]
            require((folder/"status.json").is_file() and not (folder/"active").exists(),"Incomplete panel")
            with (folder/"status.json").open(encoding="utf-8") as f:
                status=next((line.split('"')[3] for line in f if line.startswith('  "status":')),None)
            require(status=="complete","Unfinished panel")
    out.mkdir(exist_ok=False,parents=True)
    shards={}
    with ProcessPoolExecutor(workers) as pool:
        for k,cases in groups.items():
            digest=hashlib.sha256()
            with open_gzip(out/(k+".jsonl.gz")) as f:
                for line in pool.map(extract,[(c,lock) for c in cases]):
                    f.write(line)
                    digest.update(line)
            shards[k]=dict(jobs=len(cases),sha256=digest.hexdigest())
            print("Verified",k,len(cases),flush=True)
    (out/"manifest.json").write_bytes(raw(dict(jobs=24,lock=lock,shards=shards)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if not a.verify:
        export(a.out,a.workers)
    print("Verified shear jobs",sum(1 for _ in records(a.out)))
