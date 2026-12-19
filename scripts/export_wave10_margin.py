"""Audit every assigned trajectory before publishing compact per-start finite-action results."""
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
from pde_wm import wave10_margin as s, wave10_window as pulse
from pde_wm.wave10.common import hashes,ident,load,sha
from pde_wm.wave10_galerkin import require
from scripts import run_wave10_margin as reg, export_wave10_veto as veto
from scripts import check_wave10_phase_signs as check
from scripts.export_wave10_phase import open_gzip,raw

DEST=ROOT/"results/wave10_archive/margin"
VERSION=("e1375849004c0da2dc41d379942bdef86ee34db1","4cdd259c885ad99cb7989cef9ce5e166bd3232ef64c2355c3f370b73e93bf1c7")
TRACE={"initial","zero","energy","distance","trial","choice","executed","tail","latent","invalid"}
read=veto.read


def plan(lock):
    jobs=list(reg.tasks())
    require((lock["git_commit"],lock["source_sha256"])==VERSION and len(jobs)==lock["jobs"]==192
            and reg.parent.digest(reg.parent.PIN)==lock["parent_sha256"]
            and reg.parent.digest(reg.DOC)==lock["protocol_sha256"] and ident(jobs)==lock["config_sha256"],
            "Margin assignment has changed")
    return {f"{e}_{k}":[c for c in jobs if (c["env"],c["scheme"])==(e,k)]
            for e in s.source.TASKS for k in s.source.SCHEMES}


def metadata(r,c,lock,proof):
    check.check_attempts(r,c,lock)
    m=r["metrics"]
    require(c["subset"]==list(range(16)) and m["parent_id"]==proof["input_id"]
            and m["sources"]=={"contrast":proof["sources"]["contrast"]} and check.sha(m["input_id"])
            and m["physics"]==c["physics"] and m["periods"]==72000 and m["solver_branches"]==487680
            and check.sha(m["trace"]) and set(m["rows"])==set(s.LABELS),"Invalid input or solver counts")
    require(r["dataset_seed"]==c["train_ds"] and r["training_seed"]==c["seed"] and
            r["test_seed"]==c["ds"] and r["evaluation_seed"]==c["evaluation"] and
            r["environment"]==c["env"] and r["hypothesis"]==c["hypothesis"] and
            r["checkpoint"]==proof["sources"]["contrast"]["path"] and
            r["starts"]==proof["starts"][:16] and r["projected"]==proof["projected"][:16]
            and check.sha(r["trace_sha256"]),"Broken subset or checkpoint")
    require(r["verified"]==dict(commands=64000,fractions=320000,continuations=159680),
            "Missing independent replay")
    for i,k in enumerate(s.LABELS):
        d=m["rows"][k]
        require(set(d["by_horizon"])==set(map(str,s.ENDS)),"Missing prefix")
        for flag in ("physical","numerical","latent")+(("next_bad",) if i-1 in s.FULL else ()):
            require(len(d[flag])==s.N and all(type(q) is int and (q==-1 or 1<=q<=s.H) for q in d[flag]),
                    "Invalid first alarm")
        for h in s.ENDS:
            a=d["by_horizon"][str(h)]
            fields={"cost"}
            if i:
                fields.update("instant base slack fee amplitude nonzero count0 count1 count2 count3 count4".split())
            if i-1 in s.FULL:
                fields.update(("regret","improvement","changed"))
            require(set(a)==fields and all(len(v)==s.N for v in a.values()),"Missing outcome or start")
            cost=np.asarray(a["cost"],float)
            alarm=np.asarray(d["numerical"])
            clean=(alarm<0)|(alarm>h)
            require(np.all(np.isfinite(cost[clean])) and (cost[clean]>=0).all(),"Unmarked invalid cost")
            if not i:
                continue
            levels=np.asarray([a["count"+str(j)] for j in range(5)])
            require((levels>=0).all() and (levels.sum(0)==h).all() and
                    np.array_equal(levels.T@np.array(s.SCALES),a["amplitude"]),"Inconsistent action counts")
            val=[np.array(a[t],float)[clean] for t in ("instant","base","slack","fee")]
            require(all(np.isfinite(t).all() and (t>=0).all() for t in val)
                    and np.allclose(val[0]-s.GAMMA[i-1]*val[1],val[2],rtol=1.e-11,atol=1.e-11),
                    "Incorrect margin sum")
            if i-1 in s.FULL:
                next_bad=np.asarray(d["next_bad"])
                keep=clean&((next_bad<0)|(next_bad>=h))
                require(all((np.asarray(a[t],float)[keep]>=0).all() for t in ("regret","improvement","changed"))
                        and (np.asarray(a["changed"])[keep]<=h-1).all(),"Indeterminate continuation comparisons")
    require("windows" in r,"Missing pulse data")
    pulse.validate(r["windows"],m)


def independent(trace,report,ends=s.ENDS):
    """CPU array calculation separate from the torch selection and accounting functions."""
    tr={name:t.numpy() for name,t in trace.items()}
    require(set(tr)==TRACE,"Unexpected trace columns")
    a,n,h,l=tr["energy"].shape
    require((a,l)==(8,5) and h==max(ends) and tr["tail"].shape==(4,n,h,5),"Missing choices")
    def take(x,i):
        return np.take_along_axis(x,i[...,None],axis=-1)[...,0]
    def agree(v,reported):
        require(np.allclose(v,np.array(reported,float),rtol=1.e-11,atol=1.e-10,equal_nan=True),
                "Different realized prefix")
    def first(mask):
        return np.where(np.any(mask,axis=1),mask.argmax(axis=1)+1,-1).tolist()
    for end in ends:
        ref=tr["zero"][:,:end].sum(1)
        agree(np.where(np.isfinite(ref),ref,np.nan),report["rows"]["zero"]["by_horizon"][str(end)]["cost"])
    for i,name in enumerate(s.ARMS):
        branch=report["rows"][name]
        proposal=tr["trial"][i].astype(float)
        flag=tr["invalid"][i]
        proposal=np.where(flag[...,None],0.,proposal)
        choices=proposal[:,:,None,:]*np.arange(5)[None,None,:,None]/4.
        charge=.01*np.mean(choices**2,axis=-1)
        e=tr["energy"][i]+charge
        b=tr["distance"][i]+charge
        saving=e[...,:1]-e
        gamma=(0.,.5,1.,1.)[i%4]
        ok=saving-gamma*b>1.e-9*np.maximum(1.,np.maximum(e[...,:1],e))
        ok[...,0]=True
        clean=~flag&np.isfinite(e+b).all(axis=2)
        best=np.where(ok,e,np.inf).argmin(-1)
        if i%4>=2:
            nxt=tr["tail"][2*(i//4)+i%4-2]
            require(np.all(nxt[:,-1]==0),"Terminal lookahead")
            long=e+nxt
            good=clean&np.isfinite(long).all(axis=2)
            advanced=np.where(ok,long,np.inf).argmin(-1)
            require(first(~good)==branch["next_bad"],"Changed missing continuation")
            diff=take(e,advanced)-take(e,best)
            improve=take(long,best)-take(long,advanced)
            for end in ends:
                row=branch["by_horizon"][str(end)]
                use=slice(0,end-1)
                mask=good[:,use].all(1)
                for k,v in (("changed",advanced!=best),("regret",diff),("improvement",improve)):
                    agree(v[mask,use].sum(1),np.asarray(row[k],float)[mask])
            if i%4==3:
                clean,best=good,advanced
        idx=np.where(clean,best,0)
        require(np.array_equal(idx,tr["choice"][i]),"Different minimum or rejection")
        actual=proposal*idx[...,None]/4
        require(np.array_equal(actual,tr["executed"][i]),"Mismatch in applied action")
        charged=take(e,idx)
        require(first(~clean|~np.isfinite(charged.cumsum(1)))==branch["numerical"],"Wrong invalid branch")
        fields=take(tr["energy"][i],idx)
        physical=(fields>100*np.maximum(1.,tr["initial"][:,None]))|~np.isfinite(charged.cumsum(1))
        require(first(physical)==branch["physical"] and first(tr["latent"][i])==branch["latent"],
                "Changed alarm classification")
        for end in ends:
            row=branch["by_horizon"][str(end)]
            valid=clean[:,:end].all(1)
            paid=take(saving,idx)
            movement=take(b,idx)
            for k,v in (("cost",charged),("fee",take(charge,idx)),("instant",paid),("base",movement),
                        ("slack",paid-gamma*movement),("nonzero",(actual!=0).any(-1)),
                        *((f"count{j}",idx==j) for j in range(5))):
                agree(v[valid,:end].sum(1),np.asarray(row[k],float)[valid])
    return dict(commands=a*n*h,fractions=a*n*h*l,continuations=4*n*(h-1)*l)


def extract(item):
    torch.set_num_threads(1)
    c,lock,proof=item
    folder=s.STUDY/"jobs"/c["experiment_id"]
    r=read(folder/"status.json")
    attempt=folder/Path(r["artifact_path"]).name
    require(not (folder/"active").exists() and read(folder/"config.json")==c and
            read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],"Inconsistent attempt")
    previous=[]
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            old=read(p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json"))
            old.pop("launch",None)
            previous.append(old)
    bank,inputs=s.source.inputs(c["env"],c["ds"],c["evaluation"])
    _,sources=s.source.controllers(c["env"],c["train_ds"],c["seed"],"cpu")
    require(dict(**inputs,sources=sources)==proof and
            ident(hashes(s.subset(bank)))==r["metrics"]["input_id"],"Input subset or fit discrepancy")
    file=attempt/"trace.pt"
    trace=load(file)
    audit=s.audit(trace)
    require(audit=={k:r["metrics"][k] for k in audit},"Changed raw trajectories or accounting")
    with np.errstate(invalid="ignore",over="ignore"):
        verification=independent(trace,audit)
        windows=pulse.derive(trace,audit)
    r.pop("launch",None)
    r.update(earlier_attempts=previous,hypothesis=c["hypothesis"],environment=c["env"],
             dataset_seed=c["train_ds"],training_seed=c["seed"],test_seed=c["ds"],evaluation_seed=c["evaluation"],
             checkpoint=sources["contrast"]["path"],trace_sha256=sha(file),
             starts=proof["starts"][:s.N],projected=proof["projected"][:s.N],verified=verification,windows=windows)
    metadata(r,c,lock,proof)
    return raw(r)


def records(folder=DEST):
    doc=read(folder/"manifest.json")
    lock=read(reg.PIN)
    groups=plan(lock)
    require(doc["lock"]==lock and doc["jobs"]==192 and set(doc["shards"])==set(groups),"Incomplete panel")
    parent=veto.eligible(folder.parent/"veto")
    require(ident(parent)==doc["parent_certificate"],"Wrong input certificate")
    traces,files=set(),set()
    subset_ids={}
    for tag,jobs in groups.items():
        digest=hashlib.sha256()
        with gzip.open(folder/(tag+".jsonl.gz"),"rb") as f:
            for c,line in zip(jobs,f,strict=True):
                digest.update(line)
                r=check.parse(line)
                key=veto.bkey(c)
                metadata(r,c,lock,parent["banks"][key])
                subset_ids.setdefault(key,r["metrics"]["input_id"])
                require(subset_ids[key]==r["metrics"]["input_id"] and r["trace_sha256"] not in files
                        and r["metrics"]["trace"] not in traces,"Repeated trace or unmatched start panel")
                traces.add(r["metrics"]["trace"])
                files.add(r["trace_sha256"])
                yield r
        require(doc["shards"][tag]==dict(jobs=len(jobs),sha256=digest.hexdigest()),"Changed margin ledger")
    require(len(subset_ids)==len(set(subset_ids.values()))==64,"Wrong number of distinct subsets")


def export(out,workers):
    lock=read(reg.PIN)
    groups=plan(lock)
    for jobs in groups.values():
        for c in jobs:
            folder=s.STUDY/"jobs"/c["experiment_id"]
            require((folder/"status.json").is_file() and not (folder/"active").exists(),"Open assignment")
            with (folder/"status.json").open(encoding="utf-8") as f:
                status=next((line.split('"')[3] for line in f if line.startswith('  "status":')),None)
            require(status=="complete","Incomplete cohort")
    proof=read(s.source.STUDY/"preflight.json")
    banks=reg.bank_proofs()
    require(banks==proof["banks"],"Missing parent bank")
    out.mkdir(exist_ok=False,parents=True)
    shards={}
    with ProcessPoolExecutor(workers) as pool:
        for k,jobs in groups.items():
            digest=hashlib.sha256()
            with open_gzip(out/(k+".jsonl.gz")) as f:
                for line in pool.map(extract,[(c,lock,banks[veto.bkey(c)]) for c in jobs]):
                    f.write(line)
                    digest.update(line)
            shards[k]=dict(jobs=len(jobs),sha256=digest.hexdigest())
            print("Verified",k,len(jobs),flush=True)
    doc=dict(jobs=192,lock=lock,parent_certificate=proof["sha256"],shards=shards)
    (out/"manifest.json").write_bytes(raw(doc))
    print("Verified all finite-action panels")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.verify:
        print("Verified jobs",sum(1 for _ in records(a.out)))
    else:
        export(a.out,a.workers)
