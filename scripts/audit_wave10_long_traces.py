"""Additional post-simulation checks. Never changes a registered endpoint.

The extraction path refuses to read any protected outcome until every
assigned main and replication task reports completion. The small artifact
stores the first finite excess event per start and links to the raw costs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import summarize_wave10_replication as replication
from scripts.export_wave10_phase import read,raw,open_gzip,require
from pde_wm import wave10_enstrophy as law
from pde_wm.wave10 import internal_study as plan
from pde_wm.wave10.bank import case,energy,effort
from pde_wm.wave10.common import ROOT as WORK,environment,ident,load,tensor_id,hashes
from pde_wm.wave10.records import read_records,same,cost
from pde_wm.wave10.public_arrays import gains
from pde_wm.wave10.telemetry import signed_first,CHECKS
from pde_wm.wave10.study import write_csv

PINS=ROOT/"results/wave10_archive/planning/source_lock.json"
OUT=ROOT/"results/wave10_archive/integration"
ELIGIBLE=("panel","switch","eval")
TARGET={"jets":(4831,1692416),"turb":(4831,1692416),"ks":(5047,717312)}


def jobs():
    return [c for p in plan.ALL_PHASES for c in plan.recipes(p)]


def keep(c):
    return c["kind"] in ELIGIBLE and c.get("horizon")==500


def closed(items):
    """Status-only gate for the entire protected registry."""
    require(len(items)==25707 and len({c["experiment_id"] for c in items})==25707,
            "Unknown assignment")
    for c in items:
        folder=WORK/"jobs"/c["experiment_id"]
        path=folder/"status.json"
        require(path.is_file() and not (folder/"active").exists(),"Unfinished study")
        with path.open(encoding="utf-8") as f:
            label=next((v for v in f if v.startswith('  "status":')),None)
        require(label is not None and label.split('"')[3]=="complete","Keep outcomes sealed")


@lru_cache(maxsize=64)
def system(env,d,schedule,cohort,refine,intensity,n,offset,mask,noise):
    b=case(env,d,schedule,cohort,refine,intensity,n,500,mask,noise,offset)
    if env=="ks":
        cap=None
    else:
        pde=environment(b["meta"],refine)
        require((b["forcing"][:,:,2].abs()<=law.MAX_LOAD).all(),"Forcing outside eligibility")
        cap=law.bound(pde)["step"]
    return dict(cap=cap,initial=energy(b["initial"]).numpy(),initial_sha=tensor_id(b["initial"]),
                zero=b["zero"].contiguous(),input_id=b["input_id"],pair_id=b["pair_id"],dt=b["dt"],
                substeps=b["substeps"],eval_seed=b["eval_seed"])


def context(c):
    return system(c["env"],c["ds"],c["schedule"],c.get("cohort","dev"),c.get("refine",1),
                  c.get("intensity",1.),c["n"],c.get("offset",0),c.get("mask","all"),c.get("noise_std"))


def names(c):
    if c["kind"]=="panel":
        return ["zero",*["_".join(map(str,v)) for v in c["arms"]]]
    if c["kind"]=="switch":
        return list(map(str,c["cuts"]))
    return ["single"]


def metrics(c,m):
    return m["rows"] if c["kind"]!="eval" else {"single":m}


def endpoint(v):
    y=v.numpy()
    return np.where(np.isfinite(y),y,np.nan)


def inspect(t,m,b,z,action_hash=True):
    """Independently add each stage in order, then check all five endpoints."""
    n,h=t["field"].shape
    require(h==500 and len(b["initial"])==n==m["n"] and m["input_id"]==b["input_id"] and
            (m["pde_dt"],m["pde_substeps"],m["evaluation_seed"])==(b["dt"],b["substeps"],b["eval_seed"]),
            "Wrong time, test input, seed or count")
    a=t["action"]
    if action_hash:
        require(m["action_sha256"]==tensor_id(a),"Changed actions")
    device_fee=effort(a.reshape(n*h,-1)).view(n,h)
    require(torch.allclose(device_fee,t["effort"],atol=1.e-8,rtol=2.e-6,equal_nan=True),
            "Action expense inconsistent with the recorded command")
    field=t["field"].numpy()
    with np.errstate(invalid="ignore",over="ignore"):
        stage=field+t["effort"].numpy()
        total=stage.cumsum(1,dtype=np.float32)
        untreated=z.numpy().cumsum(1,dtype=np.float32)
    require(same(t["cost"].numpy(),stage) and same(t["cumulative"].numpy(),total),
            "Incorrect per-period or accumulated charge")
    if "state_energy" in t:
        require(same(t["state_energy"].numpy(),np.column_stack((b["initial"],field[:,:-1]))),
                "Pre-action timestamps inconsistent")
    for attr,label in (("physical_flag","first_physical"),("module","first_nonfinite"),("latent_flag","first_latent")):
        if m.get(label) is None:
            require(attr=="latent_flag","Missing alarm history")
            continue
        require(signed_first(t[attr]!=0).tolist()==m[label],"Incorrect alarm time")
    code=t["module"]
    times=signed_first(code!=0)
    require(code[torch.arange(n),(times-1).clamp_min(0)].tolist()==m["first_module"],
            "Earliest module differs")
    require(set(m["by_horizon"])==set(map(str,CHECKS)),"Missing horizon")
    for at in CHECKS:
        t0=m["by_horizon"][str(at)]
        for k,v in (("raw_cost",total[:,at-1]),("zero_cost",untreated[:,at-1])):
            require(same(cost(t0[k]),np.where(np.isfinite(v),v,np.nan)),"Numerator or denominator differs")
        require(gains(t0)==t0["gain"],"Gain differs from stored charges")
        for k,u in (("state_cost","field"),("action_cost","effort")):
            require(same(cost(t0[k]),endpoint(t[u][:,:at].sum(1))),"Component sum differs")
    result=dict(pair_id=m["pair_id"],id=tensor_id(a),n=n,
                ledger=ident({k:m[k] for k in ("by_horizon","first_physical","first_nonfinite","first_latent","first_module")}),
                per_step=ident(hashes({k:t[k] for k in ("field","effort","cumulative","action","physical_flag","module")})))
    if b["cap"] is not None:
        report=law.check(field,b["initial"],b["cap"])
        first=report["first"]
        result.update(excess=first.tolist(),finite=int(report["checked"].sum()),
                      repeated=int(report["count"].sum()))
    else:
        result.update(excess=None,finite=None,repeated=None)
    return result


def inspect_job(c,m,d):
    b=context(c)
    kind=c["kind"]
    file="trace" if kind=="eval" else kind
    p=load(d/(file+".pt"))
    t=p["trace"]
    keys=names(c)
    rows=metrics(c,m)
    require(list(rows)==keys and len(set(keys))==len(keys),"Unregistered order")
    n=c["n"]
    require(t["field"].shape==(len(rows)*n,500) and m["input_id"]==b["input_id"],
            "Unexpected history dimensions")
    if kind=="panel":
        require(p["labels"]==keys,"Incorrect stored arm labels")
    elif kind=="switch":
        require(p["cuts"]==c["cuts"],"Wrong withdrawal cohort")
    if kind=="eval":
        require((c.get("sensors","default")!="default" or p["pair_id"]==b["pair_id"]) and
                p["input_id"]==b["input_id"] and
                p["offset"]==c.get("offset",0),"Different CPU evaluation conditions")
        zero=b["zero"]
    else:
        zero=t["field"][:n]
        require(tensor_id(zero)==m["zero_id"] and not t["action"][:n].count_nonzero(),"Wrong untreated arm")
    proof={}
    for i,(key,row) in enumerate(rows.items()):
        require(row["pair_id"]==p["pair_id"],"Different trace and cost pairing")
        data={k:v[n*i:n*(i+1)] for k,v in t.items()}
        proof[key]=inspect(data,row,b,zero,kind!="switch")
    if kind=="switch":
        require(proof["500"]["id"]==m["source_actions"],"Mismatched withdrawal source")
        actions=t["action"][-n:]
        for i,cut in enumerate(c["cuts"]):
            part=t["action"][i*n:(i+1)*n]
            require(same(part[:,:cut].numpy(),actions[:,:cut].numpy()) and
                    not part[:,cut:].count_nonzero(),"Incorrect dose or withdrawal time")
    return dict(experiment_id=c["experiment_id"],initial=b["initial_sha"],cap=b["cap"],proof=proof)


def one(arg):
    c,pins=arg
    torch.set_num_threads(1)
    folder=WORK/"jobs"/c["experiment_id"]
    r=read(folder/"status.json")
    require(c==r["configuration"] and r["status"]=="complete" and
            all(r[k]==pins[k] for k in ("git_commit","source_sha256")),"Wrong protected execution")
    d=folder/Path(r["artifact_path"]).name
    result=inspect_job(c,r["metrics"],d)
    return raw(result)


def export(out,items,pins,workers):
    require(pins["protocol_sha256"]==plan.LOCK and pins["config_sha256"]==plan.config_digest() and plan.sealed(),
            "Publication differs")
    closed(items)
    out.mkdir(exist_ok=True,parents=True)
    live=[c for c in items if keep(c)]
    h=hashlib.sha256()
    with ProcessPoolExecutor(max_workers=workers) as pool,open_gzip(out/"witnesses.jsonl.gz") as f:
        for j,line in enumerate(pool.map(one,[(c,pins) for c in live],chunksize=8)):
            h.update(line)
            f.write(line)
            if not j%500:
                print(j,flush=True)
    (out/"manifest.json").write_text(json.dumps(dict(source=pins,jobs=len(live),sha256=h.hexdigest()),indent=2)+"\n",
                                     encoding="utf-8")


def load_proof(out,pin):
    doc=read(out/"manifest.json")
    require(doc["source"]==pin and doc["jobs"]==14709,"Incomplete trace audit")
    witness={}
    h=hashlib.sha256()
    with gzip.open(out/"witnesses.jsonl.gz","rb") as f:
        for line in f:
            h.update(line)
            r=json.loads(line)
            require(r["experiment_id"] not in witness,"Repeated job")
            witness[r["experiment_id"]]=r
    require(h.hexdigest()==doc["sha256"] and len(witness)==doc["jobs"],"Trace ledger hash mismatch")
    return witness


def earlier(a,b):
    a,b=(np.asarray(x,dtype=int) for x in (a,b))
    require(a.shape==b.shape and ((b==-1)|((b>=1)&(b<=500))).all(),"Invalid chronology")
    return np.where(a<0,b,np.where(b<0,a,np.minimum(a,b))).tolist()


def event_risk(m,growth):
    end=m["by_horizon"]["500"]
    bad=~np.isfinite(cost(end["gain"]))
    numerical=np.asarray(m["first_nonfinite"])>0
    physical=np.asarray(m["first_physical"])>0
    ordinary=bad|numerical|physical
    if m["first_latent"] is not None:
        ordinary|=np.asarray(m["first_latent"])>0
    outside=np.zeros(m["n"],bool) if growth is None else (np.array(growth)>0)
    return np.array([m["n"],bad.sum(),numerical.sum(),physical.sum(),ordinary.sum(),
                     outside.sum(),(outside&~ordinary).sum(),(outside|ordinary).sum()],dtype=np.int64)


def summarize(out,results,pin):
    """Describe added alarms without discarding records or revising the original classifier."""
    evidence=load_proof(out,pin)
    expected={c["experiment_id"]:c for c in jobs() if keep(c)}
    require(set(expected)==set(evidence),"Different assignment and evidence")
    manifest=read(results/"wave10_manifest.json")
    stems=[Path(k).name.split(".")[0] for k in manifest["files"]
           if Path(k).name.startswith(("confirm_","replica_"))]
    counts=defaultdict(lambda:np.zeros(2,dtype=int))
    summary=defaultdict(lambda:np.zeros(8,dtype=np.int64))
    batches=defaultdict(list)
    limits=read(results/"wave10_archive/failure/growth_bounds.json")
    initial={}
    links={}
    finite=0
    for r in read_records(results,stems):
        c=r["configuration"]
        if not keep(c):
            continue
        key=c["experiment_id"]
        proof=evidence.pop(key)
        require(c==expected[key] and all(r[k]==pin[k] for k in ("git_commit","source_sha256")),
                "Changed primary registration")
        e=c["env"]
        phase=c["preregistration"]["phase"]
        if e!="ks":
            require(abs(proof["cap"]-limits[e]["step"])<1.e-6,"Incorrect forcing bound")
        else:
            require(proof["cap"] is None,"KS has no vorticity witness")
        counts[e][0]+=1
        idx=(e,c["ds"],c.get("offset",0),c["n"])
        require(initial.setdefault(idx,proof["initial"])==proof["initial"],"Initial states differ")
        rows=metrics(c,r["metrics"])
        require(set(rows)==set(proof["proof"])==set(names(c)),"Missing intervention")
        for name,m in rows.items():
            y=proof["proof"][name]
            if c["kind"]!="switch":
                require(y["id"]==m["action_sha256"],"Changed control sequence")
            elif name=="500":
                require(y["id"]==r["metrics"]["source_actions"],"Changed original treatment")
            require(y["n"]==c["n"] and y["pair_id"]==m["pair_id"] and
                    y["ledger"]==ident({k:m[k] for k in ("by_horizon","first_physical","first_nonfinite","first_latent","first_module")}),
                    "Unlinked scores")
            flags=y["excess"]
            if e!="ks":
                require(len(flags)==m["n"] and 0<=y["finite"]<=500*m["n"],"Missing exposure")
                finite+=y["finite"]
                stamp=(e,c["ds"],m["pair_id"],name,y["id"],y["per_step"])
                require(links.setdefault(stamp,flags)==flags,"Repeated identical trajectory differs")
            else:
                require(flags is None,"Unknown growth witness")
            counts[e][1]+=m["n"]
            tag=name if name!="single" else "_".join(str(c[u]) for u in
                    ("method","mode","policy","scale","objective","coverage") if u in c)
            group=(phase,e,c["schedule"],c.get("sensors","default"),c.get("refine",1),
                   c.get("intensity",1.),c.get("device","cpu"),tag)
            summary[group]+=event_risk(m,flags)
            if phase.startswith("replica_"):
                m["growth_sensitivity"]=flags
        if phase.startswith("replica_"):
            batches[e,c["ds"]].append(r)
    require(not evidence and {e:tuple(v.tolist()) for e,v in counts.items()}==TARGET,"Wrong coverage")
    table=[]
    for key,x in sorted(summary.items()):
        row=dict(zip(("phase","env","schedule","array","refine","intensity","device","arm"),key))
        row.update(dict(zip(("n","invalid","numerical","physical","ordinary","excess","additional","union"),x.tolist())))
        if row["env"]=="ks":
            row["excess"]=row["additional"]=None
        table.append(row)
    votes=[]
    for e in ("turb","jets"):
        for d,t in plan.replication.BLOCKS:
            selected,lag=replication.register(e,batches[e,d])
            panels=replication.outcome(selected,lag,d)
            ordinary=replication.criteria(e,panels,selected,lag)
            flagged={k:dict(v,first_physical=earlier(v["first_physical"],v["growth_sensitivity"]))
                     for k,v in selected.items()}
            sensitive=replication.criteria(e,panels,flagged,lag)
            for a,b in zip(ordinary,sensitive,strict=True):
                require(a["win"]>=b["win"] and (a["left"],a["right"])==(b["left"],b["right"]),
                        "A stricter event rule cannot add wins")
                votes.append(dict(env=e,ds=d,training=t,left=a["left"],right=a["right"],win=a["win"],
                                  expanded=b["win"],failed=a["failed_starts"],expanded_failed=b["failed_starts"]))
    sensitivity=[]
    for e in ("turb","jets"):
        for i,j in plan.replication.endpoints(e):
            trial=[r for r in votes if (r["env"],r["left"],r["right"])==(e,i,j)]
            require(len(trial)==32,"Missing replication")
            sensitivity.append(dict(env=e,left=i,right=j,original=sum(x["win"] for x in trial),
                                    expanded=sum(x["expanded"] for x in trial),n=32))
    write_csv(out/"exposure.csv",table)
    write_csv(out/"replication_sensitivity.csv",sensitivity)
    write_csv(out/"events.csv",votes)
    print("periods",sum(v[1] for v in TARGET.values())*500,"planar finite",finite,
          "additional flags incl repeated controls",sum(int(q["additional"] or 0) for q in table),
          "changes in votes",sum(a["original"]-a["expanded"] for a in sensitivity))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--extract",action="store_true")
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    a=p.parse_args()
    torch.set_num_threads(1)
    pin=read(PINS)
    if a.extract:
        export(a.out,jobs(),pin,a.workers)
    else:
        summarize(a.out,a.results,pin)
