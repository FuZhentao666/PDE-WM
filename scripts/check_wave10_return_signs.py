#!/usr/bin/env python3
"""Independently rebuild the 16 return-path tests from path costs and censoring.

The reader uses only the standard library. It has its own float decoder,
condition definitions, sample grid and exact null tail. The confidence
bound is checked by substitution in the binomial CDF. Simulation and
analysis modules are deliberately never imported.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"results/wave10_archive/return"
GIT = "9b488ea1d0d63212d2957af8394243f862f8ccf3"
PROTOCOL = "d0500fad67c1a8802832e0a6f60b8e68975c923da7778efe20661ebcc323fc8c"
PREFLIGHT = "51c1ee8fd8d639811a785cd07732820a6ef0d2a87699f22d97af76c78496b0e0"
ENV = {"turb":(.0025,40),"jets":(.01,5)}
DRAWS = {511013+137*i:(601+2*i,83102801+211*i,93112901+211*i) for i in range(32)}
STAGES = {"stress":2,"refine":4,"utility":2}
EVENTS = ("crossed_feedback","leading_direction","boundary_gap","positive_w90",
          "beats_fixed_w","beats_supervised","beats_learned_load","beats_field")
LOAD = {f"{i}_{g}" for i in "GL" for g in (50,100,150)}
FIELD = {f"{i}_{v}_{g}" for i in "CF" for v in ("history","forcing_span") for g in (25,50)}
FIXED = ("base","constant14","onehalf")
COMPARATORS = ({"W_"+g for g in FIXED},{"E_"+g for g in (*FIXED,"g90")},LOAD,FIELD)
STRESS = {"zero"} | {f"{i}_{s}" for i in "WE" for s in (
    "g80","g101","g105","g120","low_out_high_return","high_out_low_return","lead","perp")}
UTILITY = {"zero"} | LOAD | FIELD | {f"{i}_{s}" for i in "WE" for s in (
    *FIXED,"g80","g90","high_out_low_return")}


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    d=dict(pairs)
    need(len(d)==len(pairs),"Duplicate JSON key")
    return d


def parse(raw):
    def fail(token):
        raise ValueError("Invalid JSON number "+token)
    return json.loads(raw,object_pairs_hook=unique,parse_constant=fail)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def ledger(path):
    return parse(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def unpack(info):
    need(info["format"]=="f32le-shuffle-v1","Unknown storage")
    n=info["n"]
    b=base64.b64decode(info["bytes"],validate=True)
    need(len(b)==4*n and n>0,"Invalid byte count")
    buf=bytearray(4*n)
    for i in range(4):
        buf[i::4]=b[n*i:n*(i+1)]
    return struct.unpack("<"+str(n)+"f",buf)


def vector(data,n,x):
    if type(x) is int:
        need(0<=x<=len(data)-n,"Index outside payload")
        values=data[x:x+n]
    else:
        need(type(x) is list and len(x)==n,"Incomplete vector")
        values=x
    return tuple(None if v is None or not math.isfinite(v) else v for v in values)


def dates(n,r,k,earliest=1):
    times=r[k]
    need(len(times)==n and all(type(t) is int and (t==-1 or earliest<=t<=500) for t in times),
         "Invalid event times for "+k)
    return times


def mean(x):
    return None if None in x else math.fsum(x)/len(x)


@dataclass(frozen=True)
class Reading:
    gain: tuple
    alerts: int
    growth: int
    before: int
    ordinary: int

    @property
    def clean(self):
        return self.alerts==0

    @property
    def improves(self):
        return self.clean and None not in self.gain and math.fsum(self.gain)>0


def read_arm(name,row,z,data,proof):
    n=len(z)
    end=row["by_horizon"]["500"]
    need(n==end["n"]==row["n"] and row["horizon"]==500,"Wrong sample")
    raw,reference,field,effort=(vector(data,n,end[k]) for k in
                               ("raw_cost","zero_cost","state_cost","action_cost"))
    need(reference==z,"Panel denominator changed")
    g=tuple(None if x is None or b is None or b<=0 else (b-x)*100/b for x,b in zip(raw,z))
    alarm=[dates(n,row,k) for k in ("first_nonfinite","first_latent","first_readout","first_physical")]
    excess=dates(n,row,"first_excess")
    need(excess==proof["first_excess"],"Finite-increment witness mismatch")
    diagnostics=[vector(data,n,row["norm_by_start"])]
    if name[0] in "WE":
        held=dates(n,row,"first_lock",4)
        diagnostics.extend(vector(data,n,row[k]) for k in ("leading_abs","leading_rms","leading_mean"))
    else:
        held=[-1]*n
    terminal=[g,field,effort,*diagnostics]
    bad={i for i in range(n) if any(y[i] is None for y in terminal) or any(t[i]>0 for t in alarm)}
    outside={i for i,t in enumerate(excess) if t>0}
    return Reading(g,len(bad|outside),len(outside),sum(0<held[i]<excess[i] for i in outside),len(bad))


def decide(v):
    """Use integer counts to check all strict inequalities, including 5%."""
    outcomes=[True]*8
    for stage in ("stress","refine"):
        q=v[stage]
        if not q["zero"].clean:
            outcomes[:3]=[False]*3
        n=len(q["zero"].gain)
        for letter in "WE":
            a={k[2:]:x for k,x in q.items() if k.startswith(letter+"_")}
            if (not a["g80"].improves or not a["high_out_low_return"].improves or
                min(a["g120"].growth,a["low_out_high_return"].growth)*2<=n):
                outcomes[0]=False
            if not a["lead"].improves or a["perp"].growth*2<=n:
                outcomes[1]=False
            if 20*a["g101"].alerts>=n or 2*a["g120"].before<=n:
                outcomes[2]=False
    u=v["utility"]
    main=u["W_g90"]
    outcomes[3]=u["zero"].clean and main.improves
    for i,others in enumerate(COMPARATORS,4):
        outcomes[i]=outcomes[3] and all(
            u[k].clean and math.fsum(x-y for x,y in zip(main.gain,u[k].gain,strict=True))>0
            for k in others)
    return tuple(int(x) for x in outcomes)


def match_number(actual,want):
    if want is None:
        need(actual=="","A missing unconditional mean was replaced")
    else:
        need(actual!="" and math.isclose(float(actual),want,abs_tol=1.e-11,rel_tol=1.e-12),
             f"Estimate differs {actual} vs {want}")


def threshold(wins):
    p=Fraction(sum(math.comb(32,i) for i in range(wins,33)),2**32)
    return p,int(16*p<=Fraction(1,20)),int(101*p<=Fraction(1,20))


def check_tests(root,votes):
    observed=table(root/"events.csv")
    need(len(observed)==len(votes)==64,"Incomplete vote table")
    todo=votes.copy()
    for row in observed:
        expected=todo.pop((row["env"],int(row["train_ds"])))
        need(tuple(int(row[e]) for e in EVENTS)==expected,"A block event differs")
    tests=table(root/"tests.csv")
    todo={(e,i) for e in ENV for i in range(8)}
    for row in tests:
        e=row["env"]
        i=int(row["index"])-1
        todo.remove((e,i))
        n=sum(v[i] for (env,_),v in votes.items() if env==e)
        p,local,pooled=threshold(n)
        need((row["event"],int(row["n"]),int(row["wins"]),int(row["reject"]),int(row["pooled_reject"]))==
             (EVENTS[i],32,n,local,pooled),"Wrong count or threshold")
        for k,m in (("p",1),("adjusted",16),("pooled_adjusted",101)):
            match_number(row[k],min(1.,float(m*p)))
        x=float(row["simultaneous_lower"])
        if n==0:
            need(x==0.,"Wrong zero-win bound")
        else:
            tail=math.fsum(math.comb(32,k)*x**k*(1-x)**(32-k) for k in range(n,33))
            need(0<x<1 and abs(tail-1/320)<1.e-12,"Incorrect lower bound")
    need(not todo,"Missing test")


def read_all(root,pilot):
    meta=ledger(root/"manifest.json")
    pin=meta["publication"]
    need(pin["git_commit"]==GIT and pin["protocol_sha256"]==PROTOCOL and
         pin==ledger(ROOT/"results/wave10_archive/planning/return_lock.json"),"Changed source lock")
    banks={}
    if not pilot:
        need(meta["status"]=="complete" and meta["jobs"]==392 and meta["certificate"]==PREFLIGHT,
             "Incomplete evidence")
        with gzip.open(root/"preflight.json.gz","rb") as f:
            cert=parse(f.read())
        expected=cert.pop("sha256")
        need(expected==PREFLIGHT==digest(cert),"Changed input certificate")
        banks=cert["banks"]
        for e,size in (("jets",48224),("turb",55088)):
            taken=set(cert["earlier"][e])
            need(len(taken)==size,"Missing earlier samples")
            for _,ds,noise in DRAWS.values():
                b=banks[f"{e}_{ds}"]
                starts=set(b["starts"])
                need(len(starts)==len(b["starts"])==256 and not (starts&taken) and b["seed"]==noise,
                     "Duplicate starts or wrong noise")
                taken.update(starts)
    seen=set()
    expected={"pilot.jsonl.gz"} if pilot else {"calibration.jsonl.gz"}|{f"{e}_{j}.jsonl.gz" for e in ENV for j in range(4)}
    for file in sorted(expected):
        h=hashlib.sha256()
        n=0
        with gzip.open(root/file,"rb") as f:
            for line in f:
                n+=1
                h.update(line)
                r=parse(line)
                c=r["configuration"]
                prefix=f"return_{c['split']}_{c['stage']}_{c['env']}_{c['train_ds']}_"
                code=prefix+digest({k:v for k,v in c.items() if k!="experiment_id"})[:16]
                need(code not in seen and r["experiment_id"]==code==c["experiment_id"] and
                     r["status"]=="complete" and r["exit_code"]==0 and not r["failure_reason"],"Invalid job")
                seen.add(code)
                need(c["split"]==("pilot" if pilot else "independent"),"Selection changed")
                if not pilot:
                    need(c["preregistration"]==PROTOCOL and r["git_commit"]==GIT and
                         r["source_sha256"]==pin["source_sha256"],"Wrong production source")
                    if c["stage"] in STAGES:
                        b=banks[f"{c['env']}_{c['ds']}"]
                        need(r["metrics"]["starts"]==b["starts"] and r["metrics"]["inputs"]==b["inputs"] and
                             r["metrics"]["evaluation_seed"]==b["seed"],"Incorrect paired test bank")
                yield r
        need(meta["files"][file]==dict(uncompressed_sha256=h.hexdigest(),rows=n),"Shard count or hash error")
    need(len(seen)==(8 if pilot else 384),"Missing jobs")


def audit(root,pilot=False):
    by_block={}
    for row in table(root/"by_block.csv"):
        if row["h"]!="500":
            continue
        idx=(row["env"],int(row["train_ds"]),row["stage"],row["arm"])
        need(idx not in by_block,"Duplicate summary")
        by_block[idx]=row
    published_pilot=ledger(root/"manifest.json")["status"]=="pilot"
    compare=published_pilot==pilot
    draws={42:(101,42,740042)} if pilot else DRAWS
    n=16 if pilot else 256
    assigned={(env,d) for env in ENV for d in draws}
    interventions=defaultdict(dict)
    fits={}
    trained={}
    reads=0
    for r in read_all(root,pilot):
        c,m=r["configuration"],r["metrics"]
        env,d,stage=c["env"],c["train_ds"],c["stage"]
        b=(env,d)
        need(b in assigned and c["sensors"]=="cosine_grid","Unexpected bank or locations")
        label,ds,noise=draws[d]
        if stage=="train":
            obj=(c["objective"],c["coverage"])
            idx=(b,obj)
            need(not pilot and obj in {("contrast","extended"),("direct","forcing")} and
                 c["seed"]==m["seed"]==label and idx not in trained and m["updates"]==800,"Incorrect refit")
            trained[idx]=m
            continue
        if stage=="fit":
            need(b not in fits and c["seed"]==42 and m["id"]==digest({k:v for k,v in m.items() if k!="id"}),
                 "Changed coefficient fit")
            fits[b]=m
            continue
        need(c["seed"]==label and c["ds"]==ds and c["evaluation"]==noise and c["refine"]==STAGES[stage] and
             c["n"]==n and c["horizon"]==500 and stage not in interventions[b],"Changed intervention")
        need(m["fit"]==fits[b],"Mismatched training product")
        arms=UTILITY if stage=="utility" else STRESS
        if stage=="utility" and not pilot:
            for tag,obj in (("C",("contrast","extended")),("G",("direct","forcing"))):
                info=trained[b,obj]
                need(m["learned"][tag]==info["state_id"] and info["stream_id"]==m["fit"]["stream"],
                     "Unpaired causal heads")
            for tag in "FL":
                need(m["learned"][tag]==m["fit"]["baselines"][tag]["id"],"Unpaired FIR")
        need(set(c["arms"])==arms==set(m["rows"]) and len(c["arms"])==len(arms),"Missing comparator")
        dt,count=ENV[env]
        common=m["common"]
        need(common["dt"]==dt/STAGES[stage] and common["substeps"]==count*STAGES[stage] and
             common["period"]==dt*count and common["input_id"]==digest(m["inputs"]),"Incorrect time or forcing")
        data=unpack(r["trajectory_storage"])
        z=vector(data,n,m["rows"]["zero"]["by_horizon"]["500"]["raw_cost"])
        evidence={}
        for arm,row in m["rows"].items():
            need(row["pair_id"]==digest(common),"Mismatched policy and untreated paths")
            proof=r["trace_validation"]["arms"][arm]
            a=read_arm(arm,row,z,data,proof)
            evidence[arm]=a
            reads+=n
            if compare:
                s=by_block.pop((env,d,stage,arm))
                match_number(s["gain"],mean(a.gain))
                for key,v in (("ordinary",a.ordinary),("excess",a.growth),("any_event",a.alerts),
                              ("held_before_excess",a.before)):
                    match_number(s[key],v/n)
        interventions[b][stage]=evidence
    need(set(interventions)==set(fits)==assigned and len(trained)==(0 if pilot else 128) and
         all(set(v)==set(STAGES) for v in interventions.values()),"Changed assigned set")
    need(not compare or not by_block,"Surplus summaries")
    votes={b:decide(v) for b,v in interventions.items()}
    if not pilot:
        check_tests(root,votes)
    return dict(assigned_blocks=len(votes),path_arms=reads,h500_summaries=61*len(votes) if compare else 0,
                tests=0 if pilot else 16,decisions=0 if pilot else 8*len(votes))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ARCHIVE)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    print(audit(args.out,args.pilot))
