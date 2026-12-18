"""Independently retally the four signed tests using integer cost comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import check_wave10_phase_signs as audit
from pde_wm.wave10.public_arrays import unpack

require=audit.require
ANCHOR="f7034a25dc84d414f05d0bda9e8481f46028ce277c92b6737680f21e7911bc96"
PARENT="51c1ee8fd8d639811a785cd07732820a6ef0d2a87699f22d97af76c78496b0e0"
PUBLISHED="239bac68adcbfb5ca7ad10fdb415a57a4416437f"
SOURCES=("own","swap")
N,H=256,500
SEEDS={103271003+317*i:113473009+317*i for i in range(32)}
ARMS=("zero","own_plus","own_minus","swap_plus","swap_minus")


def qualifies(z,a,b):
    if not all(audit.number(y) and y>=0 for y in (z,a,b)) or z==0:
        return False
    # Clear the denominator of rho exactly. Handle the decimal 0.99 as 99/100.
    num,den=max(a,b).as_integer_ratio()
    zn,zd=z.as_integer_ratio()
    return 100*num*zd*(2**24-502)<99*zn*den*(2**24-3*502)


def failed(row,base):
    failure=[]
    for k in ("first_nonfinite","first_physical"):
        v=row[k]
        require(len(v)==N and all(type(t) is int and (t==-1 or 1<=t<=H) for t in v),"Bad alarm timestamp")
        failure.append(np.array(v)!=-1)
    require(np.array_equal(failure[0],np.asarray(row["first_module"])!=0) and
            Counter(audit.MODULE[k] for k in row["first_module"])==row["module_counts"],"Missing module evidence")
    node=row["by_horizon"]["500"]
    require(node["zero_cost"]==base and node["n"]==N and
            node["physical_failures"]==int(failure[1].sum()),"Mismatched cost or alarms")
    t=np.stack([audit.vector(node[k],k) for k in ("raw_cost","state_cost","action_cost")])
    valid=np.isfinite(t).all(0)
    require(not (t<0.).any() and np.allclose(t[0,valid],t[1,valid]+t[2,valid],
                                           rtol=1004.*2.**-24,atol=0.),"Bad cost split")
    return failure[0]|failure[1]|~valid


def counts(m):
    rows=m["rows"]
    require(set(rows)=={f"{r}_{k}" for r in (2,4) for k in ARMS},"Missing command branch")
    times=m["first_readout"]
    require(len(times)==N and all(type(t) is int and (t==-1 or 1<=t<=H) for t in times),"Missing readout alarm")
    source_alarm=np.asarray(times)!=-1
    valid={s:np.ones(N,bool) for s in SOURCES}
    alarms={s:np.zeros(N,bool) for s in SOURCES}
    for ref in (2,4):
        r={k:rows[f"{ref}_{k}"] for k in ARMS}
        z=r["zero"]
        base=z["by_horizon"]["500"]["raw_cost"]
        require((z["action_sha256"],z["effort_sha256"])==audit.zero_hashes() and
                z["by_horizon"]["500"]["action_cost"]==[0.]*N,"Nonzero untreated cost")
        flags={k:failed(row,base) for k,row in r.items()}
        missing=~(audit.vector(base,"zero")>0.)
        if ref==2:
            source_alarm|=flags["own_plus"]
        for k,row in r.items():
            for key in ("action_sha256","effort_sha256"):
                require(audit.sha(row[key]) and row[key]==rows["2_"+k][key],"Different replay histories")
        fee=r["own_plus"]["by_horizon"]["500"]["action_cost"]
        for s in SOURCES:
            p,b=r[s+"_plus"],r[s+"_minus"]
            require(p["effort_sha256"]==b["effort_sha256"],"Opposite command charges differ")
            p,b=[a["by_horizon"]["500"] for a in (p,b)]
            target=fee if s=="own" else fee[-1:]+fee[:-1]
            require(p["action_cost"]==b["action_cost"]==target,"Misaligned fee")
            valid[s]&=np.array([qualifies(*triple) for triple in zip(base,p["raw_cost"],b["raw_cost"],strict=True)])
            alarms[s]|=flags["zero"]|flags[s+"_plus"]|flags[s+"_minus"]|missing
    return {s:(int(valid[s].sum()),int((alarms[s]|source_alarm).sum())) for s in SOURCES}


def tails(win):
    require(type(win) is int and 0<=win<=32,"Wrong number of votes")
    terms=[(i,math.comb(32,i)) for i in range(win,33)]
    p=sum(v for i,v in terms)/2**32
    low,high=0.,1.
    if win:
        for _ in range(64):
            r=(low+high)/2
            z=math.fsum(v*r**i*(1.-r)**(32-i) for i,v in terms)
            if z<.0125:
                low=r
            else:
                high=r
    return dict(exact_p=p,bonferroni_p=min(1.,4*p),sensitivity_191=min(1.,191*p),
                lower_simultaneous=low,passes=int(4*p<=.05))


def check_files(folder):
    lock=audit.parse((folder.parent/"planning/signed_replay_lock.json").read_bytes())
    doc=audit.parse((folder/"manifest.json").read_bytes())
    require(lock["git_commit"]==PUBLISHED and doc["lock"]==lock and doc["jobs"]==lock["jobs"]==64
            and doc["input_certificate"]==ANCHOR,"Wrong signed replay lock")
    with gzip.open(folder/"preflight.json.gz","rb") as f:
        pre=audit.parse(f.read())
    require(pre.pop("sha256")==audit.ident(pre)==ANCHOR and pre["publication"]==lock
            and pre["parent"]==PARENT,"Changed eligibility")
    expected={(e,d) for d in SEEDS for e in ("turb","jets")}
    old={e:set(pre["earlier"][e]) for e in ("turb","jets")}
    require(len(old["turb"])==63280 and len(old["jets"])==56416 and len(pre["banks"])==64,
            "Wrong input population")
    config=hashlib.sha256()
    digest=hashlib.sha256()
    answers={}
    with gzip.open(folder/"records.jsonl.gz","rb") as f:
        for line in f:
            digest.update(line)
            record=unpack(audit.parse(line))
            c=record["configuration"]
            audit.check_attempts(record,c,lock)
            config.update(audit.canonical(c)+b"\n")
            e,d=c["env"],c["ds"]
            require((e,d) in expected and c["evaluation"]==SEEDS[d] and c["arms"]==list(ARMS) and
                    c["refine"]==[2,4] and c["checkpoint"]==audit.FROZEN[e] and c["n"]==N and c["horizon"]==H,
                    "Wrong block")
            expected.remove((e,d))
            m=record["metrics"]
            bank=pre["banks"][f"{e}_{d}"]
            require(m["bank"]==bank and bank["seed"]==SEEDS[d] and bank["input_id"]==audit.ident(bank["inputs"])
                    and len(set(bank["starts"]))==len(bank["starts"])==N and
                    not old[e].intersection(bank["starts"]),"Repeated or mismatched physical input")
            old[e].update(bank["starts"])
            audit.check_calibration(m["source"],e,0)
            audit.check_design(m["design"],e,0)
            proof=record["trace_validation"]
            require(proof["steps"]==10*N*H and proof["sign_pairs"]==proof["permuted_pairs"]==4*N*H
                    and proof["clock_pairs"]==5*N*H and audit.sha(proof["trace_sha256"]),"Incomplete trace evidence")
            for s,entry in counts(m).items():
                answers[e,s,d]=entry
    require(not expected and config.hexdigest()==lock["config_sha256"] and digest.hexdigest()==doc["sha256"],
            "Incomplete or altered published assignment")
    return answers


def run(folder):
    answers=check_files(folder)
    totals={(e,s):[0,0] for e in ("turb","jets") for s in SOURCES}
    for row in audit.read_table(folder/"events.csv",("environment","source","dataset","successes","failed","win")):
        k=row["environment"],row["source"]
        value=answers.pop((*k,int(row["dataset"])))
        win=int(value[0]>=13 and value[1]==0)
        require(int(row["n"])==N and int(row["horizon"])==H and value==(int(row["successes"]),int(row["failed"]))
                and int(row["win"])==win,"Changed block event")
        totals[k][0]+=win
        totals[k][1]+=int(value[1]>0)
    require(not answers,"Missing block event")
    passes=0
    for row in audit.read_table(folder/"sign_tests.csv",("environment","source","wins","n","passes")):
        w,bad=totals.pop((row["environment"],row["source"]))
        require(int(row["wins"])==w and int(row["n"])==32 and int(row["blocks_with_failure"])==bad,
                "Changed test denominator")
        for k,v in tails(w).items():
            require(math.isclose(v,float(row[k]),rel_tol=1.e-11,abs_tol=1.e-14),"Different exact inference")
        passes+=int(row["passes"])
    require(not totals,"Missing inference")
    return dict(blocks=64,assigned_tests=4,votes=128,passes=passes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_archive/signed_replay")
    print(json.dumps(run(p.parse_args().out)))
