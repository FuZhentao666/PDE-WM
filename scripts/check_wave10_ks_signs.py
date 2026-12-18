"""Independent recount of KS decisions, including ties, alarm vetoes and raw cost decoding.

Only the standard library is needed. Does not import the simulator, the public
array reader, the study plan, the summary code or any of their dependencies.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import struct

DEFAULT = Path(__file__).resolve().parents[1]/"results/wave10_archive/ks_blocks"
REV = "f5b89644d59c02c0e9dd9a086603e469496ad0d0"
SOURCE = "50165b280647c0317320d523f70082160f61fbde357f0cdb66d6f501ee729d36"
ASSIGNMENT = "517b38f3658c1ef662dd6bc27d26f3e74a3218bb927ffa2646447879d8179881"
PROTOCOL = "6859ccf5158b26fd9bcacc6dfa93ed4b544b318d1449cd9d7bbd6c4cee3fe6a7"
PAIRS = {871211+151*j:1701+2*j for j in range(32)}
MODELS = ("linear","free","ph","gru")
LOSSES = ("contrast","state")
PHASES = ("draw","prepare","train","teach","observer","fir","derivative","feedback","eval")
N = 256


def check(cond,reason):
    if not cond:
        raise ValueError(reason)


def decoder(row):
    """Reassemble single-precision values directly from four byte planes."""
    if "trajectory_storage" in row:
        v = row["trajectory_storage"]
        data = base64.b64decode(v["bytes"],validate=True)
        n = v["n"]
        check(len(data)==4*n and v["format"]=="f32le-shuffle-v1","Unknown trajectory storage")
    def unpack(x):
        if isinstance(x,list):
            check(len(x)==N,"Missing observations")
            return x
        check(isinstance(x,int) and 0<=x<=n-N,"Bad cost pointer")
        result = bytearray(4*N)
        for j in range(4):
            result[j::4] = data[j*n+x:j*n+x+N]
        return [v if math.isfinite(v) else None for v in struct.unpack("<256f",result)]
    return unpack


def valid(x):
    return x is not None and math.isfinite(x)


def avg(x):
    return math.fsum(x)/len(x) if all(map(valid,x)) else None


def subtract(a,b):
    return a-b if valid(a) and valid(b) else None


def attributes(m,get,reference,pid):
    h = m["by_horizon"]["500"]
    u,c = get(h["zero_cost"]),get(h["raw_cost"])
    check(reference==u and pid==m["pair_id"] and h["n"]==len(c)==N,"Cost or pairing changed")
    gain = [100.*((z-x)/z) if valid(z) and z>0 and valid(x) else None for x,z in zip(c,u)]
    alarms = {i for i,g in enumerate(gain) if not valid(g)}
    for k in ("first_physical","first_nonfinite","first_latent","first_filter","first_observer"):
        if m.get(k) is not None:
            check(len(m[k])==N and all(x==-1 or 1<=x<=500 for x in m[k]),"Unknown alarm")
            alarms.update(i for i,x in enumerate(m[k]) if x!=-1)
    return gain,alarms


def verify_block(d,records):
    arms,errors,gradient = {},{},{}
    reference,pid,truth = None,None,None
    for r in records:
        t,m = r["configuration"],r["metrics"]
        if t["phase"]=="derivative":
            truth = r["mixed"]["physical_gradient"]
        if t["phase"]=="feedback":
            get = decoder(r)
            zero = m["rows"]["zero"]
            pid = zero["pair_id"]
            reference = get(zero["by_horizon"]["500"]["raw_cost"])
            arms["zero"] = attributes(zero,get,reference,pid)
            arms["fir"] = attributes(m["rows"]["fir_extended_0.5_history"],get,reference,pid)
        if t["phase"]!="eval":
            continue
        arm = tuple(t["arm"])
        check(arm not in arms and t["ds"]==d and t["label"]==PAIRS[d] and t["n"]==N and
              t["horizon"]==500 and m["evaluation_seed"]==740000+d,"Changed fit")
        arms[arm] = attributes(m,decoder(r),reference,pid)
        check(len(m["first_rel_l2"])==len(m["path_rel_l2"])==N,"Lost errors")
        errors[arm] = avg(m["first_rel_l2"]),avg(m["path_rel_l2"])
        if arm[0]=="linear" and arm[2]=="whole":
            check(len(truth)==len(r["gradient"])==N,"Unpaired gradients")
            squares = []
            for g,v in zip(r["gradient"],truth):
                check(len(g)==len(v)==48,"Gradient width")
                squares.append(math.fsum((a-b)**2 for a,b in zip(g,v)) if all(map(valid,g+v)) else None)
            gradient[arm] = avg(squares)
    check(len(arms)==80 and len(gradient)==4,"Missing KS arms")
    return recount(arms,errors,gradient)


def recount(arms,errors,gradient):
    votes = {}
    def gap(a,b):
        return avg([subtract(x,y) for x,y in zip(arms[a][0],arms[b][0],strict=True)])
    def add(key,used,*margins):
        bad = set(arms["zero"][1])
        for name in used:
            bad.update(arms[name][1])
        good = all(map(valid,margins))
        check(key not in votes,"Repeated event")
        votes[key] = (len(bad),int(good),int(good and not bad and all(x>0 for x in margins)),margins)
    def contraction(initial,other):
        return subtract(initial,abs(other) if valid(other) else None)
    for model,loss in product(MODELS,LOSSES):
        w,c = [(model,loss,role,-4,-4) for role in ("whole","carry")]
        for a in (c,(model,loss,"zero",-4,-4)):
            changes = [subtract(x,y) for x,y in zip(errors[a],errors[w])]
            add(("reversal",model,loss,a[2]),[a,w],gap(a,w),*changes)
        w2,c2 = [(model,loss,role,-3,-3) for role in ("whole","carry")]
        add(("refit",model,loss,"joint"),[c,w,c2,w2],
            gap(c,w),contraction(gap(c,w),gap(c2,w2)),gap(w2,w))
        if model=="linear":
            y = (model,loss,"carry",-3,-4)
            add(("planning",model,loss,"only"),[c,w,y,w2],gap(c,w),contraction(gap(c,w),gap(y,w2)),
                subtract(gradient[w],gradient[w2]))
    for loss,role in product(LOSSES,("carry","oracle")):
        models = [(m,loss,role,-4,-4) for m in MODELS]
        add(("fir","all",loss,role),["fir",*models],*(gap("fir",m) for m in models))
    old = ("linear","kf","adaptive",-4,-4)
    for q,kind in ((-4,"only"),(1,"joint")):
        new = ("linear","kf","adaptive",1,q)
        add(("recursive","linear","kf",kind),[new,old],gap(new,"zero"),gap(new,old))
    check(len(votes)==32,"Incomplete directions")
    return votes


def files(folder):
    meta = json.loads((folder/"manifest.json").read_bytes())
    pub = meta["publication"]
    check(meta["jobs"]==pub["jobs"]==3296 and pub["config_sha256"]==ASSIGNMENT and
          pub["protocol_sha256"]==PROTOCOL and pub["git_commit"]==REV and pub["source_sha256"]==SOURCE
          and set(meta["shards"])=={f"d{d}" for d in PAIRS},"Unknown KS registration")
    schedule = defaultdict(list)
    for d,t in PAIRS.items():
        h = hashlib.sha256()
        batch = []
        with gzip.open(folder/f"d{d}.jsonl.gz","rb") as f:
            for line in f:
                h.update(line)
                r = json.loads(line)
                c = r["configuration"]
                check(c["ds"]==d and c["label"]==t and r["git_commit"]==REV and r["source_sha256"]==SOURCE
                      and c["preregistration"]==PROTOCOL and r["experiment_id"]==c["experiment_id"] and
                      r["status"]=="complete" and r["exit_code"]==0 and not r["failure_reason"],"Unmatched job")
                schedule[c["phase"]].append(c)
                batch.append(r)
        check(meta["shards"][f"d{d}"]==dict(jobs=len(batch),sha256=h.hexdigest()) and len(batch)==103,
              "Bad block digest")
        yield d,verify_block(d,batch)
    digest = hashlib.sha256()
    for phase in PHASES:
        for spec in schedule[phase]:
            digest.update(json.dumps(spec,sort_keys=True,separators=(",",":")).encode()+b"\n")
    check(digest.hexdigest()==ASSIGNMENT and set(schedule)==set(PHASES),"Changed assignments")


def near(a,b):
    return math.isclose(float(a),float(b),abs_tol=1.e-12,rel_tol=1.e-11)


def tables(folder,blocks):
    votes = {(d,key):v for d,events in blocks for key,v in events.items()}
    total = len(votes)
    check(total==1024,"Unexpected direction count")
    wins,alarms = Counter(),Counter()
    tag = lambda r:tuple(r[k] for k in ("event","model","observer","variant"))
    with (folder/"events.csv").open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            d,k = int(r["dataset"]),tag(r)
            check((d,k) in votes and PAIRS[d]==int(r["label"]),"Missing block or duplicate vote")
            count,ok,win,margins = votes.pop((d,k))
            check((count,ok,win)==tuple(int(r[key]) for key in ("alarms","finite","win")),
                  "Event disagrees with trajectories")
            for j in range(4):
                margin = margins[j] if j<len(margins) else None
                x = r[f"margin{j+1}"]
                check((margin is None and x=="") or (margin is not None and near(margin,x)),"Event margin")
            wins[k] += win
            alarms[k] += int(count>0)
    check(not votes and len(wins)==32,"Incomplete ballot")
    passed,retained = 0,0
    with (folder/"sign_tests.csv").open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            k = tag(r)
            check(k in wins,"Duplicate or unexpected test")
            w = wins.pop(k)
            check(w==int(r["wins"]) and int(r["blocks"])==32 and int(r["alarmed_blocks"])==alarms[k],
                  "Published count mismatch")
            mass = sum(math.comb(32,j) for j in range(33-w))
            p = mass/(2**32)
            check(float(r["raw_p"])==p,"Raw probability")
            for family,adjusted,limit,decision in ((32,"adjusted","simultaneous_lower","passes"),
                                                   (187,"pooled","pooled_lower","passes_pooled")):
                ok = int(mass*20*family<=2**32)
                bound = float(r[limit])
                check(float(r[adjusted])==min(1.,family*p) and ok==int(r[decision]) and
                      0<=bound<=1 and ok==(bound>.5),"Incorrect exact tail or decision")
                area = math.fsum(math.comb(32,j)*bound**j*(1-bound)**(32-j) for j in range(w,33))
                check((w==0 and bound==0) or (w>0 and abs(area-.05/family)<1.e-14),"Incorrect limit")
            passed += int(r["passes"])
            retained += int(r["passes_pooled"])
    check(not wins,"Unreported events")
    return dict(events=total,tests=32,passed=passed,retained=retained)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEFAULT)
    args = p.parse_args()
    print(tables(args.out,files(args.out)))
