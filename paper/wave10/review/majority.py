"""Post hoc sensitivity of the registered majority event to subset size and margins.

python -I majority.py paths-audit.zip [--out unused-folder]
Requires NumPy. Subsets are drawn within the recorded blocks, without replacement.
"""
import argparse
import csv
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np

CUTS=(0,10,20,50,100,200,250,500)
ENVS=("ks","jets","turb")
LOCAL=(0,5,10,15,20,25,50,100)   # hundredths of a percentage point
LOSS=(0,1,5,10,20,40)            # percentage points


def require(ok,why):
    if not ok:
        raise ValueError(why)


@lru_cache(maxsize=None)
def favorable(n,reversed_count,bad,m):
    """Return exact number of valid strict-majority subsets, and all subsets."""
    require(1<=m<=n and min(reversed_count,bad)>=0 and reversed_count+bad<=n,"Invalid counts")
    other=n-reversed_count-bad
    lo,hi=max(1+m//2,m-other),min(m,reversed_count)
    return (sum(comb(reversed_count,j)*comb(other,m-j) for j in range(lo,hi+1)),comb(n,m))


def events(data,env):
    cuts=[np.asarray(data[f"cut_{env}_{k}"]) for k in CUTS]
    require(all(c.shape==(32,256,4) and c.dtype==np.dtype("<f8") for c in cuts),"Missing path")
    for c in cuts:
        require(np.isin(c[...,2],np.arange(1,502)).all(),"Unrecognized alarm time")
    require((cuts[0][...,3]==0).all(),"Wrong untreated prefix")
    baseline,chosen=cuts[0][...,1],cuts[-1][...,1]
    local=sum(c[...,3] for c in cuts)
    valid=((cuts[0][...,2]>500)&(cuts[-1][...,2]>500)&(baseline>0)&
           np.isfinite(baseline)&np.isfinite(chosen)&np.isfinite(local))
    # An invalid path cannot contribute to a favorable subset. It stays
    # in the denominator and prevents every subset containing it from winning.
    with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
        valid&=np.isfinite(100*(baseline-chosen)/baseline)
    event=valid&(local>0)&(chosen>baseline)
    require((chosen[valid]>=0).all(),"Negative cost")
    return valid,event,local,chosen,baseline


def probabilities(valid,events,env):
    b,n=valid.shape
    require(events.shape==valid.shape and not (events&~valid).any(),"Alarmed success")
    blocks=[dict(env=env,block=i,n=n,bad=int((~v).sum()),events=int(x.sum()))
            for i,(v,x) in enumerate(zip(valid,events))]
    results=[]
    for m in range(1,n+1):
        votes=[favorable(n,q["events"],q["bad"],m)[0] for q in blocks]
        d=comb(n,m)
        good=sum(votes)
        require(0<=good<=b*d,"Wrong count of subsets")
        # Keep exact integers as text fields, including the denominator
        # before cancellation, so m=n recovers the registered frequency.
        results.append(dict(env=env,m=m,favorable=str(good),subsets=str(b*d),
                            probability=float(Fraction(good,b*d)),
                            minimum_block=float(Fraction(min(votes),d)),
                            maximum_block=float(Fraction(max(votes),d))))
    return blocks,results


def grid(valid,event,local,chosen,baseline,env):
    counts=np.zeros((len(LOCAL),len(LOSS)),dtype=int)
    # Compare the stored binary64 sums exactly against each decimal cut.
    # Do not condition the assigned denominator on successful simulation.
    for s,x,z in zip(local[valid],chosen[valid],baseline[valid]):
        sn,sd=float(s).as_integer_ratio()
        xn,xd=float(x).as_integer_ratio()
        zn,zd=float(z).as_integer_ratio()
        i=sum(10000*sn*zd>h*zn*sd for h in LOCAL)
        j=sum(100*xn*zd>(100+h)*zn*xd for h in LOSS)
        counts[:i,:j]+=1
    require(counts[0,0]==int(event.sum()),"Inconsistent strict signs")
    return [dict(env=env,local_pp=i/100,loss_pp=j,events=int(row[c]),n=valid.size,
                 failed=int((~valid).sum())) for i,row in zip(LOCAL,counts) for c,j in enumerate(LOSS)]


def compute(data):
    blocks,probabilities_by_size,thresholds=[],[],[]
    for env in ENVS:
        v,e,s,x,z=events(data,env)
        counts,p=probabilities(v,e,env)
        blocks.extend(counts)
        probabilities_by_size.extend(p)
        thresholds.extend(grid(v,e,s,x,z,env))
    return dict(majority_blocks=blocks,majority_size=probabilities_by_size,majority_margins=thresholds)


def write(folder,products):
    for name,records in products.items():
        with (folder/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    with ZipFile(a.packet) as z:
        info=json.loads(z.read("checks.json"))
        raw=z.read("paths.npz")
        require(sha256(raw).hexdigest()==info["paths.npz"],"Changed path packet")
    with np.load(BytesIO(raw),allow_pickle=False) as records:
        products=compute(records)
    if a.out:
        a.out.mkdir(parents=True,exist_ok=False)
        write(a.out,products)
    for env in ENVS:
        prob=[r for r in products["majority_size"] if r["env"]==env]
        worst=min(prob,key=lambda r:Fraction(int(r["favorable"]),int(r["subsets"])))
        print(env,"single",prob[0]["favorable"],"of",prob[0]["subsets"],
              "minimum",worst["probability"],"at",worst["m"],"full",prob[-1]["favorable"])
