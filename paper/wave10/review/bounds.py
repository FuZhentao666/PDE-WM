"""Optimistic finite-sample limits, separate from all registered estimates.

Usage: python -I bounds.py primary-audit.zip --out completion.csv
Only NumPy is required. No data are modified. Each start retains all its fits.
"""
import argparse
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path
import csv
import zipfile

import numpy as np

SCALE=10**12
ARMS=("contrast","state","direct","fir")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def minimum_edits(losses,weight):
    """Smallest number of whole groups that must become perfect to be strictly positive."""
    remaining=sum(losses)
    target=100*weight*SCALE
    if remaining<target:
        return 0
    for k,x in enumerate(sorted(losses,reverse=True),1):
        remaining-=x
        if remaining<target:
            return k
    raise ValueError("Empty population")


def endpoints(c,z):
    """100*cost/reference enclosed by integers at units of 1/SCALE, no float division."""
    if np.isnan(c) or not np.isfinite(z) or z==0:
        return 0,0
    a,b=float(c).as_integer_ratio()
    e,f=float(z).as_integer_ratio()
    num=100*SCALE*a*f
    den=b*e
    q,r=divmod(num,den)
    return q,q+int(r>0)


def summary(cost,zero):
    c=np.asarray(cost)
    z=np.asarray(zero)
    require(c.ndim==z.ndim==3 and z.shape==(c.shape[0],1,c.shape[2]) and
            c.dtype==z.dtype==np.float64 and min(c.shape)>0,"Incorrect panel or reference axes")
    require(all((np.isnan(v)|(np.isfinite(v)&(v>=0))).all() for v in (c,z)),"Invalid cost")
    z=np.broadcast_to(z,c.shape)
    missing=~np.isfinite(z)|~np.isfinite(c)|(z==0)
    d,t,n=c.shape
    m=c.size
    bounds=np.array([endpoints(x,y) for x,y in zip(c.flat,z.flat)],dtype=object).reshape(*c.shape,2)
    def limits(v):
        # Nonnegative loss is the distance from the best possible gain.
        # For a lower tail of gain, sort that loss in descending order within each fit.
        k,rem=divmod(n,10)
        tail=rounded=0
        for series in v.reshape(d*t,n):
            u=sorted(series,reverse=True)
            tail+=10*sum(u[:k])+rem*u[k]
            rounded+=sum(u[:(n+9)//10])
        groups=v.sum(axis=1)
        by_data=groups.sum(axis=1)
        return dict(mean=100-F(sum(v.flat),SCALE*m),
                    best_block=100-F(min(by_data),SCALE*t*n),
                    cvar10=100-F(tail,SCALE*m),
                    worst10=100-F(rounded,SCALE*d*t*((n+9)//10)),
                    starts_to_positive=minimum_edits(groups.ravel(),m),
                    groups_to_positive=minimum_edits(by_data,m))
    # Floors on losses give upper bounds on the supremum of gains.
    high,low=(limits(bounds[...,j]) for j in range(2))
    result=dict(cells=m,starts=d*n,groups=d,training_labels=t,group_size=n,
                missing=int(missing.sum()),ordinary_mean_available=int(not missing.any()),
                adverse_at_least=int(((c>z)&~missing).sum()))
    for k in ("mean","best_block","cvar10","worst10"):
        x,y=low[k],high[k]
        require(x<=y<=100 and y-x<=F(1,SCALE),"Wrong enclosure")
        # Bounds are decimal strings rounded toward the exterior.
        for suffix,num in (("lo",int(x*SCALE//1)),("hi",-int((-y)*SCALE//1))):
            result[k+"_sup_"+suffix]=("-" if num<0 else "")+f"{abs(num)//SCALE}.{abs(num)%SCALE:012d}"
    for k in ("starts_to_positive","groups_to_positive"):
        require(high[k]==low[k],"Increase SCALE to decide exact replacement count")
        result[k]=high[k]
    return result


def compute(data):
    rows=[]
    for split in ("cross","block"):
        for task in ("ks","jets","turb"):
            z=data[f"{split}_{task}_zero"][...,0]
            for name in ARMS:
                c=data[f"{split}_{task}_{name}"][...,0]
                expected=(5,1 if name=="fir" else 8,256) if split=="cross" else (32,1,256)
                require(c.shape==expected,"Incomplete assigned population")
                rows.append(dict(split=split,env=task,arm=name,**summary(c,z)))
    return rows


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as dst:
        w=csv.DictWriter(dst,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    with zipfile.ZipFile(args.packet) as z:
        raw=z.read("outcomes.npz")
        meta=json.loads(z.read("inventory.json"))
    require(hashlib.sha256(raw).hexdigest()==meta["sha256"]["outcomes.npz"],"Damaged packet")
    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
        rows=compute(a)
    if args.out:
        if args.out.exists():
            p.error("Choose an unused output path")
        write(args.out,rows)
    for row in rows:
        if row["env"]=="turb":
            print(row["split"],row["arm"],"missing",row["missing"],
                  "supremum at most",row["mean_sup_hi"],"starts needed",
                  row["starts_to_positive"],"of",row["starts"])


if __name__=="__main__":
    main()
