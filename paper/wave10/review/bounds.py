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


def paired(left,right,zero,prefix,failed,position):
    """Range of C-minus-other gain if one failed cost can be any value >= its prefix.

    All finite H500 entries are fixed. When the failed path is zero, the
    *same* unknown cost appears in both gains. Referring to zero with
    right=None encodes an identically zero gain for each positive reference.
    """
    c=np.asarray(left,float)
    z=np.broadcast_to(np.asarray(zero,float),c.shape)
    j=None if right is None else np.broadcast_to(np.asarray(right,float),c.shape)
    require(c.ndim==3 and all(0<=i<n for i,n in zip(position,c.shape,strict=True)),
            "Wrong coordinates")
    require(failed in ("zero","contrast") and np.isfinite(prefix) and prefix>0,
            "Need a positive observed prefix")
    require(np.all(np.isnan(c)|(np.isfinite(c)&(c>=0))) and
            np.all(np.isnan(z)|(np.isfinite(z)&(z>0))) and
            (j is None or (np.isfinite(j)&(j>=0)).all()),"Invalid cost")
    miss=np.isnan(c)|np.isnan(z)
    require(miss.sum()==1 and miss[position] and (np.isnan(c[position])==(failed=="contrast"))
            and (np.isnan(z[position])==(failed=="zero")),"Expected one missing endpoint")
    def totals(v):
        return tuple(map(sum,zip(*(endpoints(x,y) for x,y in zip(v[~miss],z[~miss])))))
    require(c.size>1,"Need a nonempty finite panel")
    # The reference-minus-C loss ratio is the paired gain difference.
    ref=totals(j) if j is not None else (100*SCALE*(c.size-1),)*2
    controlled=totals(c)
    a=F(ref[0]-controlled[1],SCALE)
    b=F(ref[1]-controlled[0],SCALE)
    p=F(float(prefix))
    if failed=="contrast":
        t=F(float(z[position]))
        best=100*((t if j is None else F(float(j[position])))-p)/t
        worst=None
    else:
        f=F(float(c[position]))
        if j is None:
            worst,best=100*(1-f/p),F(100)
        else:
            # A common denominator can vary from its positive floor to infinity.
            value=100*(F(float(j[position]))-f)/p
            worst,best=min(value,F(0)),max(value,F(0))
    def decimal(x,lower):
        y=x*SCALE/c.size
        n=int(y//1 if lower else -((-y)//1))
        return ("-" if n<0 else "")+f"{abs(n)//SCALE}.{abs(n)%SCALE:012d}"
    result={"cells":c.size,"unbounded_below":int(worst is None)}
    for key,value in (("inf",worst),("sup",best)):
        result[key+"_lo"]="" if value is None else decimal(a+value,True)
        result[key+"_hi"]="" if value is None else decimal(b+value,False)
    return result


def differences(data,prefixes):
    result=[]
    for key,arm in (("cross","contrast"),("block","zero")):
        items=[r for r in prefixes if r["split"]==key]
        require(len(prefixes)==2 and len(items)==1,"Missing or repeated prefix")
        info=items[0]
        require(info["arm"]==arm and int(info["horizon"])==200 and info["env"]=="turb",
                "Wrong prefix")
        idx=tuple(int(info[k]) for k in ("group_index","fit_index","start_index"))
        c=data[key+"_turb_contrast"][...,0]
        z=data[key+"_turb_zero"][...,0]
        for name in ("zero","state","direct","fir"):
            j=None if name=="zero" else data[key+"_turb_"+name][...,0]
            row=paired(c,j,z,float(info["cost"]),arm,idx)
            result.append(dict(split=key,env="turb",arm="contrast",other=name,**row))
    return result


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as dst:
        w=csv.DictWriter(dst,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--prefixes",type=Path)
    p.add_argument("--paired-out",type=Path)
    args=p.parse_args()
    if args.paired_out and (not args.prefixes or args.paired_out.exists() or args.paired_out==args.out):
        p.error("Need observed prefixes and a separate unused output path")
    with zipfile.ZipFile(args.packet) as z:
        raw=z.read("outcomes.npz")
        meta=json.loads(z.read("inventory.json"))
    require(hashlib.sha256(raw).hexdigest()==meta["sha256"]["outcomes.npz"],"Damaged packet")
    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
        rows=compute(a)
        if args.prefixes:
            with args.prefixes.open(encoding="utf8",newline="") as f:
                extra=differences(a,list(csv.DictReader(f)))
            if args.paired_out:
                write(args.paired_out,extra)
            for r in extra:
                print(r["split"],"C versus",r["other"],r["inf_lo"] or "-infinity",r["sup_hi"])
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
