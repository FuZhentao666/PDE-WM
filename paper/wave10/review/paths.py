"""Recalculate matched withdrawal, forcing and signed replay results from endpoint records."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import numpy as np

TASKS=("ks","jets","turb")
CUTS=(0,10,20,50,100,200,250,500)
HORIZONS=(20,50,100,200,500)
CELLS=("stationary","amplitude","phase","joint")
RULES=("zero","contrast","state","direct","fir","load_filter")
SIGNS=("zero","own_plus","own_minus","swap_plus","swap_minus")
B=20000
SEED=20261217


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def gain(z,c):
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.where(np.isfinite(z)&(z>0)&np.isfinite(c),100.*((z-c)/z),np.nan)


@lru_cache(maxsize=1)
def indices():
    return np.random.default_rng(SEED).integers(32,size=(B,32))


def effect(key,x):
    """An interval for the average block mean. Undefined if even one start is missing."""
    v=np.asarray(x,dtype=float)
    require(v.ndim==2 and v.shape[0]==32 and v.shape[1]>0,"Expected all 32 blocks for "+key)
    invalid=~np.isfinite(v)
    item=dict(endpoint=key,mean=None,ci_low=None,ci_high=None,invalid=int(invalid.sum()),
              missing=int(invalid.any(axis=1).sum()),wins=None,adjusted=None)
    if not invalid.any():
        m=v.mean(axis=1)
        lo,hi=np.quantile(m[indices()].mean(axis=1),[.025,.975])
        item.update(mean=float(m.mean()),ci_low=float(lo),ci_high=float(hi))
    return item


def vote(key,passed,family):
    passed=np.asarray(passed)
    require(passed.shape==(32,) and passed.dtype.kind=="b","Require 32 block votes")
    count=int(passed.sum())
    p=sum(math.comb(32,k) for k in range(count,33))/2**32
    return dict(endpoint=key,mean=None,ci_low=None,ci_high=None,invalid=None,missing=None,
                wins=count,adjusted=min(1.,family*p))


def withdrawal(data,env):
    prefix="cut_"+env+"_"
    cuts={k:np.asarray(data[prefix+str(k)],float) for k in CUTS}
    require(all(z.shape==(32,256,4) for z in cuts.values()),"Incomplete withdrawal paths")
    # Columns are cost at 50, cost at 500, first alarm (501 if absent), and
    # the sum of local savings since the previous right endpoint.
    z0,z=cuts[0][...,0],cuts[0][...,1]
    basebad=(cuts[0][...,2]<=500)|~np.isfinite(z)|(z<=0)
    require(np.all(cuts[0][...,3]==0),"Zero prefix has nonzero immediate savings")
    gains,bad={},{}
    for k in CUTS:
        row=cuts[k]
        require(np.isin(row[...,2],np.arange(1,502)).all(),"Unknown alarm time")
        if k>=50:
            require(np.array_equal(row[...,0],cuts[500][...,0],equal_nan=True),"Changed prefix cost")
        gains[k]=gain(z,row[...,1])
        bad[k]=basebad|(row[...,2]<=500)|(cuts[500][...,2]<=k)|~np.isfinite(gains[k])
    local=sum(cuts[k][...,3] for k in CUTS)
    early=gain(z0,cuts[50][...,0])
    longer=gains[250]-gains[50]
    with np.errstate(invalid="ignore",divide="ignore"):
        middle=100*sum(cuts[k][...,3] for k in (100,200,250))/z
    valid=~(bad[500]|~np.isfinite(local)).any(1)
    majority=((local>0)&(gains[500]<0)).sum(1)>128
    yield vote(prefix+"majority",valid&majority,53)
    valid=~(bad[50]|~np.isfinite(early)).any(1)
    yield vote(prefix+"early",valid&(early.mean(1)>0)&(gains[50].mean(1)<0),53)
    valid=~(bad[50]|bad[250]|~np.isfinite(middle)|~np.isfinite(longer)).any(1)
    yield vote(prefix+"middle",valid&(middle.mean(1)>0)&(longer.mean(1)<0),53)
    for start,stop in ((0,500),(50,250)):
        now=sum(cuts[k][...,3] for k in CUTS if start<k<=stop)
        total=cuts[start][...,1]-cuts[stop][...,1]
        for label,values in (("immediate",now),("total",total),("downstream",total-now)):
            with np.errstate(invalid="ignore",divide="ignore"):
                v=np.where((z>0)&np.isfinite(z),100*values/z,np.nan)
            yield effect(f"{prefix}{start}_{stop}_{label}",v)


def readout(data,name):
    a=np.asarray(data[name],float)
    require(a.shape==(32,256,8) and (np.isnan(a[...,:5])|(a[...,:5]>=0)).all(),
            "Invalid endpoint data "+name)
    flags=a[...,5:]
    require(np.all(np.isin(flags,np.r_[-1,1:501])),"Invalid first-alarm period")
    return a[...,:5],(flags>0).any(2)


def persistence(data,clock):
    prefix=f"phase_{clock}_"
    for arm in RULES[1:]:
        gains={}
        for cell in CELLS:
            z,b0=readout(data,prefix+cell+"_zero")
            c,b=readout(data,prefix+cell+"_"+arm)
            start=f"{prefix}{cell}_{arm}_"
            g=gain(z,c)
            if clock>1:
                require(not (b|b0).any() and np.isfinite(g).all(),"New refined alarm")
            gains[cell]=g[...,4]
            for j,h in enumerate(HORIZONS):
                yield effect(start+str(h),g[...,j])
            yield effect(start+"adverse",(g[...,4]<0)|~np.isfinite(g[...,4]))
            yield effect(start+"bad_reference",~np.isfinite(z[...,4])|(z[...,4]<=0))
            yield effect(start+"bad_controller",~np.isfinite(c[...,4]))
        yield effect(prefix+arm+"_phase_effect",gains["phase"]-gains["stationary"])


def above_margin(proposed,zero):
    """Compare exact binary inputs with the 500-term conservative threshold."""
    a,b=np.broadcast_arrays(np.asarray(proposed,float),np.asarray(zero,float))
    require(np.isfinite([a,b]).all() and (a>=0).all() and (b>0).all(),"Invalid signed cost")
    h=502
    left=100*(2**24-h)
    right=99*(2**24-3*h)
    # Use integer ratios throughout, including near the strict boundary.
    def better(x,y):
        xn,xd=float(x).as_integer_ratio()
        yn,yd=float(y).as_integer_ratio()
        return left*xn*yd < right*yn*xd
    return np.fromiter((better(x,y) for x,y in zip(a.flat,b.flat)),bool,count=a.size).reshape(a.shape)


def signed(data,env,source):
    prefix="sign_"+env+"_"
    tag=prefix+source+"_"
    hit=[]
    clean=np.ones(32,bool)
    for clock in (2,4):
        z,b0=readout(data,prefix+str(clock)+"_zero")
        p,bp=readout(data,prefix+str(clock)+"_"+source+"_plus")
        n,bn=readout(data,prefix+str(clock)+"_"+source+"_minus")
        require(np.isfinite([z,p,n]).all() and (z>0).all(),"Missing signed score")
        clean &= ~(b0|bp|bn).any(1)
        for sign,c in (("plus",p),("minus",n)):
            yield effect(f"{tag}{clock}_{sign}",gain(z[...,4],c[...,4]))
        # Inflate the proposal and deflate zero by (h+2)/(2**24-2*(h+2)).
        ok=above_margin(np.maximum(p[...,4],n[...,4]),z[...,4])
        hit.append(ok)
        yield effect(tag+("half" if clock==2 else "quarter"),ok)
    both=hit[0]&hit[1]
    yield effect(tag+"intersection",both)
    yield vote(tag+"blocks",clean&(both.sum(1)>=13),4)


def compute(data):
    expected={f"cut_{e}_{k}" for e in TASKS for k in CUTS}
    expected.update(f"phase_{i}_{j}_{a}" for i in (1,2,4) for j in CELLS for a in RULES)
    expected.update(f"sign_{e}_{i}_{a}" for e in TASKS[1:] for i in (2,4) for a in SIGNS)
    require(set(data)==expected and len(data)==len(expected),"Incomplete or duplicated input")
    rows=[]
    for e in TASKS:
        rows.extend(withdrawal(data,e))
    for i in (1,2,4):
        rows.extend(persistence(data,i))
    for e in TASKS[1:]:
        for source in ("own","swap"):
            rows.extend(signed(data,e,source))
    return rows


def check(rows,ref):
    require(len(rows)==len({r["endpoint"] for r in ref})==len(ref),"Incomplete reference")
    for a,b in zip(rows,ref,strict=True):
        require(set(a)==set(b) and a["endpoint"]==b["endpoint"],"Wrong ordering or columns")
        for k,v in a.items():
            if v is None:
                ok=b[k] in (None,"")
            elif isinstance(v,float):
                ok=b[k] not in (None,"") and math.isclose(v,float(b[k]),rel_tol=2.e-8,
                                                       abs_tol=1.e-16 if k=="adjusted" else 1.e-10)
            else:
                ok=str(v)==str(b[k])
            require(ok,f"Mismatch at {a['endpoint']} {k} ({v}, {b[k]})")


def save(dest,rows):
    with dest.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(folder):
    info=json.loads((folder/"checks.json").read_bytes())
    for name in ("paths.npz","published.csv"):
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==info[name],"Changed "+name)
    with np.load(folder/"paths.npz",allow_pickle=False) as data:
        rows=compute(data)
    with (folder/"published.csv").open(encoding="utf8",newline="") as f:
        check(rows,list(csv.DictReader(f)))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("recomputed"))
    args=p.parse_args()
    rows=audit(Path(__file__).resolve().parent)
    args.out.mkdir(exist_ok=True,parents=True)
    save(args.out/"paths.csv",rows)
    print("Verified",len(rows),"rows in paths.csv.")
    for r in rows:
        if r["wins"] is not None:
            print(r["endpoint"],r["wins"],"/ 32")
