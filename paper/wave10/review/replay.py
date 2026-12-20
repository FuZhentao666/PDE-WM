"""Recalculate fixed-command and live-feedback diagnostics from ordered costs."""
from __future__ import annotations

import argparse
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

TASKS=("ks","jets","turb")
CONTROLLERS=("zero","contrast","state","direct","fir")
RUNS=("accelerator","fixed","online")
PREFIX=(20,50,100,200,500)
FEATURES=("cost","gain_pct","adverse","physical","invalid_cost")
FLAGS=("physical","invalid_cost")
DATA=(310017,310019,310031,310043,310049)
TRAIN=(211,223,227,229,233,239,241,251)
SUMMARY=("endpoints","discordance","differences","transitions")
ROWS=(450,720,1500,1560)
FILES=("charges.npz",*(k+".csv" for k in SUMMARY))
SEED=20261217
B=20000


def need(test,message):
    if not test:
        raise ValueError(message)


def size(arm):
    return 1 if arm in ("zero","fir") else 8


def validate(a,primary,arm):
    """Use primary endpoints and their first physical alarms as external constraints."""
    shape=(5,size(arm),256)
    need(a.shape==(3,*shape,6) and primary.shape==(*shape,4) and
         primary.dtype==a.dtype==np.float64,"Wrong input format")
    need(np.array_equal(a[0,...,4:],primary[...,:2],equal_nan=True),"Mismatch with primary endpoints")
    if arm=="zero":
        need(np.array_equal(a[1],a[2],equal_nan=True),"Host untreated paths differ")
    cost,time=a[...,:5],a[...,5]
    need(np.all(np.isnan(cost)|((cost>=0)&np.isfinite(cost))) and
         np.isin(time,[-1,*range(1,501)]).all(),"Unrecognized cost or first alarm")
    missing=np.isnan(cost)
    ordered=np.where(missing,np.inf,cost)
    need(np.all(ordered[...,1:]>=ordered[...,:-1]),"Cumulative cost declined or recovered after invalidity")
    alarm=((time[...,None]>0)&(time[...,None]<=np.array(PREFIX)))
    need(not np.any(missing&~alarm),"Invalid outcome before the plant flag")
    return cost,alarm


def levels(cost,flag,z):
    with np.errstate(divide="ignore",invalid="ignore"):
        pct=np.where((z>0)&np.isfinite(z),100.*(z-cost)/z,np.nan)
    need(not np.isinf(pct).any(),"Gain overflow")
    return dict(cost=cost,gain_pct=pct,adverse=~np.isfinite(pct)|(pct<0),
                physical=flag,invalid_cost=np.isnan(cost))


def bootstrap(x,draws=B):
    """Form joint dataset and path counts per draw, then contract against crossed fit counts."""
    d,t,n,m=x.shape
    result=np.full((2,m),np.nan)
    keep=np.isfinite(x).all(axis=(0,1,2))
    same=np.logical_and(keep,np.all(x==x[0,0,0],axis=(0,1,2)))
    result[:,same]=x[0,0,0,same]
    active=keep&~same
    if not active.any():
        return result
    cols=int(active.sum())
    data=x[...,active].transpose(0,2,1,3).reshape(d*n,t*cols)
    rng=[np.random.default_rng(v) for v in np.random.SeedSequence(SEED).spawn(3)]
    values=np.empty((draws,cols))
    for j in range(0,draws,384):
        count=min(384,draws-j)
        groups=rng[0].integers(d,size=(count,d))
        labels=rng[1].integers(t,size=(count,t))
        starts=rng[2].integers(n,size=(count,d,n))
        # Repeated dataset occurrences have independent nested start draws.
        # They enter the same row of weights when they hit the same start.
        location=n*(groups+d*np.arange(count)[:,None])
        bins=starts+location[...,None]
        path_weight=np.bincount(bins.ravel(),minlength=count*d*n).reshape(count,d*n)
        by_fit=(path_weight.astype(float)@data).reshape(count,t,cols)
        selected=np.take_along_axis(by_fit,labels[...,None],axis=1)
        values[j:j+count]=selected.sum(axis=1)/(d*n*t)
    result[:,active]=np.quantile(values,[.025,.975],axis=0)
    return result


def avg(x):
    return float(x.mean()) if np.isfinite(x).all() else None


def linked(runs):
    """At each start take the union over controlled policies and training labels within a platform."""
    need(set(runs)==set(CONTROLLERS),"Missing policy")
    return {k:np.concatenate([runs[a][k] for a in CONTROLLERS[1:]],axis=2).any(2,keepdims=True)
            for k in FLAGS}


def flag_rows(tag,x):
    for f in FLAGS:
        for i,h in enumerate(PREFIX):
            new=x[f][2,...,i]
            for j in (0,1):
                old=x[f][j,...,i]
                # Code 1 is an online event only and 2 a reference event only.
                b=np.bincount((2*old+new).ravel(),minlength=4)
                yield dict(**tag,reference=RUNS[j],horizon=h,event=f,paths=new.size,both=int(b[3]),
                           reference_only=int(b[2]),online_only=int(b[1]),neither=int(b[0]))


def effect_rows(tag,x,draws):
    tags=[(j,name,i) for j in (0,1) for name in FEATURES for i in range(len(PREFIX))]
    matrix=np.stack([x[name][2,...,i].astype(float)-x[name][j,...,i] for j,name,i in tags],axis=-1)
    limits=bootstrap(matrix,draws)
    for k,(ref,key,i) in enumerate(tags):
        delta=matrix[...,k]
        undefined=int(np.isnan(delta).sum())
        low,high=limits[:,k] if not undefined else (None,None)
        yield dict(**tag,reference=RUNS[ref],horizon=PREFIX[i],metric=key,paths=delta.size,
                   undefined=undefined,delta=avg(delta),low=low,high=high)


def endpoints(tag,x):
    for i,h in enumerate(PREFIX):
        for j,mode in enumerate(RUNS):
            v={k:q[j,...,i] for k,q in x.items()}
            yield dict(**tag,mode=mode,horizon=h,paths=v["cost"].size,
                       **{k:avg(a) for k,a in v.items()},
                       **{k+"_count":int(v[k].sum()) for k in FEATURES[2:]},
                       undefined_gain=int(np.isnan(v["gain_pct"]).sum()))


def transition_rows(env,arm,cost,flag,zero):
    """Independently classify the two CPU histories by comparing raw charges at H500."""
    base=zero[1,...,-1]
    need(np.array_equal(base,zero[2,...,-1],equal_nan=True),"Different host baselines")
    x=cost[1:,...,-1]
    known=np.isfinite(x)&np.isfinite(base)&(base>0)
    label=np.where(known,(x>base).astype(int),2)
    names=("ok","loss","undefined")
    alarm=2*flag[1,...,-1]+flag[2,...,-1]
    code=9*alarm+3*label[0]+label[1]
    fits={"zero":(0,),"fir":(42,)}.get(arm,TRAIN)
    for i,d in enumerate(DATA):
        for j,t in enumerate(fits):
            table=np.bincount(code[i,j],minlength=36).reshape(4,3,3)
            for h,counts in enumerate(table):
                yield dict(environment=env,arm=arm,dataset=d,training_label=t,
                           fixed_alarm=h//2,online_alarm=h%2,paths=int(counts.sum()),
                           **{f"{a}_to_{b}":int(counts[l,r]) for l,a in enumerate(names)
                              for r,b in enumerate(names)})


def analyze(archive,primary,draws=B):
    result={k:[] for k in SUMMARY}
    matched=0
    for e in TASKS:
        full={}
        for a in CONTROLLERS:
            key=e+"_"+a
            cost,flag=validate(archive[key],primary["cross_"+key],a)
            matched+=cost[0,...,-1].size
            if a=="zero":
                zero=cost
            full[a]=levels(cost,flag,zero)
            result["transitions"].extend(transition_rows(e,a,cost,flag,zero))
        for part in ("all","pilot"):
            group=full if part=="all" else {a:{k:v[:,:1,:1] for k,v in x.items()} for a,x in full.items()}
            for a,x in group.items():
                keys=dict(environment=e,arm=a,scope=part)
                result["endpoints"].extend(endpoints(keys,x))
                result["differences"].extend(effect_rows(keys,x,draws))
                result["discordance"].extend(flag_rows(keys,x))
            union=dict(environment=e,arm="any_control",scope=part)
            result["discordance"].extend(flag_rows(union,linked(group)))
    need(matched==99840 and tuple(len(result[k]) for k in SUMMARY)==ROWS,"Incomplete replay")
    return result


def compare(table,rows,reference):
    keys=["environment","arm","scope","horizon"]
    if table=="transitions":
        keys=["environment","arm","dataset","training_label","fixed_alarm","online_alarm"]
    elif table=="endpoints":
        keys+=["mode"]
    else:
        keys+=["reference","event" if table=="discordance" else "metric"]
    def index(items):
        return {tuple(str(r[k]) for k in keys):r for r in items}
    x,y=index(rows),index(reference)
    need(len(x)==len(y)==len(rows)==len(reference) and set(x)==set(y),"Mismatched or duplicate rows")
    for tag,r in x.items():
        expected=y[tag]
        need(r.keys()==expected.keys(),"Wrong reference fields")
        for k,v in r.items():
            w=expected[k]
            if isinstance(v,(int,str)):
                ok=str(v)==w
            elif v is None:
                ok=w==""
            else:
                ok=w!="" and math.isfinite(v) and math.isclose(v,float(w),rel_tol=2e-8,abs_tol=1e-10)
            need(ok,f"Changed {table} {tag} {k}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(folder,primary,dest):
    info=json.loads((folder/"inventory.json").read_bytes())
    need(info==dict(version=1,sha256={k:sha(folder/k) for k in FILES},datasets=list(DATA),
                    labels=list(TRAIN),runs=list(RUNS),horizons=list(PREFIX)),"Replay inventory changed")
    with ZipFile(primary) as packet:
        raw=packet.read("outcomes.npz")
    with np.load(folder/"charges.npz",allow_pickle=False) as numbers, \
            np.load(BytesIO(raw),allow_pickle=False) as parent:
        need(sorted(numbers.files)==sorted(e+"_"+k for e in TASKS for k in CONTROLLERS),"Missing charge arrays")
        results=analyze(numbers,parent)
    dest.mkdir(parents=True,exist_ok=False)
    for key,rows in results.items():
        with (folder/(key+".csv")).open(encoding="ascii",newline="") as f:
            source=csv.DictReader(f)
            need(len(source.fieldnames)==len(set(source.fieldnames)),"Duplicate columns")
            compare(key,rows,list(source))
        with (dest/(key+".csv")).open("x",encoding="ascii",newline="") as f:
            table=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            table.writeheader()
            table.writerows(rows)
    print("Matched 99840 endpoint records, checked 450 groups, 720 paired counts, 1500 differences and 1560 post hoc strata.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--primary",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    run(Path(__file__).resolve().parent,args.primary,args.out)
