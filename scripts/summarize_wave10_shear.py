"""Paired, noise-only uncertainty in a fixed deterministic orientation experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_shear as s
from pde_wm.wave10_galerkin import require
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import counts,complete_mean,tails
from scripts import export_wave10_shear as export

PHASES=(0,1,2,"mean")
COLUMNS={k:np.array([i for i,(a,b,_) in enumerate(s.labels()) if (a,b)==k])
         for k in dict.fromkeys((a,b) for a,b,_ in s.labels())}


def interval(x):
    """For mean statistics only. Last index is the history, shared in every cell."""
    x=np.asarray(x,float)
    require(x.shape in ((1,),(s.N,)),"Unknown sample unit")
    if len(x)==1 or not np.isfinite(x).all():
        return None,None
    if (x==x[0]).all():
        return float(x[0]),float(x[0])
    boot=np.einsum("ij,j->i",counts(s.N),x,optimize=False)/s.N
    return tuple(float(t) for t in np.quantile(boot,[.025,.975]))


def average(v,phase):
    require(v.ndim==2 and v.shape[0]==3,"One row per rotation")
    return v.mean(0) if phase=="mean" else v[phase]


def read_panel(m,h):
    d={k:np.asarray(x,float) for k,x in m["by_horizon"][str(h)].items()}
    z=d["cost"][:,:1]
    with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
        d["saving"]=z-d["cost"]
        d["zero"]=np.broadcast_to(z,d["cost"].shape)
        gain=np.where((z>0.)&np.isfinite(z),100*d["saving"]/z,np.nan)
    d["gain"]=gain
    d["invalid"]=~np.isfinite(gain)
    d["adverse"]=d["invalid"]|(gain<0.)
    d["failure"]=d["invalid"].copy()
    for name in ("physical","monitor","nonfinite"):
        t=np.array(m["first_"+name])
        d[name]=(t>0)&(t<=h)
        d["failure"]|=d[name]|d[name][:,:1]
    # Do not infer any physical failure from a withheld reference score.
    # Each component rate is the arm's own rate. Failure includes the reference.
    for k in ("invalid","failure","physical","monitor","nonfinite","adverse"):
        d[k]=d[k].astype(float)
    return d


def subset(d,info,rule):
    ix=COLUMNS[(info,rule)]
    require(len(ix)==(s.N if info=="noisy" else 1),"Lost a noise index")
    return {k:v[:,ix] for k,v in d.items()}


def per_phase(arm,phase):
    result={}
    for k,row in arm.items():
        value=average(row,phase)
        result[k]=complete_mean(value)
        if k in ("gain","saving","failure","adverse") or (phase=="mean" and k in s.TERMS):
            result[k+"_lo"],result[k+"_hi"]=interval(value)
        elif k in s.TERMS:
            result[k+"_lo"]=result[k+"_hi"]=None
    # Compute the fractional lower tail within a phase. A deterministic
    # policy has only a singleton, not 32 copies with a fictitious interval.
    v=np.array([tails(row) for row in arm["gain"]],float)
    w=v.mean(0) if phase=="mean" else v[phase]
    result.update(worst10=complete_mean(w[0]),cvar10=complete_mean(w[1]))
    return result


def differences(a,b):
    """Use matched histories for two noisy branches, or subtract a single fixed reference."""
    require(a["gain"].shape==b["gain"].shape or b["gain"].shape==(3,1),"Wrong noise pairs")
    result={}
    for metric in ("gain","saving","cost","adverse","failure","effort",*s.TERMS):
        change=a[metric]-b[metric]
        value=average(change,"mean")
        result[metric]=complete_mean(value)
        if metric in ("gain","saving","adverse","failure"):
            result[metric+"_lo"],result[metric+"_hi"]=interval(value)
    delta=a["gain"]-b["gain"]
    result["win"]=float((delta>0.).mean()) if np.isfinite(delta).all() else None
    for j,name in enumerate(("worst10","cvar10")):
        one,two=[np.array([tails(row)[j] for row in z["gain"]],float) for z in (a,b)]
        result[name]=complete_mean(one-two)
    return result


def design(scheme,axis,amplitude,info,p):
    for q in ("clip","reset","linear","plan"):
        if p!=q:
            yield "policy",(scheme,axis,amplitude,info,q)
    if info!="modal_drive":
        ref={"noisy":"point","point":"modal_lag","modal_lag":"modal_drive"}[info]
        yield "information",(scheme,axis,amplitude,ref,p)
    if axis=="transverse" and scheme!="stokes":
        yield "rotation",(scheme,"parallel",amplitude,info,p)
        if scheme=="low":
            yield "advection",("stokes",axis,amplitude,info,p)
    if scheme in ("fine","wide"):
        ref={"wide":"low","fine":"wide"}[scheme]
        yield "time" if scheme=="fine" else "space",(ref,axis,amplitude,info,p)


def tail_samples(v,weights=None):
    """Fractional rebinned empirical tail using the same resampling IDs across phases."""
    require(v.shape==(3,s.N) and np.isfinite(v).all(),"Tail needs complete matched scores")
    if weights is None:
        weights=counts(s.N)
    total=np.zeros(len(weights))
    for row in v:
        if (row==row[0]).all():
            total+=row[0]
            continue
        order=np.argsort(row)
        # Numerator units are 1/10 of one start. Only the smallest 3.2 starts matter.
        mass=np.minimum(s.N,10*np.cumsum(weights[:,order],axis=1,dtype=np.int32))
        take=np.diff(mass,axis=1,prepend=0)
        total+=np.einsum("ij,j->i",take,row[order],optimize=False)/s.N
    return total/3


def summaries(records):
    data={}
    audits=[]
    for rec in records:
        c,m=rec["configuration"],rec["metrics"]
        key=(c["scheme"],c["axis"],c["amplitude"])
        require(key not in data,"Duplicate rotation assignment")
        data[key]=m
        alarms={k:int((np.asarray(m["first_"+k])>0).sum()) for k in ("physical","monitor","nonfinite")}
        audits.append(dict(scheme=key[0],axis=key[1],amplitude=key[2],periods=m["periods"],
                           attempts=1+len(rec["earlier_attempts"]),kkt=m["kkt"],closure=m["closure"],**alarms))
    require(len(data)==24,"All 24 assignments required")
    policy,paired=[],[]
    for h in s.ENDS:
        items={}
        for key,m in data.items():
            panel=read_panel(m,h)
            for info,p in COLUMNS:
                items[(*key,info,p)]=subset(panel,info,p)
        for key,arm in items.items():
            scheme,axis,amp,info,p=key
            ids=dict(scheme=scheme,axis=axis,amplitude=amp,info=info,rule=p,horizon=h)
            for ph in PHASES:
                row=per_phase(arm,ph)
                low=high=None
                if ph=="mean" and info=="noisy" and row["cvar10"] is not None:
                    low,high=np.quantile(tail_samples(arm["gain"]),[.025,.975])
                policy.append(dict(**ids,phase=ph,n=arm["gain"].shape[1],**row,cvar10_lo=low,cvar10_hi=high))
            if info=="zero":
                continue
            for comparison,other in design(*key):
                ref=items[other]
                if comparison in ("policy","information"):
                    require(np.array_equal(arm["zero"][:,0],ref["zero"][:,0],equal_nan=True),"Different references")
                pair=differences(arm,ref)
                paired.append(dict(**ids,comparison=comparison,ref_scheme=other[0],ref_axis=other[1],
                                   ref_info=other[3],ref_rule=other[4],n=arm["gain"].shape[1],**pair))
    require(len(policy)==24*29*5*4 and len(audits)==24,"Lost phase or arm")
    return policy,paired,audits


def main(folder):
    policy,paired,audits=summaries(export.records(folder))
    for tag,data in (("policy",policy),("paired",paired),("audits",audits)):
        write_csv(folder/(tag+".csv"),data)
    result=dict(jobs=len(audits),earlier_attempts=sum(r["attempts"]-1 for r in audits),
                solver_periods=sum(r["periods"] for r in audits),policy=len(policy),paired=len(paired),
                rotations=3,noise_histories=s.N,noise_seed=s.SEED,bootstrap=20000,seed=20261217,
                resampling_unit="entire measurement noise history",directional_tests=0)
    (folder/"validation.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=export.DEST)
    main(p.parse_args().out)
