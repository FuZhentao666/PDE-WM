"""Descriptive paired effects with the entire study replication as one cluster.

Independent dataset-by-training pairs are not a factorial grid. No resampling
of trajectories, repeated labels, or fixed policies inside a sampled block.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

DEFAULT_SEED=20261217
BOOTSTRAP=20000


def complete_mean(x):
    a=np.asarray(x,dtype=np.float64)
    return float(a.mean()) if a.size and np.isfinite(a).all() else None


def tails(x):
    """Report both the rounded and exact empirical lower ten percent."""
    z=np.asarray(x,dtype=np.float64)
    if z.ndim!=1 or len(z)==0:
        raise ValueError("Use one nonempty vector per assigned block")
    if not np.isfinite(z).all():
        return None,None
    z=np.sort(z)
    n=len(z)
    k,rem=divmod(n,10)
    return float(z[:math.ceil(n/10)].mean()),float((z[:k].sum()*10+rem*z[k])/n)


def path_metrics(cost,untreated,*,state=None,effort=None,physical=None,numerical=None,latent=None,other=None):
    c,z=(np.asarray(v,dtype=np.float64) for v in (cost,untreated))
    if c.ndim!=1 or c.shape!=z.shape or not len(c):
        raise ValueError("Unpaired or empty cost vectors")
    with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
        g=np.where(np.isfinite(z)&(z>0),(z-c)/z*100.,np.nan)
    failed=~np.isfinite(g)
    adverse=failed|(g<0)
    flags={}
    for name,vec in (("physical",physical),("numerical",numerical),("latent",latent),("other",other)):
        if vec is None:
            flags[name]=None
        else:
            bad=np.asarray(vec)
            if bad.shape!=c.shape or bad.dtype!=np.bool_:
                raise ValueError("Alarm mask must be a boolean for every start")
            failed=failed|bad
            flags[name]=float(bad.mean())
    w,v=tails(g)
    for x in (state,effort):
        if x is not None and np.asarray(x).shape!=c.shape:
            raise ValueError("Missing cost component")
    info=dict(cost=complete_mean(c),zero=complete_mean(z),gain=complete_mean(g),worst10=w,cvar10=v,
              state=complete_mean(state),effort=complete_mean(effort),adverse=float(adverse.mean()),
              invalid=float((~np.isfinite(g)).mean()),failure=float(failed.mean()),**flags)
    return dict(cost=c,zero=z,gain=g,failure=failed,adverse=adverse,metrics=info)


def paired_metrics(a,b):
    z=a["zero"]
    if not np.array_equal(z,b["zero"],equal_nan=True):
        raise ValueError("Unpaired untreated cost")
    with np.errstate(invalid="ignore",over="ignore"):
        delta=a["gain"]-b["gain"]
        saving=b["cost"]-a["cost"]
        change=a["cost"]-b["cost"]
    w,v=tails(delta)
    paired=np.isfinite(delta)
    valid=int(paired.sum())
    def advantage(name):
        x,y=(k["metrics"][name] for k in (a,b))
        return x-y if x is not None and y is not None else None
    return dict(gain_pp=complete_mean(delta),savings=complete_mean(saving),cost_change=complete_mean(change),
                win=float((delta>0).mean()) if paired.all() else None,
                strict_win_all=float(((delta>0)&paired).mean()),
                invalid=float(1-valid/len(delta)),alarm_union=float((a["failure"]|b["failure"]).mean()),
                adverse_change=advantage("adverse"),failure_change=advantage("failure"),
                worst10_change=advantage("worst10"),cvar10_change=advantage("cvar10"),
                worst10_delta=w,cvar10_delta=v)


@lru_cache(maxsize=8)
def counts(n,B=BOOTSTRAP,seed=DEFAULT_SEED):
    if n<2 or B<2:
        raise ValueError("At least two assigned blocks and draws are required")
    rng=np.random.default_rng(seed)
    idx=rng.integers(n,size=(B,n))
    rows=np.arange(B)[:,None]*n
    weights=np.bincount((rows+idx).ravel(),minlength=B*n).reshape(B,n)
    weights.flags.writeable=False
    return weights


def estimate(x,B=BOOTSTRAP,seed=DEFAULT_SEED):
    values=np.asarray(x,dtype=np.float64)
    if values.ndim!=1 or len(values)<2:
        raise ValueError("Expected at least two independent blocks")
    n=len(values)
    ans=dict(blocks=n,missing_blocks=int((~np.isfinite(values)).sum()),mean=None,ci_low=None,ci_high=None,
             median=None,sd=None,min_block=None,max_block=None,leave_one_low=None,leave_one_high=None)
    if np.isfinite(values).all():
        sample=np.einsum("ij,j->i",counts(n,B,seed),values,optimize=False)/n
        lo,hi=np.quantile(sample,[.025,.975])
        omit=(values.sum()-values)/(n-1)
        ans.update(mean=float(values.mean()),ci_low=float(lo),ci_high=float(hi),median=float(np.median(values)),
                   sd=float(values.std(ddof=1)),min_block=float(values.min()),max_block=float(values.max()),
                   leave_one_low=float(omit.min()),leave_one_high=float(omit.max()))
    return ans


def aggregate(rows,labels,expected,metrics,block="dataset",B=BOOTSTRAP):
    """Validate replication membership before estimating any group quantity."""
    groups={}
    expected=tuple(expected)
    if len(expected)!=len(set(expected)):
        raise ValueError("Repeated block in the registry")
    for row in rows:
        key=tuple(row[k] for k in labels)
        blocks=groups.setdefault(key,{})
        if row[block] in blocks:
            raise ValueError("Multiple contributions from one block")
        blocks[row[block]]=row
    out=[]
    for key,table in sorted(groups.items()):
        if set(table)!=set(expected):
            raise ValueError(f"Missing or unexpected blocks for {key}")
        for metric in metrics:
            x=[table[d][metric] for d in expected]
            out.append(dict(zip(labels,key),metric=metric,**estimate(x,B)))
    return out
