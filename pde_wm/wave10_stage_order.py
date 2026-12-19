"""Witnesses of an energy-order crossing, evaluated solely on stored trajectories."""
from __future__ import annotations

import numpy as np

from pde_wm.wave10_batch_stats import complete_mean


def require(ok,message):
    if not ok:
        raise ValueError(message)


def pack(v,ok):
    return [float(x) if flag else None for x,flag in zip(v,ok,strict=True)]


def witness(initial,zero,local,executed,paid,valid,work=None):
    """Rows are assigned starts. All columns contain post-step energies or costs."""
    n,h = zero.shape
    require(initial.shape==(n,) and all(x.shape==(n,h) for x in (local,executed,paid,valid)),
            "Unpaired stage comparisons")
    with np.errstate(invalid="ignore",over="ignore"):
        gap = np.concatenate((np.zeros((n,1)),(zero-executed)[:,:-1]),axis=1)
        legacy = zero-local
        immediate = local-paid
        higher = paid>zero
        intact = valid.all(1)&np.isfinite(zero).all(1)&np.isfinite(paid).all(1)&np.isfinite(local).all(1)
        found = intact & higher.any(1)
        first = np.argmax(higher,axis=1)
        i = np.arange(n)
        clean = found & (immediate>=0).all(1)
        crossing = (gap>=0)&(legacy<0)
        require(np.all(~clean|((first>0)&crossing[i,first])),"No energy-order witness at first excess")
        row = dict(valid=intact.tolist(),first=np.where(found,first+1,-1).tolist(),
                   crossings=np.where(intact,crossing.sum(1),-1).tolist())
        for name,v in (("incoming",gap),("free",local),("untreated",zero),("paid",paid)):
            row[name] = pack(v[i,first],found)
        for name,mask in (("positive",legacy>=0),("new",crossing),("inherited",(gap<0)&(legacy<0))):
            row[name] = pack(np.where(mask,legacy,0.).sum(1),intact)
        if work is not None:
            z,x = work
            require(z.shape==x.shape==(n,h,4),"Missing untreated work")
            delta = z-x
            for v in (z,x):
                require((v[intact,:,1]==0.).all(),"Nonzero actuator work on untreated branch")
            require(np.allclose((gap+delta.sum(2))[intact],legacy[intact],rtol=1.e-9,atol=1.e-9),
                    "Untreated work gap does not close")
            for index,name in ((0,"external"),(2,"viscous"),(3,"defect")):
                row[name] = pack(delta[i,first,index],found)
    return row


def summary(raw,a):
    """Uniform denominators, including missing trials as non-events for frequencies."""
    z = a["zero"]
    n, = z.shape
    def array(key):
        v = np.asarray(raw[key],dtype=float)
        require(v.shape==(n,) and not np.isinf(v).any(),"Incomplete order certificate")
        return v
    ok = np.asarray(raw["valid"])
    require(ok.shape==(n,) and ok.dtype==np.bool_ and np.all(~a["valid"]|ok),"Missing stage certificate")
    valid = a["valid"]
    t,count = array("first"),array("crossings")
    hit = t>0
    strict = a["strict"]
    require(np.all(~hit|ok) and np.all(~strict|(hit&(t>1)&(count>=1))),"Missing first loss")
    pre,free,zero,paid = (array(k) for k in ("incoming","free","untreated","paid"))
    mask = (pre>=0)&(free>=paid)&(paid>zero)
    require(np.all(~strict|mask) and np.all(paid[hit]>zero[hit]),"Order did not reverse")
    require(all(np.array_equal(np.isfinite(v),hit) for v in (pre,free,zero,paid)),
            "Mismatched witness times")
    robust = strict&((paid-zero)>1.e-9*np.maximum(1.,np.maximum(free,zero)))
    positive,new,old = (array(k) for k in ("positive","new","inherited"))
    require(np.all(positive[ok]>=0) and np.all(new[ok]<=0) and np.all(old[ok]<=0),"Wrong legacy sign")
    legacy = z-a["trajectory_cost"]-a["immediate"]
    require(np.allclose((positive+new+old)[valid],legacy[valid],rtol=1.e-8,atol=1.e-8),
            "Lost a continuation term")
    def percentage(v):
        with np.errstate(invalid="ignore",divide="ignore"):
            return complete_mean(np.where(valid,100*v/z,np.nan))
    result = dict(strict=float(strict.mean()),clear=float(robust.mean()),missing=float((~valid).mean()),
                  higher=float((hit&valid).mean()),ever_cross=float(((count>0)&valid).mean()),
                  crossings=complete_mean(np.where(valid,count,np.nan)),positive_pp=percentage(positive),
                  new_pp=percentage(new),inherited_pp=percentage(old))
    if "external" in raw:
        ext,vis,err = (array(k) for k in ("external","viscous","defect"))
        require(np.allclose((pre+ext+vis+err)[hit],(zero-free)[hit],rtol=1.e-9,atol=1.e-9),
                "Incorrect first-stage work")
        result.update(external_negative=float((strict&(ext<0)).mean()),
                      viscous_negative=float((strict&(vis<0)).mean()),
                      both_negative=float((strict&(ext<0)&(vis<0)).mean()))
        for tag,value in (("prior",pre),("local",free-paid),("external",ext),("viscous",vis),
                          ("defect",err),("stage",zero-paid)):
            # Marginal contribution over assigned starts. Non-witnesses contribute zero by definition.
            result[tag+"_at_loss"] = complete_mean(np.where(valid,np.where(strict,value,0.),np.nan))
    return result
