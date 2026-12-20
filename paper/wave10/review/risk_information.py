"""Decision regret and nonnegative lower confidence limits conditional on fixed development histories."""
from pathlib import Path
import argparse
import math

import numpy as np
if __package__:
    from . import risk_futures as fr, risk_tables as rt
else:
    import risk_futures as fr, risk_tables as rt

K=(2,4,8,16,32)
SCALES=np.exp2(np.arange(-40.,21.))
ALPHA=.05/26
UPPER={"binary_upper":1.,"brier_upper":.5}
NA=np.nan


def empirical_regret(d):
    """Best fixed action per history against choosing the cheaper arm separately for each future."""
    return np.minimum(np.maximum(d,0.).mean(-1),np.maximum(-d,0.).mean(-1))


def values(d,event,k,pulse):
    """Statistics from disjoint groups. No draw occurs twice at fixed group size."""
    d,event=[np.asarray(x,dtype=float) for x in (d,event)]
    rt.require(d.ndim==2 and d.shape==event.shape and d.shape[1]%k==0 and k in K,"grouping")
    rt.require(np.isin(event[np.isfinite(event)],(0.,1.)).all(),"event labels")
    good=np.isfinite(d)&np.isfinite(event)
    if pulse:
        rt.require(np.array_equal(d[good]>0,event[good].astype(bool)),"pulse sign")
    ok=good.reshape(-1,k).all(1)
    x,y=[np.where(good,a,0.).reshape(-1,k) for a in (d,event)]
    count=y.sum(1,keepdims=True)
    loo=(count-y)>(k-1)/2.
    brier=np.var(y,axis=1,ddof=1)
    with np.errstate(over="raise"):
        raw=dict(mae=np.abs(x-np.median(x,axis=1,keepdims=True)).mean(1),
                 mse=np.var(x,axis=1,ddof=1),binary=np.minimum(y.mean(1),1.-y.mean(1)),brier=brier,
                 binary_upper=1.-np.not_equal(loo,y).mean(1),brier_upper=.5-brier)
        if pulse:
            raw["regret"]=empirical_regret(x)
    result={key:np.where(ok,v,0.) for key,v in raw.items()}
    rt.require(all((np.isfinite(v)&(v>=0.)).all() for v in result.values()),"nonnegative inputs")
    return result,ok


def log_mix(v):
    m=np.max(v)
    return float(m+np.log(np.exp(v-m).mean()))


def components(samples,scales=SCALES):
    """Store log numerators separately per group size and bet."""
    scales=np.asarray(scales,float)
    rt.require(scales.ndim==1 and (scales>0.).all() and np.isfinite(scales).all(),"bet roster")
    numerators=[]
    sizes=[]
    for y in samples:
        v=np.asarray(y,float)
        rt.require(v.ndim==1 and v.size>0 and np.isfinite(v).all() and (v>=0.).all(),"invalid bet inputs")
        # Zero values contribute exactly log(1)=0. Avoid prior clipping of large costs.
        positive=v[v>0]
        numerators.append(np.logaddexp(0.,np.log(scales)[:,None]+np.log(positive)[None,:]).sum(1))
        sizes.append(len(v))
    return np.stack(numerators),np.array(sizes,float)[:,None],scales


def statistic(data,m):
    a,n,scales=data
    rt.require(m>=0. and np.isfinite(m),"nonnegative null mean")
    if m==0:
        return log_mix(a)
    return log_mix(a-n*np.logaddexp(0.,np.log(scales)+math.log(m)))


def lower(samples,alpha=ALPHA,scales=SCALES):
    rt.require(0.<alpha<1.,"test level")
    data=components(samples,scales)
    goal=-math.log(alpha)
    if statistic(data,0.)<=goal:
        return 0.
    # The largest group mean bounds the root by AM-GM.
    high=max(q.mean() for q in samples)
    rt.require(statistic(data,high)<goal,"inversion range")
    low=0.
    for _ in range(100):
        u=low+.5*(high-low)
        if statistic(data,u)>goal:
            low=u
        else:
            high=u
    return low


def bounds(d,y,pulse,widths=K):
    groups={}
    rows=[]
    for k in widths:
        z,ok=values(d,y,k,pulse)
        for name,x in z.items():
            groups.setdefault(name,[]).append(x)
            rows.append(dict(metric=name,k=k,groups=len(x),invalid=(~ok).sum(),
                             nonzero=(x>0).sum(),sample=x.mean(),max=x.max()))
    limits=[]
    for name,series in groups.items():
        lo=lower(series)
        cap=UPPER.get(name)
        limit=min(cap-lo,.5*cap) if cap else lo
        limits.append(dict(metric=name,side="upper" if cap else "lower",limit=limit,alpha=ALPHA,
                           invalid_draws=(~(np.isfinite(d)&np.isfinite(y))).sum(),n=d.shape[0],draws=d.shape[1]))
    return limits,rows


def regret_decisions(d,accepted,scores):
    """Every simple rule uses exactly one common act per history. LOO uses the other draws explicitly."""
    n,r=d.shape
    rt.require(r>1 and accepted.shape==(n,) and accepted.dtype==bool and
               scores.shape==(n,2,len(fr.METHODS["pulse"])),"decision inputs")
    z=np.zeros(n,bool)
    options=[("zero",z,None,"fixed"),("pulse",~z,None,"fixed"),("approved",accepted,None,"true_step")]
    for i,name in enumerate(fr.METHODS["pulse"]):
        f,p=scores[:,:,i].T
        access="privileged" if name.startswith("true_") else "sensor_on_checked_path"
        options.append((name+"_value",f<0,~np.isfinite(f),access))
        options.append((name+"_event",p<.5,~np.isfinite(p),access))
    unavailable=~np.isfinite(d)
    a=d.mean(1)
    leave=(d.sum(1,keepdims=True)-d)/(r-1)
    options.extend([("within_mean",a<0,unavailable.any(1),"hindsight"),
                    ("leave_one_out",leave<0,unavailable.any(1),"other_futures")])
    out=[]
    for name,take,missing,info in options:
        act=np.broadcast_to(take[:,None] if take.ndim==1 else take,d.shape)
        fail=unavailable.copy()
        if missing is not None:
            fail|=missing[:,None]
        chosen=np.where(act,d,0.)
        diff=chosen-np.minimum(d,0.)
        rt.require((diff[~fail]>=0.).all(),"oracle dominance")
        if name=="within_mean" and not fail.any():
            np.testing.assert_allclose(diff.mean(1),empirical_regret(d),rtol=1.e-11,atol=1.e-11)
        def mean(q):
            return float(q.mean()) if not fail.any() else NA
        out.append(dict(rule=name,access=info,n=n,draws=r,invalid=fail.sum(),actions=mean(act),
                        excess=mean(chosen),regret=mean(diff),wrong=mean(diff>0.),
                        median=NA if fail.any() else np.median(diff),tail=NA if fail.any() else -rt.lower_tenth(-diff)))
    return out


def variance(x):
    """Check how the conditional covariance offsets branch-energy variation."""
    a,b,d=(x[v] for v in ("alignment","square","pulse"))
    rt.require(d.ndim==2 and d.shape==a.shape==b.shape and d.shape[1]>1,"paired fields")
    if not np.isfinite(a+b+d).all():
        return dict(var_alignment=NA,var_square=NA,covariance=NA,var_net=NA,cancellation=NA,
                    variances_reduced=NA,negative_cov=NA)
    denom=d.shape[1]-1
    u,v,y=[q-q.mean(1,keepdims=True) for q in (a,b,d)]
    aa,bb,ab,dd=(q.sum(1)/denom for q in (u*u,v*v,u*v,y*y))
    np.testing.assert_allclose(aa+bb+2*ab,dd,atol=1.e-6,rtol=1.e-9)
    return dict(var_alignment=aa.mean(),var_square=bb.mean(),covariance=ab.mean(),var_net=dd.mean(),
                cancellation=1.-dd.sum()/(aa+bb).sum() if (aa+bb).sum()>0 else NA,
                variances_reduced=(dd<np.minimum(aa,bb)).sum(),negative_cov=(ab<0).sum())


def results(m,x):
    env=np.array([j["config"]["env"] for j in m["jobs"]])
    limits=[]
    groups=[]
    decisions=[]
    fields=[]
    for e in rt.ENV:
        mask=env==e
        rt.require(mask.sum()==96,"history count")
        for task in fr.TASKS:
            key=dict(env=e,target=task,h=500)
            pulse=task=="pulse"
            d,y=(x[k][mask,-1,1:] for k in (task,task+"_event"))
            d=np.where(np.isfinite(y),d,NA)
            rt.require(d.shape==(96,32),"suffix shape")
            a,b=bounds(d,y,pulse)
            limits.extend(dict(key,**row) for row in a)
            groups.extend(dict(key,**row) for row in b)
            if pulse:
                rows=regret_decisions(d,x["accepted"][mask],x["pulse_scores"][mask])
                decisions.extend(dict(key,**row) for row in rows)
                for j,h in enumerate(fr.ENDS):
                    angles={k:x[k][mask,j,1:] for k in ("alignment","square","pulse")}
                    angles["pulse"]=np.where(x["pulse_valid"][mask,j,1:],angles["pulse"],NA)
                    fields.append(dict(env=e,h=h,n=len(d),draws=d.shape[1],**variance(angles)))
    rt.require(len(limits)==26 and len(groups)==26*len(K),"claim count")
    return dict(future_limits=limits,future_groups=groups,future_menu=decisions,future_variance=fields)


def run(root,out):
    m,x=fr.read(root)
    for label,rows in results(m,x).items():
        rt.write_table(out/(label+".csv"),rows)
        print(label,len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.root,a.out)
