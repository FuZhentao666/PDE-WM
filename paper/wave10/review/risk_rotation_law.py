"""Numerical probabilities for a first phase rotation under the continuous design distribution."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import zipfile

import numpy as np
if __package__:
    from . import risk_tables as rt, risk_scorecheck as sc
else:
    import risk_tables as rt, risk_scorecheck as sc


A=.4*np.pi
BAND=A+2.e-5
MIN=np.array([.799997,.3999985])
M=2048
NA=np.nan


def survival(c,d,s,arc=A):
    """P[c(cos(theta)-1) + d sin(theta) > s] under a uniform arc centered on pi."""
    rho=np.hypot(c,d)
    s=np.asarray(s,dtype=float)
    if rho==0:
        return (s<0).astype(float)
    phase=np.arctan2(d,c)
    radius=np.arccos(np.clip(-(s+c)/rho,-1.,1.))
    span=np.zeros_like(radius)
    for center in (phase-2*np.pi,phase,phase+2*np.pi):
        span+=np.maximum(0.,np.minimum(center+radius,arc)-np.maximum(center-radius,-arc))
    return np.clip(1.-span/(2*arc),0.,1.)


def integral(first,other,levels,m,arc=A):
    """Bound a one-dimensional conditional average by the endpoint sums of monotone pieces."""
    c,d=first
    a,b=other
    phi=np.arctan2(d,c)
    turn=np.clip((phi+np.pi/2)%np.pi-np.pi/2,-arc,arc)
    low=np.zeros_like(levels)
    high=np.zeros_like(levels)
    for l,u in ((-arc,turn),(turn,arc)):
        if u<=l:
            continue
        z=np.linspace(l,u,m+1)
        x=-(1.+np.cos(z))*c-np.sin(z)*d
        f=survival(a,b,levels[:,None]-x,arc)
        left,right=(r.sum(1)/m for r in (f[:,:-1],f[:,1:]))
        low+=((u-l)/(2*arc))*np.minimum(left,right)
        high+=((u-l)/(2*arc))*np.maximum(left,right)
    return np.column_stack((low,high))


def probability(q,levels=(0.,),m=M,arc=A):
    """Each output row is [lower,upper]. Trigonometric arithmetic is not directed rounding."""
    q=np.asarray(q,float)
    levels=np.atleast_1d(np.asarray(levels,float))
    rt.require(q.shape==(2,2) and np.isfinite(q).all() and levels.ndim==1 and not np.isnan(levels).any()
               and m>0 and 0<arc<np.pi/2,"probability arguments")
    zero=np.all(q==0.,axis=1)
    if zero.any():
        v=survival(*q[int(zero[0])],levels,arc)
        return np.column_stack((v,v))
    f=integral(q[0],q[1],levels,m,arc)
    g=integral(q[1],q[0],levels,m,arc)
    lower=np.maximum(f[:,0],g[:,0])
    upper=np.minimum(f[:,1],g[:,1])
    rt.require(((lower<=upper+1.e-12)&(upper-lower<=1./m+1.e-12)).all(),"incompatible channel bounds")
    return np.clip(np.column_stack((np.minimum(lower,upper),np.maximum(lower,upper))),0.,1.)


def support(q,a=BAND):
    """Sharp support for the unscaled linear contrast given two independently variable angles."""
    c,d=np.asarray(q).T
    mag=np.hypot(c,d)
    cos=np.cos(a)
    y=-cos*c
    spread=np.sin(a)*np.abs(d)
    low=np.where(c>=cos*mag,-mag,y-spread)
    high=np.where(-c>=cos*mag,mag,y+spread)
    return (low-c).sum(),(high-c).sum()


def loss_floor(bounds):
    lo,hi=bounds
    return min(lo,1.-hi),min(lo*(1.-lo),hi*(1.-hi))


def advance(q,terminal):
    """Full and half probabilities. Uniform bounds on the angularly nonlinear remainder."""
    rt.require(np.asarray(terminal).shape==(2,10),"end-of-period layout")
    r=terminal[:,2]+terminal[:,3]
    rt.require(np.all(r>=0) and np.all(terminal[:,0]<=terminal[:,1]),"negative or missing radius")
    tol=2.**-30
    s=(r*(1+tol)+tol)/MIN
    # If X dominates both the half response and the full-minus-half remainder,
    # both signs coincide and the full-amplitude absolute response is larger.
    d=(.75*terminal[0,2]+terminal[:,3].sum())*(1+tol)+tol
    threshold=max(s[1],d/MIN[1])
    prob=probability(q,np.r_[s,-s,threshold,-threshold,0.])
    interval=np.column_stack((prob[:2,0],prob[2:4,1]))
    for k in range(2):
        if terminal[k,0]>0:
            rt.require(interval[k,1]>=1.-1.e-11,"work lower vs angular upper")
            interval[k]=1.
        if terminal[k,1]<0:
            rt.require(interval[k,0]<=1.e-11,"work upper vs angular lower")
            interval[k]=0.
    rt.require(np.all(interval[:,0]<=interval[:,1]+1.e-12),"empty law")
    ordered=max(0.,min(1.,prob[4,0]+1.-prob[5,1]))
    return interval,prob[-1],ordered


def prior(x):
    """No new drive direction, outcome or selected subset is used to obtain the probabilities."""
    n=len(x["prior_valid"])
    a=x["initial"].reshape(n,2,2)
    z=x["coefficient"].reshape(n,2,2)
    old=a/np.linalg.norm(a,axis=-1,keepdims=True)
    q=np.stack(((old*z).sum(2),old[:,:,0]*z[:,:,1]-old[:,:,1]*z[:,:,0]),axis=-1)
    limits=np.full((n,2),NA)
    endpoints=np.full_like(limits,NA)
    for i in np.flatnonzero(x["prior_valid"]):
        limits[i]=probability(q[i])[0]
        y=support(q[i])
        tol=1.e-11*(1.+np.abs(z[i]).sum())
        lower,upper=y[0]-tol,y[1]+tol
        endpoints[i]=min((.8-2.e-6)*lower,(1.3+2.e-6)*lower),max((.8-2.e-6)*upper,(1.3+2.e-6)*upper)
        if lower>0 or upper<0:
            exact=float(lower>0)
            rt.require(limits[i,0]-1.e-11<=exact<=limits[i,1]+1.e-11,"arc and probability disagree")
            limits[i]=exact
    return limits,endpoints


def risk(y,p,member):
    ok=np.asarray(member,bool)&np.isfinite(y)&np.isfinite(p)
    event=np.where(ok,y>0,NA)
    z,b=sc.scores(event,p,event,p)
    return {k:z[k] for k in ("invalid_event","base_rate","positives","auroc","auprc","brier","ece",
                              "mean_probability")},b


def instant(x):
    pre=x["prior_valid"]
    lim,ep=prior({k:x[k] for k in ("prior_valid","initial","coefficient")})
    measured=x["observed"]
    ok=x["valid"]
    cert=x["certificate"]
    refined=pre&((ep[:,0]>0)|(ep[:,1]<0))
    s=(ep[:,0]>0).astype(int)-(ep[:,1]<0).astype(int)
    rt.require(np.all(~cert|refined) and np.array_equal(s[cert],x["direction"][cert]),"angular inclusion")
    lo,hi=lim.T
    p=.5*(lo+hi)
    predict=(lo>.5).astype(int)-(hi<.5).astype(int)
    missing=~ok
    details=dict(n=len(ok),valid=ok.sum(),pre_valid=pre.sum(),invalid=missing.sum(),
                 assigned=cert.sum(),refined=refined.sum(),new=(refined&~cert).sum(),
                 undecided=(pre&~refined).sum(),unknown=(refined&missing).sum(),
                 outside=(ok&((measured<ep[:,0])|(measured>ep[:,1]))).sum(),
                 wrong=(refined&ok&(s*measured<=0)).sum(),decisions=(predict!=0).sum(),
                 yes=(predict>0).sum(),decision_missing=((predict!=0)&missing).sum(),
                 mistakes=(ok&(predict!=0)&((predict>0)!=(measured>0))).sum(),
                 mean_wrong=(ok&((x["mean"]>0)!=(measured>0))).sum(),
                 proxy_wrong=(ok&((x["proxy"]>0)!=(measured>0))).sum(),
                 ambiguous=((lo>1.e-12)&(hi<1.-1.e-12)).sum(),interior=((lo>.1)&(hi<.9)).sum(),
                 width=(x["upper"]-x["lower"]).mean() if pre.all() else NA,
                 tight_width=(ep[:,1]-ep[:,0]).mean(),probability_width=(hi-lo).mean(),
                 widest=(hi-lo).max(),floor_error=np.minimum(lo,1.-hi).mean(),
                 floor_brier=np.minimum(lo*(1.-lo),hi*(1.-hi)).mean())
    metrics,bins=risk(measured,p,ok)
    details.update(metrics)
    details.update(residual=details["base_rate"]-details["mean_probability"])
    return details,bins,dict(p_bounds=lim,angular=ep)

def read_npz(folder,stem):
    info=json.loads((folder/(stem+".json")).read_bytes())
    path=folder/(stem+".npz")
    rt.require(rt.sha(path)==info["sha256"],stem+" checksum")
    with np.load(path,allow_pickle=False) as f:
        return info,dict(f)


def check_work(rk,linear):
    s,a=read_npz(rk,"starts")
    p,b=read_npz(linear,"linear")
    rt.require(s["jobs"]==p["jobs"] and s["revision"]==p["revision"],"work assignment")
    x=b["terminal"]
    np.testing.assert_array_equal(x[...,:2],a["multi"][:,:,-1])
    g=b["matrix"][...,1:,0]+b["matrix"][...,0,1:]
    c=g.reshape(*g.shape[:-1],2,2)
    e=b["initial"].reshape(c.shape)
    unit=e/np.linalg.norm(e,axis=-1,keepdims=True)
    z=np.stack(((c*unit).sum(-1),unit[...,0]*c[...,1]-unit[...,1]*c[...,0]),axis=-1)
    np.testing.assert_allclose(z,b["components"],atol=2.e-15,rtol=1.e-13)
    m=b["matrix"][...,1:,1:]
    gram=.5*(m+m.swapaxes(-1,-2))
    for i in (0,2):
        block=gram[...,i:i+2,i:i+2]
        block-=.5*block.trace(axis1=-2,axis2=-1)[...,None,None]*np.eye(2)
    u=unit.reshape(g.shape)
    fixed=np.einsum("...i,...ij,...j->...",u,gram,u)
    quad=2*np.linalg.norm(gram,axis=(-2,-1))+abs(fixed)
    q=quad[...,None]*np.square([1.300003,.6500015])
    good=np.isfinite(x[...,2])
    np.testing.assert_allclose(q[good],x[...,2][good],rtol=1.e-11,atol=1.e-16)
    rt.require(not s["interval_misses"],"parent audit failed")
    return p["jobs"],b,a["observed"][:,:,-1]


def integrated(coeff,terminal,y):
    raw=[advance(q,t) for q,t in zip(coeff,terminal,strict=True)]
    interval,p,ordered=map(np.stack,zip(*raw,strict=True))
    rt.require(np.isfinite(y).all() and y.shape==interval.shape[:2],"incomplete flux targets")
    observed=((y[:,0]*y[:,1]>0)&(abs(y[:,0])>abs(y[:,1])))
    both=dict(n=len(y),ordered_lower=ordered.mean(),ordered_observed=observed.sum(),
              scale_flip=((y[:,0]>0)!=(y[:,1]>0)).sum())
    rows=[]
    for i,amp in enumerate((1.,.5)):
        cost=y[:,i]
        lo,hi=interval[:,i].T
        m=(lo>.5)|(hi<.5)
        event=cost>0
        wrong=m&((lo>.5)!=event)
        t=terminal[:,i]
        decided=(t[:,0]>0)|(t[:,1]<0)
        rt.require(np.all(~decided|m) and not (decided&wrong).any(),"invalid propagated sign")
        risk=np.minimum(lo,1.-hi)
        row=dict(both,scale=amp,deterministic=decided.sum(),more_than_half=m.sum(),new=(m&~decided).sum(),
                 positive=event.sum(),mistakes=wrong.sum(),uncertain=(~m).sum(),
                 envelope_low=lo.mean(),envelope_high=hi.mean(),width=(hi-lo).mean(),
                 median_width=np.median(hi-lo),full_interval=((lo<=1.e-12)&(hi>=1.-1.e-12)).sum(),
                 floor_error=risk.mean(),floor_brier=np.minimum(lo*(1.-lo),hi*(1.-hi)).mean(),
                 interior=((lo>.1)&(hi<.9)).sum(),uninformative=(~np.isfinite(t[:,0])).sum())
        rows.append(row)
    return rows,dict(work=interval,linear=p,ordered=ordered,measured=y)


def cells(root,original,folder):
    if original:
        m,a=rt.panel(root,"jump",label="switching")
        rt.require(a["valid"].all(),"development input needs explicit prior validity")
        for i,j in enumerate(m["jobs"]):
            payload={k:v[i] for k,v in a.items()}
            payload["prior_valid"]=np.ones_like(payload["valid"])
            yield j["job"],j["config"],payload
    else:
        if __package__:
            from . import risk_start_audit as audit, risk_block_audit as blocks
        else:
            import risk_start_audit as audit, risk_block_audit as blocks
        records,_=blocks.load(root)
        for r in records:
            if r["kind"].startswith("jump_"):
                c=dict(env=r["env"],fit=r["block"],scheme=r["kind"][5:],n=r["n"])
                yield r["job"],c,audit.archive(folder,r)


def run(root,rk,linear,out,starts):
    original=starts is None
    assignments,b,flux=check_work(rk,linear)
    expected={r["name"]:j for j,r in enumerate(assignments)}
    rt.require(len(expected)==len(assignments)==(12 if original else 128),"incomplete work source")
    manager=nullcontext(starts) if original or starts.is_dir() else zipfile.ZipFile(starts)
    details=[]
    instant_rows=[]
    integrated_rows=[]
    bins=[]
    samples=[]
    with manager as folder:
        for job,info,x in cells(root,original,folder):
            ix=expected.pop(job)
            conf=assignments[ix]["config"]
            rt.require(all(info[k]==conf[k] for k in ("env","scheme","fit")),"wrong fit")
            key=dict(env=info["env"],grid=info["scheme"],fit=info["fit"],job=job)
            n=conf["n"]
            np.testing.assert_array_equal(x["initial"][:n],b["initial"][ix])
            np.testing.assert_allclose(x["next_excess"][0,:,:n].T,flux[ix],atol=2.e-8,rtol=2.e-10)
            q,binvals,arr=instant(x)
            instant_rows.append(dict(key,**q))
            for k,(size,mean,rate) in enumerate(binvals):
                bins.append(dict(key,bin=k,n=size,probability=mean,rate=rate))
            for i,(limits,endpoints) in enumerate(zip(arr["p_bounds"],arr["angular"],strict=True)):
                details.append(dict(key,slot=i,lower=limits[0],upper=limits[1],tight_low=endpoints[0],
                                    tight_high=endpoints[1],valid=x["valid"][i],assigned=x["certificate"][i],
                                    derivative=x["observed"][i],expectation=x["mean"][i],proxy=x["proxy"][i]))
            rows,results=integrated(b["components"][ix],b["terminal"][ix],flux[ix])
            integrated_rows.extend(dict(key,**row) for row in rows)
            for i in range(n):
                y=results["measured"][i]
                z=results["work"][i]
                samples.append(dict(key,slot=i,linear_low=results["linear"][i,0],linear_high=results["linear"][i,1],
                                    full_low=z[0,0],full_high=z[0,1],half_low=z[1,0],half_high=z[1,1],
                                    ordered_low=results["ordered"][i],full=y[0],half=y[1]))
    rt.require(not expected,"missing switch")
    for name,values in (("instant",instant_rows),("starts",details),("period",integrated_rows),
                        ("period_starts",samples),("bins",bins)):
        rt.write_table(out/("rotation_"+name+".csv"),values)
        print(name,len(values))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("rk",type=Path)
    cli.add_argument("linear",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--starts",type=Path,help="For confirmation, requires a complete archive and release receipt")
    a=cli.parse_args()
    run(a.root,a.rk,a.linear,a.out,a.starts)
