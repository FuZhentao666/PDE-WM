"""Offline paired future diagnostics. Unit of inference for conditional risks is a future draw, given its history."""
import argparse
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_tables as rt, risk_work as work, risk_registration as reg
else:
    import risk_tables as rt, risk_work as work, risk_registration as reg

REV="52baac2b65a397ef310c77ba69a878edb237cfcd"
ENDS=(100,200,500)
TASKS=("pulse","path")
METHODS={"pulse":("constant","sensor_norm","action_norm","ridge","temporal",
                  "true_norm","true_local","true_gap","true_error"),
         "path":("constant","sensor_norm","action_norm","ridge","increments","projected","true_gap")}


def read(root):
    m,x=rt.panel(root,"futures",label="suffix")
    ref,prior=rt.panel(root,"factors")
    jobs=m["jobs"]
    rt.require(m["revision"]==REV and m["receipt"]==reg.digest(jobs) and len(jobs)==192,"roster")
    rt.require(m["training"]["pulse"]==ref["training"],"pulse transfer")
    fits={}
    for y in m["training"]["path"]:
        env,i=y["env"],y["fit"]
        old=[a for a in ref["jobs"] if a["config"]["env"]==env and a["config"]["fit"]!=i]
        proof=[dict(job=a["job"],sha=a["attempts"][-1]["records"]) for a in old]
        rt.require(len(proof)==12 and y["used"]==proof and (env,i) not in fits,"holdout")
        fits[env,i]=True
    rt.require(len(fits)==6 and list(ENDS)==m["branch_h"],"training sets or dates")
    base={(c["env"],c["fit"]):j for j,a in enumerate(ref["jobs"]) if (c:=a["config"])["variant"]=="base"}
    keys=set()
    seeds=set()
    hashes=set()
    raw=set()
    for j,q in enumerate(jobs):
        c=q["config"]
        work.check_attempt(q,REV)
        info=q["attempts"][-1]
        rt.require(q["job"]==f"suffix_{j:04d}_{info['configuration'][:10]}" and
                   info["parent_exit"]["code"]==0 and info["parent_exit"]["pid"]==info["pid"],"attempt exit")
        e,i,t=c["env"],c["fit"],c["origin"]
        keys.add((e,i,t))
        seeds.add(c["future_seed"])
        rt.require(c["future_seed"]==733459431+int(e=="jets")*100019+i*503+t,"future assignment")
        k=base[e,i]
        z=ref["jobs"][k]
        rt.require(all(c[v]==z["config"][v] for v in ("env","fit","n","horizon","variant","initial","noise",
                                                      "scheme","proposal","policy")),"prefix source")
        rt.require(c["periods"]==[50] and c["stop"]==500 and c["draws"]==32 and c["role"]=="future_development"
                   and q["inputs"]==z["inputs"] and q["weights"]==z["weights"] and q["fields"]==74400,"pairing")
        rt.require(len(q["schedules"])==33 and q["schedules"][0]==q["drive"],"schedule shape")
        hashes.update(q["schedules"])
        raw.add(q["original"])
        np.testing.assert_allclose(x["prior_pulse"][j,-1],prior["net"][k,1,-1,t],atol=2.e-8,rtol=2.e-10)
        np.testing.assert_allclose(x["prior_path"][j],
                                   prior["cost"][k,2:,t]-prior["zero"][k,2:,t],atol=2.e-8,rtol=2.e-10)
    rt.require(len(seeds)==192 and keys=={(e,i,j) for e in rt.ENV for i in range(3) for j in range(32)},"origins")
    rt.require(m["repeated_starts"]==192-len(raw) and m["repeated_schedules"]==192*33-len(hashes),"repeats")
    rt.require(len(hashes)==192*33,"duplicate drives must be investigated before computing a bound")
    check(x,len(jobs),32)
    for k in TASKS:
        rt.require(tuple(m[k])==METHODS[k],"predictors")
    return m,x


def check(x,n,r):
    fee=.01*(x["command"]**2).mean(-1)
    rt.require(x["command"].shape==(n,8),"action shape")
    np.testing.assert_allclose(x["fee"],np.broadcast_to(fee[:,None,None],(n,3,1+r)),rtol=1.e-10,atol=1.e-14)
    for task,names in METHODS.items():
        val,ok,event=[x[task+k] for k in ("","_valid","_event")]
        rt.require(val.shape==ok.shape==event.shape==(n,3,r+1) and ok.dtype==bool,"targets")
        rt.require(np.isfinite(val[ok]).all() and np.array_equal(ok,np.isfinite(event)),"valid mask")
        pred=x[task+"_scores"]
        rt.require(pred.shape==(n,2,len(names)),"fixed forecasts")
        rt.require((~np.isfinite(pred[:,1])|((pred[:,1]>=0)&(pred[:,1]<=1))).all(),"probability")
        if task=="pulse":
            np.testing.assert_allclose(val[ok],(x["alignment"]+x["square"]+x["fee"])[ok],atol=2.e-8,rtol=2.e-10)
            rt.require((x["square"][ok]>=0).all(),"energy")
            event_def=val>0
        else:
            den=x["zero"]
            rt.require((np.isfinite(den[ok])&(den[ok]>0)).all(),"reference")
            rt.require(np.array_equal(x["favorable"][ok],x["local_savings"][ok]>0),"strict savings")
            event_def=(val>0)&x["favorable"]
        rt.require(np.array_equal(event[ok],event_def[ok]),"event definition")


def finite_mean(q):
    return q.mean() if np.isfinite(q).all() else np.nan


def floors(d,y,*,simultaneous=False):
    """Take all unordered pairs, then an independent-pair confidence check using fixed disjoint pairs."""
    d,y=np.asarray(d,float),np.asarray(y,float)
    rt.require(d.shape==y.shape and y.ndim==2 and len(y)>0 and y.shape[1]>=2 and y.shape[1]%2==0,"draws")
    n,r=d.shape
    a,b=np.triu_indices(r,1)
    ok=np.isfinite(y)
    rt.require(np.isin(y[ok],[0,1]).all() and np.isfinite(d[ok]).all(),"binary outcome")
    diff=np.abs(d[:,a]-d[:,b])
    live=ok[:,a]&ok[:,b]
    diff=np.where(live,diff,np.nan)
    mae=.5*finite_mean(diff)
    variance=.5*finite_mean(diff**2)
    discord=(y[:,a]!=y[:,b])&live
    complete=(ok[:,::2]&ok[:,1::2])
    independent=complete&(y[:,::2]!=y[:,1::2])
    brier=discord.mean()/2 if ok.all() else np.nan
    both=(y==0).any(1)&(y==1).any(1)
    # Balanced, bounded differences. No concentration claim for magnitudes.
    radius=.5*math.sqrt(math.log(4/.05)/(2*independent.size))
    lower=max(0.,independent.mean()/2-radius) if simultaneous else np.nan
    median=np.median(d,axis=1)
    empirical=finite_mean(np.where(ok,np.abs(d-median[:,None]),np.nan))
    empirical_class=finite_mean(np.minimum(y.mean(1),1-y.mean(1)))
    if ok.all():
        positive=y.sum(1)
        np.testing.assert_allclose([variance,brier],[np.var(d,axis=1,ddof=1).mean(),
                    (positive*(r-positive)/(r*(r-1))).mean()],rtol=1.e-11,atol=2.e-13)
        rt.require(empirical+max(1.e-10,mae*1.e-10)>=mae and empirical_class+1.e-10>=brier,"risk order")
    # Largest contribution from one history, with all fits still visible.
    contributions=diff.mean(1)/2.
    share=contributions.max()/(mae*n) if mae>0 else np.nan
    return dict(largest_mae_share=share,n=n,r=r,invalid=int((~ok).sum()),positives=int((y==1).sum()),base=finite_mean(y),
                mixed=int(both.sum()),constant_pos=int((y==1).all(1).sum()),constant_neg=int((y==0).all(1).sum()),
                pairs=discord.size,pairs_bad=int((~live).sum()),discordant=int(discord.sum()),
                disjoint=independent.size,disjoint_bad=int((~complete).sum()),different=int(independent.sum()),
                mae_floor=mae,mse_floor=variance,brier_floor=brier,event_lower=lower,
                empirical_mae=empirical,empirical_sign=empirical_class,
                mean=finite_mean(np.where(ok,d,np.nan)),max_abs=np.max(np.abs(np.where(ok,d,np.nan))),
                median_range=np.median(np.ptp(np.where(ok,d,np.nan),axis=1)))

def risks(d,y,pred,floor):
    y,pred=np.asarray(y,float),np.asarray(pred,float)
    d=np.where(np.isfinite(y),d,np.nan)
    f,p=pred[:,0,None],pred[:,1,None]
    mae=finite_mean(np.abs(d-f))
    mse=finite_mean((d-f)**2)
    brier=finite_mean((y-p)**2)
    sign=finite_mean(np.where(np.isfinite(d+f),(d>0)!=(f>0),np.nan))
    err=finite_mean(np.where(np.isfinite(y+p),(y==1)!=(p>.5),np.nan))
    second_moment=(d-f).mean(1)**2
    bias=finite_mean((y-p).mean(1)**2)
    r=y.shape[1]
    # Sample mean-square and Brier identities include a 1/r finite-sample correction.
    if np.isfinite(brier):
        np.testing.assert_allclose(brier,(1-1/r)*floor["brier_floor"]+bias,atol=1.e-12,rtol=1.e-11)
        rt.require(err+1.e-12>=floor["empirical_sign"],"fixed prediction across different labels")
    if np.isfinite(mae):
        np.testing.assert_allclose(mse,(1-1/r)*floor["mse_floor"]+second_moment.mean(),atol=1.e-10,rtol=1.e-11)
        rt.require(mae+1.e-10>=floor["empirical_mae"],"MAE below same-sample optimum")
    return dict(invalid_value=int((~np.isfinite(f)).sum()),invalid_prob=int((~np.isfinite(p)).sum()),
                mae=mae,mae_gap=mae-floor["mae_floor"],sign=sign,mse=mse,mse_gap=mse-floor["mse_floor"],
                brier=brier,brier_gap=brier-floor["brier_floor"],event_error=err,
                probability=finite_mean(p),predicted=finite_mean(f))


def summarize(m,x):
    configs=[q["config"] for q in m["jobs"]]
    env=np.array([c["env"] for c in configs])
    fit=np.array([c["fit"] for c in configs])
    origin=np.array([c["origin"] for c in configs])
    limits,scores,starts,refs=[],[],[],[]
    for task in TASKS:
        for j,h in enumerate(ENDS):
            val=x[task][:,j,1:]
            y=x[task+"_event"][:,j,1:]
            count=x[task+"_valid"][:,j,1:]
            for i,c in enumerate(configs):
                f=floors(val[i:i+1],y[i:i+1])
                starts.append(dict(env=env[i],fit=fit[i],origin=origin[i],task=task,h=h,accepted=x["accepted"][i],
                                   saving=x["saving"][i],gap=x["gap"][i],**f))
            for e in rt.ENV:
                select=env==e
                prior=x["prior_"+task][select,j]
                now=x[task][select,j,0]
                good=x[task+"_valid"][select,j,0]&np.isfinite(prior)
                refs.append(dict(env=e,task=task,h=h,n=int(select.sum()),unavailable=int((~good).sum()),
                                 mismatch=int((good&((prior>0)!=(now>0))).sum()),
                                 mae=finite_mean(np.where(good,np.abs(now-prior),np.nan)),
                                 prefix_flips=int(x["disagree"][select].sum()),
                                 histories=int((x["disagree"][select]>0).sum()),
                                 max_action=x["maxdiff_action"][select].max(),max_cost=x["maxdiff_cost"][select].max(),
                                 max_reading=x["maxdiff_y"][select].max(),max_zero=x["maxdiff_zero"][select].max()))
                all_groups=[("all",select)]+[("fit"+str(i),select&(fit==i)) for i in range(3)]
                if task=="pulse":
                    all_groups.extend([("accepted",select&x["accepted"]),("rejected",select&~x["accepted"])])
                for level,mask in all_groups:
                    if not mask.any():
                        continue
                    confirm=level=="all" and h==500
                    key=dict(env=e,task=task,h=h,level=level)
                    d,b=val[mask],y[mask]
                    f=floors(d,b,simultaneous=confirm)
                    denom=x["zero"][mask,j,1:]
                    alarm=x["alarm"][mask,j,1:]
                    adverse=int((~count[mask]|(d>0)).sum())
                    gain=finite_mean(-100*d/denom) if task=="path" and count[mask].all() else np.nan
                    limits.append(dict(**key,**f,alarm=int(alarm.sum()),adverse=adverse,gain=gain))
                    if h==500:
                        for l,method in enumerate(m[task]):
                            scores.append(dict(**key,method=method,**risks(d,b,x[task+"_scores"][mask,:,l],f)))
    return dict(future_floors=limits,future_risks=scores,future_origins=starts,future_replay=refs)


def main(root,out):
    m,x=read(root)
    result=summarize(m,x)
    for name,rows in result.items():
        rt.write_table(out/(name+".csv"),rows)
    print([(k,len(v)) for k,v in result.items()])
    print(len(m["jobs"]),"historical prefixes",sum(q["fields"] for q in m["jobs"]),"field periods")
    print(sum(a["seconds"] for q in m["jobs"] for a in q["attempts"])/3600,"CPU process hours")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
