"""Prediction diagnostics on the released start archive. Never changes the registered decisions."""
import argparse
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
import zipfile

import numpy as np
if __package__:
    from . import risk_tables as rt, risk_start_audit as audit, risk_block_audit as blocks
    from . import risk_confirm_control as ctl, risk_scorecheck as sc, risk_forecast_review as fr
else:
    import risk_tables as rt, risk_start_audit as audit, risk_block_audit as blocks
    import risk_confirm_control as ctl, risk_scorecheck as sc, risk_forecast_review as fr

PANELS=(("checked","prefix",fr.TASKS,sc.PREFIX,"reversal50","projected"),
        ("raw","prefix",fr.RAW,sc.PREFIX,"loss50","projected"),
        ("checked","pulse",sc.FLASH,sc.PULSE,"d50","temporal"))
SCOPES={**{k:(k,) for k in blocks.KNOWN+blocks.NOVEL},**blocks.GROUPS}
NA=np.nan


def inputs(rows,folder,env,kind):
    data={}
    for r in rows:
        if (r["env"],r["kind"])!=(env,kind):
            continue
        k=r["block"],r["condition"]
        rt.require(k not in data and r["n"]==256,"assignment")
        x=audit.archive(folder,r)
        data[k]={key:value for key,value in x.items() if key.startswith(("prefix_","pulse_"))
                 and key.split("_",1)[1] in ("loss","pred","prob","event","subset")}
    rt.require(set(data)=={(i,v) for i in range(blocks.N) for v in blocks.KNOWN+blocks.NOVEL},"missing panel")
    return data


def material(data,target,task,method,population):
    pieces={}
    for k,x in data.items():
        p=target+"_"
        part=(x[p+"loss"][task],x[p+"pred"][task,method],x[p+"event"][task],x[p+"prob"][task,method],
              x[p+"subset"][task] if population=="subset" else np.ones_like(x[p+"subset"][task]))
        pieces[k]=part,sc.scores(*part)[0]
    return pieces


def totals(units):
    columns=tuple(np.concatenate(q) for q in zip(*(x for x,_ in units),strict=True))
    z,bins=sc.scores(*columns)
    cells=[q for _,q in units]
    d=fr.selection_rates(cells)
    d["incomplete"]=sum(int(not np.isfinite(q["n"]) or q["invalid_event"]!=0) for q in cells)
    d.update(conditional_cov=NA,conditional_prediction_var=NA,excess_centered=NA)
    if d["incomplete"]:
        for k in ("two_class","constant_negative","constant_positive","empty","no_auc"):
            d[k]=NA
    if np.isfinite(z["brier"]):
        order=0.
        covariance=0.
        for (_,_,a,p,m),q in units:
            if not q["n"]:
                continue
            idx=m.astype(bool)
            v=p[idx]-p[idx].mean()
            order+=v@v
            covariance+=v@(a[idx]-a[idx].mean())
        d.update(conditional_cov=covariance/z["n"],conditional_prediction_var=order/z["n"],
                 excess_centered=d["conditional_centered"]-d["conditional_variance"])
        rt.require(abs(z["brier"]-d["conditional_bias"]-d["conditional_centered"])<1.e-11 and
                   abs(d["excess_centered"]-(order-2*covariance)/z["n"])<1.e-11,"Brier identity")
    return dict(z,**d),bins


def pairs(y,p):
    """Return [number of unlike outcome pairs, twice the concordant count with half credit for ties]."""
    lo=np.sort(p[y==0])
    hi=p[y==1]
    return np.array([lo.size*hi.size,np.searchsorted(lo,hi,"left").sum()+np.searchsorted(lo,hi,"right").sum()],
                    dtype=np.int64)


def partition(y,p):
    """One fit, common starts, one row per condition. Partition its positive-negative pairs exactly."""
    rt.require(y.ndim==2 and y.shape==p.shape and np.isin(y,(0,1)).all() and np.isfinite(p).all(),"rank inputs")
    all_pairs=pairs(y.ravel(),p.ravel())
    cell=sum(pairs(a,b) for a,b in zip(y,p,strict=True))
    matched=np.zeros(2,dtype=np.int64)
    for i,j in combinations(range(len(p)),2):
        delta=y[i].astype(float)-y[j]
        keep=delta!=0
        order=(p[i]-p[j])*delta
        matched[0]+=int(keep.sum())
        matched[1]+=2*int((order>0).sum())+int(((order==0)&keep).sum())
    return np.stack((cell,matched,all_pairs-cell-matched))


def ratio(a):
    return a[1]/(2*a[0]) if a[0]>0 else NA


def rank_view(records,scope,w,display):
    names=("same_cell","matched_other_condition","unmatched_other_condition","between_fits")
    z={}
    for k in names:
        z.update({k+s:NA for s in ("_pairs","_auc","_concordance2")})
        if k!="between_fits":
            z.update({k+s:NA for s in ("_lo","_hi","_zero_draws")})
    if display["incomplete"]:
        return z
    n=w.shape[1]
    y,p=[np.stack([[records[j,v][0][k] for v in scope] for j in range(n)]) for k in (2,3)]
    sections=np.stack([partition(a,b) for a,b in zip(y,p,strict=True)])
    all_pairs=pairs(y.ravel(),p.ravel())
    within=sections.sum(0)
    counts=np.vstack((within,all_pairs-within.sum(0)))
    rt.require(np.all(counts>=0) and np.all(counts[:,1]<=2*counts[:,0]),"rank partition")
    np.testing.assert_allclose([ratio(all_pairs),ratio(counts[0])],[display["auroc"],display["conditional_auc"]],
                               rtol=0,atol=1.e-12,equal_nan=True)
    for k,(key,c) in enumerate(zip(names,counts,strict=True)):
        z[key+"_pairs"],z[key+"_concordance2"]=c
        z[key+"_auc"]=ratio(c)
        if k==3:
            continue
        d=w@sections[:,k,:]
        z[key+"_zero_draws"]=int((d[:,0]==0).sum())
        if (d[:,0]>0).all():
            z[key+"_lo"],z[key+"_hi"]=np.quantile(.5*d[:,1]/d[:,0],[.025,.975])
    return z

def comparison(data,env,kind,target,task,head,name,models,scope,w):
    """Apply each scoring rule to all conditions first. Compare paired block averages second."""
    scores={}
    for loss in ("mae","brier"):
        for model in models:
            scores[loss,model]=np.array([np.mean([blocks.finite(data[env,j,kind,v][target][task][model][loss])
                                         for v in scope]) for j in range(len(w[0]))])
        scores[loss,"best_four"]=np.min(np.stack([scores[loss,m] for m in blocks.SIMPLE]),axis=0)
    for label in ("best_four",*(m for m in models if m!=head)):
        row=dict(env=env,history=kind,target=target,task=task,scope=name,head=head,reference=label,blocks=w.shape[1])
        for loss in ("mae","brier"):
            ref=scores[loss,label]
            est=scores[loss,head]
            delta=ref-est
            margin=(.98*ref-est) if loss=="mae" else delta-.002
            z=np.column_stack((ref,est,delta,margin))
            info=ctl.pool([dict(zip(("reference","model","improvement","margin"),r,strict=True)) for r in z],
                         ("reference","model","improvement","margin"),w)
            row.update({loss+"_"+k:v for k,v in info.items()})
            row.update({loss+"_wins":np.count_nonzero(delta>0),loss+"_margin_wins":np.count_nonzero(margin>0),
                        loss+"_invalid":np.count_nonzero(~np.isfinite(delta))})
        yield row


def describe(data,cells,env,panel,w,scopes=SCOPES):
    kind,target,tasks,models,endpoint,head=panel
    tables=dict(forecasts=[],forecast_bins=[],forecast_rank=[],forecast_pairs=[])
    for i,task in enumerate(tasks):
        for j,model in enumerate(models):
            key=dict(env=env,history=kind,target=target,task=task,method=model,
                     information="privileged" if model.startswith("true_") else "sensor_features")
            for pop in ("all","subset"):
                values=material(cells,target,i,j,pop)
                if pop=="all":
                    for (b,v),(_,q) in values.items():
                        ref=data[env,b,kind,v][target][task][model]
                        # Compare all archived statistics. Event variance is defined only on classified rows there.
                        calc={t:q[t] for t in ref}
                        if q["invalid_event"]:
                            calc["variance"]=NA
                        audit.match(ref,calc,(key,b,v))
                for name,scope in scopes.items():
                    sub=dict(key,scope=name,population=pop)
                    samples=[values[b,v] for b in range(w.shape[1]) for v in scope]
                    obs,cal=totals(samples)
                    tables["forecasts"].append(dict(sub,**obs))
                    if task==endpoint and pop=="all":
                        tables["forecast_rank"].append(dict(sub,pooled=obs["auroc"],**rank_view(values,scope,w,obs)))
                    for k,(n,avg,rate) in enumerate(cal):
                        tables["forecast_bins"].append(dict(sub,bin=k,n=n,probability=avg,rate=rate))
    for name,scope in scopes.items():
        tables["forecast_pairs"].extend(comparison(data,env,kind,target,endpoint,head,name,models,scope,w))
    return tables


def run(root,source,out):
    rows,_=blocks.load(root)
    data=blocks.blocks(rows)
    manager=nullcontext(source) if source.is_dir() else zipfile.ZipFile(source)
    final={}
    with manager as folder:
        for env in rt.ENV:
            w=ctl.weights(env)
            for kind in ("checked","raw"):
                cells=inputs(rows,folder,env,kind)
                for panel in PANELS:
                    if panel[0]==kind:
                        print(env,kind,panel[1],flush=True)
                        for k,v in describe(data,cells,env,panel,w).items():
                            final.setdefault(k,[]).extend(v)
    for k,v in final.items():
        rt.write_table(out/(k+".csv"),v)
        print(k,len(v))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("starts",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.starts,args.out)
