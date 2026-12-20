"""Validate prediction labels, refit projected increments, and distinguish mixture and conditional performance."""
from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np
if __package__:
    from . import risk_tables as rt
    from . import risk_scorecheck as sc
else:
    import risk_tables as rt
    import risk_scorecheck as sc


OLD={"pre_lofo":"factors","pre_phase":"phase","pre_transportfit":"transportfit"}
CASES={"factors":6,"phase":2,"transportfit":5,"senstrain":6,"sensx":5,"modes":2}
TASKS=("loss20","loss50","reversal20","reversal50")
RAW=("loss20","loss50","flip20","flip50")
BRANCH=sc.FLASH+TASKS+("failure20","failure50")


def release(root,tag):
    if tag in OLD:
        return rt.panel(root,tag,label=tag[4:])
    return rt.panel(root,tag)


def check_labels(r,parent,raw=False):
    def take(k):
        a=parent[k]
        return a[:,0] if raw else a
    cost,zero=take("cost"),take("zero")
    valid=take("valid")[-1]
    outcome=np.where(valid,cost[-1]-zero[-1],np.nan)
    mask=np.where(take("valid")[:2],cost[:2]<zero[:2],np.nan)
    rt.require((r["valid"]==valid).all(),"label validity")
    np.testing.assert_allclose(r["loss"],np.broadcast_to(outcome,r["loss"].shape),rtol=2.e-10,
                               atol=2.e-8,equal_nan=True)
    sc.agree(r["subset"],np.vstack((mask,mask)),"prefix clock")
    loss=np.where(valid,outcome>0,np.nan)
    if raw:
        reverse=np.where(np.isfinite(mask)&valid,(mask==1)&(outcome>0),np.nan)
    else:
        rt.require(not r["feedback_mismatch"].any(),"actual charges")
        favorable=r["favorable"]
        rt.require(not np.any(favorable&(r["local_total"]<=0)),"zero local savings")
        reverse=np.tile(np.where(valid,favorable&(outcome>0),np.nan),(2,1))
    sc.agree(r["event"],np.vstack((loss,loss,reverse)),"event definition")


def check_pulse(a,z):
    rt.require(not a["pulse_mismatch"].any() and not a["feedback_mismatch"].any(),"replay discrepancy")
    ok=z["valid_branch"][:,-1]
    np.testing.assert_allclose(a["loss"][:3],np.where(ok,z["net"][:,-1],np.nan),
                               atol=2.e-8,rtol=2.e-10,equal_nan=True)
    sc.agree(a["event"][:3],np.where(ok,z["net"][:,-1]>0,np.nan),"pulse signs")
    sc.agree(a["subset"][:3],z["accepted"],"pulse selection")


def held(training,job):
    c=job["config"]
    ids=[i for i,q in enumerate(training) if q["config"]["env"]==c["env"] and q["fit"]!=job["fit"]]
    fits={tuple(training[i]["fit"]) for i in ids}
    rt.require(len(fits) in (2,3) and len(ids)==6*len(fits),"incomplete training")
    for i in ids:
        q=training[i]
        rt.require(q["inputs"]!=job["inputs"] and q["weights"]["contrast"]!=job["weights"]["contrast"]
                   and not {q["config"][k] for k in ("initial","noise")}&{c[k] for k in ("initial","noise")},
                   "fit overlap")
        if "starts" in q and "starts" in job:
            rt.require(q["starts"]!=job["starts"] and q["projected"]!=job["projected"],"initial overlap")
    return ids


def block_info(physical,job):
    c=job["config"]
    key=(c["env"],c["fit"],c["variant"])
    rt.require(c["horizon"]==500 and c["n"]==64 and c["proposal"]=="contrast" and
               c["scheme"]=="low","forecast protocol")
    return dict(panel=physical,env=key[0],fit=key[1],variant=key[2],job=job["job"])


def validate_prefix(root,tag,reference,train):
    m,x=release(root,tag)
    raw=tag not in OLD
    panel=OLD.get(tag,tag)
    q=m if raw else m["prefix"]
    tasks=RAW if raw else TASKS
    p="prefix_" if raw else ""
    rt.require(tuple(q["methods"])==sc.PREFIX and tuple(q["metrics"])==sc.FIELDS and
               tuple(q["tasks"])==tasks,"prefix definitions")
    jobs=m["jobs"]
    training,tdata=train
    training=training["jobs"]
    if m["training"]!="jobs":
        rt.require(training==m["training"],"teacher data")
    tdata=sc.columns(tdata,p)
    roster,parent=reference
    ref={(j["config"]["env"],j["config"]["fit"],j["config"]["variant"]):i for i,j in enumerate(roster["jobs"])}
    rt.require(len(jobs)==len(ref),"unequal assigned groups")
    split={}
    if not raw:
        for v in m["splits"]:
            for i in v["testing"]:
                rt.require(i not in split,"repeated fold")
                split[i]=v
    profiles=[]
    errors=[]
    forecasts=[]
    refits={}
    for i,job in enumerate(jobs):
        row=block_info(panel,job)
        k=ref.pop((row["env"],row["fit"],row["variant"]))
        j=roster["jobs"][k]
        rt.require(all(j[name]==job[name] for name in ("fit","weights","inputs")),"different physical input")
        if not raw:
            rt.require(j["job"]==job["job"] and j["config"]==job["config"],"pulse origin mismatch")
        a=sc.columns(x,p,i)
        ids=held(training,job)
        if not raw:
            rt.require(split[i]["training"]==ids and split[i]["fit"]==job["fit"],"fold mismatch")
        count=3 if panel in ("transportfit","sensx") else 2
        rt.require(a["fit_blocks"]==count and a["fit_size"]==len(ids)*64 and a["fit_starts"]==count*64
                   and len(ids)==count*6,"wrong block count")
        rt.require(not a["fit_failed"].any() and not a["fit_invalid"].any(),"incomplete development training")
        if tuple(ids) not in refits:
            refits[tuple(ids)]=sc.refit_projected(tdata,ids)
        dr,dp=sc.check_refit(refits[tuple(ids)],a)
        errors.append(dict(row,train_blocks=count,train_starts=count*64,train_rows=len(ids)*64,
                           cost_error=dr,probability_error=dp))
        check_labels(a,sc.columns(x,"",i) if raw else sc.columns(parent,"",k),raw)
        if not raw:
            for key in ("event","loss","subset"):
                sc.agree(a[key],parent["forecast_"+key][k,3:7],"prefix vs fixed label")
        rows=sc.verify(a,tasks,sc.PREFIX)
        for r in rows:
            profiles.append(dict(row,model="prefix",**r))
        forecasts.append((row,a))
    return profiles,errors,forecasts


def validate_pulse(panel,m,x):
    meta=m["forecast"]
    rt.require(tuple(meta["methods"])==sc.PULSE and tuple(meta["metrics"])==sc.FIELDS and
               tuple(meta["tasks"])==BRANCH,"pulse definitions")
    profiles=[]
    cases=[]
    for i,job in enumerate(m["jobs"]):
        row=block_info(panel,job)
        a=sc.columns(x,"forecast_",i)
        teach=m["training"][row["env"]]["training"]
        rt.require(len(teach)==3 and a["fit_size"]==192 and not a["fit_failed"].any()
                   and not a["fit_invalid"].any() and a["fit_veto"] and not a["transfer"],"branch teacher")
        for t in teach:
            rt.require(t["inputs"]!=job["inputs"] and t["config"]["variant"]=="base" and
                       t["config"]["policy"]=="veto" and t["config"]["env"]==row["env"],"pulse split")
        check_pulse(a,sc.columns(x,"",i))
        profiles.extend(dict(row,model="base_only",**r) for r in sc.verify(a,BRANCH,sc.PULSE))
        cases.append((row,a))
    return profiles,cases


def selection_rates(groups):
    """Separate the mean shift within each fit and condition from variation about its own mean."""
    all_ok=all(np.isfinite(z["n"]) and z["invalid_event"]==0 for z in groups)
    total=sum(z["n"] for z in groups)
    d=dict(cells=len(groups),two_class=0,constant_negative=0,constant_positive=0,empty=0,
           no_auc=0,conditional_auc=sc.NA,conditional_bias=sc.NA,conditional_centered=sc.NA,
           conditional_variance=sc.NA)
    if not all_ok:
        return d
    d["empty"]=sum(z["n"]==0 for z in groups)
    d["constant_negative"]=sum(z["n"]>0 and z["positives"]==0 for z in groups)
    d["constant_positive"]=sum(z["n"]>0 and z["positives"]==z["n"] for z in groups)
    mixed=[z for z in groups if 0<z["positives"]<z["n"]]
    d["two_class"]=len(mixed)
    d["no_auc"]=len(groups)-len(mixed)
    if mixed:
        w=[r["positives"]*(r["n"]-r["positives"]) for r in mixed]
        d["conditional_auc"]=np.average([z["auroc"] for z in mixed],weights=w)
    if total:
        for term in ("bias","centered","variance"):
            d["conditional_"+term]=sum(z[term]*z["n"] for z in groups if z["n"])/total
    return d


def summarize(panel,model,forecasts,tasks,methods):
    """Pooled ranks are descriptive over the named mixture. Cells preserve the original block and setting."""
    views=defaultdict(list)
    expected=CASES[panel]
    fits=1 if panel in ("transportfit","sensx") else 3
    for head,values in forecasts:
        views[head["env"],head["variant"]].append((head,values))
        views[head["env"],"ALL"].append((head,values))
    rt.require(len(views)==2*(expected+1),"missing physical conditions")
    for (env,variant),items in views.items():
        unique={(r["fit"],r["variant"]) for r,_ in items}
        rt.require(len(unique)==len(items)==fits*(expected if variant=="ALL" else 1),"missing assignments")
        for i,task in enumerate(tasks):
            for j,method in enumerate(methods):
                for pop in ("all","subset"):
                    bits=[]
                    cells=[]
                    for head,x in items:
                        member=x["subset"][i] if pop=="subset" else np.ones_like(x["subset"][i])
                        part=(x["loss"][i],x["pred"][i,j],x["event"][i],x["prob"][i,j],member)
                        cells.append(sc.scores(*part)[0])
                        bits.append(part)
                    joined=tuple(np.concatenate(t) for t in zip(*bits,strict=True))
                    estim,cal=sc.scores(*joined)
                    decomp=selection_rates(cells)
                    if np.isfinite(estim["brier"]):
                        rt.require(abs(estim["brier"]-decomp["conditional_bias"]-
                                       decomp["conditional_centered"])<1.e-11,"decomposition")
                    yield dict(panel=panel,model=model,env=env,variant=variant,task=task,method=method,
                               population=pop,fits=fits,**estim,**decomp)


def run(root,out):
    stats=[]
    checked=[]
    tables=[]
    teacher=release(root,"pre_lofo")
    sensor=release(root,"senstrain")
    for tag in (*OLD,"senstrain","sensx"):
        raw=tag not in OLD
        panel=OLD.get(tag,tag)
        ref=release(root,OLD.get(tag,"factors" if tag=="senstrain" else "transportfit"))
        rows,errors,cases=validate_prefix(root,tag,ref,sensor if raw else teacher)
        stats.extend(rows)
        checked.extend(errors)
        tables.extend(summarize(panel,"prefix",cases,RAW if raw else TASKS,sc.PREFIX))
    for panel in ("factors","phase","transportfit","modes"):
        rows,cases=validate_pulse(panel,*release(root,panel))
        stats.extend(rows)
        tables.extend(summarize(panel,"base_only",cases,BRANCH,sc.PULSE))
    for name,rows in (("forecast_cells",stats),("forecast_refits",checked),("forecast_scores",tables)):
        rt.write_table(out/(name+".csv"),rows)
        print(name,len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    opts=cli.parse_args()
    run(opts.root,opts.out)
