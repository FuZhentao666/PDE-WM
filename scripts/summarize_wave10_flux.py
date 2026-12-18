"""Paired fluid-work contributions and score changes across pre-existing controllers."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import export_wave10_flux as export,export_wave10_substeps as parent
from scripts.export_wave10_flux import DEST,flux,CHECKS,require
from pde_wm.wave10.records import Group,same,cost,read_records,finite
from pde_wm.wave10.study import seed_rows,write_gz,write_csv
from pde_wm.wave10.statistics import _estimates,DEFAULT_B,DEFAULT_SEED

TERMS=(*flux.BUDGET,"effort","accumulation")
POLICIES=flux.POLICIES
METHODS=flux.METHODS


def read_controls(out,results):
    canonical={r["experiment_id"]:r for r in read_records(results,["e4"])}
    strict={}
    for r,field,levels,hit in parent.records(results/"wave10_archive/substeps"):
        c=r["configuration"]
        if c["rule"]=="strict":
            strict[c["source"]]=(r["metrics"],field,hit)
    limits=json.loads((results/"wave10_archive/failure/growth_bounds.json").read_text(encoding="utf-8"))
    cross,bridge,data,groups={},[],defaultdict(dict),defaultdict(Group)
    repeats=0
    for row,y,(levels,low,high) in export.records(out):
        c=row["configuration"]
        m=row["metrics"]
        e,s,arm,kind,t=c["env"],c["schedule"],c["treatment"],c["method"],c["seed"]
        original=canonical[c["source"]]
        q=original["metrics"]
        reference=(m["input_id"],m["pair_id"],m["zero"],m["nominal_dt"],m["nominal_substeps"],m["period"])
        require(cross.setdefault((e,s),reference)==reference and q["input_id"]==m["input_id"] and
                q["pair_id"]==m["parent"] and original["configuration"]==row["parent_configuration"] and
                q.get("checkpoint_state")==m["checkpoint"] and m["period"]==q["period"] and
                m["nominal_dt"]==q["pde_dt"] and m["nominal_substeps"]==q["pde_substeps"] and
                abs(m["bound"]-limits[e]["step"])<1.e-6,"Incorrect evaluation, time or training population")
        if arm in ("zero","base") or arm=="projection" and t==42 and kind=="ph":
            if arm=="projection":
                matches=[k for k in strict if canonical[k]["configuration"]["env"]==e and
                         canonical[k]["configuration"]["schedule"]==s and strict[k][0]["privileged"]]
                require(len(matches)==1,"Missing privileged comparator")
                key=matches[0]
            else:
                key=c["source"]
            old,x,ceiling=strict.pop(key)
            require(old["checkpoint"]==m["checkpoint"] and old["input_id"]==m["input_id"],
                    "Changed controller at the earlier ceiling")
            k=int(np.argwhere(ceiling.any(0))[0,0]) if ceiling.any() else 500
            require(same(x[:,:k+1],y[:,:k+1]) and np.array_equal(ceiling[:,:k+1],low[:,:k+1]),
                    "Different history before the first binding cap")
            eq=old["action_sha256"]==m["action_sha256"]
            require(k<500 or eq,"Unexpected intervention in a non-binding cell")
            bridge.append(dict(current=c["experiment_id"],original=key,env=e,schedule=s,method=kind,
                               training=t,arm=arm,identical_periods=k,old_binding=int(ceiling.sum()),
                               old_binding_paths=int(ceiling.any(1).sum()),new_binding=int(high.sum()),
                               new_binding_paths=int(high.any(1).sum()),actions_identical=int(eq)))
        z=e,s,kind,arm
        require(t not in data[z],"Duplicate training label")
        data[z][t]=dict(m=m,segments=row["segments"],id=c["experiment_id"],old=low,cap=high,levels=levels,
                         rounding=row["max_rounding"],closure=row["max_closure"],finite=row["finite_periods"])
        groups[z].add(42,t,m,c["experiment_id"])
        repeats+=len(row["earlier_attempts"])
    require(not strict and len(bridge)==36 and len(data)==76 and len(cross)==4,"Incomplete coverage")
    panels={}
    for e,s in cross:
        for kind in (*METHODS,"zero"):
            for arm in (POLICIES if kind!="zero" else ("zero",)):
                z=e,s,kind,arm
                seeds=(42,) if kind in ("zero","linear") else (42,43,44)
                require(tuple(sorted(data[z]))==seeds,"Unbalanced historical labels")
                for h in CHECKS:
                    p=groups[z].horizon(h,32)
                    panels[z+(h,)]=p
    return panels,data,bridge,repeats


def contribution(a,b,h):
    """Per-start signed percentage points, positive is favorable to a.

    Each total component is the reference minus controller integrand, repeated
    H-t+1 times for a field increment. Both nominal denominators must match.
    """
    ma,mb=a["m"],b["m"]
    x,y=ma["by_horizon"][str(h)],mb["by_horizon"][str(h)]
    zero=cost(x["zero_cost"])
    require(ma["pair_id"]==mb["pair_id"] and same(zero,cost(y["zero_cost"])) and same(ma["initial"],mb["initial"]),
            "Different initial state or denominator")
    ca,cb=cost(x["raw_cost"]),cost(y["raw_cost"])
    ok=np.isfinite(ca)&np.isfinite(cb)&np.isfinite(zero)&(zero>0)
    factor=np.divide(100.,zero,where=ok,out=np.full(len(zero),np.nan))
    va,vb=ma["balance"][str(h)],mb["balance"][str(h)]
    rows={k:(cost(vb[k])-cost(va[k]))*factor for k in (*TERMS,*flux.PARTS)}
    gap=(cb-ca)*factor
    total=sum(rows[k] for k in TERMS)
    estimate=sum(rows[k] for k in flux.PARTS)
    for expected,pred in ((gap,total),(rows["input"],estimate)):
        require(np.allclose(pred,expected,rtol=1.e-8,atol=1.e-8,equal_nan=True),
                "Contribution identity failed")
    return dict(gain=gap,**rows)


def panel_terms(data,k,reference):
    a=k[:4]
    b=reference[:4]
    h=k[4]
    xs=sorted(data[a])
    ys=sorted(data[b])
    require(xs==ys or len(ys)==1,"Unpaired label")
    parts=[contribution(data[a][t],data[b][ys[0] if len(ys)==1 else t],h) for t in xs]
    return {u:np.stack([q[u] for q in parts])[None] for u in parts[0]}


def path_stats(subset):
    rows=[]
    for t in sorted(subset):
        v=subset[t]
        a,b=v["m"]["by_horizon"]["50"],v["m"]["by_horizon"]["500"]
        short,long=cost(a["gain"]),cost(b["gain"])
        rows.append(dict(early_good=short>0.,reversal=(short>0)&((long<0)|~np.isfinite(long)),
                         any_excess=np.asarray(v["m"]["first_excess"])>0,
                         exceeds_old=v["old"].any(1),binding=v["cap"].any(1),
                         level=v["levels"].mean(1)))
    return {u:np.stack([q[u] for q in rows])[None] for u in rows[0]}


def comparisons(panels,data):
    for k,p in sorted(panels.items()):
        e,s,method,arm,h=k
        yield "groups",k,p,None
        if h==500:
            yield "risks",k,path_stats(data[k[:4]]),None
        if arm=="zero":
            continue
        others=[("zero","zero")]
        if arm!="base":
            others.append((method,"base"))
        if method=="ph":
            others.extend([("gru",arm),("linear",arm)])
        for model,treat in others:
            ref=(e,s,model,treat,h)
            yield "effects",k+(model,treat),p,panels[ref]
            if (h in (50,200,500) and (treat=="zero" or model==method)):
                yield "terms",k+(model,treat),panel_terms(data,k,ref),None


def compute(task):
    tag,k,a,b=task
    if tag=="groups":
        value=a.summarize()
    elif tag=="effects":
        value=a.compare(b)
    else:
        shape=next(iter(a.values())).shape
        value=_estimates(a,shape,DEFAULT_B,DEFAULT_SEED)
        value["n"]=int(np.prod(shape))
    return tag,"/".join(map(str,k)),value


def publish(out,results,workers):
    panels,data,bridge,repeats=read_controls(out,results)
    assigned=list(comparisons(panels,data))
    print("Paired",len(panels),"groups",len(assigned),"summaries including contrasts",flush=True)
    summary={k:{} for k in ("groups","risks","effects","terms")}
    def consume(iterator):
        for tag,key,value in iterator:
            require(key not in summary[tag],"Duplicate metric")
            summary[tag][key]=value
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            consume(pool.map(compute,assigned,chunksize=4))
    else:
        consume(map(compute,assigned))
    seed=[r for k,p in sorted(panels.items()) for r in seed_rows(p,"/".join(map(str,k)))]
    write_csv(out/"by_seed.csv",seed)
    write_csv(out/"ceiling.csv",bridge)
    for tag,values in summary.items():
        items=[]
        for key,x in sorted(values.items()):
            v=dict(key=key,n=x["n"])
            for name,r in x.items():
                if isinstance(r,dict) and "estimate" in r:
                    v[name]=r["estimate"]
                    v[name+"_lo"],v[name+"_hi"]=r["ci95"] or (None,None)
            items.append(v)
        write_csv(out/(tag+".csv"),items)
    ids,means,paths=[],[],[]
    metrics=sorted({k for series in data.values() for o in series.values() for seg in o["segments"].values()
                    for k in seg["metrics"]})
    for (e,s,m,r),series in sorted(data.items()):
        for t,v in sorted(series.items()):
            header=dict(env=e,schedule=s,method=m,treatment=r,seed=t,experiment_id=v["id"])
            ids.append(dict(**header,old_cap=int(v["old"].sum()),cap=int(v["cap"].sum()),
                            steps=int(v["levels"].sum())*v["m"]["nominal_substeps"],
                            closure=v["closure"],rounding=v["rounding"],finite=v["finite"]))
            for end,seg in v["segments"].items():
                entry=dict(**header,start=seg["start"],stop=int(end))
                means.append(dict(**entry,**{k:finite(cost(seg["metrics"][k]).mean()) if k in seg["metrics"]
                                             else None for k in metrics}))
            for h in (50,200,500):
                values=contribution(v,data[e,s,"zero","zero"][42],h)
                for j in range(32):
                    paths.append(dict(**header,h=h,path=j,**{k:finite(a[j]) for k,a in values.items()}))
    write_csv(out/"by_run.csv",ids)
    write_csv(out/"windows.csv",means)
    write_csv(out/"path_contributions.csv",paths)
    validation=dict(B=DEFAULT_B,seed=DEFAULT_SEED,earlier_attempts=repeats,bridges=len(bridge),
                    closed_jobs=len(ids),periods=len(ids)*16000,finite_periods=sum(q["finite"] for q in ids),
                    largest_normalized_residual=max(q["rounding"] for q in ids),
                    max_balance_error=max(q["closure"] for q in ids),ceiling_events=sum(q["cap"] for q in ids))
    print(validation)
    write_gz(out/"summary.json.gz",dict(validation=validation,**summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(1)
    publish(a.out,a.results,a.workers)
