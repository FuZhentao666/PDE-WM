#!/usr/bin/env python3
"""Analyze the complete, registered crossed simulation. No search and no partial release."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10 import internal_study as plan
from pde_wm.wave10.locked_evidence import get_rows,require,tag,OUTCOME
from pde_wm.wave10.records import finite,same
from pde_wm.wave10.study import Book,write_csv,digest
from pde_wm.wave10.statistics import DEFAULT_SEED,_replicates

FIXED=("zero","fir","kf_state","kf_joint","load_filter","dmdc","zero_res","linear")
CUTS=(0,10,20,50,100,200,250,500)
PRIMARY=12
B=20000


def scope(c):
    subset=tag(c) in ("internal_cpu_shift","internal_gpu_shift","internal_task_cpu",
                      "internal_task_refine") or tag(c).startswith("internal_harmonic_")
    return (plan.DATA_SEEDS[:3],plan.SEEDS[:5]) if subset else (plan.DATA_SEEDS,plan.SEEDS)


def primary_key(e,device="bw",layout="default"):
    return "/".join([e,plan.main_condition(e)["schedule"],"r1_x1",device,layout])


def suite(c):
    return "/".join((c["env"],c["schedule"],f"r{c.get('refine',1)}_x{c.get('intensity',1.):g}",
                     "cpu" if c.get("device","cpu")=="cpu" else "bw",c.get("sensors","default")))


def label(obj,s,cov="extended",law="history"):
    return "_".join(map(str,[obj,cov,s,law])).removesuffix("_history")


def arms(c):
    """Derive every arm, including the one fixed untreated control, only from the registry."""
    if c["kind"]=="panel":
        yield "zero","zero",True
        for a in c["arms"]:
            name="_".join(map(str,a))
            yield name.removesuffix("_history"),name,a[0] in FIXED
    elif c["kind"]=="eval":
        m=c["method"]
        if c["mode"] in ("observer","subspace"):
            yield f'{m}_{c["mode"]}_{c["objective"]}',None,False
        else:
            suffix="_fixed" if c["mode"]=="fixed" else ""
            if c["policy"]=="work":
                suffix+=f'_work_{c["scale"]}'
            yield m+suffix,None,m in FIXED
    elif c["kind"]=="switch":
        for k in c["cuts"]:
            yield "cut"+str(k),str(k),k==0


def endpoint(c,name):
    return suite(c)+"/"+name


def horizons(key):
    e,s,r,device,layout,arm=key.split("/")
    if s in ("id","ood"):
        return (20 if e=="ks" else 16,)
    if layout=="default" and r=="r1_x1" and s==plan.main_condition(e)["schedule"]:
        return (20,50,100,200,500)
    return (20,500)


def prefix_events(raw):
    """Replay has no estimator. Attribute source alarms only while that policy was active."""
    for row in raw.values():
        c=row["configuration"]
        if c["kind"]!="switch":
            continue
        full=raw[c["source"]]["metrics"]["rows"][c["target"]]
        for k,item in row["metrics"]["rows"].items():
            cut=int(k)
            if not cut:
                continue
            merged=dict(item)
            for event in ("first_latent","first_nonfinite"):
                t=np.asarray(full[event],dtype=int)
                require(len(t)==c["n"],"Inconsistent prefix alarms")
                before=np.where((t>0)&(t<=cut),t,c["horizon"]+1)
                if item.get(event) is not None:
                    u=np.asarray(item[event],dtype=int)
                    before=np.minimum(before,np.where(u>0,u,c["horizon"]+1))
                merged[event]=np.where(before>c["horizon"],-1,before).tolist()
            row["metrics"]["rows"][k]=merged


def catalog():
    """Model-independent registration of sample axes, shards and repeated controls."""
    panels=defaultdict(set)
    axes={}
    entries=[]
    marks=set()
    for phase in plan.PHASES:
        for c in plan.recipes(phase):
            if c["kind"] not in OUTCOME:
                continue
            ds,training=scope(c)
            for name,original,fixed in arms(c):
                k=endpoint(c,name)
                t=42 if fixed else c.get("observer_seed",c["seed"])
                seeds=(42,) if fixed else training
                require(t in seeds and c["ds"] in ds,"Training or dataset assignment changed")
                require(axes.setdefault(k,(ds,seeds))==(ds,seeds),"Two distinct trial designs merged")
                panels[suite(c)].add(name)
                mark=(k,c["ds"],t,c.get("offset",0))
                if mark in marks:
                    require(name in ("zero","cut0"),"Missing treatment distinction "+k)
                marks.add(mark)
                entries.append((k,c,original,t,name in ("zero","cut0")))
    for k,(datasets,seeds) in axes.items():
        offsets=range(0,plan.N,plan.SLICE) if k.split("/")[3]=="cpu" else (0,)
        for d in datasets:
            for t in seeds:
                for offset in offsets:
                    require((k,d,t,offset) in marks,"Missing registered path "+k)
    return panels,axes,entries


def core_pairs(e,names):
    scale=plan.MAIN[e]
    c,s,d,f,joint,kf=[label(a,scale) for a in ("contrast","state","direct","fir","kf_joint","kf_state")]
    cp=label("contrast",.25,law="forcing_span")
    pairs={(c,b) for b in ("zero",s,d,f,kf,joint,"ph","ph_fixed","free","lowrank","linear",
                              "linear_fixed","gru","dmdc","zero_res",label("rank",scale))}
    pairs.update((a,b) for a,b in ((d,s),(d,f),(s,f),(joint,kf),(joint,f),(d,joint),(f,"zero"),(d,"zero")))
    for m in ("linear","free","ph","gru"):
        pairs.update([(m+"_fixed",m),(m+"_work_"+str(scale),m),(c,m+"_work_"+str(scale))])
        for mode in ("subspace","observer"):
            a=f"{m}_{mode}_contrast"
            pairs.update([(a,f"{m}_{mode}_state"),(a,m),(a,c),(f"{m}_{mode}_state",m)])
        pairs.add((f"{m}_subspace_contrast",f"{m}_observer_contrast"))
    for m in ("linear","free","lowrank","gru","dmdc","zero_res","zero"):
        pairs.add(("ph",m))
        pairs.add(("ph_fixed",m))
        pairs.add(("ph_fixed",m+"_fixed"))
        pairs.add((cp,m))
    for a in ("state","direct","contrast","fir","kf_joint","kf_state"):
        main=label(a,scale)
        pairs.update([(main,label(a,scale,"offline")),(label(a,.5),label(a,.25))])
        for q in (.25,.5):
            pairs.add((label("contrast",q),label(a,q)))
            pairs.add((label(a,q),"zero"))
    for other in names:
        if other.startswith("contrast_extended_0.25_") or other in ("zero",c,s,d,f):
            pairs.add((cp,other))
    for obj in ("direct","state","fir"):
        a=label(obj,.25,law="forcing_span")
        pairs.update([(cp,a),(a,label(obj,.25)),(a,"zero")])
    for q in (.5,1.):
        load=label("load_filter",q,"forcing","forcing_span")
        recurrent=label("direct",q,"forcing","forcing_span")
        for a in (load,recurrent):
            pairs.update((a,b) for b in ("zero",cp,c,d,label("direct",.5),f,joint))
        pairs.add((load,recurrent))
    for a in ("load_filter","direct"):
        pairs.add((label(a,1.,"forcing","forcing_span"),label(a,.5,"forcing","forcing_span")))
    pairs.add((label("load_filter",1.,"forcing","forcing_span"),label("direct",.5,"forcing","forcing_span")))
    for a,b in [*zip(CUTS,CUTS[1:]),(50,250)]:
        pairs.add((f"cut{b}",f"cut{a}"))
        pairs.add((f"cut{b}","cut0"))
    return sorted((a,b) for a,b in pairs if a in names and b in names and a!=b)


def primary_keys():
    result=[]
    for e in plan.ENVS:
        ref=primary_key(e)
        s=plan.MAIN[e]
        for b in ("zero","state","direct","fir"):
            result.append((e,b,ref+"/"+label("contrast",s)+"/h500",
                           ref+"/"+("zero" if b=="zero" else label(b,s))+"/h500"))
    require(len(set(result))==PRIMARY,"Wrong number of primary contrasts")
    return result

def calibrated_sites(raw):
    """Verify modality and model refits, including the two distinct DMDc state spaces."""
    seen,models,observations={}, {}, {}
    for r in raw.values():
        c,m=r["configuration"],r["metrics"]
        k=c["kind"]
        if k not in ("eval","panel"):
            continue
        mesh=c.get("sensors","default")
        ref=(c["env"],c["ds"],mesh)
        if k=="panel":
            cid=m["coordinate_id"]
        elif mesh!="default":
            a=m["measurement_model"]
            require(a["sensors"]==mesh and a["training_ds"]==c["ds"],"Sensor refit changed datasets")
            cid=a["coordinates"]
            cols=("classical_C","classical_R") if c["method"]=="dmdc" else ("C","R","K")
            design=tuple(a[j] for j in cols)
            require(models.setdefault((*ref,cols),design)==design,"Changed observation calibration")
            inputs=(a["noise_id"],a["mask_id"],a["measurement_std"])
            key=ref[:2]+(m["input_id"],c["offset"])
            require(observations.setdefault(key,inputs)==inputs,"Unpaired measurement noise or mask")
        else:
            continue
        require(cid and seen.setdefault(ref,cid)==cid,"Incorrect array at deployment")
    coords=defaultdict(list)
    for (e,d,grid),v in seen.items():
        require(v not in coords[e,d],"Declared alternative layouts are not distinct")
        coords[e,d].append(v)
    return dict(unique_protocols=len(seen),calibrations=len(models),matched_measurements=len(observations),
                arrays=[dict(env=e,ds=d,design=g,coordinate_id=v) for (e,d,g),v in sorted(seen.items())])


def random_comparator(book,q):
    """A mean of five fixed controls is a diagnostic, never a new deployed policy."""
    keys=[q+"/"+label("contrast",.25,law=law)+"/h500" for law in plan.NULLS]
    if keys[0] not in book.inputs:
        return
    rows=[book.inputs[k] for k in keys]
    p=rows[0]
    for v in rows:
        require(v.ids==p.ids and v.seeds==p.seeds and v.pairs==p.pairs and same(p.J0,v.J0),
                "Unaligned random subspaces")
    def average(field):
        return np.mean([getattr(v,field) for v in rows],axis=0)
    def union(field):
        return np.any([getattr(v,field) for v in rows],axis=0)
    k=q+"/random_mean"
    item=replace(p,J=average("J"),action=average("action"),field=average("field"),
                 physical=union("physical"),latent=union("latent"),numerical=union("numerical"))
    book.inputs[k+"/h500"]=item
    book.details[k+"/h500"]=k
    for key in keys:
        book.refs[k].update(book.refs[book.details[key]])
    book.pair(q+"/"+label("contrast",.25,law="forcing_span")+"/h500",k+"/h500")


def paired_layouts(book,panels):
    """When a smaller design is involved, use only the prespecified common Cartesian axes."""
    selected={}
    def aligned(q,name,small):
        source=q+"/"+name
        k=source+"/h500"
        p=book.inputs[k]
        if not small or p.ids==plan.DATA_SEEDS[:3]:
            return k
        require(p.ids==plan.DATA_SEEDS and p.seeds in ((42,),plan.SEEDS),"Unknown common layout axes")
        if k in selected:
            return selected[k]
        # Only one index prefix. No outcome-dependent subset or coordinate suppression.
        prefix=source+"_first3d5s"
        for eid,arm in sorted(book.refs[source]):
            c=book.raw[eid]["configuration"]
            if c["ds"] in plan.DATA_SEEDS[:3] and c["seed"] in (42,*plan.SEEDS[:5]):
                book.add(prefix,c,arm=arm,total_n=plan.N)
        book.align(prefix,(500,),plan.DATA_SEEDS[:3],p.seeds[:5])
        selected[k]=prefix+"/h500"
        return selected[k]
    for q,names in sorted(panels.items()):
        e,s,r,device,grid=q.split("/")
        if device!="bw" or r!="r1_x1" or grid=="default":
            continue
        comparisons={"cosine_grid":("sine_grid","task_grid","default"),
                     "sine_grid":("task_grid","default"),"sufficient_grid":("cosine_grid","sine_grid","default","task_grid"),
                     "task_grid":("default",)}
        for other in comparisons[grid]:
            ref=q.rsplit("/",1)[0]+"/"+other
            for name in sorted((names & panels.get(ref,set()))-{"zero"}):
                small=grid in plan.DESIGNS or other in plan.DESIGNS
                book.pair_design(aligned(q,name,small),aligned(ref,name,small))


def register(results,raw):
    # Already verified by get_rows. Restrict Book to an empty stem list to avoid a
    # second read of the multi-gigabyte archive, then add the authenticated rows.
    book=Book(results,[],[])
    prefix_events(raw)
    book.raw=raw
    panels,axes,entries=catalog()
    for k,c,original,t,repeat in entries:
        book.add(k,c,arm=original,seed=t,repeat=repeat,total_n=plan.N)
    for name,(ds,seeds) in sorted(axes.items()):
        book.align(name,horizons(name),ds,seeds)
    primary={(a,b) for e,ref,a,b in primary_keys()}
    for q,names in sorted(panels.items()):
        e=q.split("/")[0]
        for a,b in core_pairs(e,names):
            ka,kb=q+"/"+a,q+"/"+b
            # All paired end points. The complete time course of each method is archived.
            primary_at_500=(ka+"/h500",kb+"/h500") in primary
            for h in ((20,50,100,200,500) if primary_at_500 else (500,20,16)):
                u,v=ka+f"/h{h}",kb+f"/h{h}"
                if u in book.inputs and v in book.inputs:
                    book.pair(u,v,PRIMARY if (u,v) in primary else 0)
        random_comparator(book,q)
    paired_layouts(book,panels)
    require({(u,v) for u,v,f in book.pairs.values() if f==PRIMARY}==primary,"Primary family changed")
    return book


def failures(p):
    bad=~np.isfinite(p.gain)|p.physical|p.numerical
    if p.latent is not None:
        bad|=p.latent
    return bad


def sensitivity(x):
    """Conditional t4 and leave-one-dataset-out sensitivity, with no finite filtering."""
    require(x.shape==(5,8,256),"Expected the complete crossed dataset")
    means=x.mean((1,2))
    dropped=np.asarray([np.delete(means,i).mean() for i in range(5)])
    delta=2.7764451051977987*np.std(means,ddof=1)/np.sqrt(5)
    mu=means.mean()
    return dict(data_means=[finite(v) for v in means],
                conditional_t4=[finite(mu-delta),finite(mu+delta)],
                leave_one_out=[finite(v) for v in dropped],
                range_leave_one_out=[finite(dropped.min()),finite(dropped.max())])


def primary_summary(book,stats):
    table,clusters=[],[]
    for e,ref,a,b in primary_keys():
        x,y=book.inputs[a],book.inputs[b]
        effect=stats["contrasts"][a+" vs "+b]
        opt=sensitivity(x.gain-y.gain)
        summ=stats["summaries"][a]
        failed=failures(x).any(axis=1)
        require(failed.shape==(5,256),"Count unique starts in each dataset")
        upper=1.-.05**(1./failed.size) if not failed.any() else None
        bad_untreated=failures(book.inputs[primary_key(e)+"/zero/h500"])
        def entry(k):
            obj=effect[k]
            lo,hi=obj["ci95"] or (None,None)
            return {k:obj["estimate"],k+"_lo":lo,k+"_hi":hi}
        value=dict(env=e,reference=ref,arm=a,comparator=b,start_count=int(failed.size),
                   trajectories_per_label=plan.N,training_count=len(x.seeds),
                   reference_trainings=len(y.seeds),gain=summ["mean_gain_pct"]["estimate"],
                   control_cost=summ["mean_cost"]["estimate"],zero_cost=summ["mean_zero_cost"]["estimate"],
                   failed_starts=int(failed.sum()),zero_failed_starts=int(bad_untreated.sum()),
                   conditional_zero_event_upper=upper,
                   physical=summ["physical_count"],latent=summ["latent_count"],invalid=summ["n_nonfinite"],
                   numerical=summ["first_numerical_events"],adverse=summ["negative_or_nonfinite_rate"]["estimate"],
                   cvar10=summ["cvar10_pct"]["estimate"],invalid_pairs=effect["n_nonfinite_pairs"])
        for k in ("delta_gain_pp","absolute_cost_saving","win_rate","tie_rate","delta_negative_or_nonfinite_rate"):
            value.update(entry(k))
        value["adjusted_lo"],value["adjusted_hi"]=effect["gain_bonferroni"] or (None,None)
        value["t4_lo"],value["t4_hi"]=opt["conditional_t4"]
        value["loo_lo"],value["loo_hi"]=opt["range_leave_one_out"]
        table.append(value)
        for i,d in enumerate(plan.DATA_SEEDS):
            clusters.append(dict(env=e,reference=ref,dataset=d,delta=opt["data_means"][i],
                                 leave_this_out=opt["leave_one_out"][i],failed_starts=int(failed[i].sum())))
    return table,clusters

def verify_frames(results,raw):
    from pde_wm.wave10.locked_evidence import verified_protocols,condition
    from pde_wm.wave10.common import tensor_id
    from pde_wm.wave10.teaching import layout
    from pde_wm.wave10.harmonics import coordinates
    import torch
    metadata={k:v["meta"] for k,v in verified_protocols(results).items()}
    expected={}
    banks={}
    zeros={}
    for row in raw.values():
        c,m=row["configuration"],row["metrics"]
        k=(c["env"],c["ds"])
        if c["kind"]=="design":
            table={g:tensor_id(torch.tensor(coords,dtype=torch.long)) for g,coords in m["points"].items()}
            require(digest(table)==m["coord_id"],"Sensor design payload differs")
            expected[*k,"task_grid"]=table["task_grid"]
        if c["kind"]=="bank":
            banks[condition(c)]=m
    for k,meta in metadata.items():
        if k[1] not in plan.DATA_SEEDS:
            continue
        expected[*k,"default"]=tensor_id(layout(meta))
        if k[0]!="ks":
            for g in plan.DESIGNS:
                expected[*k,g]=tensor_id(coordinates(meta,g))
    checked=0
    for row in raw.values():
        c,m=row["configuration"],row["metrics"]
        k=(c["env"],c["ds"])
        kind=c["kind"]
        sensors=c.get("sensors","default")
        if kind=="load_filter":
            require(m["sensor_id"]==expected[*k,sensors],"Load estimator received different coordinates")
        if kind not in OUTCOME:
            continue
        b=banks[condition(c)]
        if kind=="panel":
            require(m["coordinate_id"]==expected[*k,sensors],"Panel sites differ from design")
        elif kind=="eval" and sensors!="default":
            require(m["measurement_model"]["coordinates"]==expected[*k,sensors],"MPC sensor calibration differs")
        items=[m] if kind=="eval" else list(m["rows"].values())
        require(all(x["evaluation_seed"]==b["eval_seed"] for x in items),"Row evaluation seed changed")
        if c.get("device")!="cuda":
            continue
        require(zeros.setdefault(condition(c),m["zero_id"])==m["zero_id"],"Changed accelerator zero")
        param=float(metadata[k]["ood_param"]) if c["schedule"]=="ood" else None
        pair=digest(dict(inputs=b["input_id"],zero=b["zero_id"],dt=b["dt"],param=param,idx=[0,plan.N],H=c["horizon"]))
        pair=digest(dict(parent=pair,zero=m["zero_id"],backend="cuda",sensors=sensors))
        if sensors!="default":
            pair=digest(dict(parent=pair,coordinates=expected[*k,sensors]))
        require(all(x["pair_id"]==pair for x in items),"Solver, batch, control path or treatment identity changed")
        checked+=len(items)
        if kind=="switch":
            target=raw[c["source"]]["metrics"]["rows"][c["target"]]
            for key,x in m["rows"].items():
                for h,v in x["by_horizon"].items():
                    base=target["by_horizon"][h]
                    require(v["zero_cost"]==base["zero_cost"],"Untreated prefix cost differs")
                    if int(h)<=int(key):
                        require(all(v[q]==base[q] for q in ("raw_cost","gain","state_cost","action_cost")),
                                "Withdrawal does not reproduce the observed prefix")
    return dict(verified_accelerator_arms=checked,untreated_full_path_hashes=len(zeros))


def crossed_metrics(metrics,B):
    """Percentile intervals for custom pathwise quantities with common random draws."""
    arrays=[]
    out={}
    for name,x in metrics.items():
        x=np.asarray(x,float)
        require(x.shape==(5,8,256),"Missing withdrawal units")
        missing=~np.isfinite(x)
        out[name]=dict(estimate=None,lo=None,hi=None,invalid=int(missing.sum()))
        if missing.any():
            continue
        out[name]["estimate"]=float(x.mean())
        arrays.append((name,x))
    if arrays:
        dist=_replicates(np.stack([x for name,x in arrays],-1),[],B,DEFAULT_SEED)
        ci=np.quantile(dist,[.025,.975],axis=0)
        for j,(name,x) in enumerate(arrays):
            out[name].update(lo=float(ci[0,j]),hi=float(ci[1,j]))
    return out


def withdrawals(book,B):
    rows,events=[],[]
    for e in plan.ENVS:
        key=primary_key(e)
        primary=label("contrast",plan.MAIN[e])
        def take(name,h=500):
            return book.inputs[f"{key}/{name}/h{h}"]
        def cut(i,h=500):
            return take("cut"+str(i),h)
        active=take(primary)
        zero=take("zero")
        require(same(active.J,cut(500).J) and same(zero.J,cut(0).J),"Mismatch at withdrawal endpoints")
        z=active.J0
        valid=np.isfinite(z)&(z>0)
        ids=book.refs[key+"/cut500"]
        index={}
        for eid,arm in ids:
            r=book.raw[eid]
            c,m=r["configuration"],r["metrics"]
            src=book.raw[c["source"]]["metrics"]["rows"][c["target"]]
            index[c["ds"],c["seed"]]=(m["immediate"],src["audit"])
        require(len(index)==40,"Incomplete trained cohorts")
        def stack(i,k):
            return np.asarray([[index[d,t][i][k] for t in plan.SEEDS] for d in plan.DATA_SEEDS],float)
        lag={i:stack(0,str(i)) for i in CUTS}
        avg=stack(1,"saving")
        reconstructed=sum(lag.values())/500.
        require(np.allclose(avg,reconstructed,rtol=1.e-9,atol=1.e-10,equal_nan=True),
                "Immediate cost difference is not additive")
        def ratio(x):
            with np.errstate(invalid="ignore",divide="ignore"):
                return np.where(valid,100.*x/z,np.nan)
        def stats(a,b,metrics):
            for tag,st in crossed_metrics(metrics,B).items():
                rows.append(dict(env=e,start=a,stop=b,metric=tag,**st))
        reversal=np.where(np.isfinite(avg)&np.isfinite(active.gain),(avg>0)&(active.gain<0),np.nan)
        stats(0,500,dict(reversal=reversal,immediate_positive=np.where(np.isfinite(avg),avg>0,np.nan),
                         saving_per_step=avg,net_gain=active.gain,immediate_full_pp=ratio(avg*500),
                         continuation_full_pp=active.gain-ratio(avg*500)))
        for a,b in [*zip(CUTS,CUTS[1:]),(50,250)]:
            immediate=sum(lag[k] for k in CUTS if a<k<=b)
            net=cut(a).J-cut(b).J
            metrics=dict(immediate_pp=ratio(immediate),net_pp=ratio(net),continuation_pp=ratio(net-immediate),
                         net_raw=net,immediate_raw=immediate,continuation_raw=net-immediate,
                         stopped_gain=cut(b).gain,adverse=((cut(b).gain<0)|~np.isfinite(cut(b).gain)).astype(float),
                         observed_failure=failures(cut(b)).astype(float))
            if b in (20,50,100,200):
                prefix=cut(b,b)
                saving=prefix.J0-prefix.J
                suffix=cut(b).J0-cut(b).J-saving
                metrics.update(prefix_gain=prefix.gain,prefix_pp=ratio(saving),suffix_pp=ratio(suffix),
                               suffix_raw=suffix)
            stats(a,b,metrics)
        for i,d in enumerate(plan.DATA_SEEDS):
            for j,t in enumerate(plan.SEEDS):
                events.append(dict(env=e,dataset=d,training=t,reversal=finite(reversal[i,j].mean()),
                            prefix50_gain=finite(cut(50,50).gain[i,j].mean()),
                            stop50_gain=finite(cut(50).gain[i,j].mean()),
                            middle_pp=finite((cut(250).gain-cut(50).gain)[i,j].mean()),
                            immediate_middle_pp=finite(ratio(lag[100]+lag[200]+lag[250])[i,j].mean()),
                            immediate_full_pp=finite(ratio(avg*500)[i,j].mean()),
                            full_gain=finite(active.gain[i,j].mean())))
    return rows,events


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--pins",type=Path)
    args=ap.parse_args()
    root=args.results/"wave10_archive"
    out=args.out or root/"internal"
    pins=json.loads((args.pins or root/"planning"/"source_lock.json").read_text(encoding="utf-8"))
    raw,info,_=get_rows(args.results,"internal",pins)
    info.update(calibrated_sites(raw))
    info.update(verify_frames(args.results,raw))
    book=register(args.results,raw)
    stats=book.compute(args.workers,B)
    table,clusters=primary_summary(book,stats)
    lag,lag_seeds=withdrawals(book,B)
    stats.update(evidence=info,primary=table,primary_dataset_sensitivity=clusters,
                 withdrawal=lag,withdrawal_by_seed=lag_seeds)
    book.save(out,stats)
    for f,rows in (("primary",table),("by_dataset",clusters),("withdrawal",lag),("withdrawal_per_seed",lag_seeds)):
        write_csv(out/(f+".csv"),rows)
    print("Verified release",info["trials"],"jobs",len(table),"primary contrasts")
    for row in table:
        print(row["env"],row["reference"],row["delta_gain_pp"],row["adjusted_lo"],row["adjusted_hi"])


if __name__=="__main__":
    main()
