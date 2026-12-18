#!/usr/bin/env python3
"""Reintegration audit of development-only Turb withdrawal with fixed actions.

The sole input is the checked dev_turb shard. The source actions were chosen
on a BW rollout at dt. Nothing in this analysis computes a new control law.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if sys.platform == "win32" and __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.recipes import recipe
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _replicates
from pde_wm.wave10.study import Book, digest, write_csv
from scripts.summarize_wave10_withdrawal import (CHECKS, CUTS, DATA, H, N, SEEDS,
                                                   check_replay, require)

ENV = ("turb",)
TARGET = "contrast_extended_0.25_history"
DT, SUBSTEPS, PERIOD = .0025, 40, .1
LEVELS = {f"{dev}{r}":(device,r) for dev,device in (("BW","cuda"),("CPU","cpu")) for r in (1,2,4)}
PAIRS = [(f"{d}{i}",f"{d}{j}") for d in ("BW","CPU") for i,j in ((2,1),(4,2),(4,1))]
PAIRS += [(f"CPU{r}",f"BW{r}") for r in (1,2,4)]
SEGMENTS = (*zip(CUTS,CUTS[1:]), (50,250), (0,H))
FULL = len(DATA)*len(SEEDS)*N
FOCUS = (42,103,23)
AT = (DATA.index(FOCUS[0]),SEEDS.index(FOCUS[1]),FOCUS[2])


def specs():
    args = ENV,DATA,SEEDS
    audit = list(recipe("work_audit",*args))
    original = [x for x in recipe("switch",*args) if x["target"]==TARGET]
    cpu = list(recipe("withdraw_cpu",*args))
    bw = list(recipe("withdraw_gpu",*args))
    require([len(x) for x in (audit,original,cpu,bw)] == [6,6,72,12], "Registration differs")
    require({x["source"] for x in original} == {x["experiment_id"] for x in audit}, "Wrong source panel")
    require({x["source"] for x in cpu+bw} == {x["experiment_id"] for x in original}, "Wrong action source")
    return audit,original,cpu+bw


def valid_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def level(cfg):
    r=cfg.get("refine",1)
    name=("CPU" if cfg["device"]=="cpu" else "BW")+str(r)
    require(LEVELS.get(name)==(cfg["device"],r), "Unknown integration condition")
    return name


def measurement(values,n,key):
    x=np.asarray(values,dtype=float)
    require(x.shape==(n,) and not np.isinf(x).any(), f"Bad vector for {key}")
    return x


def check_job(cfg,m,src):
    """The original replay and integrations share the forcing bank and the full action tensor."""
    name=level(cfg)
    device,r=LEVELS[name]
    n,off=cfg["n"],cfg.get("offset",0)
    require(cfg["env"]=="turb" and cfg["ds"] in DATA and cfg["seed"] in SEEDS
            and cfg["horizon"]==H and cfg["schedule"]=="multi_jump", "Wrong development condition")
    require(n==(16 if device=="cpu" else 64) and off in range(0,N,n),"Wrong slice")
    require(set(m["rows"])==set(map(str,CUTS)), "Missing withdrawal variant")
    require(all(m[k]==src[k] for k in ("source_id","source_actions","input_id","evaluation_seed"))
            and m["evaluation_seed"]==740000+cfg["ds"], "Action source or forcing changed")
    require(all(valid_digest(m[k]) for k in ("source_actions","zero_id","input_id")), "Missing tensor hash")
    original=name=="BW1"
    if not original:
        require(valid_digest(m["executed"]),"Missing local action digest")
        pair=digest(dict(inputs=m["input_id"],zero=m["zero_id"],range=[off,off+n],dt=DT/r,device=device))
    else:
        pair=src["rows"]["0"]["pair_id"]
    require((m["device_name"]=="cpu")== (device=="cpu"), "Device metadata changed")
    gap=0.
    events=[]
    for cut in CUTS:
        row=m["rows"][str(cut)]
        require(row["pair_id"]==pair and row["input_id"]==m["input_id"]
                and row["evaluation_seed"]==m["evaluation_seed"], "Wrong paired replay")
        require((row["n"],row["offset"],row["horizon"])==(n,off,H),"Misaligned slice")
        require(row["pde_dt"]==DT/r and row["pde_substeps"]==SUBSTEPS*r
                and row["period"]==PERIOD==row["pde_dt"]*row["pde_substeps"],"Physical time changed")
        require(row["first_latent"] is None and set(row["by_horizon"])==set(map(str,CHECKS)),
                "Unexpected policy update or incomplete checkpoints")
        phys,num,module=(measurement(row[k],n,k) for k in ("first_physical","first_nonfinite","first_module"))
        for flag in (phys,num):
            require(np.all((flag==-1)|((flag>=1)&(flag<=H)&(flag==np.floor(flag)))),"Invalid event time")
        require(np.array_equal(num>0,module!=0) and np.isin(module,(0,7,8)).all(),
                "Failure code inconsistent with a fixed, finite action sequence")
        for i in np.flatnonzero((phys>0)|(num>0)):
            events.append(dict(level=name,dataset=cfg["ds"],training=cfg["seed"],index=off+int(i),cut=cut,
                               first_physical=int(phys[i]), first_nonfinite=int(num[i]), module=int(module[i]),
                               experiment_id=cfg["experiment_id"]))
        for h in CHECKS:
            a=row["by_horizon"][str(h)]
            cost,zero,gain,fee,state=(measurement(a[k],n,k) for k in
                                      ("raw_cost","zero_cost","gain","action_cost","state_cost"))
            ref=m["rows"]["0"]["by_horizon"][str(h)]
            require(a["n"]==n and np.array_equal(zero,np.asarray(ref["raw_cost"],float),equal_nan=True),
                    "Zero path depends on cut")
            invalid=(~np.isfinite(zero))|(zero<=0)
            bad=(num>0)&(num<=h)
            require(np.array_equal(~np.isfinite(cost),bad) and np.array_equal(~np.isfinite(gain),bad|invalid)
                    and a["n_nonfinite"]==int((bad|invalid).sum()) and a["n_zero_invalid"]==int(invalid.sum()),
                    "Undefined cost or gain inconsistent with event counts")
            require(int(((phys>0)&(phys<=h)).sum())==a["physical_failures"], "Physical count mismatch")
            ok=~(bad|invalid)
            require(np.allclose(100*(zero[ok]-cost[ok])/zero[ok],gain[ok],rtol=1.e-5,atol=1.e-5),
                    "Gain denominator mismatch")
            require(np.allclose(cost,state+fee,rtol=1.e-5,atol=1.e-6,equal_nan=True),
                    "Field cost and effort disagree with total")
            source=src["rows"][str(cut)]["by_horizon"][str(h)]
            effort=measurement(source["action_cost"],N,"source effort")[off:off+n]
            require(np.isfinite(fee).all() and np.allclose(fee,effort,rtol=1.e-5,atol=1.e-10),
                    "Executed effort differs from source")
            gap=max(gap,float(np.max(np.abs(fee-effort))))
            if cut==0:
                require(not fee.any(),"Nonzero baseline effort")
            if h<=cut:
                target=m["rows"][str(H)]["by_horizon"][str(h)]
                require(all(np.array_equal(np.asarray(a[k],float),np.asarray(target[k],float),equal_nan=True)
                            for k in ("raw_cost","state_cost","action_cost")),"Prefix path changed")
            if h>=cut:
                require(np.allclose(fee,row["by_horizon"][str(H)]["action_cost"],rtol=1.e-5,atol=1.e-10),
                        "Effort accumulated after stop")
    return pair,gap,events


def register(results):
    work,old,new=specs()
    book=Book(results,["dev_turb"],work+old+new)
    for cfg in work:
        book.add("source",cfg,arm=TARGET)
    provenance,events=[],[]
    for cfg in old+new:
        item=book.raw[cfg["experiment_id"]]
        m=item["metrics"]
        name=level(cfg)
        ds,seed,off,n=cfg["ds"],cfg["seed"],cfg.get("offset",0),cfg["n"]
        original=item if name=="BW1" else book.raw[cfg["source"]]
        source=original["metrics"]
        parent=book.raw[original["configuration"]["source"]]
        require((original["configuration"]["ds"],original["configuration"]["seed"])==(ds,seed),
                "Wrong original action panel")
        if name=="BW1":
            check_replay(cfg,m,parent["metrics"])
        pair,gap,ev=check_job(cfg,m,source)
        events.extend(ev)
        for cut in CUTS:
            book.add((name,cut),cfg,arm=str(cut),total_n=N)
        book.checked(("input",ds),m["input_id"])
        book.checked(("model",ds,seed),m["source_id"])
        book.checked(("actions",ds,seed),m["source_actions"])
        book.checked(("zero",name,ds,off),m["zero_id"])
        book.checked(("pair",name,ds,off),pair)
        if name!="BW1":
            book.checked(("executed",ds,seed,cfg["device"],off,n),m["executed"])
        provenance.append(dict(level=name,dataset=ds,training=seed,offset=off,n=n,
                               experiment_id=cfg["experiment_id"],device_name=m["device_name"],
                               source_sha256=item["source_sha256"],metrics_sha256=digest([cfg,m]),
                               original=original["experiment_id"],work=parent["experiment_id"],
                               work_sha256=digest([parent["configuration"],parent["metrics"]]),
                               pair_id=pair,zero_id=m["zero_id"],input_id=m["input_id"],
                               source_actions=m["source_actions"],checkpoint=m["source_id"],
                               executed=m.get("executed"),max_effort_error=gap,
                               source_has_action_sha256="action_sha256" in parent["metrics"]["rows"][TARGET]))
    require(len({r["input_id"] for r in provenance})==2 and len({r["source_actions"] for r in provenance})==6,
            "Repeated evaluation bank or source action sequences")
    for is_original in (False,True):
        versions={r["source_sha256"] for r in provenance if (r["level"]=="BW1")==is_original}
        require(len(versions)==1,"Mixed code revisions within one replay protocol")
    panels={}
    for name in LEVELS:
        for c in CUTS:
            key=(name,c)
            book.align(key,[*CHECKS],DATA,SEEDS)
            for h in CHECKS:
                p=book.inputs[f"{key}/h{h}"]
                require(p.J.shape==(len(DATA),len(SEEDS),N),"Wrong dataset, training or trajectory count")
                panels[name,c,h]=p
                base=panels[name,0,h]
                require(base.pairs==p.pairs and np.array_equal(base.J0,p.J0,equal_nan=True),
                        "Unmatched baseline within solver")
    return panels,provenance,events


def finite(x):
    return float(x) if np.isfinite(x) else None


def normalized(x,z):
    return np.divide(100*x,z,out=np.full_like(x,np.nan,dtype=float),
                     where=np.isfinite(x)&np.isfinite(z)&(z>0))


def extract(panels):
    """Only within-grid costs are subtracted to define controller benefit."""
    data,seed_rows,focus={},[],[]
    all_ok=np.ones((len(DATA),len(SEEDS),N),bool)
    for name in LEVELS:
        def get(c,h=H):
            return panels[name,c,h]
        z=get(0).J
        for c in CUTS:
            p=get(c)
            g=p.gain
            ok=np.isfinite(g)
            all_ok &= ok
            vals=dict(gain_pct=g,cost=p.J,zero_cost=z,effort=p.action,
                      physical=p.physical,numerical=p.numerical,invalid_gain=~ok,
                      invalid_zero=(~np.isfinite(z))|(z<=0),adverse_or_invalid=(g<0)|~ok)
            if c in (50,100):
                short=get(c,c)
                before=get(0,c).J-short.J
                after=z-p.J-before
                vals.update(short_gain_pct=short.gain,before_pp=normalized(before,z),
                            after_pp=normalized(after,z),before_cost=before,after_cost=after)
                all_ok &= np.isfinite(short.gain)
                require(np.allclose(vals["before_pp"]+vals["after_pp"],g,equal_nan=True),
                        "Pre/post withdrawal accounting failed")
            data[name,f"stop{c}"]=vals
            prior=get(CUTS[CUTS.index(c)-1]).J if c else z
            marginal=normalized(prior-p.J,z)
            bridge=normalized(get(50).J-p.J,z) if c==250 else None
            for i,ds in enumerate(DATA):
                for j,s in enumerate(SEEDS):
                    contributions={k:finite(vals[k][i,j].mean()) if k in vals else None
                                   for k in ("short_gain_pct","before_pp","after_pp","after_cost")}
                    seed_rows.append(dict(level=name,dataset=ds,training=s,cut=c,n=N,
                                          cost=finite(p.J[i,j].mean()),zero_cost=finite(z[i,j].mean()),
                                          gain_pct=finite(g[i,j].mean()),invalid=int((~ok[i,j]).sum()),
                                          physical=int(p.physical[i,j].sum()),numerical=int(p.numerical[i,j].sum()),
                                          effort=finite(p.action[i,j].mean()),**contributions,
                                          previous_stop_contribution_pp=finite(marginal[i,j].mean()) if c else None,
                                          bridge_50_250_pp=finite(bridge[i,j].mean()) if c==250 else None))
            for h in CHECKS:
                q=get(c,h)
                focus.append(dict(level=name,dataset=FOCUS[0],training=FOCUS[1],index=FOCUS[2],cut=c,h=h,
                                  cost=finite(q.J[AT]),zero_cost=finite(get(0,h).J[AT]),
                                  gain_pct=finite(q.gain[AT]),effort=finite(q.action[AT]),
                                  numerical=bool(q.numerical[AT]),physical=bool(q.physical[AT])))
        for a,b in SEGMENTS:
            net=get(a).J-get(b).J
            pp=normalized(net,z)
            require(np.allclose(pp,get(b).gain-get(a).gain,equal_nan=True),"Within-grid savings disagree")
            data[name,f"{a}-{b}"]=dict(net=net,net_pp=pp,net_per_action=net/(b-a),
                                       unavailable=~np.isfinite(pp))
        coarse=sum(data[name,k]["net_pp"] for k in ("0-10","10-50","50-250","250-500"))
        keep=np.isfinite(coarse)
        require(np.allclose(coarse[keep],get(H).gain[keep]),"Observed merged intervals do not telescope")
    return data,all_ok,seed_rows,focus


def paired(panels,data):
    """Compare scalar outcomes for the same trajectory and action prefix across grids.

    Normalizing by the second grid's baseline decomposes any gain change into
    a change in the saved cost and a residual from updating the denominator.
    Neither term identifies which physical trajectory is more accurate.
    """
    result={}
    for first,ref in PAIRS:
        label=first+"-"+ref
        for c in CUTS:
            a,b=panels[first,c,H],panels[ref,c,H]
            diff=a.gain-b.gain
            cost_gap=(a.J0-a.J)-(b.J0-b.J)
            raw=normalized(cost_gap,b.J0)
            result[label,f"stop{c}"]=dict(gain_change_pp=diff,abs_change_pp=np.abs(diff),
                rms_change_pp=diff*diff,
                sign_flip=np.where(np.isfinite(diff),((a.gain<0)!=(b.gain<0)).astype(float),np.nan),
                saving_change_ref_pp=raw,denominator_change_pp=diff-raw,
                abs_cost_change=np.abs(a.J-b.J),numerical_change=a.numerical.astype(float)-b.numerical,
                physical_change=a.physical.astype(float)-b.physical)
        for a,b in SEGMENTS:
            k=f"{a}-{b}"
            diff=data[first,k]["net_pp"]-data[ref,k]["net_pp"]
            result[label,k]=dict(net_change_pp=diff,abs_change_pp=np.abs(diff))
        for c in (50,100):
            k=f"stop{c}"
            for metric in ("before_pp","after_pp","short_gain_pct"):
                result[label,k][metric+"_change"]=data[first,k][metric]-data[ref,k][metric]
    return result


def infer(data,B=DEFAULT_B,seed=DEFAULT_SEED,mask=None):
    """Identical crossed draws for all columns. No fill value enters an unconditional estimate."""
    keys=[(label,period,metric) for (label,period),z in data.items() for metric in z]
    require(B>0 and keys,"Missing inference inputs")
    result={}
    for start in range(0,len(keys),128):
        group=keys[start:start+128]
        matrix=np.stack([data[a,b][k] for a,b,k in group],axis=-1).astype(float)
        if mask is None:
            n=int(np.prod(matrix.shape[:3]))
            keep=np.isfinite(matrix).all((0,1,2))
            scores=np.full((B+1,len(group)),np.nan)
            if keep.any():
                x=matrix[...,keep]
                scores[0,keep]=x.mean((0,1,2))
                scores[1:,keep]=_replicates(x,(),B,seed)
        else:
            require(matrix.shape[:3]==mask.shape and mask.dtype==bool and mask.any()
                    and np.isfinite(matrix[mask]).all(),"Invalid shared finite-pair mask")
            n=int(mask.sum())
            # Ratio estimator, condition on the same rows for all grids and cuts.
            x=np.concatenate((np.where(mask[...,None],matrix,0.),mask[...,None]),axis=-1)
            avg=np.vstack([x.mean((0,1,2)),_replicates(x,(),B,seed)])
            require(np.all(avg[:,-1]>0),"No common observations in a bootstrap draw")
            scores=avg[:,:-1]/avg[:,[-1]]
        for (label,period,k),x in zip(group,scores.T):
            entry=dict(estimate=None,ci95=[None,None],n=n)
            if np.isfinite(x).all():
                if k=="rms_change_pp":
                    x=np.sqrt(x)
                entry.update(estimate=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
                if k=="net_pp" and period in ("50-250","250-500"):
                    # Descriptive adjustment over two focal blocks and six numerical conditions.
                    p=.025/(2*len(LEVELS))
                    entry["bonferroni12"]=np.quantile(x[1:],[p,1-p]).tolist()
            result.setdefault(label,{}).setdefault(period,{})[k]=entry
    return result


def budget(provenance):
    counts=[]
    for name,(dev,r) in LEVELS.items():
        entries=[x for x in provenance if x["level"]==name]
        cases=sum(x["n"] for x in entries)
        require(cases==FULL,"Unbalanced computation")
        runs=cases*len(CUTS)
        counts.append(dict(level=name,device=dev,refine=r,jobs=len(entries),pairs=cases,
                           paths=runs,step_size=DT/r,substeps=SUBSTEPS*r,period=PERIOD,
                           duration=H*PERIOD,control_steps=runs*H,solver_substeps=runs*H*SUBSTEPS*r,
                           prescribed_prefix_steps=cases*sum(CUTS),zero_tail_steps=runs*H-cases*sum(CUTS)))
    return counts


def completion_bounds(panels):
    """Arithmetic bounds for fixed finite prefixes, never substituted for failed outcomes."""
    limits=[]
    for name in LEVELS:
        z=panels[name,0,H].J
        if not (np.isfinite(z)&(z>0)).all():
            continue
        for pos,c in enumerate(CUTS[1:],start=1):
            p=panels[name,c,H]
            bad=~np.isfinite(p.J)
            if not bad.any():
                continue
            last=np.zeros_like(p.J)
            at=np.zeros_like(p.J,dtype=int)
            for h in CHECKS[:-1]:
                previous=panels[name,c,h].J
                ok=bad&np.isfinite(previous)
                last[ok]=previous[ok]
                at[ok]=h
            upper=(p.gain[~bad].sum()+np.sum(100*(1-last[bad]/z[bad])))/p.J.size
            result=dict(level=name,cut=c,failed=int(bad.sum()),last_finite_checkpoints=sorted(set(at[bad].tolist())),
                        max_mean_gain_pct=float(upper),max_previous_contribution_pp=None,
                        min_next_contribution_pp=None)
            earlier=panels[name,CUTS[pos-1],H].gain
            if np.isfinite(earlier).all():
                result["max_previous_contribution_pp"]=float(upper-earlier.mean())
            if pos+1<len(CUTS):
                later=panels[name,CUTS[pos+1],H].gain
                if np.isfinite(later).all():
                    result["min_next_contribution_pp"]=float(later.mean()-upper)
            limits.append(result)
    return limits


def build(results,B=DEFAULT_B,seed=DEFAULT_SEED):
    panels,sources,events=register(results)
    data,mask,rows,focus=extract(panels)
    data.update(paired(panels,data))
    summary=dict(design=dict(env="turb",schedule="multi_jump",cohort="dev",target=TARGET,datasets=list(DATA),
                             training=list(SEEDS),n=N,H=H,cuts=list(CUTS),B=B,seed=seed,
                             levels=list(LEVELS),comparisons=PAIRS,
                             denominator="each solver's own zero-cost trajectory at the same horizon",
                             intervention="recorded BW1 actions through cut, followed by zeros; no replanning",
                             paired="same action source, bank, scenario index, training seed and stopping point",
                             intervals="pointwise crossed bootstrap; optional Bonferroni over six grids x two blocks",
                             sensitivity="ratio of sums over trajectories finite under every integration and cut"),
                 provenance=sources,events=events,budget=budget(sources),complete=int(mask.sum()),n=FULL,
                 excluded=[dict(dataset=DATA[d],training=SEEDS[s],index=int(i)) for d,s,i in np.argwhere(~mask)],
                 full=infer(data,B,seed),sensitivity=infer(data,B,seed,mask) if not mask.all() else {},
                 focus=focus,fixed_prefix_bounds=completion_bounds(panels))
    return summary,rows


def write_tables(out,s,rows):
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for part,filename in (("full","intervals.csv"),("sensitivity","finite_pairs.csv")):
        scores=[]
        for label,x in s[part].items():
            for period,y in x.items():
                for metric,z in y.items():
                    lo,hi=z.get("bonferroni12",[None,None])
                    scores.append(dict(label=label,period=period,metric=metric,n=z["n"],defined=z["estimate"] is not None,
                                       estimate=z["estimate"],lo95=z["ci95"][0],hi95=z["ci95"][1],
                                       lo12=lo,hi12=hi))
        write_csv(out/filename,scores)
    write_csv(out/"per_seed.csv",rows)
    for k in ("budget","events","provenance","focus"):
        write_csv(out/(k+".csv"),s[k])


def fmt(value,digits=2):
    return "NA" if value is None else f"{value:+.{digits}f}"


def ci(x,digits=2,key="ci95"):
    if x["estimate"] is None or key not in x:
        return "NA"
    return f"{fmt(x['estimate'],digits)} [{fmt(x[key][0],digits)}, {fmt(x[key][1],digits)}]"


def rate(x):
    return "NA" if x["estimate"] is None else f"{100*x['estimate']:.1f}%"


def case_map(s):
    return {(x["level"],x["cut"],x["h"]):x for x in s["focus"]}


def figure(out,s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    grids=list(LEVELS)
    case=case_map(s)
    f=s["full"]
    matched=s["sensitivity"] or f
    fig,axes=plt.subplots(2,2,figsize=(13.6,8.7),dpi=150)
    fig.subplots_adjust(left=.075,right=.985,top=.827,bottom=.118,wspace=.18,hspace=.41)
    fig.text(.055,.951,"Turb   /   Fixed actions across six integrations",
             fontsize=16.5,weight="bold",color="#162D43")
    fig.text(.055,.911,"Withdrawal sets every later action to zero. The control period and forcing path stay fixed."
             " Each integration uses its own baseline.",fontsize=10.5,color="#3F576D")
    for ax in axes.flat:
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#A2AFBF")
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.grid(axis="y",lw=.65,color="#E0E6ED")
        ax.axhline(0,color="#617489",lw=.9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=.13)
    colors=["#064A7B","#DB6C1C","#138078"]
    def dots(ax,idx,scores,marker,color,label):
        y=np.array([z["estimate"] for z in scores],float)
        lo,hi=np.array([z["ci95"] for z in scores],float).T
        good=np.isfinite(y)
        ax.vlines(idx[good],lo[good],hi[good],lw=1.3,color=color)
        ax.scatter(idx[good],y[good],s=30,marker=marker,c=color,label=label,
                   edgecolors="white",linewidths=.5,zorder=3)
        for x in idx[~good]:
            ax.text(x,.025,"NA",color=color,fontsize=7,weight="bold",ha="center",
                    transform=ax.get_xaxis_transform(),bbox=dict(facecolor="white",edgecolor="none",pad=.25))
    cset=CUTS[1:]
    x=np.arange(len(cset))
    for j,name in enumerate(grids):
        marker=["o","s","^"][j%3]
        color=["#085887","#BA5224"][j//3]
        xx=x+(j-2.5)*.135
        dots(axes[0,0],xx,[f[name][f"stop{c}"]["gain_pct"] for c in cset],marker,color,name)
        points=[dict(estimate=case[name,c,H]["gain_pct"],ci95=[None,None]) for c in cset]
        dots(axes[0,1],xx,points,marker,color,name)
    for ax in axes[0]:
        ax.set_ylabel("Gain at H = 500 (%)",fontsize=9)
        ax.set_xlabel("Actions before withdrawal",fontsize=9)
        ax.set_xlim(-.48,len(x)-.52)
        ax.set_xticks(x,cset)
    axes[0,0].set_title("A   All 384 paired evaluations",loc="left",fontsize=12,pad=9,weight="bold")
    axes[0,1].set_title("B   Original failure case only",loc="left",fontsize=12,pad=9,weight="bold")
    x=np.arange(len(grids))
    for i,(key,metric,label) in enumerate((("stop50","after_pp","Tail after 50"),("50-250","net_pp","50 to 250"),
                                           ("250-500","net_pp","250 to 500"))):
        dots(axes[1,0],x+(i-1)*.21,[f[name][key][metric] for name in grids],["o","s","^"][i],colors[i],label)
    ax=axes[1,0]
    ax.set_title("C   Contributions to total gain",loc="left",fontsize=12,pad=10,weight="bold")
    ax.set_xticks(x,grids)
    ax.set_ylabel("Contribution (pp)",fontsize=9)
    ax.set_ylim(top=max(1.,ax.get_ylim()[1])+.21*np.ptp(ax.get_ylim()))
    ax.legend(ncol=3,loc="upper center",frameon=False,fontsize=8.5,handletextpad=.1,columnspacing=.9)
    ax=axes[1,1]
    comparisons=[("BW2-BW1","BW\n2 vs 1"),("BW4-BW2","BW\n4 vs 2"),("CPU2-CPU1","CPU\n2 vs 1"),
                 ("CPU4-CPU2","CPU\n4 vs 2"),("CPU4-BW4","CPU vs BW\nfactor 4")]
    x=np.arange(len(comparisons))
    for i,c in enumerate((50,100,250)):
        dots(ax,x+(i-1)*.21,[matched[p][f"stop{c}"]["abs_change_pp"] for p,_ in comparisons],
             ["o","s","^"][i],colors[i],f"Stop {c}")
    ax.set_xticks(x,[v for _,v in comparisons])
    ax.set_ylabel("Mean absolute change (pp)",fontsize=9)
    ax.set_ylim(top=ax.get_ylim()[1]+.22*np.ptp(ax.get_ylim()))
    ax.legend(ncol=3,loc="upper center",frameon=False,fontsize=8.5,handletextpad=.1,columnspacing=1.1)
    ax.set_title(f"D   Path sensitivity on {s['complete']} complete pairs",loc="left",
                 fontsize=12,pad=10,weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.988,.979),
               ncol=6,frameon=False,handletextpad=.15,columnspacing=.55,fontsize=8.8)
    fig.text(.055,.043,"BW and CPU designate the numerical backend. The suffix divides the original time step."
             " Bars show pointwise 95% crossed bootstrap intervals.",fontsize=9,color="#3F576D")
    fig.text(.055,.019,"NA marks an unavailable endpoint. Panel B is a single trajectory with no interval."
             " Panel D excludes rows with any missing outcome.",fontsize=9,color="#3F576D")
    fig.savefig(out/"withdrawal_refine.png",facecolor="white")
    plt.close(fig)


def interval_direction(conditions,section,metric,band="ci95"):
    vals=[x[section][metric] for x in conditions]
    valid=[v for v in vals if v["estimate"] is not None and band in v]
    below=sum(x[band][1]<0 for x in valid)
    above=sum(x[band][0]>0 for x in valid)
    return dict(defined=len(valid),negative=below,positive=above,
                lo=min((x["estimate"] for x in valid),default=None),
                hi=max((x["estimate"] for x in valid),default=None))


def report(s):
    f=s["full"]
    complete=s["sensitivity"] or f
    case=case_map(s)
    settings=[f[x] for x in LEVELS]
    tail=interval_direction(settings,"stop50","after_pp")
    merged=interval_direction(settings,"50-250","net_pp","bonferroni12")
    final=interval_direction(settings,"250-500","net_pp","bonferroni12")
    focal=[x for x in s["events"] if (x["dataset"],x["training"],x["index"],x["cut"])==(*FOCUS,100)]
    affected=[x["level"] for x in focal if x["first_nonfinite"]>0]
    fine=f["CPU4-BW4"]["stop100"]
    flips=fine["sign_flip"]
    invalid_full=f["CPU1"]["stop500"]["numerical"]
    n_failed=sum(e["first_nonfinite"]>0 for e in s["events"])
    B=s["design"]["B"]
    runs=sum(x["paths"] for x in s["budget"])
    steps=sum(x["control_steps"] for x in s["budget"])
    substeps=sum(x["solver_substeps"] for x in s["budget"])
    added=sum(x["solver_substeps"] for x in s["budget"] if x["level"]!="BW1")
    lines=[
        "# Turb 停用实验的时间步长与计算后端复核","",
        "本分析只覆盖多次跳变外力下的两个开发数据种子。固定 Contrast 扩展训练、历史输入和 0.25 动作比例。"
        "原始 BW 路径提供每一步的控制动作。对同一条初态和外力路径，先执行保存的前 $c$ 个动作，"
        "随后将所有动作置零。各组都积分 500 个控制周期。细化时没有重新观测状态、更新控制器或计算新动作。"
        "因此比较的是给定输入下积分结果的敏感性。它无法直接评估控制器在新求解器内重新闭环运行的表现。","",
        "BW1 是已有回放。BW 和 CPU 后的数字是子步细化倍数。每组以自身的无控制轨迹作分母。"
        "NA 表示所需的终点或分母无效，对应主分析不提供估计值。","",
        f"- 原第 100 步停用失败的样本，在 {len(affected)}/6 种数值条件下出现非有限结果"
        f"（{'、'.join(affected) if affected else '无'}）。",
        f"- {runs:,} 条路径共有 {n_failed} 条非有限结果。CPU 原步长执行全部 500 个保存动作时，"
        f"失败 {round(invalid_full['estimate']*FULL)}/{FULL} 条。该组的平均增益与 250→500 净贡献均为 NA。"
        "两个后端的半步长和四分之一步长在这批回放中均无失败。",
        f"- 停在 50 步后的 450 步零动作尾段，平均贡献从 {fmt(tail['lo'],3)} 到 {fmt(tail['hi'],3)} 个百分点。"
        f"{tail['negative']}/{tail['defined']} 个可估计的逐项区间完全低于零。",
        f"- 直接延长控制前缀 50→250 步，各组净贡献从 {fmt(merged['lo'],3)} 到 {fmt(merged['hi'],3)} 个百分点。"
        f"250→500 步从 {fmt(final['lo'],3)} 到 {fmt(final['hi'],3)} 个百分点。"
        f"同时查看两段和六种条件，经 Bonferroni 调整的区间分别有 "
        f"{merged['negative']}/{merged['defined']} 与 {final['negative']}/{final['defined']} 个低于零。"
        "各组共享动作和初态，六组结果有关联。", "",
        f"即使取最细步长，单条路径的变化也很大。停 100 时，全部 {FULL} 个配对的 CPU4 减 BW4 "
        f"增益差均值为 {ci(fine['gain_change_pp'])} 个百分点，"
        f"先取绝对值再平均得到 {ci(fine['abs_change_pp'])} 个百分点。"
        f"有 {rate(flips)} 的配对改变了增益是否为负的判定"
        f"（逐项区间 {100*flips['ci95'][0]:.1f}% 至 {100*flips['ci95'][1]:.1f}%）。"
        "因此，跨步长较稳定的是部分平均贡献的方向，逐轨迹增益的收敛仍缺乏证据。","",
        "![六种积分条件的逐轨迹回放比较](withdrawal_refine.png)", "",
        "## 原失败样本","",
        "数据种子 42，训练标签 103，场景索引 23（从零开始）。下表只看该样本第 100 步停用的路径。"
        "成本均为从起点到列名所示时刻的累计值。首次报警和非有限时刻从 1 开始计数。"
        "空事件用横线表示。", "",
        "| 条件 | 成本 100 | 成本 200 | 成本 500 | 无控制成本 500 | 增益 % | 物理报警 | 非有限 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in LEVELS:
        q=case[name,100,H]
        ev=next((x for x in focal if x["level"]==name),None)
        t=lambda k:str(ev[k]) if ev and ev[k]>0 else "—"
        lines.append(f"| {name} | {fmt(case[name,100,100]['cost'])} | {fmt(case[name,100,200]['cost'])} | "
                     f"{fmt(q['cost'])} | {fmt(q['zero_cost'])} | {fmt(q['gain_pct'])} | "
                     f"{t('first_physical')} | {t('first_nonfinite')} |")
    lines.extend(["","原始求解中某一条路径非有限，无法用其他后端或更细步长得到的成本填补该数值条件。"
                  "这些计算从第零步重新积分，停用时的状态也可能已有差异。"
                  "同一轨迹在各条件下的有限结果差异同样值得检查。"
                  "[焦点轨迹](focus.csv) 保存全部停用点和五个检查时刻。","",
                  "## 全体样本的停用前缀及分段节省","",
                  r"设 $J^g_c$ 是数值条件 $g$ 下执行前 $c$ 个动作再停用的 500 步总成本。"
                  r"先对每个配对样本计算 $G^g_c=100(J^g_0-J^g_c)/J^g_0$，再求均值。"
                  r"将停用点从 $a$ 延长到 $b$ 的净贡献为 $G^g_b-G^g_a$。"
                  "它衡量此前从同一初始条件启动、延长动作前缀并在各自停用后保持零输入的代价差。"
                  "50→250 使用两个实际端点的差，无需第 100 步的停用结果。","",
                  "| 条件 | 停 10，% | 停 50，% | 停 100，% | 停 250，% | 全程控制，% |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name in LEVELS:
        lines.append("| "+name+" | "+" | ".join(ci(f[name][f"stop{c}"]["gain_pct"]) for c in CUTS[1:])+" |")
    lines.extend(["","下表为分段净贡献，单位均为全程增益的百分点。"
                  "最后两列使用对六组条件与两个重点区间调整后的界限。"
                  "50→250 已包含前两段，求总和时只计一次。","",
                  "| 条件 | 50→100 | 100→250 | 50→250，调整后 | 250→500，调整后 |",
                  "|---|---:|---:|---:|---:|"])
    for name in LEVELS:
        q=f[name]
        lines.append(f"| {name} | {ci(q['50-100']['net_pp'])} | {ci(q['100-250']['net_pp'])} | "
                     f"{ci(q['50-250']['net_pp'],2,'bonferroni12')} | {ci(q['250-500']['net_pp'],2,'bonferroni12')} |")
    lines.extend(["","## 短程收益和撤掉动作后的尾段","",
                  "短程增益以该短时域的无控制代价为分母。前段和尾段的贡献都以该条轨迹的 500 步无控制代价"
                  "为分母，两者相加可还原上表对应停用点的全程增益。"
                  "尾段中两条路径的动作均为零，初始状态由此前各自轨迹决定。"
                  "最后一列保留原始代价单位，便于核对逐轨迹归一化对置信区间的影响。","",
                  "| 条件 | 停用步 | 短程增益 % | 前段贡献 pp | 尾段贡献 pp | 尾段原始节省 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for c in (50,100):
        for name in LEVELS:
            q=f[name][f"stop{c}"]
            lines.append(f"| {name} | {c} | {ci(q['short_gain_pct'])} | {ci(q['before_pp'],3)} | "
                         f"{ci(q['after_pp'],3)} | {ci(q['after_cost'])} |")

    lines.extend(["","## 数值失败和零分母","",
                  "每个条件和停用点有 384 个数据种子、训练标签与场景组合。物理报警可在代价仍有限时发生，"
                  "数值失败指轨迹出现非有限值。分母失效指该条件下的零控制代价非有限或不大于零。"
                  "报警和失败次数按停用路径计数。分母在同一数据种子的三个训练标签间共享。","",
                  "| 条件 | 物理报警数 | 数值失败数 | 所有停用点合计 | 失效分母数 | "
                  "停 100 失败率 % | 全程控制失败率 % |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name in LEVELS:
        bycut=[f[name][f"stop{c}"] for c in CUTS]
        phys,num=[sum(round(z[k]["estimate"]*FULL) for z in bycut) for k in ("physical","numerical")]
        bad=round(bycut[0]["invalid_zero"]["estimate"]*FULL)
        rates=[]
        for c in (100,500):
            x=f[name][f"stop{c}"]["numerical"]
            lo,hi=x["ci95"]
            rates.append(f"{100*x['estimate']:.3f} [{100*lo:.3f}, {100*hi:.3f}]")
        lines.append(f"| {name} | {phys} | {num} | {FULL*len(CUTS)} | {bad}/{FULL} | "+" | ".join(rates)+" |")
    lines.extend(["","[事件列表](events.csv) 列出每次报警或失败。两条停 100 的异常对应不同场景。"
                  "BW1 为数据 42、训练 103、场景 23，CPU1 为数据 42、训练 101、场景 37。"
                  "所有非有限事件的第一个异常模块都是 PDE 求解器。"
                  "经验重采样对零事件组会给出零宽区间，这无法证明该条件在新样本上不会失败。","",
                  "### 固定已记录前缀的算术约束","",
                  "对失败路径保留第 200 步的已记录累计代价。若此后的每步代价都非负，"
                  "任何满足条件的有限补全都不能把总成本降到这个前缀值以下。由此可以约束原批次的平均增益。"
                  "以下单侧界限只使用非负性和已记录前缀，不提供总体区间，也不进入主分析。"
                  "重新积分会改变前缀，其他步长的结果不受这些界限约束。","",
                  "| 条件 | 停用点 | 缺失数 | 全程平均增益上界 % | 前一段净贡献上界 pp | 后一段净贡献下界 pp |",
                  "|---|---:|---:|---:|---:|---:|"])
    for x in s["fixed_prefix_bounds"]:
        lines.append(f"| {x['level']} | {x['cut']} | {x['failed']} | {fmt(x['max_mean_gain_pct'],3)} | "
                     f"{fmt(x['max_previous_contribution_pp'],3)} | {fmt(x['min_next_contribution_pp'],3)} |")
    lines.extend(["",
                  "## 按相同动作和场景配对比较","",
                  "左侧条件减右侧条件。条目均为增益的百分点差。只要对照中任一端缺失，"
                  "有关的全体估计就保持 NA。每个积分条件的零控制代价也可能变化，"
                  "因此增益差同时包含节省额和分母的变化。","",
                  "| 条件差 | 停 50 | 停 100 | 停 250 | 50→250 贡献之差 | 全程控制 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for a,b in PAIRS:
        q=f[a+"-"+b]
        lines.append(f"| {a} − {b} | {ci(q['stop50']['gain_change_pp'])} | {ci(q['stop100']['gain_change_pp'])} | "
                     f"{ci(q['stop250']['gain_change_pp'])} | {ci(q['50-250']['net_change_pp'])} | "
                     f"{ci(q['stop500']['gain_change_pp'])} |")
    lines.extend(["","写 $S_g=J^g_0-J^g_c$。在两个分母均有效时，配对变化满足","",
                  r"$$G^g_c-G^r_c=\frac{100(S_g-S_r)}{J^r_0}"
                  r"+100S_g\left(\frac{1}{J^g_0}-\frac{1}{J^r_0}\right).$$","",
                  "前一项固定右侧分母，后一项来自分母变化。两者都在 [全量区间](intervals.csv) 中给出。"
                  "从控制周期开始就改变积分步长时，不同路径的控制前状态一般会变化。"
                  "细化轨迹没有额外计算同状态单步零动作分支，因此不能沿用原步长的即时节省量来分解新结果。","",
                  f"### 各种条件共同完整的 {s['complete']} 个配对","",
                  "只在单独的敏感性分析中，同时保留所有停用点、控制前缀和积分条件都能计算增益的行。"
                  "下表报告平均绝对增益差，即先对每个配对取绝对值再平均。"
                  "最后一列给出停 100 时增益为负的判定改变的比例。该筛选依赖实际运行结果，"
                  "只解释这个条件子集。","",
                  "| 条件差 | 停 50，pp | 停 100，pp | 停 250，pp | 全程，pp | 停 100 负值判定改变 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for a,b in PAIRS:
        q=complete[a+"-"+b]
        lines.append(f"| {a} − {b} | {ci(q['stop50']['abs_change_pp'])} | {ci(q['stop100']['abs_change_pp'])} | "
                     f"{ci(q['stop250']['abs_change_pp'])} | {ci(q['stop500']['abs_change_pp'])} | "
                     f"{rate(q['stop100']['sign_flip'])} |")
    lines.extend(["","| 条件 | 停 100 增益 % | 50→100 净贡献 pp | 100→250 净贡献 pp | 50→250 净贡献 pp |",
                  "|---|---:|---:|---:|---:|"])
    for name in LEVELS:
        q=complete[name]
        lines.append(f"| {name} | {ci(q['stop100']['gain_pct'])} | {ci(q['50-100']['net_pp'])} | "
                     f"{ci(q['100-250']['net_pp'])} | {ci(q['50-250']['net_pp'])} |")
    lines.extend(["","## 物理时长与计算量","",
                  "| 条件 | 任务数 | 积分步长 | 每周期子步 | 控制周期 | 总物理时长 | 路径 | 路径累计子步 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for x in s["budget"]:
        lines.append(f"| {x['level']} | {x['jobs']} | {x['step_size']} | {x['substeps']} | {x['period']} | "
                     f"{x['duration']:.1f} | {x['paths']:,} | {x['solver_substeps']:,} |")
    provenance=s["provenance"]
    original=[x for x in provenance if x["level"]=="BW1"]
    recorded=sum(r["source_has_action_sha256"] for r in original)
    lines.extend(["",f"6 个原始 BW 停用任务、12 个 BW 细化任务和 72 个 CPU 分片合计 {runs:,} 条路径，"
                  f"按每条路径逐步累计为 {steps:,} 个控制周期和 {substeps:,} 个求解器子步。"
                  f"其中新增复算 {added:,} 个子步。这里计入所有计划子步，包括发生非有限结果后的固定长度循环。"
                  "这些数值未按硬件并行程度折算运行时长。","",
                  "## 来源、统计和解释边界","",
                  "- 只读取开发集 Turb 分片，逐任务核对已注册配置、输入标识、源动作哈希、"
                  "原始 6 个一步审计面板、训练模型标识和控制周期。CPU 每份 16 条，按偏移 0、16、32、48 "
                  "还原对应的 64 个场景。BW 每个任务直接回放 64 条。",
                  "- 运行时逐字节核对完整源动作哈希并重建各停用前缀，逐步核对同组内各前缀与全程控制的动作、"
                  "场代价和累计代价。各停用点之后的动作全为零。公开摘要核对每个后端相同切片在不同细化倍数下"
                  "执行动作的哈希。CPU 与 BW 批形状不同，无法从切片哈希单独重建整个动作张量。"
                  f"原始一步审计面板中另有动作哈希的任务数为 {recorded}/{len(original)}。"
                  f"所有已存检查点的动作费用相对原始回放的最大绝对差为 "
                  f"{max(x['max_effort_error'] for x in provenance):.3g}。",
                  f"- 数据种子为 42 和 202709，每个有 64 个评估场景。3 个训练标签共享每个数据种子的场景。"
                  f"使用 {B:,} 次交叉自助抽样，随机种子 {s['design']['seed']}。独立重采样数据种子与训练标签，"
                  "每次抽到数据种子时在其中重采样场景。所有步长、后端、停用点和训练标签共享同一场景抽样。"
                  "完整子集以同步抽样的保留行之和除以保留行数。方括号默认给出逐项 95% 百分位区间。"
                  "重点两段的十二重校正只用于同一分析人群内的六组数值条件与两段净贡献。",
                  "- 该组复核由已观察到的失败触发。只有两个开发数据种子，所有策略动作来自同一原始后端。"
                  "硬件、批量和计算实现同时改变，无法将跨后端差异归因于其中某个单一因素。"
                  "没有独立的精确解，最细步长只能作为对照。单条轨迹的差异、总体指标的稳定性和离散收敛"
                  "是不同问题。本实验未验证真实解、积分收敛阶或新控制器的泛化表现。","",
                  "[原始来源](provenance.csv) · [逐种子](per_seed.csv) · [共同完整样本](finite_pairs.csv) · "
                  "[计算量](budget.csv) · [完整统计](summary.json)","",
                  "在仓库根目录执行 `python scripts/summarize_wave10_withdrawal_refine.py "
                  "--results results --out results/wave10_archive/withdrawal_refine`。",""])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"results/wave10_archive/withdrawal_refine")
    args=parser.parse_args()
    s,rows=build(args.results)
    write_tables(args.out,s,rows)
    figure(args.out,s)
    (args.out/"README.md").write_text(report(s),encoding="utf-8")
    print("Verified 6 original Turb replays, 84 integrations and 6 source panels.",flush=True)
    print("Fully observed across all settings:",s["complete"],"/",s["n"])
    print("Event reports:",len(s["events"]))


if __name__=="__main__":
    main()
