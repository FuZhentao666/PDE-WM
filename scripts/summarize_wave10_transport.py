#!/usr/bin/env python3
"""Reconstruct the equal-time Oracle ablations from the 16 development jobs."""
from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from pde_wm.wave10.records import Group, finite, read_records, same
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _replicates
from pde_wm.wave10.study import digest, interval, seed_rows, write_csv, write_gz
from pde_wm.wave10.transport import ARMS,BANDS,DATASETS,HOLDS,INITIAL,MACRO,REYNOLDS,TICK,recipes

CELLS=tuple(itertools.product(REYNOLDS,INITIAL,HOLDS))
HORIZON=2*MACRO
FACTORS=("Re","strength","frequency")
PAIRS=(("span","full"),("span","norm"),("norm","full"),("load","span"),
       ("full","zero"),("span","zero"),("norm","zero"),("load","zero"))
TIMES=(20,50,100,200,HORIZON)
PROJECTION=("span_vs_full","span_vs_norm")
FAMILY=len(CELLS)*len(PROJECTION)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def cell_label(cell):
    re,scale,hold=cell
    return f"Re{int(re)}_sd{3*scale:g}_dt{hold*TICK:g}"


def registered(results):
    specs=list(recipes("transport",("turb",),DATASETS,()))
    expected={c["experiment_id"]:c for c in specs}
    rows={}
    for r in read_records(results,["dev_turb"]):
        key=r["experiment_id"]
        if key not in expected:
            continue
        c=expected[key]
        require(r["status"]=="complete" and r["configuration"]==c, f"Changed or incomplete {key}")
        require(r["device"]=="cuda" and r["git_commit"] and r["source_sha256"], f"Missing source proof in {key}")
        require(r["metrics"]["device_name"] and r["node"] and isinstance(r["card"],int)
                and r["exit_code"]==0 and r["runtime"]>0, f"Missing hardware provenance in {key}")
        pair=((c["reynolds"],c["initial_scale"],c["hold"]),c["ds"])
        require(pair not in rows, f"Duplicated {key}")
        rows[pair]=r
    require(set(rows)==set(itertools.product(CELLS,DATASETS)),"Incomplete transport panel")
    require(len({r["source_sha256"] for r in rows.values()})==1,"Inconsistent transport code")
    return rows


def verify_scores(a):
    """Verify the signed outcome from independent stored costs. Preserve missing entries."""
    raw,zero,field,effort,gain=(np.asarray(a[k],float) for k in
                               ("raw_cost","zero_cost","state_cost","action_cost","gain"))
    require(all(v.shape==(64,) for v in (raw,zero,field,effort,gain)), "Truncated costs")
    with np.errstate(invalid="ignore",divide="ignore"):
        expected=np.where(np.isfinite(zero)&(zero>0),100.*(zero-raw)/zero,np.nan)
    require(np.allclose(raw,field+effort,rtol=1.e-10,atol=1.e-9,equal_nan=True),"Inconsistent integrated costs")
    require(np.allclose(gain,expected,rtol=1.e-10,atol=1.e-9,equal_nan=True),"Incorrect benefit sign or denominator")
    require(not (effort<0).any() and not (field<0).any(),"Negative enstrophy or effort")


def audit_pairs(rows):
    """Check common inputs and frequency-invariant outcomes across devices."""
    ledger=[]
    for ds,re,scale in itertools.product(DATASETS,REYNOLDS,INITIAL):
        slow,fast=(rows[(re,scale,h),ds] for h in HOLDS)
        a,b=slow["metrics"],fast["metrics"]
        shared={k:a[k] for k in ("controller_id","input_id","initial_id","forcing_id","zero_id")}
        require(all(b[k]==v for k,v in shared.items()),"Inconsistent frequency pairing")
        require(digest(a["rows"]["zero"]["by_horizon"])==digest(b["rows"]["zero"]["by_horizon"]),
                "Unexpected zero drift")
        different={arm+"_changed":a["rows"][arm]["action_sha256"]!=b["rows"][arm]["action_sha256"]
                   for arm in ("full","span","norm")}
        ledger.append(dict(dataset=ds,Re=re,initial_sd=scale*3,slow=slow["experiment_id"],
                           fast=fast["experiment_id"],slow_node=slow["node"],slow_gpu=slow["card"],
                           fast_node=fast["node"],fast_gpu=fast["card"],**shared,**different,
                           load_action_id=a["rows"]["load"]["action_sha256"],
                           load_cost_id=digest(a["rows"]["load"]["by_horizon"])))
    return ledger


def validate(rows):
    fixed={}
    branches=defaultdict(int)
    def shared(k,v):
        require(v and fixed.setdefault(k,v)==v,f"Changed experimental invariant {k}")
    for (cell,ds),r in rows.items():
        m=r["metrics"]
        re,scale,hold=cell
        require(m["duration"]==25. and m["score_period"]==TICK and m["updates"]==HORIZON//hold,
                "Physical time or update count differs")
        require(m["evaluation_seed"]==740000+ds, "Unexpected evaluation draw")
        require(set(m["rows"])==set(ARMS),"Missing comparator")
        for field in ("controller_id","geometry_id"):
            shared(field,m[field])
        for field in ("base_id","input_id","unscaled_id","forcing_id"):
            shared((field,ds),m[field])
        shared(("initial",ds,scale),m["initial_id"])
        shared(("untreated",ds,re,scale),m["zero_id"])
        require(m["geometry_id"]==digest(dict(controller=m["controller_id"],tick=TICK,dt=.0025,
                                               n=64,duration=m["duration"])), "Changed fixed maps")
        require(m["base_id"]==digest(dict(input=m["input_id"],start=m["unscaled_id"],
                                          forcing=m["forcing_id"],geometry=m["geometry_id"])), "Changed pairing")
        require(m["pair_id"]==digest(dict(base=m["base_id"],re=re,initial=m["initial_id"],
                                          zero=m["zero_id"],hold=hold)), "Wrong cell assignment")
        for arm,u in m["rows"].items():
            require((u["n"],u["offset"],u["horizon"],u["period"],u["pde_dt"],u["pde_substeps"])==
                    (64,0,HORIZON,TICK,.0025,20), "Scoring clock changed")
            require((u["pair_id"],u["input_id"],u["evaluation_seed"])==
                    (m["pair_id"],m["input_id"],m["evaluation_seed"]), "Controller data pairing differs")
            require(u["first_latent"] is None and len(u["first_module"])==64, "Unexpected latent or failure flags")
            require(set(u["by_horizon"])==set(map(str,TIMES)), "Incomplete timeline")
            for h in map(str,TIMES):
                a=u["by_horizon"][h]
                require(a["n"]==64 and a["zero_cost"]==m["rows"]["zero"]["by_horizon"][h]["raw_cost"],
                        "Wrong zero reference")
                verify_scores(a)
            for key,a in u["integrals"].items():
                require(len(a)==64 and (arm=="full" or "at_full" not in key),"Malformed counterfactual")
            for kind in (["tick_branch","macro_branch"]+(["at_full_norm","at_full_span"] if arm=="full" else [])):
                events=np.asarray(u["integrals"]["first_"+kind+"_bad"])
                require(np.all((events==-1)|((events>=1)&(events<=HORIZON))),"Invalid first-event clock")
                branches[kind]+=int(np.sum(events>0))
            if arm=="zero":
                require(u["action_norm"]==u["action_change"]==u["saturation"]==0.,"Nonzero untreated action")
                shared("zero_actions",u["action_sha256"])
            if arm=="load":
                shared(("load_actions",ds),u["action_sha256"])
            if arm in ("zero","load"):
                shared((arm,ds,re,scale),digest({k:u[k] for k in
                      ("action_sha256","action_norm","action_change","saturation","by_horizon","first_module",
                       "first_nonfinite","first_physical","integrals")}))
    require(len({m["metrics"]["base_id"] for m in rows.values()})==len(DATASETS),"Duplicated data population")
    for d in DATASETS:
        require(fixed["initial",d,1.]==fixed["unscaled_id",d] and fixed["initial",d,.5]!=fixed["unscaled_id",d],
                "Initial strength did not change as specified")
    return dict(matched_frequency_controls=len(DATASETS)*len(REYNOLDS)*len(INITIAL)*2,
                audit_pairs=audit_pairs(rows),invalid_branch_trajectories=dict(branches),
                solver_ticks_per_trajectory=HORIZON,macrosteps_per_trajectory=MACRO,
                unique_initial_fields_before_scaling=64*len(DATASETS),controller_id=fixed["controller_id"],
                source={r["experiment_id"]:dict(source_sha256=r["source_sha256"],git_commit=r["git_commit"],
                        gpu=r["metrics"]["device_name"],node=r["node"],card=r["card"],
                        runtime=r["runtime"],metrics_sha256=digest(r["metrics"])) for r in rows.values()})


def panel(rows,cell,arm):
    group=Group()
    integrals=defaultdict(list)
    for d in DATASETS:
        r=rows[cell,d]
        t=r["metrics"]["rows"][arm]
        group.add(d,0,t,r["experiment_id"])
        for k,v in t["integrals"].items():
            integrals[k].append(v)
    x={k:np.asarray(v,float)[:,None,:] for k,v in integrals.items()}
    for k,v in x.items():
        require(v.shape==(len(DATASETS),1,64),"Unbalanced auxiliary quantity")
    terminal=group.horizon(HORIZON,64)
    require(terminal.ids==DATASETS and terminal.seeds==(0,),"Unexpected training axis")
    for tag in ("tick","macro"):
        missed=x[f"first_{tag}_branch_bad"]>0
        require(not (missed & np.isfinite(x[tag+"_saving"])).any(),"An undefined branch became a finite saving")
        pieces=sum(x[f"{tag}_change_{k}"] for k in BANDS)-terminal.action
        valid=np.isfinite(terminal.field)&np.isfinite(x[tag+"_saving"])
        require(np.all(np.abs(pieces[valid]-x[tag+"_saving"][valid])<=
                       1.e-5*np.maximum(1.,terminal.field[valid])),"Wrong local saving sign")
    if arm=="full":
        for key in ("span","norm"):
            missed=x[f"first_at_full_{key}_bad"]>0
            require(not (missed&np.isfinite(x[f"at_full_{key}"])).any(),"Failed substitution has a finite saving")
    # Enstrophy computed in real space and via the full FFT differs only by roundoff.
    spectral=sum(x["band_"+b] for b in BANDS)
    mask=np.isfinite(spectral)&np.isfinite(terminal.field)
    require(np.allclose(spectral[mask],terminal.field[mask],rtol=1.e-5,atol=1.e-8),
            "Enstrophy does not close in Fourier space")
    require(np.allclose(terminal.J,terminal.field+terminal.action,rtol=1.e-10,atol=1.e-9,equal_nan=True),
            "Physical costs and action fees do not close")
    return group,terminal,x


def means(columns,B=DEFAULT_B):
    """One D by 1 by N paired draw for all supplied columns. No row deletion."""
    names=list(columns)
    data=np.stack([columns[k] for k in names],axis=-1)
    require(data.ndim==4 and data.shape[1]==1,"Missing paired data axes")
    good=np.isfinite(data).all((0,1,2))
    intervals={}
    if good.any():
        distribution=_replicates(data[...,good],[],B,DEFAULT_SEED)
        limits=np.quantile(distribution,[.025,.975],axis=0)
        for index,ci in zip(np.flatnonzero(good),limits.T):
            intervals[names[index]]=ci.tolist()
    return {k:dict(estimate=finite(x.mean()) if good[j] else None,ci95=intervals.get(k),
                   invalid=int((~np.isfinite(x)).sum()),
                   by_dataset=[finite(v.mean()) if np.isfinite(v).all() else None for v in x])
            for j,(k,x) in enumerate(columns.items())}


def contributions(p,x):
    with np.errstate(divide="ignore",invalid="ignore"):
        rate=np.where(np.isfinite(p.J0)&(p.J0>0),100./p.J0,np.nan)
        a={k:v for k,v in x.items() if not k.startswith("first_")}
        for key in ("tick","macro"):
            saving=x[key+"_saving"]
            a[key+"_pp"]=rate*saving
            a[key+"_remainder_pp"]=p.gain-a[key+"_pp"]
            a[key+"_branch_event"]=(x[f"first_{key}_branch_bad"]>0).astype(float)
            valid=np.isfinite(saving)&np.isfinite(p.gain)
            a[key+"_reversal_rate"]=np.where(valid,((saving>0)&(p.gain<0)).astype(float),np.nan)
        a["energy_invariant"]=sum(x["band_"+b] for b in BANDS[:3])
        a["energy_complement"]=sum(x["band_"+b] for b in BANDS[3:])
        return a


def decomposition(p,x,first,second):
    """Effect is savings of first against second. Local signs use the full-policy history."""
    a,b=p[first],p[second]
    require(a.ids==b.ids and a.pairs==b.pairs and same(a.J0,b.J0),"Unpaired comparator")
    with np.errstate(divide="ignore",invalid="ignore"):
        rate=np.where(np.isfinite(a.J0)&(a.J0>0),100./a.J0,np.nan)
        net=b.J-a.J
        delta=a.gain-b.gain
        out=dict(net_pp=delta,absolute=net,effort_pp=rate*(b.action-a.action))
        for field in BANDS:
            key="band_"+field
            out[field+"_pp"]=rate*(x[second][key]-x[first][key])
        out["invariant_pp"]=sum(out[k+"_pp"] for k in BANDS[:3])
        out["complement_pp"]=sum(out[k+"_pp"] for k in BANDS[3:])
        out["parseval_residual_pp"]=delta-out["effort_pp"]-out["invariant_pp"]-out["complement_pp"]
        # A separate diagnostic of the action's effect at each method's *own* states.
        for tag in ("tick","macro"):
            out[tag+"_own_pp"]=rate*(x[first][tag+"_saving"]-x[second][tag+"_saving"])
        if first in ("norm","span") and second in ("norm","full"):
            ref=x["full"]
            local=ref["at_full_"+first]-(ref["at_full_norm"] if second=="norm" else 0.)
            out.update(local_at_full=local,local_at_full_pp=rate*local,history=net-local,
                       history_pp=delta-rate*local)
    return out


def factorial(values):
    """Balanced main contrasts and unscaled differences of differences.

    Each within-cell effect is paired *before* contrasts across interventions.
    Every array uses the same D × 1 × N trajectories. Never subtract raw costs
    while sharing a zero reference between different physical systems.
    """
    require(set(values)==set(CELLS),"Missing factorial cell")
    columns=tuple(values[CELLS[0]])
    require(all(tuple(v)==columns for v in values.values()),"Incomplete measurements")
    signs={c:tuple(1 if value==axis[-1] else -1 for value,axis in zip(c,(REYNOLDS,INITIAL,HOLDS))) for c in CELLS}
    out={}
    for order in range(4):
        for axes in itertools.combinations(range(3),order):
            name="_x_".join(FACTORS[j] for j in axes) or "balanced"
            weights={c:(2**order/8)*float(np.prod([signs[c][j] for j in axes])) for c in CELLS}
            out[name]={k:sum(weights[c]*values[c][k] for c in CELLS) for k in columns}
    for scale,hold in itertools.product(INITIAL,HOLDS):
        low,high=(values[re,scale,hold] for re in REYNOLDS)
        out[f"Re_at_sd{3*scale:g}_dt{TICK*hold:g}"]={k:high[k]-low[k] for k in columns}
    return out


def compute(rows,B=DEFAULT_B):
    checks=validate(rows)
    result=dict(checks=checks,B=B,seed=DEFAULT_SEED,datasets=DATASETS,n_per_dataset=64,cells={},factorial={},
                sensitivity_family=FAMILY)
    seed_table=[]
    specs=defaultdict(dict)
    for cell in CELLS:
        label=cell_label(cell)
        panels,x,snapshots={},{},{}
        entry=dict(arms={},effects={},timeline={},timeline_effects={})
        for arm in ARMS:
            group,panel_data,extra=panel(rows,cell,arm)
            panels[arm],x[arm]=panel_data,extra
            seed_table.extend(seed_rows(panel_data,label+"/"+arm))
            entry["arms"][arm]=dict(summary=panel_data.summarize(B),diagnostics=means(contributions(panel_data,extra),B))
            entry["timeline"][arm]={}
            for h in TIMES:
                p=group.horizon(h,64)
                snapshots[h,arm]=p
                entry["timeline"][arm][str(h)]=means(dict(gain_pct=p.gain,expected_cost=p.J,
                    invalid=(~np.isfinite(p.gain)).astype(float),physical=p.physical.astype(float)),B)
        for a,b in PAIRS:
            key=a+"_vs_"+b
            d=decomposition(panels,x,a,b)
            entry["effects"][key]=dict(paired=panels[a].compare(panels[b],B),terms=means(d,B))
            if key in PROJECTION:
                specs[key][cell]=d
                entry["effects"][key]["family_limits"]=interval(d["net_pp"],B,FAMILY)
                entry["timeline_effects"][key]={}
                for h in TIMES:
                    v,w=snapshots[h,a],snapshots[h,b]
                    require(v.pairs==w.pairs and same(v.J0,w.J0),"Unpaired trajectory at a scoring endpoint")
                    delta=v.gain-w.gain
                    entry["timeline_effects"][key][str(h)]=means(dict(
                        net_pp=delta,absolute=w.J-v.J,change_to_end_pp=d["net_pp"]-delta),B)
        result["cells"][label]=entry
        print(label,"complete",flush=True)
    for pair,data in specs.items():
        result["factorial"][pair]={k:means(v,B) for k,v in factorial(data).items()}
    return result,seed_table


def limits(row):
    return [row["estimate"],*(row["ci95"] or (None,None))]


def flat(prefix,rows):
    out=dict(prefix)
    for metric,v in rows.items():
        if isinstance(v,dict) and "ci95" in v:
            out[metric],out[metric+"_lo"],out[metric+"_hi"]=limits(v)
    return out


def save(out,results,seeds):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    write_gz(out/"summary.json.gz",results)
    write_csv(out/"by_dataset.csv",[{k:v for k,v in r.items() if k!="training"} for r in seeds])
    write_csv(out/"hardware_pairs.csv",results["checks"]["audit_pairs"])
    arms,effects,curves,fac,auxiliary,paths=[],[],[],[],[],[]
    for label,v in results["cells"].items():
        for arm,u in v["arms"].items():
            row=flat(dict(cell=label,arm=arm),u["summary"])
            row.update(invalid=u["summary"]["n_nonfinite"],first_nonfinite=u["summary"]["first_numerical_events"])
            arms.append(row)
            for k,var in u["diagnostics"].items():
                auxiliary.append(dict(cell=label,arm=arm,metric=k,estimate=var["estimate"],
                                      lower=(var["ci95"] or [None,None])[0],
                                      upper=(var["ci95"] or [None,None])[1],
                                      invalid=var["invalid"],d42=var["by_dataset"][0],d202709=var["by_dataset"][1]))
            for h,terms in v["timeline"][arm].items():
                curves.append(flat(dict(cell=label,arm=arm,tick=int(h),time=TICK*int(h)),terms))
        for pair,series in v["timeline_effects"].items():
            for h,terms in series.items():
                paths.append(flat(dict(cell=label,contrast=pair,tick=int(h),time=TICK*int(h)),terms))
        for k,var in v["effects"].items():
            row=flat(dict(cell=label,contrast=k),var["paired"])
            row["d42"],row["d202709"]=var["terms"]["net_pp"]["by_dataset"]
            row["family_lo"],row["family_hi"]=var.get("family_limits") or [None,None]
            terms={**var["terms"]}
            for key in ("local_at_full","local_at_full_pp","history","history_pp"):
                terms.setdefault(key,dict(estimate=None,ci95=None))
            effects.append(flat(row,terms))
    for pair,data in results["factorial"].items():
        for contrast,v in data.items():
            fac.append(flat(dict(comparison=pair,contrast=contrast),v))
    for name,rows in (("arms",arms),("diagnostics",auxiliary),("effects",effects),("timeline",curves),
                      ("timeline_effects",paths),("factorial",fac)):
        write_csv(out/(name+".csv"),rows)
    plot(out/"transport.png",results)
    timing_figure(out/"timing.png",results)
    report(out/"README.md",results)


def plot(path,r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink="#172D3E"
    amber="#BE511D"
    teal="#007A73"
    slate="#6B7789"
    purple="#6853A4"
    labels=[cell_label(c) for c in CELLS]
    with plt.rc_context({"font.size":10,"font.family":"DejaVu Sans","text.color":ink,
                         "axes.labelcolor":ink,"axes.edgecolor":"#9EB2C0","xtick.color":ink,
                         "ytick.color":ink,"axes.linewidth":.8}):
        fig,axes=plt.subplots(1,3,figsize=(14.1,7.1),gridspec_kw=dict(width_ratios=(1.1,1.,1.)))
        fig.subplots_adjust(left=.142,right=.975,top=.787,bottom=.155,wspace=.17)
        fig.text(.025,.957,"Projection effects at fixed physical time",fontsize=19,weight="bold",ha="left",va="top")
        if r["B"] != DEFAULT_B:
            fig.text(.965,.948,"SYNTHETIC TEST",fontsize=12,color=amber,ha="right",weight="bold")
        fig.text(.025,.90,"Oracle interventions   /   128 paired initial fields   /   identical forcing through time 25",
                 fontsize=11,color=slate,ha="left")
        titles=["A   Gain over zero (%)","B   Projected minus full (pp)","C   Cost components (pp)"]
        series=[
            [("Full",amber,"o"),("Projected",teal,"D"),("Norm",slate,"s"),("Load",purple,"^")],
            [("Local",amber,"o"),("History",purple,"s"),("Net",teal,"D")],
            [("Invariant",teal,"o"),("Complement",purple,"s"),("Effort",slate,"^")]]
        for j,ax in enumerate(axes):
            ax.set_axisbelow(True)
            for i in (0,2,4,6):
                ax.axhspan(i-.5,i+1.5,color="#F2F7F9" if i in (0,4) else "#FCFDFE",zorder=-5)
            ax.axhline(3.5,color="#B4C5D1",lw=1.1)
            ax.set_ylim(7.55,-.55)
            ax.set_yticks(range(8))
            ax.tick_params(axis="y",length=0,pad=10)
            if not j:
                names=[f"{re:>4}     {scale*3:.1f}     {hold*TICK:.2f}" for re,scale,hold in CELLS]
                ax.set_yticklabels(names,fontfamily="DejaVu Sans Mono",fontsize=9)
                ax.text(-.042,1.02,"  Re      SD       Δt",transform=ax.transAxes,ha="right",
                        fontsize=9,fontfamily="DejaVu Sans Mono",weight="bold")
            else:
                ax.set_yticklabels([])
            for side in ("top","left","right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="x",color="#DCE7EB",lw=.75)
            ax.axvline(0,color="#718898",lw=1.1)
            ax.text(0.,1.107,titles[j],transform=ax.transAxes,fontsize=12,weight="bold")
            handles=[Line2D([0],[0],marker=marker,color=color,lw=0,label=title,markersize=5.5)
                     for title,color,marker in series[j]]
            ax.legend(handles=handles,loc="lower left",frameon=False,ncol=len(handles),fontsize=8.8,
                      columnspacing=.72,handletextpad=.36,handlelength=.85,
                      bbox_to_anchor=(-.015,1.018),borderaxespad=0.)
            for i,lab in enumerate(labels):
                cell=r["cells"][lab]
                effect=cell["effects"]["span_vs_full"]["terms"]
                rows=([cell["arms"][a]["summary"]["mean_gain_pct"] for a in ("full","span","norm","load")]
                      if j==0 else [effect[k] for k in (("local_at_full_pp","history_pp","net_pp") if j==1
                                                        else ("invariant_pp","complement_pp","effort_pp"))])
                for y,(_,color,marker),v in zip(np.linspace(i-.265,i+.265,len(rows)),series[j],rows):
                    est,lo,hi=limits(v)
                    if est is None:
                        ax.text(.975,y,"×",transform=ax.get_yaxis_transform(),va="center",ha="right",color=color)
                        continue
                    if lo is not None:
                        ax.plot([lo,hi],[y]*2,color=color,lw=1.45,alpha=.86,solid_capstyle="round")
                    ax.plot([est],[y],marker=marker,ms=5.6,mec="white",mew=.55,mfc=color,zorder=3)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.margins(x=.08)
            ax.tick_params(axis="x",labelsize=9)
        fig.text(.025,.065,"SD = initial vorticity standard deviation.  Δt = action update period.  All settings use the same 0.05 scoring grid.",
                 fontsize=9.6,color=ink)
        fig.text(.025,.030,"Points show means. Lines show descriptive 95% bootstrap intervals across two datasets and their paired starts.  × = undefined mean.",
                 fontsize=9.6,color=slate)
        fig.savefig(path,dpi=160,facecolor="white")
        plt.close(fig)


def timing_figure(path,r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink="#172D3E"
    slate="#657487"
    colors={100:"#B64B1E",1000:"#007772"}
    t=TICK*np.asarray(TIMES)
    styles={2:("o","-"),1:("s",(0,(3,2)))}
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,"xtick.color":ink,
                         "ytick.color":ink,"axes.labelcolor":ink,"axes.edgecolor":"#C3D0D9"}):
        fig,aa=plt.subplots(2,2,figsize=(12.6,7.3),sharex=True,sharey=True)
        fig.subplots_adjust(left=.08,right=.976,bottom=.173,top=.79,hspace=.24,wspace=.09)
        fig.text(.026,.952,"When does projection change cumulative gain?",fontsize=18,weight="bold",va="top")
        if r["B"]!=DEFAULT_B:
            fig.text(.974,.95,"SYNTHETIC TEST",fontsize=11,color=colors[100],ha="right",va="top")
        fig.text(.026,.885,"Paired difference through each endpoint in percentage points. Positive values favor projection.",
                 color=slate,fontsize=11)
        handles=[]
        for re,hold in itertools.product(REYNOLDS,HOLDS):
            marker,style=styles[hold]
            handles.append(Line2D([0],[0],color=colors[re],marker=marker,ls=style,lw=1.7,markersize=5,
                                  mfc=colors[re] if hold==2 else "white",label=f"Re {re}   /   Δt {hold*TICK:.2f}"))
        fig.legend(handles=handles,ncol=4,frameon=False,loc="upper left",bbox_to_anchor=(.019,.878),
                   columnspacing=3.6,handlelength=2.6)
        for i,pair in enumerate(PROJECTION):
            for j,scale in enumerate(INITIAL):
                ax=aa[i,j]
                ax.grid(axis="y",color="#DCE6EC",lw=.8)
                ax.axhline(0,color="#70879B",lw=1.1,zorder=1)
                ax.set_xlim(.1,26)
                ax.set_xticks(t,[f"{v:g}" for v in t])
                ax.yaxis.set_major_locator(MaxNLocator(6))
                ax.tick_params(length=0,pad=7)
                for side in ("top","left","right"):
                    ax.spines[side].set_visible(False)
                if i:
                    ax.set_xlabel("Physical time",labelpad=7)
                reference="full feedback" if not i else "norm-matched feedback"
                ax.set_title(f"Projected minus {reference}    /    SD {scale*3:g}",
                             loc="left",color=ink,pad=7,fontsize=11,weight="bold")
                for re,hold in itertools.product(REYNOLDS,HOLDS):
                    marker,style=styles[hold]
                    points=r["cells"][cell_label((re,scale,hold))]["timeline_effects"][pair]
                    vals=[points[str(h)]["net_pp"]["estimate"] for h in TIMES]
                    ax.plot(t,vals,marker=marker,color=colors[re],ls=style,lw=1.6,ms=5.2,mew=1.1,
                            mfc=colors[re] if hold==2 else "white")
        fig.text(.026,.059,"SD = initial vorticity standard deviation.  Δt = action update period.  Markers show 128-start averages.",
                 color=slate,fontsize=9.6)
        fig.text(.026,.029,"Lines connect measured endpoints only. Refer to timeline_effects.csv for paired intervals and changes to the final endpoint.",
                 color=slate,fontsize=9.6)
        fig.savefig(path,dpi=160,facecolor="white")
        plt.close(fig)


def fmt(z,places=2):
    return "未定义" if z is None else f"{z:+.{places}f}".replace("-","−")


def ci(x,places=2):
    if x["estimate"] is None:
        return "未定义"
    return fmt(x["estimate"],places)+" ["+", ".join(fmt(k,places) for k in x["ci95"])+"]"


def findings(r):
    if r["B"]!=DEFAULT_B:
        return ["**合成单测，仅验证格式。**",""]
    lines=[]
    for pair,title in (("span_vs_full","完整反馈"),("span_vs_norm","同场匹配范数的反馈")):
        counts=[]
        for re in REYNOLDS:
            rows=[r["cells"][cell_label(c)]["effects"][pair] for c in CELLS if c[0]==re]
            intervals=[v["family_limits"] for v in rows]
            below=sum(lim is not None and lim[1]<0 for lim in intervals)
            above=sum(lim is not None and lim[0]>0 for lim in intervals)
            uncertain=sum(lim is not None for lim in intervals)-below-above
            counts.append(f"Re {re} 的四格中，"+ "、".join(f"{n} 格{msg}" for n,msg in
                          ((below,"低于零"),(above,"高于零"),(uncertain,"包含零"),(4-above-below-uncertain,"未定义")) if n))
        lines.append(f"- **投影与{title}的终点增益差区间**　"+"。".join(counts)+"。")
    lines+=["",f"上面两项是事后敏感性分析。对 {r['sensitivity_family']} 个格内比较采用 Bonferroni 校正，"
             "每尾的分位数概率为 0.025/16。下表均列普通逐项 95% 区间。两种口径都仅描述这两套开发数据，包含零不证明两者等效。",
             ""]
    return lines


def report(path,r):
    lines=["# 投影方向在不同物理条件下的代价",
           "",
           "**开发集真场与真实负荷干预。** 同一批起始场和外力，终点为物理时间 25，统一每 0.05 计费一次。"
           "这里的 500 个计分点与原版 Turb 的 500 个决策周期不可混合。"
           "每个单元格含 2 个数据生成种子，每套各 64 条路径，固定控制器各只有一个实例。",
           "",
           "[设置、公式及限制](../../../docs/WAVE10_TRANSPORT.md) · [实验代码](../../../pde_wm/wave10/transport.py) · "
           "[汇总代码](../../../scripts/summarize_wave10_transport.py)",
           "",
           *findings(r),
           "![不同雷诺数和初场强度下的同历史投影对比与频带贡献](transport.png)",
           "",
           "## 共同零路径下的配对收益",
           "",
           "每行内 full、span、norm、load 分别是完整真场反馈、真场方向投影、保持原方向并匹配范数、真外力负荷参考。"
           "前四列为增益百分数，末两列为投影的增益差及其 95% 配对区间，单位为百分点。正值有利于投影。",
           "",
           "| Re | 初场标准差 | 更新间隔 | full | span | norm | load | span − full | span − norm |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for cell in CELLS:
        c=r["cells"][cell_label(cell)]
        header=f"| {cell[0]} | {3*cell[1]:g} | {TICK*cell[2]:g} | "
        values=[fmt(c["arms"][k]["summary"]["mean_gain_pct"]["estimate"]) for k in ARMS[1:]]
        values.extend(ci(c["effects"][k]["terms"]["net_pp"]) for k in ("span_vs_full","span_vs_norm"))
        lines.append(header+" | ".join(values)+" |")
    lines.extend(["","## 投影减去完整反馈的配对分解","",
                  "同历史项在 full 的当前轨迹上，单独替换当前计分段的动作。历史余项等于净差减同历史项。"
                  "后面三项是另一种独立分解，按平移不变子空间、其正交补和动作费用拆账。每项均除以本轨迹的零控制代价，并以百分点报告。"
                  "每行的两种分解各自加回净差，不将两种分解相加。",
                  "",
                  "| Re | 初场标准差 | 更新间隔 | 同历史项 | 历史余项 | 平移不变 | 正交补 | 动作费用 |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for cell in CELLS:
        c=r["cells"][cell_label(cell)]["effects"]["span_vs_full"]["terms"]
        vals=[fmt(c[k]["estimate"],4 if k=="effort_pp" else 2) for k in
              ("local_at_full_pp","history_pp","invariant_pp","complement_pp","effort_pp")]
        lines.append(f"| {cell[0]} | {3*cell[1]:g} | {TICK*cell[2]:g} | "+" | ".join(vals)+" |")
    lines.extend(["","## 均衡析因对比","",
                  "低到高分别代表雷诺数 100 到 1000，初场空间标准差 1.5 到 3，更新频率每 0.1 一次到每 0.05 一次。"
                  "主效应为其余因素平均后的高水平减低水平，交互为差中差或三重差。"
                  "收益差先在各自物理设置内归一化。绝对节省列保留原始积分代价单位。",
                  "",
                  "| 对比 | span − full（百分点） | full − span（绝对节省） | span − norm（百分点） |",
                  "|---|---:|---:|---:|"])
    for k,label in (("balanced","八格平均"),("Re","雷诺数"),("strength","初场强度"),("frequency","频率"),
                    ("Re_x_strength","雷诺数 × 强度"),("Re_x_frequency","雷诺数 × 频率"),
                    ("strength_x_frequency","强度 × 频率"),("Re_x_strength_x_frequency","三因素交互")):
        a,b=(r["factorial"][key][k] for key in ("span_vs_full","span_vs_norm"))
        lines.append(f"| {label} | {ci(a['net_pp'])} | {ci(a['absolute'])} | {ci(b['net_pp'])} |")
    lines.extend(["","## 雷诺数改变了哪些代价分量","",
                  "下面只取雷诺数从 100 提升到 1000 时的平均改变，均为百分点。"
                  "平移不变项已包含直接外力谐波。正交补按波数模长是否达到 4 拆分。"
                  "局部与历史是第二种独立分解。","",
                  "| 分量 | span − full | span − norm |","|---|---:|---:|"])
    for key,label,places in (("invariant_pp","平移不变项",2),("load4_pp","其中直接外力谐波",2),
                             ("complement_pp","正交补",2),("other_low_pp","其中低频",2),
                             ("other_high_pp","其中高频",2),("effort_pp","动作费",6),
                             ("local_at_full_pp","同历史项",4),("history_pp","历史余项",2)):
        a,b=(r["factorial"][pair]["Re"][key] for pair in PROJECTION)
        lines.append(f"| {label} | {ci(a,places)} | {ci(b,places)} |")
    lines.extend(["","## 投影的收益差怎样随终点改变","",
                  "每个终点的累计收益差用截至该点的零控制代价作分母。只用五个已记录的终点，"
                  "不能从图中确定两条轨迹首次交叉的时刻。"
                  "下表是后续描述性分析，比较 Re 1000 下 span 和 norm，末列对同一路径的两个终点作差再重采样。",
                  "","![五个物理终点下投影与完整反馈及匹配范数控制的增益差](timing.png)","",
                  "| 初场标准差 | 更新间隔 | t=5 | t=10 | t=25 | t=25 减 t=5 |",
                  "|---|---|---:|---:|---:|---:|"])
    for scale,hold in itertools.product(INITIAL,HOLDS):
        points=r["cells"][cell_label((1000,scale,hold))]["timeline_effects"]["span_vs_norm"]
        values=[ci(points[str(h)]["net_pp"]) for h in (100,200,500)]
        values.append(ci(points["100"]["change_to_end_pp"]))
        lines.append(f"| {3*scale:g} | {TICK*hold:g} | "+" | ".join(values)+" |")
    path_count=sum(v["summary"]["n"] for c in r["cells"].values() for v in c["arms"].values())
    terms=[v["summary"] for c in r["cells"].values() for v in c["arms"].values()]
    invalid=sum(a["n_nonfinite"] for a in terms)
    physical=sum(round(a["physical_failure_rate"]["estimate"]*a["n"]) for a in terms)
    numerical=sum(a["first_numerical_events"] for a in terms)
    checks=r["checks"]
    provenance=list(checks["source"].values())
    pairs=checks["audit_pairs"]
    hardware="、".join(sorted({a["node"]+" / "+a["gpu"] for a in provenance}))
    cards="、".join(str(v) for v in sorted({a["card"] for a in provenance}))
    cross=sum((p["slow_node"],p["slow_gpu"])!=(p["fast_node"],p["fast_gpu"]) for p in pairs)
    changed=sum(p[k+"_changed"] for p in pairs for k in ("full","norm","span"))
    invalid_branch=sum(checks["invalid_branch_trajectories"].values())
    lines.extend(["","## 审计与再现","",
                  f"16 个任务共 {path_count:,} 个策略与设置下的轨迹，只有 128 个独立起始场。"
                  f"非有限收益或无效分母 {invalid} 条，物理告警 {physical} 条，出现数值事件 {numerical} 条。"
                  f"零控制和真负荷参考共 {r['checks']['matched_frequency_controls']} 对跨频率核查全部相同。"
                  "相同起始场在多个物理设置下的重复评测不增加独立样本量。",
                  "",
                  f"任务使用 {hardware} 的 {cards} 号卡。{len(pairs)} 对频率对照中 {cross} 对跨卡。"
                  "零路径各计分点能量的哈希、零控制与真实负荷的动作哈希、计分摘要和积分诊断均逐项核对。"
                  f"三种真场反馈的动作序列中，{changed}/{len(pairs)*3} 对在频率改变后哈希不同。"
                  f"单步、双步零动作分支与同历史替代分支出现非有限参考的路径计数合计为 {invalid_branch}。"
                  "代码不读取潜在状态。动作持有期另在合成真场单测中逐步检查。","",
                  f"按数据集和集内初场成对重采样 {r['B']:,} 次，所有方法和因素共享抽样索引。"
                  "两套数据生成种子的百分位区间仅描述本开发面板的不确定性。实际部署还受稀疏观测、模型训练和真正决策周期的影响。"
                  "频带贡献描述能量占用变化，不估计频间通量。历史余项不能独立证明某一流体机理。",
                  "",
                  "逐任务原始数组在 [dev_turb 分片](../records/dev_turb.jsonl.gz)。"
                  "这里的 [逐数据集统计](by_dataset.csv)、[控制器统计](arms.csv)、[所有配对差](effects.csv)、"
                  "[完整析因表](factorial.csv)、[分时统计](timeline.csv)、[分时配对差](timeline_effects.csv)、"
                  "[硬件配对](hardware_pairs.csv)、[分支和能量诊断](diagnostics.csv) "
                  "及 [含来源的结构化汇总](summary.json.gz) 可直接核对。",
                  "",
                  "在仓库根目录重建此分析。",
                  "",
                  "~~~bash","python scripts/summarize_wave10_transport.py","~~~"])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path,default=ROOT/"results"/"wave10_archive"/"transport")
    args=ap.parse_args()
    rows=registered(args.results)
    result,table=compute(rows)
    save(args.out,result,table)
    print("Verified jobs",len(rows),"replicates",result["B"],flush=True)


if __name__=="__main__":
    main()
