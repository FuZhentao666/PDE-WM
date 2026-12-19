"""Compute event timing, the cost identity and the distance budget on every assigned start."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_separation_ledger as lg, wave10_margin as m
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate, complete_mean, BOOTSTRAP, DEFAULT_SEED
from scripts import export_wave10_separation as release

FIELDS=("env","scheme","arm")
BASE=ROOT/"results/wave10_archive"
EXPECTED=tuple(d for _,_,d,_ in m.source.BLOCKS)
METRICS=("separation","alignment","saving","net","transport","viscous","defect","injection",
         "pulse","effort","distance","terminal","sum_abs_defect")
CLOSURE=("cost_error","distance_error","alignment_error","max_defect")


def values(x,gamma):
    events=lg.events(x,gamma)
    extra=lg.bound(x,gamma)
    raw={k:complete_mean(x[k]) for k in (*METRICS,"reference","charge")}
    percent={k+"_pct":complete_mean(100*x[k]/x["reference"]) for k in METRICS}
    row={k:float(v.mean()) for k,v in events.items()}
    for k in lg.COUNTS:
        row[k]=complete_mean(np.where(x["unavailable"],np.nan,x[k]/lg.H))
    return dict(**row,**raw,**percent), events, extra


def joint_events(by_scheme):
    """Intersect on the original start index within each fitted block."""
    schemes = ("low","wide","fine")
    lg.need(set(by_scheme) == set(schemes), "Missing paired scheme")

    def get(key):
        return np.stack([by_scheme[name][key] for name in schemes])

    ok = ~get("unavailable").any(0)
    guard, lost = get("guard"), get("lost")
    both = ok & lost.all(0)
    out = dict(unavailable=~ok, lost=both, guard=ok & guard.all(0),
               guard_no_loss=ok & (guard & ~lost).all(0),
               lost_no_guard=both & ~guard.any(0),
               lost_no_growth=both & ~get("growth").any(0))
    for key in ("aggregate_contracts", "applicable", "useful"):
        out[key] = ok & get(key).all(0)
    for kind in ("stage","loss"):
        prefix = kind+"_"
        total = np.zeros_like(ok, dtype=int)
        for name in ("earlier","same","later","alone","guard_only","neither"):
            q = ok & get(prefix+name).all(0)
            total += q
            out[prefix+name] = q
        lg.need((total<=1).all(), "Overlapping first event orders")
        out[prefix+"mixed"] = ok & (total==0)
        prior = (get(prefix+"earlier") | get(prefix+"alone")).all(0)
        out[prefix+"prior_or_alone"] = ok & prior
        out[prefix+"final_prior_or_alone"] = both & prior
        out[prefix+"final_same"] = both & out[prefix+"same"]
        out[prefix+"final_later"] = both & out[prefix+"later"]
        out[prefix+"final_mixed"] = both & ~(prior | out[prefix+"same"] | out[prefix+"later"])
    return out


def joint_rows(groups):
    rows = []
    for (env,arm,ds), parts in sorted(groups.items()):
        events = joint_events(parts)
        lg.need(all(v.shape==(16,) and v.dtype==np.bool_ for v in events.values()), "Bad start indices")
        rows.append(dict(env=env,scheme="all",arm=arm,dataset=ds,
                         **{k:float(v.mean()) for k,v in events.items()}))
    lg.need(len(rows)==2*8*32, "Missing block in order comparison")
    return rows


def summary(jobs,data,info,bootstrap=BOOTSTRAP):
    rows=[]
    timing={}
    grouped={}
    checks=[]
    for i,job in enumerate(jobs):
        cfg=job["configuration"]
        ds=cfg["ds"]
        for j,arm in enumerate(m.ARMS):
            key=cfg["env"],cfg["scheme"],arm
            head=dict(zip(FIELDS,key))
            x={k:v[i,j] for k,v in data.items()}
            row,events,extra=values(x,m.GAMMA[j])
            cell=grouped.setdefault((cfg['env'],arm,ds),{})
            lg.need(cfg['scheme'] not in cell, 'Repeated paired scheme')
            cell[cfg['scheme']]=events
            rows.append(dict(**head,dataset=ds,fit=cfg["seed"],train_ds=cfg["train_ds"],**row))
            if key not in timing:
                timing[key]=dict(dates={k:[] for k in lg.FIRST},events={k:0 for k in events},
                                 bound={k:[] for k in ("ratio","price","factor")},errors={k:[] for k in CLOSURE})
            t=timing[key]
            for k in lg.FIRST:
                t["dates"][k].extend(x[k].tolist())
            for k in events:
                t["events"][k]+=int(events[k].sum())
            for k in t["bound"]:
                q=extra[k]
                t["bound"][k].extend(q[np.isfinite(q)].tolist())
            for k in t["errors"]:
                q=x[k]
                t["errors"][k].extend(q[np.isfinite(q)].tolist())
    lg.need(len(rows)==192*8 and len(timing)==48,"Incomplete study")
    metrics=list(rows[0])[6:]
    stats=aggregate(rows,FIELDS,EXPECTED,metrics,B=bootstrap)
    order=joint_rows(grouped)
    stats.extend(aggregate(order,FIELDS,EXPECTED,list(order[0])[4:],B=bootstrap))
    logs=[]
    for combo,r in sorted(timing.items()):
        key=dict(zip(FIELDS,combo))
        details={}
        for measure,ts in r["dates"].items():
            ts=np.array(ts)
            lg.need(ts.shape==(512,),"Missing assigned starts")
            days,counts=np.unique(ts,return_counts=True)
            observed=ts[ts>0]
            details[measure+"_median"]=float(np.median(observed)) if observed.size else None
            for d,n in zip(days,counts,strict=True):
                logs.append(dict(**key,event=measure,period=int(d),starts=int(n)))
        for measure,obs in r["bound"].items():
            details[measure+"_available"]=len(obs)
            details[measure+"_median"]=float(np.median(obs)) if obs else None
        for measure,obs in r["errors"].items():
            details[measure+"_max"]=max(obs,default=None)
        checks.append(dict(**key,starts=512,**r["events"],**details))
    status=dict(bootstrap=bootstrap,seed=DEFAULT_SEED,blocks=32,starts_per_block=16,starts_per_group=512,
                groups=len(timing),jobs=len(jobs),revision=info["commit"],periods=info["periods"],
                exact_checks=sum(x["checks"] for x in info["jobs"]),
                original_batch_retries=sum(x["method"]=="expanded" for x in info["jobs"]),
                seconds=sum(x["seconds"] for x in info["jobs"]),
                unavailable=sum(r["unavailable"] for r in checks),
                **{k:max((r[k+"_max"] for r in checks if r[k+"_max"] is not None),default=None)
                   for k in CLOSURE})
    return dict(blocks=rows,paired=stats,counts=checks,timing=logs,order_blocks=order),status


def main(folder,parents,veto):
    jobs,data,info=release.load(parents,veto,folder)
    tables,checked=summary(jobs,data,info)
    for name,rows in tables.items():
        write_csv(folder/(name+".csv"),rows)
    (folder/"validation.json").write_text(json.dumps(checked,indent=2,allow_nan=False)+"\n",
                                         encoding="ascii",newline="\n")
    print(json.dumps(checked,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"separation")
    p.add_argument("--parents",type=Path)
    p.add_argument("--veto",type=Path)
    args=p.parse_args()
    main(args.out,args.parents or args.out.parent/"margin",args.veto or args.out.parent/"veto")
