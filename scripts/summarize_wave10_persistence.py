"""All assigned starts of the original-Jets transfer, paired by fit and by input."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_persistence as s
from pde_wm.wave10.study import write_csv
from pde_wm.wave10.telemetry import MODULES
from pde_wm.wave10_batch_stats import aggregate, complete_mean, path_metrics, paired_metrics
from scripts import export_wave10_persistence as export

require,check = export.require,export.check
LABELS = tuple(d for _,_,d,_ in s.BLOCKS)
PAIRS = [(k,"zero") for k in s.ARMS[1:]]+list(combinations(s.ARMS[1:],2))
TIMES = ("first_physical","first_nonfinite","first_latent")
DIFFS = ("numerical","physical","invalid_zero","invalid_control","gain_pp")


def validate(row,arm):
    require(set(row)=={*TIMES,"first_module","action_id","by_horizon"} and check.sha(row["action_id"])
            and set(row["by_horizon"])==set(map(str,s.HORIZONS)), "Missing intervention or horizon")
    times={}
    for key in TIMES:
        if arm=="zero" and key=="first_latent":
            require(row[key] is None,"Unexpected estimator in untreated arm")
            continue
        v=check.vector(row[key],key)
        require(np.all((v==-1)|((v>=1)&(v<=s.H)&(v==np.floor(v)))),"Invalid first event time")
        times[key]=v.astype(int)
    module=check.vector(row["first_module"],"first_module")
    require(np.isin(module,[0,1,3,6,7,8]).all() and
            np.array_equal(module==0,times["first_nonfinite"]==-1),"Inconsistent event module")
    if arm=="zero":
        require(np.isin(module,[0,7,8]).all(),"Invalid untreated event")
    return times


def vectors(row,times,h,arm):
    group=row["by_horizon"][str(h)]
    require(set(group)=={"cost","state","effort"},"Cost components changed")
    cost,state,fee=(check.vector(group[k],k) for k in ("cost","state","effort"))
    require(all((np.isnan(v)|(v>=0)).all() for v in (cost,state,fee)),"Negative cost")
    ok=np.isfinite(cost)
    require(np.allclose(cost[ok],(state+fee)[ok],rtol=6.e-5,atol=1.e-7),"Component sum differs")
    if arm=="zero":
        require(np.all(fee==0),"Untreated effort changed")
    flags={k:(v>0)&(v<=h) for k,v in times.items()}
    require(np.all(ok | (flags["first_nonfinite"]&flags["first_physical"])),"Unmarked invalid cost")
    return dict(cost=cost,state=state,effort=fee,numerical=flags["first_nonfinite"],
                physical=flags["first_physical"],latent=flags.get("first_latent"))


def score(v,z):
    a=path_metrics(untreated=z,**v)
    invalid_zero=~np.isfinite(z)|(z<=0)
    invalid_control=~np.isfinite(v["cost"])
    finite=np.isfinite(a["gain"])
    negative=finite&(a["gain"]<0)
    a["metrics"].update(invalid_zero=float(invalid_zero.mean()),invalid_control=float(invalid_control.mean()),
                         negative=float(negative.mean()) if finite.all() else None,
                         negative_lower=float(negative.mean()))
    a["change"]=dict(numerical=v["numerical"],physical=v["physical"],invalid_zero=invalid_zero,
                     invalid_control=invalid_control,gain_pp=a["gain"])
    return a


def compare(plus,minus):
    """Per-start difference. For an interaction, both sides are sums of two branches."""
    require(len(plus)==len(minus) and len(plus) in (1,2),"Wrong paired contrast")
    def total(side,k):
        z=np.stack([r[k] for r in side])
        require(z.shape==(len(side),len(plus[0][k])),"Unbalanced intervention")
        return z.sum(axis=0,dtype=np.float64)
    out={k:complete_mean(total(plus,k)-total(minus,k)) for k in DIFFS}
    rescued=lost=None
    if len(plus)==1:
        new,old=plus[0]["numerical"],minus[0]["numerical"]
        rescued,lost=float((old&~new).mean()),float((~old&new).mean())
        require(abs(lost-rescued-out["numerical"])<1.e-12,"Unpaired alarms")
    return dict(**out,rescued=rescued,new_failure=lost)


def contrasts(dataset,panel):
    def emit(axis,fixed,arm,change,plus,minus):
        return dict(dataset=dataset,axis=axis,fixed=fixed,arm=arm,change=change,**compare(plus,minus))
    for arm in s.ARMS:
        for clock in s.CLOCKS:
            x={cell:panel[clock,cell,arm] for cell in s.CELLS}
            for k in s.CELLS[1:]:
                yield emit("forcing",str(clock),arm,k+"_minus_stationary",[x[k]],[x["stationary"]])
            yield emit("forcing",str(clock),arm,"interaction",
                       [x["joint"],x["stationary"]],[x["phase"],x["amplitude"]])
        for cell in s.CELLS:
            for a,b in combinations(s.CLOCKS,2):
                yield emit("clock",cell,arm,f"{b}_minus_{a}",[panel[b,cell,arm]],[panel[a,cell,arm]])


def process(r,products,events,ends):
    c,m=r["configuration"],r["metrics"]
    ds,clock=c["ds"],c["refine"]
    for cell in s.CELLS:
        rows={arm:m["rows"][cell+"/"+arm] for arm in s.ARMS}
        times={k:validate(v,k) for k,v in rows.items()}
        for k,which in times.items():
            for key,w in which.items():
                modules=rows[k]["first_module"] if key=="first_nonfinite" else [0]*len(w)
                events.update((clock,cell,k,key,t,MODULES[code] if key=="first_nonfinite" else "")
                              for t,code in zip(w,modules,strict=True))
        for h in s.HORIZONS:
            base=dict(dataset=ds,refine=clock,cell=cell,horizon=h)
            panel={}
            for k,row in rows.items():
                v=vectors(row,times[k],h,k)
                if k=="zero":
                    untreated=v["cost"]
                a=score(v,untreated)
                products["policy"].append(dict(**base,arm=k,**a["metrics"]))
                panel[k]=a
                if h==s.H:
                    require((clock,cell,k) not in ends[ds],"Block repeated")
                    ends[ds][clock,cell,k]=a["change"]
            for p,q in PAIRS:
                products["paired"].append(dict(**base,left=p,right=q,**paired_metrics(panel[p],panel[q])))


def summarize(folder):
    keys={"policy":("refine","cell","horizon","arm"),"paired":("refine","cell","horizon","left","right"),
          "intervention":("axis","fixed","arm","change")}
    products={k:[] for k in keys}
    events=Counter()
    ends={d:{} for d in LABELS}
    attempts=0
    for r in export.records(folder):
        process(r,products,events,ends)
        attempts+=len(r["earlier_attempts"])
    for d,p in ends.items():
        require(len(p)==72,"Incomplete block")
        products["intervention"].extend(contrasts(d,p))
    require(len(products["policy"])==13824 and len(products["paired"])==34560
            and len(products["intervention"])==4608 and sum(events.values())==32*3*4*17*256,
            "Unexpected number of cells")
    timing=[dict(refine=i,cell=cell,arm=k,event=event,first_step=int(t),module=module,count=n)
            for (i,cell,k,event,t,module),n in sorted(events.items())]
    write_csv(folder/"first_counts.csv",timing)
    for k,labels in keys.items():
        rows=products[k]
        metrics=[col for col in rows[0] if col not in labels and col not in {"dataset","other"}]
        summary=aggregate(rows,labels,LABELS,metrics)
        write_csv(folder/(k+"_blocks.csv"),rows)
        write_csv(folder/(k+".csv"),summary)
        print(k,len(rows),len(summary),flush=True)
    note=dict(test_starts=len(LABELS)*s.N,episodes=len(LABELS)*72*s.N,
              periods=len(LABELS)*72*s.N*s.H,blocks=len(LABELS),earlier_attempts=attempts,
              new_tests=0,bootstrap_draws=20000,bootstrap_seed=20261217)
    (folder/"validation.json").write_bytes((json.dumps(note,indent=2)+"\n").encode())
    print(note)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=export.DEST)
    summarize(p.parse_args().out)
