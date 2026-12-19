"""Descriptive replay on exactly the same start indices at all five schemes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_resolution as s
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate,path_metrics,complete_mean
from pde_wm.wave10_signed_costs import window,contrasts
from scripts import export_wave10_resolution as export, summarize_wave10_signed_replay as parent

require=s.require
PARENTS=("half","quarter")
LEVELS=(*PARENTS,*s.CASES)
LINKS=(("wide","low"),("fine","wide"))
SOURCES=("own","swap")
FIELDS={"policy":("scheme","arm"),"signed":("scheme","source"),
        "agreement":("source",),"changes":("comparison","arm")}


def alarm(data,h):
    v=np.asarray(data,float)
    require(v.shape==(s.N,) and np.isin(v,[-1,*range(1,s.H+1)]).all(),"Invalid first event")
    return (v>0)&(v<=h)


def arm(record,h,z,scheme,arm):
    require(set(record["by_horizon"])==set(map(str,s.ENDS)),"Missing duration")
    group=record["by_horizon"][str(h)]
    raw,field,high,fee=(np.asarray(group[k],float) for k in ("cost","state","high","effort"))
    require(all(v.shape==(s.N,) and not (v<0).any() for v in (raw,field,high,fee)) and
            np.isfinite(fee).all() and (arm!="zero" or (fee==0.).all()),"Invalid cost vector")
    ok=np.isfinite(raw)
    require(np.allclose(raw[ok],(field+fee)[ok],rtol=1.e-11,atol=1.e-12)
            and (high[ok]<=field[ok]*(1.+1.e-11)).all(),"Charge accounting changed")
    if scheme=="low":
        require((high[ok]==0.).all(),"Unresolved band active at low cutoff")
    numerical=alarm(record["first_nonfinite"],h)
    physical=alarm(record["first_physical"],h)
    require((ok|(numerical&physical)).all(),"Missing failure alarm")
    out=path_metrics(raw,z,state=field,effort=fee,physical=physical,numerical=numerical)
    with np.errstate(divide="ignore",invalid="ignore"):
        fraction=complete_mean(high/field)
    return dict(**out,state=field,effort=fee,tail_fraction=fraction)


def assess(arms,source,h,precision):
    items=[arms[k] for k in ("zero",source+"_plus",source+"_minus")]
    raw,field=(np.stack([a[k] for a in items]) for k in ("cost","state"))
    z,p,m=raw
    valid=np.isfinite(raw).all(0)&np.isfinite(field).all(0)&(z>0)&(field[0]>0)
    failed=np.any([a["failure"] for a in items],0)|~valid
    # Common conservative FP32 gate. Use the actual precision for summation-error bounds.
    q=(h+2)*2.**-24
    rho=q/(1-2*q)
    hit=~failed & (np.maximum(p,m)*(1.+rho)<.99*z*(1.-rho))
    require(np.array_equal(items[1]["effort"],items[2]["effort"]),"Unequal sign cost")
    data=dict(both_one=float(hit.mean()),failure=float(failed.mean()),invalid=float((~valid).mean()))
    fields=("orientation","symmetric","regret_margin","nonconvex_margin","uniform_error")
    values={}
    if valid.all():
        values=contrasts(window(raw,h,precision=precision),window(field,h,precision=precision))
    data.update({k:complete_mean(values.get(k)) for k in fields})
    return hit,data


def agreement(masks):
    require(set(masks)==set(LEVELS),"Missing solver setting")
    a,b,l,w,f=(masks[k] for k in LEVELS)
    require(all(v.ndim==1 and v.shape==a.shape and v.dtype==bool for v in masks.values()),
            "Unpaired indicator vectors")
    summary={k:float(v.mean()) for k,v in masks.items()}
    summary.update(original=float((a&b).mean()),three=float((l&w&f).mean()),
                   all_five=float((a&b&l&w&f).mean()))
    for left,right in LINKS:
        v,u=masks[left],masks[right]
        label=left+"_minus_"+right
        summary[label]=float(v.mean()-u.mean())
        summary[label+"_new"]=float((v&~u).mean())
        summary[label+"_lost"]=float((~v&u).mean())
    return summary


def collect(folder):
    outputs={k:[] for k in FIELDS}
    terminal=defaultdict(dict)
    masks=defaultdict(dict)
    drops=[]
    outputs_before=set()

    def process(env,ds,level,h,panel):
        base=dict(env=env,dataset=ds,horizon=h)
        for k,v in panel.items():
            m={x:y for x,y in v["metrics"].items() if x!="latent"}
            outputs["policy"].append(dict(**base,scheme=level,arm=k,**m,
                                          high_fraction=v.get("tail_fraction")))
        for source in SOURCES:
            hit,terms=assess(panel,source,h,24 if level in PARENTS else 53)
            outputs["signed"].append(dict(**base,scheme=level,source=source,**terms))
            name=(env,ds,h,source)
            require(level not in masks[name],"Repeated level")
            masks[name][level]=hit
        if h==s.H:
            terminal[env,ds][level]=panel

    for r in export.original.records(folder.parent/"signed_replay"):
        c,m=r["configuration"],r["metrics"]
        for h in s.ENDS:
            for i,k in zip((2,4),PARENTS):
                all_arms=parent.panel(m,c,i,h)
                matched={}
                for name,a in all_arms.items():
                    pick=list(s.OFFSETS)
                    v=m["rows"][f"{i}_{name}"]
                    alarm1=parent.alarm(v,"first_nonfinite",h)[pick]
                    alarm2=parent.alarm(v,"first_physical",h)[pick]
                    alarm3=parent.alarm(m,"first_readout",h)[pick] if i==2 and name=="own_plus" else None
                    state,fee=a["state"][pick],a["effort"][pick]
                    scores=path_metrics(a["cost"][pick],a["zero"][pick],state=state,effort=fee,
                                        numerical=alarm1,physical=alarm2,other=alarm3)
                    matched[name]=dict(**scores,state=state,effort=fee)
                process(c["env"],c["ds"],k,h,matched)
    retries=0
    for r,proof in export.records(folder):
        retries+=len(r["earlier_attempts"])
        c,m=r["configuration"],r["metrics"]
        env,ds,k=c["env"],c["ds"],c["scheme"]
        if c["parent"] not in outputs_before:
            drops.append(dict(env=env,dataset=ds,initial_mean=complete_mean(proof["dropped_state"]),
                              initial_max=max(proof["dropped_state"]),jet_mean=complete_mean(proof["dropped_actuator"]),
                              jet_max=max(proof["dropped_actuator"])))
            outputs_before.add(c["parent"])
        for h in s.ENDS:
            z=m["rows"]["zero"]["by_horizon"][str(h)]["cost"]
            current={a:arm(m["rows"][a],h,z,k,a) for a in s.TAGS}
            process(env,ds,k,h,current)
    require(len(terminal)==len(drops)==64 and len(masks)==640,"Missing exposure")
    for (env,ds,h,source),d in sorted(masks.items()):
        outputs["agreement"].append(dict(env=env,dataset=ds,horizon=h,source=source,**agreement(d)))
    for (env,ds),panel in sorted(terminal.items()):
        for k in s.TAGS:
            for name in LEVELS:
                a,b=panel[name][k],panel["fine"][k]
                require(np.allclose(a["effort"],b["effort"],rtol=1.e-4 if name in PARENTS else 0.,atol=0.),
                        "Effort differs across solvers or donors")
            for left,right in LINKS:
                a,b=panel[left][k],panel[right][k]
                outputs["changes"].append(dict(env=env,dataset=ds,arm=k,horizon=s.H,
                    comparison=left+"_minus_"+right,gain_pp=complete_mean(a["gain"]-b["gain"]),
                    cost=complete_mean(a["cost"]-b["cost"]),
                    adverse=float(a["adverse"].mean()-b["adverse"].mean()),
                    failure=float(a["failure"].mean()-b["failure"].mean())))
    return outputs,drops,retries


def summarize(folder):
    outputs,drops,retries=collect(folder)
    require({k:len(v) for k,v in outputs.items()}==
            dict(policy=8000,signed=3200,agreement=640,changes=640),"Wrong number of rows")
    write_csv(folder/"projection.csv",drops)
    for k,rows in outputs.items():
        keys=("env","horizon",*FIELDS[k])
        metrics=tuple(v for v in rows[0] if v not in keys and v!="dataset")
        summary=aggregate(rows,keys,s.parent.EVALUATION,metrics)
        write_csv(folder/(k+"_blocks.csv"),rows)
        write_csv(folder/(k+".csv"),summary)
        print(k,len(rows),len(summary),flush=True)
    note=dict(earlier_attempts=retries,blocks_per_task=32,starts_per_block=s.N,new_starts=0,new_tests=0,
              solver_periods=192*5*s.N*s.H,bootstrap=20000,seed=20261217)
    (folder/"validation.json").write_bytes((json.dumps(note,indent=2)+"\n").encode())
    print(note)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=export.DEST)
    summarize(p.parse_args().out)
