"""Six-way time sensitivity on E4, including the original single-precision grid."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_wave10_substeps import DEST,records,trials,require,decode,law
from scripts.audit_wave10_enstrophy import FILE
from pde_wm.wave10.records import Group,read_records,finite,same
from pde_wm.wave10.statistics import DEFAULT_B,DEFAULT_SEED,_estimates
from pde_wm.wave10.study import seed_rows,write_csv,write_gz
from pde_wm.wave10.telemetry import CHECKS

SOLVERS=("fixed32","fixed64","regular32","regular","strict32","strict")
CHANGES=(("fixed64","fixed32"),("regular","fixed64"),("regular32","fixed32"),
         ("regular","regular32"),("strict","strict32"),("strict","regular"),("strict32","regular32"))
SEEDS={"zero":(42,),"linear":(42,),"ph":(42,43,44),"gru":(42,43,44),"projection":(42,)}


def load_series(out,results):
    ids={c["source"] for c in trials()}
    original={r["experiment_id"]:r for r in read_records(results,["e4"]) if r["experiment_id"] in ids}
    folder=results/"wave10_archive/failure"
    limits=json.loads((folder/"growth_bounds.json").read_text(encoding="utf-8"))
    base={}
    with gzip.open(folder/FILE,"rb") as f:
        for line in f:
            r=json.loads(line)
            key=r["configuration"]["experiment_id"]
            if key not in ids:
                continue
            b=original[key]
            m=b["metrics"]
            c=b["configuration"]
            require(key not in base and c==r["configuration"] and m["input_id"]==r["input_id"] and
                    m["pair_id"]==r["pair_id"] and m["action_sha256"]==r["action"] and
                    r["exposure"]==[500]*32,"Changed native trial")
            field=decode(r["field"])
            cap=limits[c["env"]]["step"]
            check=law.check(field[:,1:],field[:,0],cap)
            base[key]=(field,dict(**m,first_excess=check["first"].tolist(),
                                   finite_steps=check["checked"].tolist(),bound=cap,
                                   nominal_substeps=m["pde_substeps"],nominal_dt=m["pde_dt"],
                                   precision="fp32",rule="fixed32",source=key))
    require(len(base)==len(original)==len(ids)==36,"Missing historical controller")
    for key,(field,m) in base.items():
        yield original[key]["configuration"],key,m,np.ones((32,500),int),np.zeros((32,500),bool)
    for r,field,timing,hit in records(out):
        c=r["configuration"]
        parent=c["source"]
        a=original[parent]["configuration"]
        m=r["metrics"]
        x,y=base[parent]
        require(all(a[k]==c[k] for k in ("env","method","schedule","seed","ds")) and
                m["input_id"]==y["input_id"] and r["parent"]==y["pair_id"] and
                m["reference_action"]==y["action_sha256"] and m["checkpoint"]==y.get("checkpoint_state") and
                m["privileged"]==(a.get("mode")=="projection") and y["period"]==m["period"] and
                m["nominal_dt"]==y["pde_dt"] and m["nominal_substeps"]==y["pde_substeps"] and
                abs(m["bound"]-y["bound"])<1.e-6 and same(x[:,0],field[:,0]),
                "Controller, initial field or control period changed")
        yield a,r["experiment_id"],m,timing,hit


def name(key):
    return "/".join(map(str,key))


def build(out,results):
    groups=defaultdict(Group)
    inputs,zeros,refs,diagnostics={},{},defaultdict(dict),{}
    runs,paths=[],[]
    for c,eid,m,timing,hit in load_series(out,results):
        e,s,t,rule=c["env"],c["schedule"],c["seed"],m["rule"]
        kind="projection" if c.get("mode")=="projection" else c["method"]
        group=(e,s,rule,kind)
        key=group+(t,)
        stamp=(m["input_id"],m["evaluation_seed"],m["n"],m["offset"],m["period"])
        require(inputs.setdefault((e,s),stamp)==stamp and rule in SOLVERS and
                kind in SEEDS and t in SEEDS[kind] and key not in diagnostics,"Mismatch in scenario or training axes")
        base=(m["pair_id"],m.get("zero"),*[m["by_horizon"][str(h)]["zero_cost"] for h in CHECKS])
        require(zeros.setdefault(group[:3],base)==base,"Mismatched untreated history")
        if kind=="zero":
            require(all(m["by_horizon"][str(h)]["raw_cost"]==m["by_horizon"][str(h)]["zero_cost"]
                        for h in CHECKS),"Wrong untreated costs")
        groups[group].add(42,t,m,eid)
        refs[group][t]=eid
        if kind=="ph" and t==42:
            groups[(e,s,rule,"ph42")].add(42,t,m,eid)
        header=dict(episode_id=eid,source=m["source"],env=e,schedule=s,rule=rule,precision=m["precision"],
                    controller=kind,seed=t)
        lag=np.array(m["first_excess"])
        times={k:np.array(m["first_"+k]) for k in ("nonfinite","physical","latent") if m["first_"+k] is not None}
        costs=m["by_horizon"]["500"]
        a,b=(np.asarray(costs[k],float) for k in ("raw_cost","zero_cost"))
        with np.errstate(divide="ignore",invalid="ignore"):
            gain=np.where(np.isfinite(b)&(b>0),100.*(b-a)/b,np.nan)
        flags=np.logical_or.reduce([~np.isfinite(gain),*(v>0 for v in times.values())])
        diagnostics[key]=dict(growth=lag>0,cap=hit.any(1),steps=timing.mean(1),alarm=flags,
                              guarded=flags|(lag>0)|hit.any(1))
        runs.append(dict(**header,n=len(gain),mean_factor=float(timing.mean()),max_factor=int(timing.max()),
                         capped=int(hit.any(1).sum()),excess=int((lag>0).sum()),checked=sum(m["finite_steps"]),
                         invalid=int((~np.isfinite(gain)).sum()),negative_or_invalid=int(((gain<0)|~np.isfinite(gain)).sum()),
                         physical=int((times["physical"]>0).sum()),nonfinite=int((times["nonfinite"]>0).sum()),
                         latent=int((times["latent"]>0).sum()) if "latent" in times else None,
                         mean_cost=finite(a.mean()),zero=finite(b.mean()),gain=finite(gain.mean()),
                         saturation=m.get("saturation"),action_norm=m.get("action_norm")))
        for i in range(len(gain)):
            paths.append(dict(**header,path=i,raw_cost=finite(a[i]),zero=finite(b[i]),gain=finite(gain[i]),
                              first_excess=int(lag[i]),nonfinite=int(times["nonfinite"][i]),
                              physical=int(times["physical"][i]),latent=int(times["latent"][i]) if "latent" in times else None,
                              any_alarm=int(flags[i]),max_factor=int(timing[i].max()),mean_factor=float(timing[i].mean()),
                              clipped=int(hit[i].sum())))
    require(len(inputs)==4 and len(zeros)==24 and len(runs)==216,"Unbalanced factorial")
    panels={}
    for e,s in inputs:
        for rule in SOLVERS:
            for method,seeds in {**SEEDS,"ph42":(42,)}.items():
                k=e,s,rule,method
                require(k in groups and tuple(sorted(groups[k].rows[42]))==seeds,"Incorrect seed assignment")
                for h in CHECKS:
                    panels[k+(h,)]=groups[k].horizon(h,32)
    return panels,diagnostics,runs,paths,refs


def changes(a,b):
    """Same controller and ordered exogenous draws, each solver with its own zero."""
    require(a.ids==b.ids and a.seeds==b.seeds and a.J.shape==b.J.shape,"Unpaired solver cells")
    ga,gb=a.gain,b.gain
    ok=np.isfinite(ga)&np.isfinite(gb)
    flip=(ga<0)!=(gb<0)
    linear=dict(cost_change=a.J-b.J,zero_cost_change=a.J0-b.J0,gain_change=ga-gb,
                sign_flip=flip if ok.all() else None,
                physical_change=a.physical.astype(float)-b.physical,
                numerical_change=a.numerical.astype(float)-b.numerical,
                invalid_change=(~np.isfinite(ga)).astype(float)-(~np.isfinite(gb)),
                adverse_change=((ga<0)|~np.isfinite(ga)).astype(float)-((gb<0)|~np.isfinite(gb)))
    row=_estimates(linear,a.J.shape,DEFAULT_B,DEFAULT_SEED)
    row.update(n=int(ok.size),n_missing=int((~ok).sum()))
    return row


def compute(task):
    tag,key,a,b=task
    if tag=="effects":
        value=a.compare(b)
    elif tag=="sensitivity":
        value=changes(a,b)
    elif tag=="diagnostics":
        value=_estimates(a,next(iter(a.values())).shape,DEFAULT_B,DEFAULT_SEED)
        value["n"]=int(next(iter(a.values())).size)
    else:
        value=a.summarize()
    return tag,key,value


def tasks(panels,diagnostics):
    for key,p in sorted(panels.items()):
        e,s,r,m,h=key
        if m=="ph42":
            continue
        yield "groups",name(key),p,None
        if h==500:
            info=[diagnostics[(e,s,r,m,t)] for t in p.seeds]
            arrays={k:np.stack([q[k] for q in info])[None] for k in info[0]}
            yield "diagnostics",name(key),arrays,None
        if m=="ph":
            for other in ("zero","linear","gru"):
                yield "effects",name(key+(other,)),p,panels[e,s,r,other,h]
        if m=="projection":
            yield "effects",name(key+("ph42",)),p,panels[e,s,r,"ph42",h]
        if h==500:
            for i,j in CHANGES:
                if r==i:
                    yield "sensitivity",name(key+(j,)),p,panels[e,s,j,m,h]


def save(out,results,workers):
    panels,diags,runs,paths,refs=build(out,results)
    todo=list(tasks(panels,diags))
    by_seed=[row for k,p in sorted(panels.items()) if k[3]!="ph42" for row in seed_rows(p,name(k))]
    data={k:{} for k in ("groups","effects","diagnostics","sensitivity")}
    print("Verified",len(runs),"records",len(todo),"estimates",flush=True)
    def consume(iterator):
        for tag,key,row in iterator:
            require(key not in data[tag],"Repeated estimate")
            data[tag][key]=row
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            consume(pool.map(compute,todo,chunksize=5))
    else:
        consume(map(compute,todo))
    for tag,items in data.items():
        values=[]
        for k,x in sorted(items.items()):
            row=dict(key=k,n=x["n"])
            for field,v in x.items():
                if isinstance(v,dict) and "estimate" in v:
                    row[field]=v["estimate"]
                    row[field+"_lo"],row[field+"_hi"]=v["ci95"] or (None,None)
            values.append(row)
        write_csv(out/(tag+".csv"),values)
    write_csv(out/"by_seed.csv",by_seed)
    write_csv(out/"by_run.csv",runs)
    write_csv(out/"paths.csv",paths)
    write_gz(out/"summary.json.gz",dict(**data,sources={name(k):v for k,v in refs.items()},
                                       B=DEFAULT_B,seed=DEFAULT_SEED))
    print({k:len(v) for k,v in data.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEST)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    torch.set_num_threads(1)
    save(args.out,args.results,args.workers)
