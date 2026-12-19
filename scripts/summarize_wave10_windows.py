"""Two-period pulse evidence on exactly the margin panel, without additional testing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_window as pulse
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate,complete_mean,DEFAULT_SEED,BOOTSTRAP
from scripts import export_wave10_margin as export

panel,require=pulse.panel,pulse.require
DATA=tuple(d for _,_,d,_ in panel.source.BLOCKS)
EVENTS=("joint","pointwise","guarded")
COSTS=("saving","instant","next","two","drop","residual")
GROUPS={"windows":("env","scheme","horizon","arm"),"window_joint":("env","horizon","arm"),
        "window_pair":("env","scheme","horizon","left","right")}


def outcome(row,zero,record,h):
    ix=str(h)
    current=row["by_horizon"][ix]
    keep=pulse.usable(row,zero,h)
    clean=lambda x:np.where(keep,np.asarray(x,float),np.nan)
    z=clean(zero["by_horizon"][ix]["cost"])
    c=clean(current["cost"])
    v={k:clean(x) for k,x in record[ix].items()}
    v.update(instant=clean(current["instant"]),saving=z-c)
    with np.errstate(divide="ignore",invalid="ignore"):
        v.update({k+"_pp":v[k]/z*100. for k in COSTS})
    joint=(keep&(v["worse_one"]==0)&(v["worse_two"]==0)&(v["instant"]>0)&
           (v["two"]>0)&(c>z))
    budget=v["sum_abs"]+1.e-9*np.maximum(1.,np.maximum(c,z))
    v.update(joint=joint,pointwise=joint&(v["worse_next"]==0),
             guarded=joint&(v["two"]>budget)&(c-z>budget),missing=~keep)
    v.update(any_next=np.where(keep,v["worse_next"]>0,np.nan),
             any_two=np.where(keep,v["worse_two"]>0,np.nan))
    return v


def block(v):
    r={k:complete_mean(x) for k,x in v.items()}
    for k in ("missing",*EVENTS):
        r[k+"_count"]=int(v[k].sum())
    for k in ("max_abs","sum_abs","roundoff","residual"):
        r["largest_"+k]=None if v["missing"].any() else float(np.abs(v[k]).max())
    return r


def compare(parts):
    require(set(parts)==set(panel.source.SCHEMES),"Missing scheme for window comparison")
    missing=np.logical_or.reduce([v["missing"] for v in parts.values()])
    r=dict(missing_count=int(missing.sum()),missing=float(missing.mean()))
    for k in EVENTS:
        event=np.logical_and.reduce([v[k] for v in parts.values()])
        require(not np.any(event&missing),"Missing event was counted")
        r[k]=float(event.mean())
        r[k+"_count"]=int(event.sum())
        r[k+"_majority"]=int(not missing.any() and event.mean()>.5)
        r[k+"_different"]=float((~missing&~event&np.logical_or.reduce([v[k] for v in parts.values()])).mean())
    return r


def pair(a,b):
    diff={k:complete_mean(a[k].astype(float)-b[k].astype(float))
          for k in (*EVENTS,"saving_pp","instant_pp","two_pp","drop_pp","any_two","any_next")}
    diff["missing"]=float((a["missing"]|b["missing"]).mean())
    return diff


def process(r,tables,cross,ends=panel.ENDS):
    c=r["configuration"]
    env,d,scheme=c["env"],c["ds"],c["scheme"]
    rows=r["metrics"]["rows"]
    for h in ends:
        group=dict(env=env,scheme=scheme,dataset=d,horizon=h)
        paths={}
        for name in pulse.ARMS:
            v=paths[name]=outcome(rows[name],rows["zero"],r["windows"][name],h)
            tables["windows"].append(dict(**group,arm=name,**block(v)))
            parts=cross.setdefault((env,d,h,name),{})
            require(scheme not in parts,"Repeated scheme in window comparison")
            parts[scheme]=v
        for src in panel.SOURCES:
            left,right=src+"_continuation",src+"_full"
            tables["window_pair"].append(dict(**group,left=left,right=right,**pair(paths[left],paths[right])))


def summarize(folder):
    tables={k:[] for k in GROUPS}
    cross={}
    jobs=0
    for r in export.records(folder):
        process(r,tables,cross)
        jobs+=1
    require(jobs==192 and len(cross)==len(panel.source.TASKS)*len(DATA)*len(panel.ENDS)*len(pulse.ARMS),
            "Incomplete window panel")
    for (env,d,h,name),parts in cross.items():
        tables["window_joint"].append(dict(env=env,dataset=d,horizon=h,arm=name,**compare(parts)))
    expected=dict(windows=jobs*len(panel.ENDS)*len(pulse.ARMS),window_joint=len(cross),
                  window_pair=jobs*len(panel.ENDS)*len(panel.SOURCES))
    for k,labels in GROUPS.items():
        data=tables[k]
        require(len(data)==expected[k],"Incorrect block count for "+k)
        metrics=[name for name in data[0] if name not in {*labels,"dataset"}]
        estimates=aggregate(data,labels,DATA,metrics)
        write_csv(folder/(k+"_blocks.csv"),data)
        write_csv(folder/(k+".csv"),estimates)
        print(k,len(data),len(estimates),flush=True)
    note=dict(jobs=jobs,blocks_per_task=len(DATA),starts_per_block=panel.N,branches=list(pulse.ARMS),
              bootstrap_seed=DEFAULT_SEED,bootstrap_draws=BOOTSTRAP,new_tests=0)
    cells=tables["windows"]
    note["missing_prefixes"]=sum(r["missing_count"] for r in cells)
    for k in ("max_abs","sum_abs","roundoff","residual"):
        note["largest_"+k]=None if note["missing_prefixes"] else max(r["largest_"+k] for r in cells)
    (folder/"window_validation.json").write_bytes((json.dumps(note,indent=2)+"\n").encode())
    print(note)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=export.DEST)
    summarize(parser.parse_args().out)
