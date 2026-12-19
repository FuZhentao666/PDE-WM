"""Replay crossed trajectories on the host with fixed commands and with live controllers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import replay_wave10_actuation as base,replay_wave10_host as jobs
from scripts import diagnose_wave10_platform as diagnostic
from scripts.replay_wave10_actuation import digest,require,write_new,HORIZONS,ROSTER_SHA

SHA="79c5e90c43bd3f327ffb9d6da78f48fdb843179a0e21ea668c18763b72328479"
N,H=256,500
MODES=("fixed","online")
TOTAL=135


def read_parent(results):
    from pde_wm.wave10.records import read_records
    records={}
    for row in read_records(results,[f"confirm_{e}_{d}_gpu_main" for e in base.TASKS for d in base.DATASETS]):
        c=row["configuration"]
        if c["kind"]=="panel" and c["preregistration"]["phase"]=="internal_gpu_main":
            require(row["experiment_id"]==c["experiment_id"] and row["experiment_id"] not in records,
                    "Duplicate source job")
            records[row["experiment_id"]]=row
    configs=sorted((v["configuration"] for v in records.values()),key=lambda c:(c["ds"],c["seed"],c["env"]))
    require(len(configs)==TOTAL and digest(configs)==SHA,"Wrong configuration list")
    return configs,records


def assignment(roster,recipe):
    full=json.loads(roster.read_bytes())
    cfg=json.loads(recipe.read_bytes())
    require(digest(full)==ROSTER_SHA and digest(cfg)==SHA and len(cfg)==TOTAL,"Changed registry")
    specs=full[:TOTAL]
    require(all(r["phase"]=="internal_gpu_main" and r["task"]==c["experiment_id"]
                and r["dataset"]==c["ds"] and r["seed"]==c["seed"] and r["env"]==c["env"]
                for c,r in zip(cfg,specs,strict=True)),"Roster does not match the archived configuration order")
    return cfg,specs


def arguments(c):
    require((c["preregistration"]["phase"],c["n"],c["horizon"],c["refine"],c["device"],c["kind"])==
            ("internal_gpu_main",N,H,1,"cuda","panel"),"Unexpected task")
    args={k:v for k,v in c.items() if k not in ("hypothesis","kind","preregistration","experiment_id")}
    args["device"]="cpu"
    return args


def first(x):
    require(x.shape==(N,H) and x.dtype==np.dtype(bool),"Wrong event mask")
    return np.where(x.any(1),np.argmax(x,axis=1)+1,-1).tolist()


def endpoints(spec,trace,actions):
    from pde_wm.wave10.common import tensor_id
    rows={}
    for key in ("zero",*sorted(spec["active"])):
        k=0 if key=="zero" else spec["active"][key]["index"]
        group=slice(k*N,(k+1)*N)
        alarm=trace["physical_flag"][group].numpy()
        cost=trace["cumulative"][group].numpy()
        invalid=~np.isfinite(cost)
        require(np.all(~invalid|alarm) and not np.any(invalid[:,:-1]&~invalid[:,1:]),
                "Invalid cumulative flags")
        charges=[[v if math.isfinite(v) else None for v in cost[:,h-1].tolist()] for h in HORIZONS]
        rows[key]=dict(first_physical=first(alarm),first_invalid=first(invalid),cost=charges,
                       action=tensor_id(actions[group]),field=tensor_id(trace["field"][group]))
    return rows


def validate(rec,cfg,spec,code,mode):
    stamp,rows=rec["receipt"],rec["data"]
    require((stamp["mode"],stamp["parameters"],stamp["task"],stamp["commit"],stamp["roster"],stamp["inputs"],
             stamp["threads"],stamp["device"],stamp["result"],stamp["specification"])==
            (mode,digest(arguments(cfg)),spec["task"],code,ROSTER_SHA,spec["input_id"],1,"cpu",digest(rows),
             digest(spec)) and mode in MODES and stamp["seconds"]>0 and
            set(rows)=={"zero",*spec["active"]},"Unverified task")
    if mode=="fixed":
        require(re.fullmatch("[0-9a-f]{64}",stamp["mask"]) is not None,"Missing fixed masks")
    else:
        require(stamp["mask"] is None,"Unexpected comparison mask")
    for k,r in rows.items():
        i=0 if k=="zero" else spec["active"][k]["index"]
        require(re.fullmatch("[0-9a-f]{64}",r["field"]) and re.fullmatch("[0-9a-f]{64}",r["action"]) and
                (mode=="online" and k!="zero" or spec["actions"][i]==r["action"]),"Unexpected command")
        timepoints=(r["first_physical"],r["first_invalid"])
        require(all(len(d)==N and all(type(t) is int and (t==-1 or 1<=t<=H) for t in d) for d in timepoints)
                and all(j==-1 or 0<i<=j for i,j in zip(*timepoints,strict=True)),"Changed alarm times")
        require(len(r["cost"])==len(HORIZONS),"Missing prefix")
        for h,series in zip(HORIZONS,r["cost"],strict=True):
            require(len(series)==N and
                    all((v is None)==(0<t<=h) and (v is None or (math.isfinite(v) and v>=0))
                        for t,v in zip(timepoints[1],series,strict=True)),"Changed prefix validity")


def fixed(spec,t,bank,idx):
    from pde_wm.wave10.common import environment,tensor_id
    pde=environment(bank["meta"])
    require((pde.dt,pde.substeps)==(bank["dt"],bank["substeps"]),"Changed integrator")
    noise=base.incoming_noise(bank["noise"],N,H,len(idx))
    _,host=base.play(pde,bank["initial"],t["action"],bank["forcing"],noise,idx,
                     [x["index"] for x in spec["active"].values()])
    mask=diagnostic.masks(t,host).reshape(len(diagnostic.MASKS),len(spec["names"]),N,H)
    import torch
    return endpoints(spec,host,t["action"]),tensor_id(torch.from_numpy(mask))


def online(spec,cfg,dest):
    from pde_wm.wave10.common import load
    from pde_wm.wave10.panel import run
    result=run(dest,**arguments(cfg))
    require(result["device_name"]=="cpu","Wrong solver device")
    summary=jobs.selected(result,spec)
    stored=load(dest/"panel.pt")
    require(stored["pair_id"]==summary["pair_id"] and stored["labels"]==spec["names"],"Mismatched input bank")
    trace=stored["trace"]
    rows=endpoints(spec,trace,trace["action"])
    for k,r in rows.items():
        previous=summary["rows"][k]
        idx=0 if k=="zero" else spec["active"][k]["index"]
        item=result["rows"][spec["names"][idx]]
        charges=[item["by_horizon"][str(h)]["raw_cost"] for h in HORIZONS]
        require(previous["cost"]==r["cost"][-1] and r["cost"]==charges and
                r["first_physical"]==previous["first_physical"] and r["action"]==previous["action"],
                "Stored history and summary do not agree")
    return rows,None


def check_mask(rec,index,masks):
    import torch
    from pde_wm.wave10.common import tensor_id
    with np.load(masks/f"pilot{index}.npz",allow_pickle=False) as f:
        field=np.unpackbits(f["fields"],bitorder="little",axis=-1,count=H).astype(bool)
        require(rec["receipt"]["specification"]==f["job"].item().decode() and
                tensor_id(torch.from_numpy(field))==rec["receipt"]["mask"],"First host replay changed")


def execute(spec,cfg,dest,mode,code):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(not torch.cuda.is_available(),"Host workers cannot use GPUs")
    print(json.dumps(dict(mode=mode,inputs=digest(spec),task=spec["task"],pid=os.getpid(),commit=code,
                          configuration=arguments(cfg)),sort_keys=True),flush=True)
    t,bank,idx,_=base.check_files(spec,Path.cwd())
    start=time.monotonic()
    with torch.no_grad():
        if mode=="fixed":
            rows,mask=fixed(spec,t,bank,idx)
        else:
            rows,mask=online(spec,cfg,dest)
    rec=dict(receipt=dict(mode=mode,parameters=digest(arguments(cfg)),task=spec["task"],commit=code,
                          roster=ROSTER_SHA,specification=digest(spec),device="cpu",inputs=spec["input_id"],
                          threads=torch.get_num_threads(),pid=os.getpid(),torch=str(torch.__version__),
                          machine=platform.machine(),mask=mask,result=digest(rows),seconds=time.monotonic()-start),
             data=rows)
    validate(rec,cfg,spec,code,mode)
    write_new(dest/"checked.json",rec)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roster",type=Path,required=True)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--prepare",type=Path,help="Path to the public results folder")
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--out",type=Path)
    p.add_argument("--masks",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--index",type=int,help=argparse.SUPPRESS)
    p.add_argument("--revision",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.prepare:
        cfg,_=read_parent(a.prepare)
        write_new(a.recipe,cfg)
    cfg,roster=assignment(a.roster,a.recipe)
    if a.prepare:
        print("Verified",len(roster),"tasks",digest(cfg))
        return
    require(a.mode and a.out and a.masks and 1<=a.workers<=64,"Missing settings")
    code=jobs.revision()
    if a.index is not None:
        require(0<=a.index<TOTAL and a.revision==code,"Unbound job")
        execute(roster[a.index],cfg[a.index],a.out,a.mode,code)
        return
    out=a.out/a.mode
    out.mkdir(exist_ok=True,parents=True)
    lock=out/"active"
    lock.mkdir()
    try:
        indices=list(range(6 if a.pilot else TOTAL))
        indices.sort(key=lambda j:({"turb":0,"jets":1,"ks":2}[roster[j]["env"]],roster[j]["seed"]==42))
        def launch(i):
            def bound(row,c,s,rev):
                validate(row,c,s,rev,a.mode)
                if i<6 and a.mode=="fixed":
                    check_mask(row,i,a.masks)
            options=("--recipe",str(a.recipe),"--mode",a.mode,"--masks",str(a.masks))
            return jobs.worker(cfg[i],roster[i],a.roster,out,code,i,driver=__file__,verify=bound,options=options)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            status=list(pool.map(launch,indices))
        require(all(status),"Failed host assignments")
        print(a.mode,"verified",len(status),flush=True)
    finally:
        lock.rmdir()


if __name__=="__main__":
    main()
