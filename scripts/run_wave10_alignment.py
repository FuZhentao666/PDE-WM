"""Sensor/actuator translation study, isolated from the sealed main registry."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_orchestrator as runner

LOCK=ROOT/"docs/WAVE10_PHASE_PREREGISTRATION.md"
STUDY=Path(os.getenv("WAVE10_PHASE_OUTPUT","outputs/wave10_phase"))
SPLITS=("pilot","development","independent")
CORE=runner.source
BASE_SCRIPT=runner.HERE


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def source():
    info=CORE()
    # runner.HERE points at this entry point during dispatch.
    files=[BASE_SCRIPT,ROOT/"pde_wm/wave10_phase.py"]
    if LOCK.is_file():
        files.append(LOCK)
    h=hashlib.sha256(info["source_sha256"].encode())
    for file in files:
        h.update(file.relative_to(ROOT).as_posix().encode()+b"\0"+digest(file).encode())
    info["source_sha256"]=h.hexdigest()
    return info


def recipe(split):
    from pde_wm.wave10_phase import ACTUATORS,BLOCKS,H,TASKS
    from pde_wm.wave10.common import ident
    if split not in SPLITS:
        raise ValueError("Bad split")
    if split=="independent" and not LOCK.is_file():
        raise ValueError("Independent runs require published design")
    dataset=BLOCKS if split=="independent" else (42,202709)
    n={"pilot":16,"development":64,"independent":256}[split]
    resolution={"pilot":(1,),"development":(1,2),"independent":(2,)}[split]
    for r in resolution:
        for ds in dataset:
            for jet in ACTUATORS:
                for env in TASKS:
                    c=dict(kind="alignment",env=env,ds=ds,jet=jet,n=n,horizon=H,split=split,refine=r,
                           device="cpu" if split=="pilot" else "cuda",
                           hypothesis="H500, equal budget, translating actuators reverses the preferred sensor array")
                    if split=="independent":
                        c["preregistration"]=digest(LOCK)
                    c["experiment_id"]=f"phase_{split}_{env}_{ds}_j{jet}_r{r}_"+ident(c)[:16]
                    yield c


def worker(task,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_phase import run
    if task not in list(recipe(task["split"])):
        raise ValueError("Unregistered sensor/actuator trial")
    config={k:v for k,v in task.items() if k not in ("experiment_id","kind","hypothesis","preregistration")}
    runner.dump(out/"metrics.json",run(out,**config))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=SPLITS)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    args=p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    i,total=args.shard
    if not (0<=i<total and args.slots>0 and args.phase):
        p.error("Check phase, shard and slots")
    tasks=list(recipe(args.phase))[i::total]
    if args.plan:
        return print(json.dumps(tasks,indent=2))
    if args.phase!="pilot" and (not args.cards or len(set(args.cards))<args.slots):
        p.error("Allocate one physical device per slot")
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,args.phase,len(tasks),flush=True)
    failures=runner.dispatch(tasks,args)
    if failures:
        print("Failed jobs",failures,flush=True)
        raise SystemExit(1)


if __name__=="__main__":
    main()
