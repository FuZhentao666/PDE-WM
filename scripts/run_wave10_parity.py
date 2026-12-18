"""Control phase intervention, frozen coefficients and signed forcing directions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align

runner=align.runner
PINS=ROOT/"results/wave10_archive/planning/phase_lock.json"
LOCK=align.LOCK


def recipe(split,kind="parity"):
    from pde_wm.wave10.common import ident
    from pde_wm.wave10_phase import ACTUATORS,BLOCKS,TASKS,FROZEN_IDS
    if split not in ("development","independent") or kind not in ("parity","moments"):
        raise ValueError((split,kind))
    test=split=="independent"
    if test and not LOCK.is_file():
        raise ValueError("Publish the sensor protocol first")
    for d in (BLOCKS if test else (42,202709)):
        if kind=="moments":
            for env in TASKS:
                c=dict(kind="moments",env=env,ds=d,n=256 if test else 64,horizon=500,split=split,
                       refine=2,device="cuda",checkpoint=FROZEN_IDS[env],
                       hypothesis="Transport noise covariance versus supervised cross moment at matched effort")
                if test:
                    c["preregistration"]=align.digest(LOCK)
                yield dict(**c,experiment_id=f"moments_{split}_{env}_{d}_"+ident(c)[:16])
            continue
        for jet in ACTUATORS:
            for env in TASKS:
                c=dict(kind="parity",env=env,ds=d,jet=jet,n=256 if test else 64,horizon=500,
                       split=split,refine=2,device="cuda",checkpoint=FROZEN_IDS[env],
                       hypothesis="Opposite array rankings under independent actuator shifts at fixed readout")
                if test:
                    c["preregistration"]=align.digest(LOCK)
                yield dict(**c,experiment_id=f"parity_{split}_{env}_{d}_j{jet}_"+ident(c)[:16])


def source():
    # Direct pin generation and dispatch must hash the same entry point.
    previous=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=align.source()
    finally:
        runner.HERE=previous
    h=hashlib.sha256(info["source_sha256"].encode())
    for p in (ROOT/"pde_wm/wave10_parity.py",ROOT/"scripts/run_wave10_alignment.py",
              ROOT/"pde_wm/wave10_decoder.py",ROOT/"pde_wm/wave10_moments.py"):
        h.update(align.digest(p).encode())
    info["source_sha256"]=h.hexdigest()
    return info


def pins():
    h=hashlib.sha256()
    for kind in ("parity","moments"):
        for c in recipe("independent",kind):
            h.update(json.dumps(c,sort_keys=True,separators=(",",":")).encode()+b"\n")
    return dict(**source(),config_sha256=h.hexdigest(),protocol_sha256=align.digest(LOCK))


def check_pins():
    if not PINS.is_file() or pins()!=runner.read(PINS):
        raise ValueError("Launch independent intervention from its hash-verified publication checkout")


def worker(task,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if task["kind"]=="moments":
        from pde_wm.wave10_moments import run
    else:
        from pde_wm.wave10_parity import run
    if task["split"]=="independent":
        check_pins()
    if task not in list(recipe(task["split"],task["kind"])):
        raise ValueError("Changed parity configuration")
    config={k:v for k,v in task.items() if k not in ("kind","hypothesis","experiment_id","checkpoint","preregistration")}
    runner.dump(out/"metrics.json",run(out,**config))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("development","independent"))
    p.add_argument("--kind",choices=("parity","moments","all"),default="parity")
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    p.add_argument("--pins",action="store_true")
    args=p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    if args.pins:
        return print(json.dumps(pins(),indent=2))
    index,total=args.shard
    if not 0<=index<total:
        p.error("Invalid shard")
    kinds=("parity","moments") if args.kind=="all" else (args.kind,)
    tasks=[c for kind in kinds for c in recipe(args.phase,kind)][index::total]
    if args.plan:
        return print(json.dumps(tasks,indent=2))
    if not args.cards or len(set(args.cards))!=len(args.cards):
        p.error("Use distinct allocated devices")
    if args.phase=="independent":
        check_pins()
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=align.STUDY/"geometry"
    runner.source=source
    args.slots=len(args.cards)
    print(runner.timestamp(),runner.NODE,args.phase,len(tasks),flush=True)
    if runner.dispatch(tasks,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
