"""Feedback strength and gain on reused development data, in a separate output tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align

runner = align.runner
STUDY = Path(os.getenv("WAVE10_POLES_OUTPUT","outputs/wave10_poles"))


def source():
    previous = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = align.source()
    finally:
        runner.HERE = previous
    h = hashlib.sha256(info["source_sha256"].encode())
    for p in ("scripts/run_wave10_alignment.py","pde_wm/wave10_moments.py",
              "pde_wm/wave10_decoder.py","pde_wm/wave10_poles.py"):
        h.update(p.encode()+b"\0"+align.digest(ROOT/p).encode())
    info["source_sha256"] = h.hexdigest()
    return info


def recipe():
    from pde_wm.wave10.common import ident
    from pde_wm.wave10_phase import FROZEN_IDS
    from pde_wm.wave10_poles import FILTERS
    for refine in (2,4):
        for ds in (42,202709):
            for method in FILTERS:
                for env in ("turb","jets"):
                    row = dict(kind="poles",env=env,ds=ds,n=64,horizon=500,refine=refine,device="cuda",
                               method=method,checkpoint=FROZEN_IDS[env],
                               hypothesis="Intervene on action subtraction independently of readout gain")
                    eid = f"poles_{env}_{ds}_{method}_r{refine}_"+ident(row)[:16]
                    yield dict(**row,experiment_id=eid)


def worker(task, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_poles import run
    if task not in list(recipe()):
        raise ValueError("Unregistered pole analysis")
    cfg = {k:v for k,v in task.items() if k not in ("kind","hypothesis","checkpoint","experiment_id")}
    runner.dump(out/"metrics.json",run(out,**cfg))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--refine",type=int,nargs="+",choices=(2,4),default=[2,4])
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    args = p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    i,n = args.shard
    if not 0<=i<n:
        p.error("Invalid shard")
    tasks = [r for r in recipe() if r["refine"] in args.refine][i::n]
    if args.plan:
        return print(json.dumps(tasks,indent=2))
    if not args.cards or min(args.cards)<0 or len(set(args.cards))!=len(args.cards):
        p.error("Requires distinct allocated devices")
    runner.HERE = Path(__file__).resolve()
    runner.JOBS = STUDY/"jobs"
    runner.source = source
    args.slots = len(args.cards)
    print(runner.timestamp(),runner.NODE,"development",len(tasks),flush=True)
    if runner.dispatch(tasks,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
