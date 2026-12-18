"""Closed-loop feedback, excitation and time-history probes on development paths only."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align

runner=align.runner


def recipe(refine):
    from pde_wm.wave10.common import ident
    if refine not in (2,4):
        raise ValueError("Retain physical duration with registered integration refinements")
    for env in ("turb","jets"):
        for ds in (42,202709):
            c=dict(kind="decoder",env=env,ds=ds,refine=refine,n=64,horizon=500,device="cuda",
                   hypothesis="Separate internal action feedback, amplitude, transport noise and history length")
            yield dict(**c,experiment_id=f"decoder_{env}_{ds}_r{refine}_"+ident(c)[:16])


def source():
    info=align.source()
    h=hashlib.sha256(info["source_sha256"].encode())
    for p in (ROOT/"pde_wm/wave10_decoder.py",ROOT/"scripts/run_wave10_alignment.py"):
        h.update(align.digest(p).encode())
    info["source_sha256"]=h.hexdigest()
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--refine",type=int,choices=(2,4),nargs="+",default=[2])
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--retries",type=int,default=1)
    args=p.parse_args()
    if args.worker:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from pde_wm.wave10_decoder import run
        task=runner.read(args.worker)
        if task not in list(recipe(task["refine"])):
            raise ValueError("Unknown decoder experiment")
        config={k:v for k,v in task.items() if k not in ("kind","experiment_id","hypothesis")}
        runner.dump(args.out/"metrics.json",run(args.out,**config))
        return
    if not args.cards or len(set(args.cards))!=len(args.cards) or len(set(args.refine))!=len(args.refine):
        raise ValueError("Need distinct allocated devices and refinements")
    args.slots=len(args.cards)
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=align.STUDY/"probes"
    runner.source=source
    tasks=[c for i in args.refine for c in recipe(i)]
    print(runner.timestamp(),runner.NODE,"decoder",len(tasks),flush=True)
    if runner.dispatch(tasks,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
