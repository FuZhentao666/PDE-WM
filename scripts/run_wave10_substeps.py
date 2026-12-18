"""Diagnostic only. Reuse the exact historical controllers with state-dependent plant steps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_step_audit as stage
runner=stage.runner


def source():
    previous=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=stage.BASE()
    finally:
        runner.HERE=previous
    h=hashlib.sha256(info["source_sha256"].encode())
    for f in (stage.ORIGINAL,Path(stage.__file__),ROOT/"pde_wm/wave10_substeps.py",
              ROOT/"pde_wm/wave10_step_audit.py",ROOT/"pde_wm/wave10_enstrophy.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+f.read_bytes().replace(b"\r\n",b"\n"))
    info["source_sha256"]=h.hexdigest()
    return info


def tasks(phase):
    from pde_wm.wave10.recipes import recipe
    from pde_wm.wave10.common import ident
    from pde_wm.wave10_substeps import RULES,PRECISION
    if phase not in ("zero","control","zero_precision","control_precision"):
        raise ValueError("Invalid phase")
    if phase.startswith("zero"):
        choices=[c for c in recipe("isolate") if c["method"]=="zero"]
    else:
        choices=list(recipe("e4_check"))+[c for c in recipe("isolate") if c.get("mode")=="projection"]
    for c in choices:
        if c["env"] not in ("jets","turb"):
            continue
        for rule in PRECISION if phase.endswith("_precision") else RULES:
            args=dict(source=c["experiment_id"],env=c["env"],ds=c["ds"],method=c["method"],
                      schedule=c["schedule"],seed=c["seed"],device="cpu",rule=rule)
            key=f"adaptive_{c['env']}_{c['method']}_{rule}_"+ident(args)[:16]
            note = ("Time discretization versus precision at fixed decision periods"
                    if phase.endswith("_precision") else "Controller cost under a local modal time step")
            yield dict(**args,kind="adaptive_steps",phase=phase,hypothesis=note,experiment_id=key)


def worker(c,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_substeps import run
    if c not in list(tasks(c["phase"])):
        raise ValueError("Unknown case")
    args={k:v for k,v in c.items() if k not in ("kind","phase","experiment_id","hypothesis")}
    runner.dump(out/"metrics.json",run(out,**args))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--phase",choices=("zero","control","zero_precision","control_precision"))
    p.add_argument("--slots",type=int,default=8)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    args=p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    from pde_wm.wave10_substeps import STUDY
    i,n=args.shard
    if not 0<=i<n or args.slots<1:
        p.error("Invalid assignment")
    selected=list(tasks(args.phase))[i::n]
    if args.plan:
        return print(json.dumps(selected,indent=2))
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,args.phase,len(selected),flush=True)
    if runner.dispatch(selected,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
