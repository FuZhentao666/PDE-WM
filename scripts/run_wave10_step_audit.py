"""Run local one-period checks from the state immediately before excessive vorticity growth."""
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

BASE=runner.source
ORIGINAL=runner.HERE
STUDY=Path(os.environ.get("WAVE10_STEP_OUTPUT","outputs/wave10_step"))


def source():
    old = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = BASE()
    finally:
        runner.HERE = old
    h = hashlib.sha256(info["source_sha256"].encode())
    for f in (ORIGINAL,ROOT/"pde_wm/wave10_step_audit.py",ROOT/"pde_wm/wave10_enstrophy.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+f.read_bytes().replace(b"\r\n",b"\n"))
    info["source_sha256"] = h.hexdigest()
    return info


def tasks():
    from pde_wm.wave10.recipes import recipe
    from pde_wm.wave10.common import ident
    for group in ("e4_check","isolate","replay"):
        for c in recipe(group):
            if c["env"] not in ("jets","turb"):
                continue
            args = dict(source=c["experiment_id"],group=group,env=c["env"],ds=c["ds"],
                        seed=c["seed"],schedule=c["schedule"],device="cpu")
            yield dict(**args,kind="conditional_step",hypothesis="Separate temporal energy injection at fixed states",
                       experiment_id="step_"+group+"_"+c["env"]+"_"+ident(args)[:16])


def worker(c,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_step_audit import run
    if c not in list(tasks()):
        raise ValueError("Unknown step")
    args = {k:v for k,v in c.items() if k not in ("kind","experiment_id","hypothesis")}
    runner.dump(out/"metrics.json",run(out,**args))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--slots",type=int,default=8)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--stall",type=int,default=3600)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    args=p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    i,n=args.shard
    if not 0<=i<n or args.slots<1:
        p.error("Invalid assignment")
    selected=list(tasks())[i::n]
    if args.plan:
        return print(json.dumps(selected,indent=2))
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,len(selected),flush=True)
    if runner.dispatch(selected,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
