"""Larger-ceiling work audit of fixed E4 policies with common decisions and exogenous inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_substeps as sub

runner=sub.runner
PHASES=("zero","baseline","dose","gain","oracle")


def source():
    saved=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=sub.stage.BASE()
    finally:
        runner.HERE=saved
    h=hashlib.sha256(info["source_sha256"].encode())
    for f in (sub.stage.ORIGINAL,Path(sub.stage.__file__),Path(sub.__file__),ROOT/"pde_wm/wave10_substeps.py",
              ROOT/"pde_wm/wave10_flux.py",ROOT/"pde_wm/wave10_step_audit.py",ROOT/"pde_wm/wave10_enstrophy.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+f.read_bytes().replace(b"\r\n",b"\n"))
    info["source_sha256"]=h.hexdigest()
    return info


def tasks(phase):
    from pde_wm.wave10.recipes import recipe
    from pde_wm.wave10.common import ident
    policies={"zero":["zero"],"baseline":["base"],"dose":["quarter","half","three_quarters"],
              "gain":["fixed"],"oracle":["projection"]}
    for c in recipe("isolate" if phase=="zero" else "e4_check"):
        if c["env"] not in ("jets","turb") or phase=="zero" and c["method"]!="zero":
            continue
        for treatment in policies[phase]:
            args={k:c[k] for k in ("env","ds","seed","method","schedule")}
            args.update(source=c["experiment_id"],device="cpu",treatment=treatment)
            key=f"flux_{c['env']}_{c['method']}_{treatment}_{c['seed']}_"+ident(args)[:16]
            yield dict(**args,kind="flux",phase=phase,experiment_id=key,
                       hypothesis="Separate actuator work from forcing, estimation and integration effects")


def worker(c,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_flux import run
    if c not in list(tasks(c["phase"])):
        raise ValueError("Unknown intervention")
    config={k:v for k,v in c.items() if k not in ("kind","phase","experiment_id","hypothesis")}
    runner.dump(out/"metrics.json",run(out,**config))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--phase",choices=PHASES,nargs="+")
    p.add_argument("--slots",type=int,default=8)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--stall",type=int,default=14400)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    args=p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    from pde_wm.wave10_flux import STUDY
    i,n=args.shard
    if not 0<=i<n or args.slots<1 or not args.phase:
        p.error("Invalid assignment")
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=STUDY/"jobs"
    runner.source=source
    for phase in args.phase:
        selected=list(tasks(phase))[i::n]
        if args.plan:
            print(json.dumps(selected,indent=2))
            continue
        print(runner.timestamp(),runner.NODE,phase,len(selected),flush=True)
        if runner.dispatch(selected,args):
            raise SystemExit(1)


if __name__=="__main__":
    main()
