"""Launch a fixed external counterfactual study without editing the fitting code."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if __name__=="__main__":
    os.environ["WAVE10_OUTPUT"] = "outputs/wave10_cg_blocks"
    os.environ["WAVE10_DATA"] = "data/wave10_cg_blocks"

from scripts import run_wave10_cg_blocks as prior
from scripts import run_wave10_orchestrator as runner
from pde_wm import wave10_cg_veto as ex
from pde_wm.wave10 import common

PINS = ROOT/"results/wave10_archive/planning/cg_veto_lock.json"


def source():
    dep = prior.source()
    paths = (Path(__file__).resolve(),ROOT/"pde_wm/wave10_cg_veto.py",ex.DOC,ex.OLDER)
    digest = ex.ident([dep["source_sha256"],*[ex.prior.previous.lf_digest(p) for p in paths]])
    return dict(git_commit=dep["git_commit"],source_sha256=digest)


def pins():
    tasks = list(ex.recipes())
    ex.require(len(tasks)==len({r["experiment_id"] for r in tasks})==576,"Unexpected assignment size")
    return dict(**source(),config_sha256=ex.ident(tasks),plan_id=ex.ident(ex.design()),
                protocol_sha256=ex.design()["document"],jobs=len(tasks))


def permits():
    receipt = runner.read(ex.CHECK)
    payload = receipt["study"]
    ex.require(receipt["lock"]==runner.read(PINS) and receipt["id"]==ex.ident(payload)
               and payload["plan"]==ex.ident(ex.design()) and len(payload["roster"])==96
               and payload["fresh"]==24576 and payload["parent"]==ex.sha(ex.PARENT/"manifest.json"),
               "Missing or changed external eligibility check")
    return payload


def complete(tasks,payload):
    rev = source()
    fingerprint = ex.ident(payload)
    for cfg in tasks:
        folder = runner.JOBS/cfg["experiment_id"]
        status = runner.read(folder/"status.json")
        ex.require(status["configuration"]==cfg and status["status"]=="complete"
                   and all(status[k]==v for k,v in rev.items())
                   and status["metrics"]["preflight"]==fingerprint and status["metrics"]["replays"]==4
                   and status["metrics"]["sha256"]==ex.sha(Path(status["artifact_path"])/"traces.pt"),
                   "Incomplete native assignment")


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--pins",action="store_true")
    group.add_argument("--plan",action="store_true")
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--worker",type=Path)
    group.add_argument("--pilot",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--stall",type=int,default=3600)
    args = p.parse_args()
    if args.pins:
        return print(json.dumps(pins(),indent=2))
    tasks = list(ex.recipes())
    if args.plan:
        return print(json.dumps(tasks,indent=2))
    ex.require(common.ROOT==Path("outputs/wave10_cg_blocks") and common.DATA==Path("data/wave10_cg_blocks"),
               "Original fitting roots required")
    if args.smoke:
        return ex.smoke()
    ex.require(pins()==runner.read(PINS),"Wrong native veto source or recipe")
    if args.preflight:
        audit = ex.preflight()
        record = dict(lock=runner.read(PINS),study=audit,id=ex.ident(audit))
        if ex.CHECK.exists():
            ex.require(record==runner.read(ex.CHECK),"Previous audit differs")
        else:
            common.atomic(ex.CHECK,record)
        data = permits()
        return print("Eligibility verified",data["old"],data["fresh"],len(data["roster"]),flush=True)
    approval = permits()
    if args.worker:
        cfg = runner.read(args.worker)
        return runner.dump(args.out/"metrics.json",ex.run(args.out,cfg,approval))
    args.cards = None
    if args.slots<1 or args.stall<1 or args.retries<0:
        p.error("Invalid allocation")
    runner.HERE,runner.JOBS,runner.source = Path(__file__).resolve(),ex.STUDY/"jobs",source
    if args.pilot:
        tasks = tasks[:3]
    else:
        complete(tasks[:3],approval)
    if runner.dispatch(tasks,args):
        raise SystemExit(1)
    complete(tasks,approval)
    print("Verified native assignments",len(tasks),flush=True)


if __name__=="__main__":
    main()
