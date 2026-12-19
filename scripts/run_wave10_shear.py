"""Run the prospective shear rotation experiment with a frozen assignment list."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_orchestrator as runner
from pde_wm import wave10_shear as s
from pde_wm.wave10.common import hashes, ident
from pde_wm.wave10_galerkin import require

CORE,BASE=runner.source,runner.HERE
DOC=ROOT/"docs/WAVE10_SHEAR_PROTOCOL.md"
PIN=ROOT/"results/wave10_archive/planning/shear_lock.json"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def source():
    original=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        data=CORE()
    finally:
        runner.HERE=original
    h=hashlib.sha256(data["source_sha256"].encode())
    for f in (BASE,DOC,ROOT/"pde_wm/wave10_shear.py",ROOT/"pde_wm/wave10_galerkin.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+digest(f).encode())
    return dict(data,source_sha256=h.hexdigest())


def tasks():
    protocol=digest(DOC)
    for scheme in s.SCHEMES:
        physics=s.scheme_info(scheme)
        for axis,amplitude in s.contexts(scheme):
            bank=s.inputs(axis,amplitude,physics["side"])
            config=dict(kind="shear",env="forced_shear",ds=None,seed=None,evaluation=s.SEED,
                        device="cuda",n=s.N,horizon=s.H,arms=list(s.RULES),readings=list(s.INFO),
                        rotations=[0,1,2],axis=axis,amplitude=amplitude,physics=physics,
                        scheme=scheme,protocol=protocol,cohort="forced_diagnostic",inputs=hashes(bank),
                        hypothesis="Does the effect of retaining a feasible reset survive transverse advection?")
            yield dict(**config,experiment_id=f"shear_{scheme}_{axis}_{int(16*amplitude)}_"+ident(config)[:16])


def pins():
    cfg=list(tasks())
    require(len(cfg)==len(set(c["experiment_id"] for c in cfg))==24,"Unexpected shear panel")
    require(len({(x["inputs"]["forcing"],x["inputs"]["noise"]) for x in cfg})==1,
            "Inconsistent load or measurement schedules")
    return dict(**source(),protocol_sha256=digest(DOC),config_sha256=ident(cfg),jobs=len(cfg),
                labels=ident(s.labels()))


def verify_pins():
    require(PIN.is_file() and runner.read(PIN)==pins(),"Check the pinned code, plan or inputs")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=3600)
    p.add_argument("--retries",type=int,default=0)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--pins",action="store_true")
    p.add_argument("--plan",action="store_true")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.pins:
        return print(json.dumps(pins(),indent=2))
    idx,n=a.shard
    require(0<=idx<n,"Invalid shard")
    jobs=list(tasks())[idx::n]
    if a.plan:
        return print(json.dumps(jobs,indent=2))
    verify_pins()
    if a.worker:
        c=runner.read(a.worker)
        require(c in jobs and a.out,"Unassigned configuration")
        return runner.dump(a.out/"metrics.json",s.run(a.out,c))
    if a.preflight:
        return print("Checked all settings",pins())
    require(a.cards and min(a.cards)>=0 and len(set(a.cards))==len(a.cards),"Need assigned devices")
    a.slots=len(a.cards)
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=s.STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,len(jobs),flush=True)
    if runner.dispatch(jobs,a):
        raise SystemExit(1)


if __name__=="__main__":
    main()
