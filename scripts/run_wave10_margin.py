"""Schedule the measured margin diagnostic using the frozen veto preflight and a separate pin."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_orchestrator as runner,run_wave10_veto as parent
from pde_wm import wave10_margin as study
from pde_wm.wave10.common import ident
from pde_wm.wave10_galerkin import require

DOC=ROOT/"docs/WAVE10_MARGIN_PROTOCOL.md"
PIN=parent.LOCKS/"margin_lock.json"
BASE,CORE=runner.HERE,runner.source


def source():
    original=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        meta=CORE()
    finally:
        runner.HERE=original
    h=hashlib.sha256(meta["source_sha256"].encode())
    for f in (BASE,DOC,Path(parent.__file__).resolve(),parent.DOC,parent.PIN,
              ROOT/"pde_wm/wave10_margin.py",ROOT/"pde_wm/wave10_veto.py",
              ROOT/"pde_wm/wave10_galerkin.py",parent.LOCKS/"source_lock.json",
              parent.LOCKS/"signed_replay_lock.json",parent.LOCKS/"persistence_lock.json"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+parent.digest(f).encode())
    return dict(meta,source_sha256=h.hexdigest())


def tasks():
    protocol=parent.digest(DOC)
    for p in parent.tasks():
        cfg={k:p[k] for k in ("env","ds","seed","train_ds","evaluation","device","horizon",
                              "scheme","physics","sensors")}
        cfg.update(kind="margin",parent=p["experiment_id"],cohort="measured_margin",
                   n=study.N,subset=list(range(study.N)),arms=list(study.LABELS),fractions=list(study.SCALES),
                   gamma=list(study.GAMMA),protocol=protocol,
                   hypothesis="Does a stricter local margin prevent reversals, and does looking one step ahead help?")
        yield dict(**cfg,experiment_id=f"margin_{p['env']}_{p['ds']}_{p['scheme']}_"+ident(cfg)[:16])


def pins():
    jobs=list(tasks())
    require(len(jobs)==len(set(c["experiment_id"] for c in jobs))==192,"Unexpected panel")
    return dict(**source(),jobs=len(jobs),parent_sha256=parent.digest(parent.PIN),
                protocol_sha256=parent.digest(DOC),config_sha256=ident(jobs))


def verify_pins():
    require(PIN.is_file() and runner.read(PIN)==pins(),"Missing or changed margin pin")


def bank_proofs():
    proofs=parent.banks()
    require(len(proofs)==64,"Expected two tasks with 32 blocks")
    return proofs


def worker(c,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_pins()
    require(c in list(tasks()),"Unassigned job")
    bank=bank_proofs()[f"{c['env']}_{c['ds']}"]
    runner.dump(out/"metrics.json",study.run(out,c,bank))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=21600)
    p.add_argument("--retries",type=int,default=0)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--pins",action="store_true")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--plan",action="store_true")
    a=p.parse_args()
    if a.worker:
        return worker(runner.read(a.worker),a.out)
    if a.pins:
        return print(json.dumps(pins(),indent=2))
    i,n=a.shard
    require(0<=i<n,"Invalid shard")
    jobs=list(tasks())[i::n]
    if a.plan:
        return print(json.dumps(jobs,indent=2))
    verify_pins()
    proofs=bank_proofs()
    if a.preflight:
        return print("Verified",len(proofs),"frozen input banks",ident(proofs))
    require(a.cards and min(a.cards)>=0 and len(set(a.cards))==len(a.cards),"Need distinct cards")
    a.slots=len(a.cards)
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=study.STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,len(jobs),flush=True)
    if runner.dispatch(jobs,a):
        raise SystemExit(1)


if __name__=="__main__":
    main()
