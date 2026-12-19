"""Schedule separately locked, dealiased replays of the same signed input sequences."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_orchestrator as runner, run_wave10_signed_replay as parent

DOC=ROOT/"docs/WAVE10_RESOLUTION_PROTOCOL.md"
PIN=ROOT/"results/wave10_archive/planning/resolution_lock.json"
BASE,CORE=runner.HERE,runner.source


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def source():
    original=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=CORE()
    finally:
        runner.HERE=original
    h=hashlib.sha256(info["source_sha256"].encode())
    for p in (BASE,DOC,ROOT/"pde_wm/wave10_galerkin.py",ROOT/"pde_wm/wave10_resolution.py",
              ROOT/"pde_wm/wave10_signed_replay.py",ROOT/"pde_wm/wave10_phase.py",
              ROOT/"pde_wm/wave10_parity.py",ROOT/"scripts/run_wave10_signed_replay.py",
              ROOT/"scripts/run_wave10_alignment.py",parent.DOC):
        h.update(p.relative_to(ROOT).as_posix().encode()+b"\0"+digest(p).encode())
    h.update(json.dumps(runner.read(parent.PIN),sort_keys=True,separators=(",",":")).encode())
    return dict(info,source_sha256=h.hexdigest())


def tasks():
    from pde_wm import wave10_resolution as study
    from pde_wm.wave10.common import ident
    protocol=digest(DOC)
    parents=list(parent.tasks())
    for scheme in study.CASES:
        for p in parents:
            e,ds=p["env"],p["ds"]
            c=dict(kind="resolution",env=e,ds=ds,seed=42,evaluation=p["evaluation"],device="cuda",
                   parent=p["experiment_id"],scheme=scheme,clock=study.setting(e,scheme),
                   n=study.N,horizon=study.H,indices=list(study.OFFSETS),arms=list(study.TAGS),
                   checkpoint=p["checkpoint"],protocol=protocol,
                   hypothesis="Test signed cost reversals under a new spectral cutoff and time integrator.")
            yield dict(c,experiment_id=f"resolution_{e}_{ds}_{scheme}_"+ident(c)[:16])


def pins():
    from pde_wm.wave10.common import ident
    plan=list(tasks())
    require(len({c["experiment_id"] for c in plan})==len(plan)==192,"Wrong number of replay cells")
    return dict(**source(),protocol_sha256=digest(DOC),config_sha256=ident(plan),jobs=len(plan))


def verify_pins():
    require(runner.read(PIN)==pins(),"Source lock changed")


def prepare(p):
    from pde_wm import wave10_resolution as study
    folder=study.parent.STUDY/"jobs"/p["experiment_id"]
    lock=runner.read(parent.PIN)
    r=runner.read(folder/"status.json")
    require(not (folder/"active").exists() and r["status"]=="complete" and r["exit_code"]==0 and
            not r["failure_reason"] and p==r["configuration"] and all(r[k]==lock[k] for k in
            ("source_sha256","git_commit")),"Missing parent or changed lock")
    return study.panel(p,r)


def validate(data):
    from pde_wm import wave10_resolution as study
    from pde_wm.wave10.common import ident
    jobs=list(parent.tasks())
    require(data["publication"]==runner.read(PIN) and data["upstream"]==runner.read(parent.PIN)
            and set(data["proof"])=={p["experiment_id"] for p in jobs},"Wrong transfer chain")
    for p in jobs:
        b=data["proof"][p["experiment_id"]]
        require(b["parent"]==p["experiment_id"] and b["checkpoint"]==p["checkpoint"] and
                len(set(b["starts"]))==len(b["starts"])==study.N and set(b["action_ids"])==set(study.TAGS)
                and set(b["series"])=={"initial","drive","basis"} and len(b["dropped_actuator"])==8 and
                len(b["dropped_state"])==study.N and all(0<=v<=1 for v in b["dropped_actuator"]+b["dropped_state"]),
                "Unexpected parent intervention")
    require(data["sha256"]==ident({k:v for k,v in data.items() if k!="sha256"}),"Changed proof")


def preflight():
    import torch
    from pde_wm import wave10_resolution as study
    from pde_wm.wave10.common import ident
    torch.set_num_threads(1)
    verify_pins()
    proof={}
    for p in parent.tasks():
        _,info=prepare(p)
        proof[p["experiment_id"]]=info
    data=dict(publication=pins(),upstream=runner.read(parent.PIN),proof=proof)
    data["sha256"]=ident(data)
    validate(data)
    study.STUDY.mkdir(exist_ok=True,parents=True)
    file=study.STUDY/"preflight.json"
    if file.exists():
        require(data==runner.read(file),"Preflight changed")
    else:
        runner.dump(file,data)
    print("Parent traces verified",len(proof),data["sha256"],flush=True)


def banks():
    from pde_wm import wave10_resolution as study
    data=runner.read(study.STUDY/"preflight.json")
    validate(data)
    return data["proof"]


def worker(c,out):
    import torch
    from pde_wm import wave10_resolution as study
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_pins()
    require(c in list(tasks()),"Unassigned treatment")
    p,=[k for k in parent.tasks() if k["experiment_id"]==c["parent"]]
    bank,proof=prepare(p)
    require(proof==banks()[c["parent"]],"Changed paired inputs")
    runner.dump(out/"metrics.json",study.run(out,c,bank,proof))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=14400)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--pins",action="store_true")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--plan",action="store_true")
    a = p.parse_args()
    if a.worker:
        return worker(runner.read(a.worker),a.out)
    if a.pins:
        return print(json.dumps(pins(),indent=2))
    if a.preflight:
        return preflight()
    from pde_wm import wave10_resolution as s
    i,n = a.shard
    require(0<=i<n,"Invalid shard")
    jobs = list(tasks())[i::n]
    if a.plan:
        return print(json.dumps(jobs,indent=2))
    verify_pins()
    banks()
    require(a.cards and min(a.cards)>=0 and len(set(a.cards))==len(a.cards),"Need distinct cards")
    a.slots = len(a.cards)
    runner.HERE = Path(__file__).resolve()
    runner.JOBS = s.STUDY/"jobs"
    runner.source = source
    print(runner.timestamp(),runner.NODE,len(jobs),flush=True)
    if runner.dispatch(jobs,a):
        raise SystemExit(1)


if __name__=="__main__":
    main()
