"""Isolated replication of the feedback mechanism, with no reuse of test paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_poles as prior

runner = prior.runner
PROTOCOL = ROOT/"docs/WAVE10_RETURN_PREREGISTRATION.md"
PIN_FILE = ROOT/"results/wave10_archive/planning/return_lock.json"


def source():
    old=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=prior.align.source()
    finally:
        runner.HERE=old
    h=hashlib.sha256(info["source_sha256"].encode())
    paths=["scripts/run_wave10_alignment.py","scripts/run_wave10_poles.py","pde_wm/wave10_moments.py",
           "pde_wm/wave10_decoder.py","pde_wm/wave10_poles.py","pde_wm/wave10_enstrophy.py",
           "pde_wm/wave10_return_study.py"]
    if PROTOCOL.exists():
        paths.append(PROTOCOL.relative_to(ROOT).as_posix())
    for path in paths:
        h.update(path.encode()+b"\0"+prior.align.digest(ROOT/path).encode())
    info["source_sha256"]=h.hexdigest()
    return info


def plan(split,stage):
    from pde_wm import wave10_return_study as experiment
    from pde_wm.wave10.common import ident
    if split not in ("pilot","independent") or stage not in experiment.TYPES:
        raise ValueError("Invalid study stage")
    test=split=="independent"
    block=experiment.BLOCKS if test else experiment.PILOT
    stamp=prior.align.digest(PROTOCOL) if test else None
    for d,t,ds,evaluation in block:
        for env in ("turb","jets"):
            if stage=="train":
                if not test:
                    continue
                configs=[dict(objective=obj,coverage=cov,device="cuda",seed=t) for obj,cov in experiment.MODELS.values()]
            elif stage=="fit":
                configs=[dict(device="cpu",seed=42)]
            else:
                configs=[dict(ds=ds,seed=t,device="cuda",n=256 if test else 16,horizon=500,
                              refine=4 if stage=="refine" else 2,arms=experiment.keys(stage),evaluation=evaluation)]
            for v in configs:
                row=dict(kind="return",stage=stage,split=split,env=env,train_ds=d,sensors=experiment.SENSOR,
                         hypothesis="Check gain and feedback direction with independent refits and matched supervision",**v)
                if stamp:
                    row["preregistration"]=stamp
                yield dict(**row,experiment_id=f"return_{split}_{stage}_{env}_{d}_"+ident(row)[:16])


def pins():
    from pde_wm.wave10_return_study import TYPES
    h=hashlib.sha256()
    count=0
    for st in TYPES:
        for row in plan("independent",st):
            h.update(json.dumps(row,separators=(",",":"),sort_keys=True).encode()+b"\n")
            count+=1
    return dict(**source(),jobs=count,config_sha256=h.hexdigest(),protocol_sha256=prior.align.digest(PROTOCOL))


def verify_pins():
    if not PIN_FILE.exists() or runner.read(PIN_FILE)!=pins():
        raise ValueError("Run independent jobs from the published feedback protocol version")


def validate_new(earlier,new):
    from pde_wm import wave10_return_study as ex
    from pde_wm.wave10.common import ident
    if set(earlier)!={"turb","jets"} or set(new)!={f"{e}_{d}" for e in earlier for _,_,d,_ in ex.BLOCKS}:
        raise ValueError("Incomplete sample certificate")
    for e,old in earlier.items():
        seen=set(old)
        if len(seen)!=len(old):
            raise ValueError("Duplicate earlier episode")
        for _,_,d,eval_seed in ex.BLOCKS:
            info=new[f"{e}_{d}"]
            v=info["starts"]
            if (len(v)!=256 or len(set(v))!=256 or seen.intersection(v) or
                info["seed"]!=eval_seed or info["input_id"]!=ident(info["inputs"])):
                raise ValueError("Overlapping or incorrect test paths")
            seen.update(v)


def preflight():
    import torch
    torch.set_num_threads(1)
    from pde_wm import wave10_return_study as ex
    from pde_wm.wave10.common import hashes,ident,tensor_id
    verify_pins()
    # Only the input eligibility record from the prior series is consulted.
    prior_cert=runner.read(prior.align.STUDY/"preflight.json")
    anchor=prior_cert.pop("sha256")
    if (anchor!=ident(prior_cert) or
        prior_cert["publication"]!=runner.read(ROOT/"results/wave10_archive/planning/phase_lock.json")):
        raise ValueError("Incorrect prior eligibility record")
    earlier,extra={},{}
    for env in ("turb","jets"):
        bank=prior_cert["earlier"][env]
        seen=bank["starts"].copy()
        if bank["ident"]!=ident(seen) or bank["count"]!=len(seen):
            raise ValueError("Earlier population changed")
        for ds in ex.ph.BLOCKS:
            seen.extend(prior_cert["banks"][f"{env}_{ds}"]["starts"])
        earlier[env]=sorted(seen)
        for _,_,ds,_ in ex.BLOCKS:
            x,f,y,seed=ex.inputs(env,ds,256,500,"independent")
            paths=hashes(dict(initial=x,noise=y,forcing=f))
            extra[f"{env}_{ds}"]=dict(starts=[tensor_id(v) for v in x],seed=seed,inputs=paths,input_id=ident(paths))
    validate_new(earlier,extra)
    payload=dict(publication=pins(),parent=anchor,earlier=earlier,banks=extra)
    record=dict(**payload,sha256=ident(payload))
    p=ex.STUDY/"preflight.json"
    if p.exists():
        if runner.read(p)!=record:
            raise ValueError("Conflicting prior certificate")
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        runner.dump(p,record)
    print("Return eligibility",record["sha256"],{k:len(v) for k,v in earlier.items()},len(extra),flush=True)


def banks():
    from pde_wm.wave10_return_study import STUDY
    from pde_wm.wave10.common import ident
    cert=runner.read(STUDY/"preflight.json")
    digest=cert.pop("sha256")
    if cert["publication"]!=runner.read(PIN_FILE) or ident(cert)!=digest:
        raise ValueError("Missing or changed preflight")
    return cert["banks"]


def worker(c,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm import wave10_return_study as ex
    test=c["split"]=="independent"
    if test:
        verify_pins()
    if c not in list(plan(c["split"],c["stage"])):
        raise ValueError("Unregistered trial")
    stage=c["stage"]
    if stage=="train":
        res=ex.neural(out,**{k:c[k] for k in ("env","train_ds","seed","objective","coverage","device")})
    elif stage=="fit":
        res=ex.fit(c["env"],c["train_ds"])
    else:
        cfg={k:c[k] for k in ("stage","env","train_ds","seed","ds","n","horizon","refine","device","split")}
        extra=banks()[f"{c['env']}_{c['ds']}"] if test else None
        res=ex.simulate(out,**cfg,expected=extra)
        if res["evaluation_seed"]!=c["evaluation"] or list(res["rows"])!=c["arms"]:
            raise ValueError("Changed evaluation schedule")
    runner.dump(out/"metrics.json",res)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--split",choices=("pilot","independent"))
    p.add_argument("--phase",nargs="+")
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--stall",type=int,default=10800)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--pins",action="store_true")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    if a.worker:
        return worker(runner.read(a.worker),a.out)
    if a.pins:
        return print(json.dumps(pins(),indent=2))
    if a.preflight:
        return preflight()
    from pde_wm.wave10_return_study import STUDY
    i,n=a.shard
    if not a.phase or not a.split or not 0<=i<n or a.slots<1:
        p.error("Need split, phase and eligible resources")
    jobs=[c for state in a.phase for c in plan(a.split,state)][i::n]
    if a.plan:
        return print(json.dumps(jobs,indent=2))
    if a.split=="independent":
        verify_pins()
        banks()
    if a.cards:
        if min(a.cards)<0 or len(set(a.cards))!=len(a.cards):
            p.error("Allocate distinct devices")
        a.slots=len(a.cards)
    if any((r["device"]=="cuda")!=bool(a.cards) for r in jobs):
        p.error("Dispatch host and accelerator groups separately")
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=STUDY/"jobs"
    runner.source=source
    print(runner.timestamp(),runner.NODE,a.split,a.phase,len(jobs),flush=True)
    if runner.dispatch(jobs,a):
        raise SystemExit(1)


if __name__=="__main__":
    main()
