"""Schedule the independent privileged stage-veto intervention, separate from the original studies."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_orchestrator as runner

DOC = ROOT/"docs/WAVE10_VETO_PROTOCOL.md"
LOCKS = ROOT/"results/wave10_archive/planning"
PIN = LOCKS/"veto_lock.json"
PREVIOUS = Path(os.getenv("WAVE10_SIGNED_REPLAY_OUTPUT","outputs/wave10_signed_replay"))/"preflight.json"
JETS = Path(os.getenv("WAVE10_PERSISTENCE_OUTPUT","outputs/wave10_persistence"))/"preflight.json"
BASE, CORE = runner.HERE,runner.source


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def source():
    old = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = CORE()
    finally:
        runner.HERE = old
    h = hashlib.sha256(info["source_sha256"].encode())
    for f in (BASE, ROOT/"pde_wm/wave10_veto.py", ROOT/"pde_wm/wave10_galerkin.py", DOC, LOCKS/"source_lock.json",
              LOCKS/"signed_replay_lock.json", LOCKS/"persistence_lock.json"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+digest(f).encode())
    return dict(info,source_sha256=h.hexdigest())


def tasks():
    from pde_wm import wave10_veto as s
    from pde_wm.wave10.common import ident
    doc = digest(DOC)
    for scheme in s.SCHEMES:
        for data, label, ds, seed in s.BLOCKS:
            for env in s.TASKS:
                c = dict(kind="veto", env=env, ds=ds, seed=label, train_ds=data, evaluation=seed,
                         device="cuda", n=s.N, horizon=s.H, arms=list(s.LABELS), scheme=scheme,
                         physics=s.settings(env,scheme), sensors="default", protocol=doc, cohort="veto_transfer",
                         hypothesis="Can a privileged stage-cost veto still lose to zero in the long run?")
                yield dict(**c, experiment_id=f"veto_{env}_{ds}_{scheme}_"+ident(c)[:16])


def pins():
    configs = list(tasks())
    h = hashlib.sha256()
    for c in configs:
        h.update(json.dumps(c,sort_keys=True,separators=(",",":")).encode()+b"\n")
    require(len(set(c["experiment_id"] for c in configs))==len(configs)==192, "Wrong veto assignments")
    return dict(**source(),protocol_sha256=digest(DOC),config_sha256=h.hexdigest(),jobs=len(configs))


def verify_pins():
    require(PIN.is_file() and runner.read(PIN)==pins(),"Missing or changed lock")


def earlier():
    from pde_wm.wave10.common import ident, base
    from pde_wm.wave10 import internal_study as study
    signed, fixed = runner.read(PREVIOUS), runner.read(JETS)
    h, j = signed.pop("sha256"), fixed.pop("sha256")
    require(ident(signed)==h==fixed["parent"] and ident(fixed)==j and
            signed["publication"]==runner.read(LOCKS/"signed_replay_lock.json") and
            fixed["publication"]==runner.read(LOCKS/"persistence_lock.json"), "Unbound parent")
    seen = {"jets": set(fixed["earlier"]), "turb": set(signed["earlier"]["turb"])}
    require(seen["jets"].issuperset(signed["earlier"]["jets"]), "Missing earlier Jets data")
    for e in seen:
        group = (b for name,b in signed["banks"].items() if name.startswith("turb_")) if e=="turb" else (
            b for b in fixed["banks"].values())
        for b in group:
            require(len(set(b["starts"]))==256 and not seen[e].intersection(b["starts"]), "Bad prior starts")
            seen[e].update(b["starts"])
        for d in study.RESERVED:
            info = runner.read(base(e,d)/"generated.json")
            require(info["ds"]==d and info["dataset_env"]==f"ns2d_{e}_switch", "Changed generation identity")
            for group in info["starts"].values():
                seen[e].update(group)
    return dict(signed_replay=h,persistence=j), {k:sorted(v) for k,v in seen.items()}


def validate(data):
    from pde_wm import wave10_veto as s
    from pde_wm.wave10.common import ident
    require(set(data["banks"])=={f"{e}_{d}" for e in s.TASKS for _,_,d,_ in s.BLOCKS}, "Missing veto bank")
    for env in s.TASKS:
        seen = set(data["earlier"][env])
        compact = set()
        require(len(seen)==len(data["earlier"][env]) and
                len(seen)>={"turb":63280+8192,"jets":56416+2*8192}[env], "Missing earlier hashes")
        for d,t,ds,seed in s.BLOCKS:
            r = data["banks"][f"{env}_{ds}"]
            for label,past in (("starts",seen),("projected",compact)):
                values = r[label]
                require(len(set(values))==len(values)==s.N and not past.intersection(values), "Overlapping starts")
                past.update(values)
            require(r["seed"]==seed and ident(r["inputs"])==r["input_id"] and
                    set(r["inputs"])=={"initial","drive","jets","noise","sites","original_readout",
                                       "raw_initial","forcing"}, "Bad solver input identity")
            require(set(r["sources"])==set(s.RULES)-{"oracle"}, "Missing proposal rule")
            for k,v in r["sources"].items():
                require(v["ds"]==d and v["env"]==env and v["objective"]==k and
                        v["sensors"]=="default" and v["seed"]==(42 if k=="fir" else t) and
                        v["coverage"]=="extended" and len(v["state_id"])==64, "Wrong fit")


def preflight():
    import torch
    from pde_wm import wave10_veto as s
    from pde_wm.wave10.common import ident
    torch.set_num_threads(1)
    verify_pins()
    parent, past = earlier()
    evidence = {}
    for d,t,ds,seed in s.BLOCKS:
        for env in s.TASKS:
            _,sources = s.controllers(env,d,t,"cpu")
            _,raw = s.inputs(env,ds,seed)
            evidence[f"{env}_{ds}"] = dict(**raw,sources=sources)
    doc = dict(publication=pins(),parent=parent,earlier=past,banks=evidence)
    validate(doc)
    saved = dict(**doc,sha256=ident(doc))
    path = s.STUDY/"preflight.json"
    if path.exists():
        require(saved==runner.read(path),"Preflight changed")
    else:
        s.STUDY.mkdir(parents=True,exist_ok=True)
        runner.dump(path,saved)
    print("Veto inputs",saved["sha256"],{k:len(v) for k,v in past.items()},"earlier starts and",
          s.N*len(evidence),"new starts")


def banks():
    from pde_wm import wave10_veto as s
    from pde_wm.wave10.common import ident
    data = runner.read(s.STUDY/"preflight.json")
    h = data.pop("sha256")
    require(ident(data)==h and data["parent"]==dict(signed_replay=runner.read(PREVIOUS)["sha256"],
            persistence=runner.read(JETS)["sha256"]) and data["publication"]==runner.read(PIN),
            "Preflight integrity failure")
    validate(data)
    return data["banks"]


def worker(c,out):
    import torch
    from pde_wm import wave10_veto as s
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_pins()
    require(c in list(tasks()), "Unassigned configuration")
    proof = banks()[f"{c['env']}_{c['ds']}"]
    runner.dump(out/"metrics.json",s.run(out,c,proof))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=21600)
    p.add_argument("--retries",type=int,default=0)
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
    from pde_wm import wave10_veto as s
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
