"""Schedule the held-out Jets forcing intervention, separate from the original studies."""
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

DOC = ROOT/"docs/WAVE10_PERSISTENCE_PROTOCOL.md"
LOCKS = ROOT/"results/wave10_archive/planning"
PIN = LOCKS/"persistence_lock.json"
PREVIOUS = Path(os.getenv("WAVE10_SIGNED_REPLAY_OUTPUT","outputs/wave10_signed_replay"))/"preflight.json"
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
    for f in (BASE, ROOT/"pde_wm/wave10_persistence.py", DOC, LOCKS/"source_lock.json",
              LOCKS/"signed_replay_lock.json"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+digest(f).encode())
    return dict(info,source_sha256=h.hexdigest())


def tasks():
    from pde_wm import wave10_persistence as s
    from pde_wm.wave10.common import ident
    doc = digest(DOC)
    for refine in s.CLOCKS:
        for data, label, ds, seed in s.BLOCKS:
            c = dict(kind="persistence",env="legacy",ds=ds,seed=label,train_ds=data,source="jets",
                     evaluation=seed,device="cuda",n=s.N,horizon=s.H,arms=list(s.ARMS),refine=refine,
                     cases=list(s.CELLS),sensors="default",protocol=doc,cohort="frozen_transfer",
                     hypothesis="Separate sensitivity to persistent phase, amplitude and numerical resolution.")
            yield dict(**c,experiment_id=f"persistence_legacy_{ds}_{refine}_"+ident(c)[:16])


def pins():
    configs = list(tasks())
    h = hashlib.sha256()
    for c in configs:
        h.update(json.dumps(c,sort_keys=True,separators=(",",":")).encode()+b"\n")
    require(len(set(c["experiment_id"] for c in configs))==len(configs)==96,"Incorrect assignments")
    return dict(**source(),protocol_sha256=digest(DOC),config_sha256=h.hexdigest(),jobs=len(configs))


def verify_pins():
    require(PIN.is_file() and runner.read(PIN)==pins(),"Missing or changed lock")


def earlier():
    from pde_wm.wave10.common import ident,load,tensor_id,base,dataset
    from pde_wm.wave10 import internal_study as study
    previous = runner.read(PREVIOUS)
    h = previous.pop("sha256")
    require(ident(previous)==h and previous["publication"]==runner.read(LOCKS/"signed_replay_lock.json"),
            "Signed replay chain missing")
    seen = set(previous["earlier"]["jets"])
    prior = [x for name,b in previous["banks"].items() if name.startswith("jets_") for x in b["starts"]]
    require(len(set(prior))==len(prior)==8192 and not seen.intersection(prior), "Unexpected earlier starts")
    seen.update(prior)
    for d in study.RESERVED:
        gen = runner.read(base("jets",d)/"generated.json")
        require(gen["ds"]==d and gen["dataset_env"]=="ns2d_jets_switch","Changed generation identity")
        for values in gen["starts"].values():
            seen.update(values)
    legacy = load(dataset("legacy",42))
    for name in ("train_100","val_id","test_id","test_ood"):
        seen.update(tensor_id(x) for x in legacy[name]["u"][:,0])
    return h,sorted(seen)


def validate(data):
    from pde_wm import wave10_persistence as s
    from pde_wm.wave10.common import ident
    seen = set(data["earlier"])
    require(len(seen)==len(data["earlier"]) and len(seen)>=56416+8192, "Incomplete prior start census")
    require(set(data["banks"])=={str(d) for _,_,d,_ in s.BLOCKS},"Missing block")
    for d,t,ds,seed in s.BLOCKS:
        r = data["banks"][str(ds)]
        starts = r["starts"]
        require(len(set(starts))==len(starts)==s.N and not seen.intersection(starts),"Repeated start")
        seen.update(starts)
        require(r["seed"]==seed and ident(r["inputs"])==r["input_id"] and
                set(r["inputs"])=={"initial","forcing","noise","coordinates"} and
                len(set(r["schedules"].values()))==len(s.CELLS) and set(r["schedules"])==set(s.CELLS)
                and r["schedules"]["joint"]==r["inputs"]["forcing"] and len(r["switches"])==s.N
                and all(7<=i<=12 for i in r["switches"]), "Incorrect exposure")
        require(set(r["sources"])==set(s.ARMS[1:]), "Missing fit")
        for k, q in r["sources"].items():
            require(q["ds"]==d and q["env"]=="jets" and q["objective"]==k and
                    q["sensors"]=="default" and q["seed"]==(42 if k in ("fir","load_filter") else t)
                    and len(q["state_id"])==64, "Unexpected transfer")


def preflight():
    import torch
    from pde_wm import wave10_persistence as s
    from pde_wm.wave10.common import ident
    torch.set_num_threads(1)
    verify_pins()
    parent, past = earlier()
    evidence = {}
    for d,t,ds,seed in s.BLOCKS:
        _,sources = s.controllers(d,t,"cpu")
        evidence[str(ds)] = dict(**s.evidence(*s.inputs(ds,seed),seed),sources=sources)
    doc = dict(publication=pins(),parent=parent,earlier=past,banks=evidence)
    validate(doc)
    saved = dict(**doc,sha256=ident(doc))
    path = s.STUDY/"preflight.json"
    if path.exists():
        require(saved==runner.read(path),"Preflight changed")
    else:
        s.STUDY.mkdir(parents=True,exist_ok=True)
        runner.dump(path,saved)
    print("Paired inputs",saved["sha256"],len(past),"earlier starts and",s.N*len(evidence),"new starts")


def banks():
    from pde_wm import wave10_persistence as s
    from pde_wm.wave10.common import ident
    data = runner.read(s.STUDY/"preflight.json")
    h = data.pop("sha256")
    require(ident(data)==h and data["parent"]==runner.read(PREVIOUS)["sha256"] and
            data["publication"]==runner.read(PIN),"Preflight integrity failure")
    validate(data)
    return data["banks"]


def worker(c,out):
    import torch
    from pde_wm import wave10_persistence as s
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_pins()
    require(c in list(tasks()),"Unassigned configuration")
    proof = banks()[str(c["ds"])]
    result = s.run(out,c["train_ds"],c["seed"],c["ds"],c["evaluation"],c["refine"],proof)
    runner.dump(out/"metrics.json",result)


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
    from pde_wm import wave10_persistence as s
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
