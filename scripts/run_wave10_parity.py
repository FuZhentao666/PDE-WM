"""Control phase intervention, frozen coefficients and signed forcing directions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align

runner=align.runner
PINS=ROOT/"results/wave10_archive/planning/phase_lock.json"
LOCK=align.LOCK
CERT=align.STUDY/"preflight.json"


def recipe(split,kind="parity"):
    from pde_wm.wave10.common import ident
    from pde_wm.wave10_phase import ACTUATORS,BLOCKS,TASKS,FROZEN_IDS
    if split not in ("development","independent") or kind not in ("parity","moments"):
        raise ValueError((split,kind))
    test=split=="independent"
    if test and not LOCK.is_file():
        raise ValueError("Publish the sensor protocol first")
    for d in (BLOCKS if test else (42,202709)):
        if kind=="moments":
            for env in TASKS:
                c=dict(kind="moments",env=env,ds=d,n=256 if test else 64,horizon=500,split=split,
                       refine=2,device="cuda",checkpoint=FROZEN_IDS[env],
                       hypothesis="Transport noise covariance versus supervised cross moment at matched effort")
                if test:
                    c["preregistration"]=align.digest(LOCK)
                yield dict(**c,experiment_id=f"moments_{split}_{env}_{d}_"+ident(c)[:16])
            continue
        for jet in ACTUATORS:
            for env in TASKS:
                c=dict(kind="parity",env=env,ds=d,jet=jet,n=256 if test else 64,horizon=500,
                       split=split,refine=2,device="cuda",checkpoint=FROZEN_IDS[env],
                       hypothesis="Opposite array rankings under independent actuator shifts at fixed readout")
                if test:
                    c["preregistration"]=align.digest(LOCK)
                yield dict(**c,experiment_id=f"parity_{split}_{env}_{d}_j{jet}_"+ident(c)[:16])


def source():
    # Direct pin generation and dispatch must hash the same entry point.
    previous=runner.HERE
    try:
        runner.HERE=Path(__file__).resolve()
        info=align.source()
    finally:
        runner.HERE=previous
    h=hashlib.sha256(info["source_sha256"].encode())
    for p in (ROOT/"pde_wm/wave10_parity.py",ROOT/"scripts/run_wave10_alignment.py",
              ROOT/"pde_wm/wave10_decoder.py",ROOT/"pde_wm/wave10_moments.py"):
        h.update(align.digest(p).encode())
    info["source_sha256"]=h.hexdigest()
    return info


def pins():
    h=hashlib.sha256()
    for kind in ("parity","moments"):
        for c in recipe("independent",kind):
            h.update(json.dumps(c,sort_keys=True,separators=(",",":")).encode()+b"\n")
    return dict(**source(),config_sha256=h.hexdigest(),protocol_sha256=align.digest(LOCK))


def check_pins():
    if not PINS.is_file() or pins()!=runner.read(PINS):
        raise ValueError("Launch independent intervention from its hash-verified publication checkout")


def validate_inputs(old,extra):
    """Check duplicates within each PDE. Cross-PDE common draws are intentional."""
    from pde_wm.wave10_phase import TASKS,BLOCKS,EVALUATION
    from pde_wm.wave10.common import ident
    if set(old)!=set(TASKS) or set(extra)!={f"{e}_{d}" for e in TASKS for d in BLOCKS}:
        raise ValueError("Incomplete input audit")
    for e in TASKS:
        seen=set(old[e])
        if len(seen)!=len(old[e]):
            raise ValueError("Earlier population has duplicate starts")
        for d in BLOCKS:
            info=extra[f"{e}_{d}"]
            starts=info["starts"]
            if (len(starts)!=256 or len(set(starts))!=256 or seen.intersection(starts) or
                info["seed"]!=EVALUATION[d] or info["input_id"]!=ident(info["inputs"])):
                raise ValueError("Reused, missing or substituted starts")
            seen.update(starts)


def preflight():
    """Input-only gate, mandatory before the independent phase."""
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check_pins()
    from pde_wm import wave10_phase as ph
    from pde_wm.wave10 import internal_study as main
    from pde_wm.wave10.common import base,dataset,hashes,ident,load,tensor_id
    earlier,extra,dev={}, {}, {}
    for e in ph.TASKS:
        ids=[]
        for d in main.RESERVED:
            manifest=runner.read(base(e,d)/"generated.json")
            if manifest["ds"]!=d or manifest["dataset_env"]!=ph.ENVS[e]:
                raise ValueError("Wrong earlier study manifest")
            for starts in manifest["starts"].values():
                ids.extend(starts)
        dev[e]=[]
        for d in (42,202709):
            data=load(dataset(e,d))
            for name in ("train_100","val_id","test_id","test_ood","test_drift"):
                dev[e].extend(tensor_id(x) for x in data[name]["u"][:,0])
        earlier[e]=sorted(ids+dev[e])
        for d in ph.BLOCKS:
            x,f,y,seed=ph.inputs(e,d,256,500,"independent")
            paths=hashes(dict(initial=x,forcing=f,noise=y))
            extra[f"{e}_{d}"]=dict(starts=[tensor_id(v) for v in x],seed=seed,inputs=paths,input_id=ident(paths))
    validate_inputs(earlier,extra)
    payload=dict(publication=pins(),banks=extra,development=dev,
                 earlier={k:dict(count=len(v),ident=ident(v),starts=v) for k,v in earlier.items()})
    record=dict(**payload,sha256=ident(payload))
    if CERT.exists():
        if runner.read(CERT)!=record:
            raise ValueError("Input gate changed after publication")
    else:
        CERT.parent.mkdir(exist_ok=True,parents=True)
        runner.dump(CERT,record)
    print("Separate study input audit",record["sha256"],{k:len(v) for k,v in earlier.items()},
          "new banks",len(extra))


def input_record():
    from pde_wm.wave10.common import ident
    info=runner.read(CERT)
    stamp=info.pop("sha256")
    if stamp!=ident(info) or info["publication"]!=runner.read(PINS):
        raise ValueError("Missing or changed eligibility evidence")
    return info["banks"]


def worker(task,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if task["kind"]=="moments":
        from pde_wm.wave10_moments import run
    else:
        from pde_wm.wave10_parity import run
    if task["split"]=="independent":
        check_pins()
    if task not in list(recipe(task["split"],task["kind"])):
        raise ValueError("Changed parity configuration")
    config={k:v for k,v in task.items() if k not in ("kind","hypothesis","experiment_id","checkpoint","preregistration")}
    independent=task["split"]=="independent"
    expected=input_record()[f"{task['env']}_{task['ds']}"] if independent else None
    result=run(out,**config)
    if independent and (expected["starts"]!=result["starts"] or expected["inputs"]!=result["inputs"]
                        or expected["seed"]!=result["evaluation_seed"]):
        raise ValueError("Inputs differ from prior eligibility check")
    runner.dump(out/"metrics.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("development","independent"))
    p.add_argument("--kind",choices=("parity","moments","all"),default="parity")
    p.add_argument("--worker",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cards",type=int,nargs="+")
    p.add_argument("--stall",type=int,default=7200)
    p.add_argument("--retries",type=int,default=1)
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--plan",action="store_true")
    p.add_argument("--pins",action="store_true")
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker),args.out)
    if args.pins:
        return print(json.dumps(pins(),indent=2))
    if args.preflight:
        return preflight()
    index,total=args.shard
    if not 0<=index<total:
        p.error("Invalid shard")
    kinds=("parity","moments") if args.kind=="all" else (args.kind,)
    tasks=[c for kind in kinds for c in recipe(args.phase,kind)][index::total]
    if args.plan:
        return print(json.dumps(tasks,indent=2))
    if not args.cards or len(set(args.cards))!=len(args.cards):
        p.error("Use distinct allocated devices")
    if args.phase=="independent":
        check_pins()
        input_record()
    runner.HERE=Path(__file__).resolve()
    runner.JOBS=align.STUDY/"geometry"
    runner.source=source
    args.slots=len(args.cards)
    print(runner.timestamp(),runner.NODE,args.phase,len(tasks),flush=True)
    if runner.dispatch(tasks,args):
        raise SystemExit(1)


if __name__=="__main__":
    main()
