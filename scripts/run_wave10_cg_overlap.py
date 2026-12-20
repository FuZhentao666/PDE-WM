"""Descriptive ControlGym audit. Retain all inputs including documented cross-block matches."""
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

import torch
from scripts import run_wave10_cg_veto as strict
from scripts import run_wave10_orchestrator as runner
from pde_wm import wave10_cg_veto as ex
from pde_wm.wave10 import common

PINS = ROOT/"results/wave10_archive/planning/cg_veto_overlap_lock.json"
NOTE = ROOT/"docs/WAVE10_CG_VETO_INPUT_AUDIT.md"
LINKS = (
    (5,417986,4258148171,"train",416701,4167016022,
     "8ab185ede2507c3cb0ff9df62dac3e4bd622a695da544ceda50b50c5d19406e0"),
    (15,420556,4268248023,"test",421584,4215848053,
     "9a90cb3b9115b2e3c92bf9984e289b2be240f19873bc550033275dcf98c12b8a"),
)


def source():
    original = strict.source()
    digest = ex.ident([original["source_sha256"],*[ex.prior.previous.lf_digest(p)
                      for p in (Path(__file__).resolve(),strict.PINS,NOTE)]])
    return dict(git_commit=original["git_commit"],source_sha256=digest)


def pins():
    first = runner.read(strict.PINS)
    original = strict.pins()
    ex.require(dict(original,git_commit=first["git_commit"])==first,"Original design or rollout changed")
    return dict(**source(),config_sha256=first["config_sha256"],plan_id=first["plan_id"],
                protocol_sha256=first["protocol_sha256"],jobs=first["jobs"],strict_lock=first,
                audit_sha256=ex.prior.previous.lf_digest(NOTE),expected_links=ex.ident(LINKS))


def audit_links(matches,banks):
    """Insist on the exact cross-dataset links. Preserve every matched state in the evidence."""
    expected = [("cg_ks",i,ds,new,"f32",digest) for i,ds,new,_,_,_,digest in LINKS]
    ex.require(matches==expected,"Different historical field overlap")
    rows = []
    for i,ds,new,part,d,old,digest in LINKS:
        env = "cg_ks"
        size = ex.cg.TRAIN_SIZE if part=="train" else ex.N
        offset = old-int(ex.cg._seeds(env,d,part,size)[0][0])
        ex.require(ds!=d and 0<=offset<size and
                   banks[env,d]["initial_ids_f32"][part][offset]==digest,"Earlier overlap source")
        _,x = ex.cg._initial(env,[old,new])
        fields = ex.prior.starts(x)
        ex.require(fields["f32"]==[digest,digest] and len(set(fields["f64"]))==2
                   and fields["f64"][0]==banks[env,d]["initial_ids"][part][offset],
                   "Earlier and new native states do not reproduce the pair")
        rows.append(dict(env=env,block=i,ds=ds,reset=new,earlier_split=part,earlier_ds=d,earlier_reset=old,
                         f32=digest,f64=fields["f64"],max_abs=float((x[0]-x[1]).abs().max())))
    return rows


def preflight():
    old,banks,expected = ex.records()
    historical,seeds,streams = ex.history(old,banks)
    count = len(seeds)
    ex.require(count==47808,"Incomplete historical inventory")
    new = {e:{"f32":set(),"f64":set()} for e in ex.TASKS}
    matches = []
    tasks,roster = ex.earlier(),{}
    noise = {row[k]["noise"] for row in banks.values() for k in ("train","validation","test")}
    for i,(ds,_,bank) in enumerate(ex.design()["assignments"]):
        for env in ex.TASKS:
            pack = ex.prior.checked_pack(env,ds)
            ex.require(ex.ident(pack["info"])==ex.ident(banks[env,ds]),"Original bank mismatch")
            w,h = ex.fit.maps(pack["anchor"]["b_lin"])
            models = {}
            for m in ex.PROPOSALS:
                key = (env,ds,m)
                model = ex.load_proposer(pack,w,h,tasks.get(key),m)
                models[m] = ex.fitted(model,pack,w,h)
                if m!="field":
                    ex.require(models[m]==expected[key],"Changed controller weights")
            a,obs = ex.generate(env,bank)
            fields = ex.prior.starts(a["initial"])
            ex.insert(env,fields,a,obs,new,seeds,streams)
            for precision,values in fields.items():
                for seed,digest in zip(a["reset_seeds"].tolist(),values,strict=True):
                    if digest in historical[env][precision]:
                        matches.append((env,i,ds,seed,precision,digest))
            digests = ex.hashes(a)
            ex.require(digests["noise"] not in noise,"Repeated measurement field")
            noise.add(digests["noise"])
            roster[f"{env}_{ds}"] = dict(inputs=digests,obs=obs,models=models,bank=bank,fields=fields)
        print("Checked external block",i+1,flush=True)
    links = audit_links(matches,banks)
    for row in links:
        bank = roster[f"{row['env']}_{row['ds']}"]
        base = ex.cg._seeds(row["env"],bank["bank"],"test",ex.N)[0][0]
        pos = row["reset"]-int(base)
        ex.require(0<=pos<256 and bank["fields"]["f64"][pos]==row["f64"][1],"New state mismatch")
    return dict(plan=ex.ident(ex.design()),parent=ex.sha(ex.PARENT/"manifest.json"),
                old=count,fresh=len(seeds)-count,roster=roster,historically_disjoint=False,
                historical_matches=links)


def permits():
    receipt = runner.read(ex.CHECK)
    payload = receipt["study"]
    ex.require(receipt["lock"]==runner.read(PINS) and receipt["id"]==ex.ident(payload)
               and payload["plan"]==ex.ident(ex.design()) and len(payload["roster"])==96
               and payload["historically_disjoint"] is False and len(payload["historical_matches"])==2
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
        audit = preflight()
        record = dict(lock=runner.read(PINS),study=audit,id=ex.ident(audit))
        if ex.CHECK.exists():
            ex.require(record==runner.read(ex.CHECK),"Previous audit differs")
        else:
            common.atomic(ex.CHECK,record)
        data = permits()
        return print("Retained all resets with two historical matches",data["old"],data["fresh"],len(data["roster"]),flush=True)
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
