"""Release all 192 diagnostic assignments after checking the actual trial trajectories."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_veto as s, wave10_stage_order as order
from pde_wm.wave10.common import ident, sha, load
from scripts import run_wave10_veto as reg, check_wave10_phase_signs as check
from scripts.export_wave10_phase import open_gzip, raw

DEST = ROOT/"results/wave10_archive/veto"
require = reg.require
TRACE = {"initial","trial","action","selected","latent","invalid","energy","work","stopped"}


def read(p):
    return check.parse(p.read_bytes())


def plan(lock):
    configs = list(reg.tasks())
    require(len(configs)==lock["jobs"]==192 and reg.digest(reg.DOC)==lock["protocol_sha256"]
            and hashlib.sha256(b"".join(check.canonical(c)+b"\n" for c in configs)).hexdigest()
            ==lock["config_sha256"],"Diagnostic protocol or configuration changed")
    return {f"{e}_{scheme}":[c for c in configs if (c["env"],c["scheme"])==(e,scheme)]
            for e in s.TASKS for scheme in s.SCHEMES}


def bkey(c):
    return f"{c['env']}_{c['ds']}"


def metadata(r,c,lock,proof):
    m = r["metrics"]
    check.check_attempts(r,c,lock)
    require(m["input_id"]==proof["input_id"] and m["sources"]==proof["sources"]
            and m["physics"]==c["physics"] and check.sha(m["trace"]) and set(m["rows"])==set(s.LABELS)
            and m["periods"]==s.N*s.H*len(s.LABELS) and m["solver_branches"]==s.N*s.H*25,"Wrong trial")
    require(r["dataset_seed"]==c["train_ds"] and r["training_seed"]==c["seed"] and
            r["test_seed"]==c["ds"] and r["evaluation_seed"]==c["evaluation"] and
            r["checkpoint"]=={k:v["path"] for k,v in proof["sources"].items()} and
            r["environment"]==c["env"] and r["hypothesis"]==c["hypothesis"] and
            check.sha(r["trace_sha256"]) and set(r["checks"])==set(s.ARMS),"Changed metadata")


def verify_local(trace):
    """Second computation using the observed branches and commands, independent of s.accept and s.audit."""
    trial,action,flag,selected,energy = (trace[k].numpy() for k in ("trial","action","invalid","selected","energy"))
    n,h = trial.shape[1:3]
    require(selected.shape==flag.shape==(len(s.ARMS),n,h) and selected.dtype==flag.dtype==np.bool_,
            "Missing decision mask")
    require(np.allclose(energy[2:21:2,:,0],energy[0,:,0],rtol=2.e-12,atol=2.e-12,equal_nan=True),
            "First local zero disagrees with the untreated rollout")
    for j,(arm,cut) in enumerate(s.CUTS):
        if cut<h:
            require(np.allclose(energy[2*arm+2,:,cut],energy[21+j,:,cut],
                                rtol=2.e-12,atol=2.e-12,equal_nan=True),
                    "Withdrawal did not restart at the last accepted state")
    result = {}
    for i,name in enumerate(s.ARMS):
        guarded = name.endswith("_veto")
        prop = energy[2*i+1]+.01*np.square(trial[i].astype(np.float64)).mean(-1)
        free = energy[2*i+2]
        valid = ~flag[i]&np.isfinite(prop)&np.isfinite(free)
        diff = free-prop
        gate = valid & (diff>1.e-9*np.maximum(1.,np.maximum(prop,free)))
        chosen = selected[i]
        require(np.array_equal(chosen,gate) if guarded else chosen.all(),"Incorrect stage decision")
        require(np.array_equal(np.where(chosen[...,None],trial[i],0.),action[i],equal_nan=True),
                "Command is not the selected trial")
        paid = np.where(chosen,diff,0.)
        if guarded:
            require((paid[valid]>=0).all(),"Veto paid more than zero")
        work = (trace["work"][0].numpy(),trace["work"][2*i+2].numpy()) if i<4 else None
        witness = order.witness(trace["initial"].numpy(),energy[0],free,np.where(chosen,energy[2*i+1],free),
                                np.where(chosen,prop,free),valid,work)
        result[name] = dict(order=witness,invalid=(~valid).sum(1).tolist(),accepted=chosen.sum(1).tolist(),
                            violations=(valid&(paid<0)).sum(1).tolist(),
                            minimum=[float(v.min()) if ok.all() else None for v,ok in zip(paid,valid)],
                            total=[float(v.sum()) if ok.all() else None for v,ok in zip(paid,valid)])
    return result


def extract(item):
    import torch
    torch.set_num_threads(1)
    c,lock,proof = item
    folder = s.STUDY/"jobs"/c["experiment_id"]
    r = read(folder/"status.json")
    attempt = folder/Path(r["artifact_path"]).name
    require(not (folder/"active").exists() and read(folder/"config.json")==c
            and read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],
            "Inconsistent attempt")
    prior = []
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            old = read(p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json"))
            old.pop("launch",None)
            prior.append(old)
    file = attempt/"trace.pt"
    r.pop("launch",None)
    _,bank = s.inputs(c["env"],c["ds"],c["evaluation"])
    _,sources = s.controllers(c["env"],c["train_ds"],c["seed"],"cpu")
    require(dict(**bank,sources=sources)==proof,"Failed to reproduce inputs or fitted weights")
    tr = load(file)
    require(set(tr)==TRACE and tr["trial"].shape==(len(s.ARMS),s.N,s.H,8),"Incomplete trace")
    audit = s.audit(tr)
    require(audit=={k:r["metrics"][k] for k in audit},"Changed trajectory metrics")
    r.update(earlier_attempts=prior,trace_sha256=sha(file),hypothesis=c["hypothesis"],
             environment=c["env"],dataset_seed=c["train_ds"],training_seed=c["seed"],
             test_seed=c["ds"],evaluation_seed=c["evaluation"],checks=verify_local(tr),
             checkpoint={k:v["path"] for k,v in proof["sources"].items()})
    metadata(r,c,lock,proof)
    return raw(r)


def certificate(folder):
    with gzip.open(folder/"preflight.json.gz","rb") as f:
        proof = check.parse(f.read())
    require(proof.pop("sha256")==ident(proof)==read(folder/"manifest.json")["input_certificate"],
            "Broken input certificate")
    return proof


def eligible(folder):
    proof = certificate(folder)
    require(proof["publication"]==read(reg.PIN),"Wrong diagnostic registration")
    reg.validate(proof)
    for study,env in (("signed_replay","turb"),("persistence","jets")):
        prior = certificate(folder.parent/study)
        require(ident(prior)==proof["parent"][study],"Wrong parent certificate")
        seen = set(prior["earlier"][env] if env=="turb" else prior["earlier"])
        for k,b in prior["banks"].items():
            if env=="jets" or k.startswith(env+"_"):
                seen.update(b["starts"])
        require(seen.issubset(proof["earlier"][env]),"Did not exclude all earlier inputs")
    return proof


def records(folder=DEST):
    lock = read(reg.PIN)
    shards = plan(lock)
    doc = read(folder/"manifest.json")
    require(doc["lock"]==lock and doc["jobs"]==192 and set(doc["shards"])==set(shards),"Missing scheme")
    proof = eligible(folder)
    ids,traces = set(),set()
    for tag,jobs in shards.items():
        digest = hashlib.sha256()
        with gzip.open(folder/(tag+".jsonl.gz"),"rb") as f:
            for c,line in zip(jobs,f,strict=True):
                digest.update(line)
                r = check.parse(line)
                metadata(r,c,lock,proof["banks"][bkey(c)])
                require(r["trace_sha256"] not in ids and r["metrics"]["trace"] not in traces,"Repeated trace")
                ids.add(r["trace_sha256"])
                traces.add(r["metrics"]["trace"])
                yield r
        require(doc["shards"][tag]==dict(jobs=len(jobs),sha256=digest.hexdigest()),"Corrupt shard")


def export(out,workers):
    lock=read(reg.PIN)
    groups=plan(lock)
    for jobs in groups.values():
        for c in jobs:
            parent=s.STUDY/"jobs"/c["experiment_id"]
            require((parent/"status.json").is_file() and not (parent/"active").exists(),"Open assignment")
            with (parent/"status.json").open(encoding="utf-8") as f:
                status=next((line.split('"')[3] for line in f if line.startswith('  "status":')),None)
            require(status=="complete","Incomplete cohort")
    proof=read(s.STUDY/"preflight.json")
    banks=reg.banks()
    parent,past=reg.earlier()
    require(banks==proof["banks"] and parent==proof["parent"] and past==proof["earlier"],
            "Eligibility changed since preflight")
    out.mkdir(exist_ok=False,parents=True)
    with open_gzip(out/"preflight.json.gz") as f:
        f.write(raw(proof))
    shards={}
    with ProcessPoolExecutor(workers) as pool:
        for key,jobs in groups.items():
            digest=hashlib.sha256()
            items=[(c,lock,banks[bkey(c)]) for c in jobs]
            with open_gzip(out/(key+".jsonl.gz")) as f:
                for n,line in enumerate(pool.map(extract,items),1):
                    digest.update(line)
                    f.write(line)
                    if n%8==0:
                        print("Verified",key,n,flush=True)
            shards[key]=dict(jobs=len(jobs),sha256=digest.hexdigest())
    doc=dict(lock=lock,jobs=192,input_certificate=proof["sha256"],shards=shards)
    (out/"manifest.json").write_bytes(raw(doc))
    print(doc)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        print("Verified",sum(1 for _ in records(a.out)))
    else:
        export(a.out,a.workers)
