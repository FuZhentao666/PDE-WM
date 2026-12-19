"""Close all 96 transfers together. Recompute endpoint vectors from private trace data."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_persistence as s
from pde_wm.wave10.common import ident, sha, load, hashes
from scripts import run_wave10_persistence as reg, check_wave10_phase_signs as check
from scripts.export_wave10_phase import open_gzip, raw

DEST = ROOT/"results/wave10_archive/persistence"
require = reg.require
TRACE = {"measurements","physical","latent","code","action","field","fee","total"}


def read(p):
    return check.parse(p.read_bytes())


def plan(lock):
    configs=list(reg.tasks())
    require(len(configs)==lock["jobs"]==96 and reg.digest(reg.DOC)==lock["protocol_sha256"]
            and hashlib.sha256(b"".join(check.canonical(c)+b"\n" for c in configs)).hexdigest()
            ==lock["config_sha256"], "Transfer protocol or configuration changed")
    return {f"clock_{i}":[c for c in configs if c["refine"]==i] for i in s.CLOCKS}


def metadata(r,c,lock,proof):
    m=r["metrics"]
    check.check_attempts(dict(r,metrics={"device_name":m["device"]}),c,lock)
    step=c["refine"]
    require((m["dt"],m["substeps"],m["seconds_per_decision"])==(.01/step,5*step,.05),
            "Incorrect physical time")
    require(m["input_id"]==proof["input_id"] and m["proof"]==ident(proof)
            and m["sources"]==proof["sources"],"Changed inputs or fit")
    require(set(m["sha256"])==TRACE and all(map(check.sha,m["sha256"].values()))
            and set(m["rows"])=={x+"/"+k for x in s.CELLS for k in s.ARMS},"Missing evidence")
    require(r["dataset_seed"]==c["train_ds"] and r["training_seed"]==c["seed"] and
            r["test_seed"]==c["ds"] and r["evaluation_seed"]==c["evaluation"] and
            r["checkpoint"]=={k:v["path"] for k,v in proof["sources"].items()} and
            r["environment"]==c["env"] and r["hypothesis"]==c["hypothesis"] and
            check.sha(r["trace_sha256"]),"Changed metadata")


def extract(item):
    import torch
    torch.set_num_threads(1)
    c,lock,proof=item
    folder=s.STUDY/"jobs"/c["experiment_id"]
    r=read(folder/"status.json")
    attempt=folder/Path(r["artifact_path"]).name
    require(not (folder/"active").exists() and read(folder/"config.json")==c
            and read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],
            "Inconsistent attempt")
    prior=[]
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            old=read(p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json"))
            old.pop("launch",None)
            prior.append(old)
    file=attempt/"trace.pt"
    r.pop("launch",None)
    r.update(earlier_attempts=prior,trace_sha256=sha(file),hypothesis=c["hypothesis"],
             environment=c["env"],dataset_seed=c["train_ds"],training_seed=c["seed"],
             test_seed=c["ds"],evaluation_seed=c["evaluation"],
             checkpoint={k:v["path"] for k,v in proof["sources"].items()})
    metadata(r,c,lock,proof)
    bank=s.inputs(c["ds"],c["evaluation"])
    _,sources=s.controllers(c["train_ds"],c["seed"],"cpu")
    require(dict(**s.evidence(*bank,c["evaluation"]),sources=sources)==proof,
            "Failed to reproduce bank or fitted weights")
    v=load(file)
    tr=v["trace"]
    require(v["inputs"]==proof["input_id"] and v["sources"]==sources and v["refine"]==c["refine"]
            and set(tr)==TRACE and hashes(tr)==r["metrics"]["sha256"],"Changed trace")
    require(s.audit(tr,bank)==r["metrics"]["rows"],"Changed endpoint metrics")
    return raw(r)


def records(folder=DEST):
    lock=read(reg.PIN)
    shards=plan(lock)
    doc=read(folder/"manifest.json")
    require(doc["lock"]==lock and doc["jobs"]==96 and set(doc["shards"])==set(shards),"Missing clock")
    with gzip.open(folder/"preflight.json.gz","rb") as f:
        proof=check.parse(f.read())
    h=proof.pop("sha256")
    require(h==ident(proof)==doc["input_certificate"] and proof["publication"]==lock and
            proof["parent"]==read(folder.parent/"signed_replay/manifest.json")["input_certificate"],
            "Invalid transfer or parent certificate")
    reg.validate(proof)
    ids=set()
    for tag,jobs in shards.items():
        digest=hashlib.sha256()
        with gzip.open(folder/(tag+".jsonl.gz"),"rb") as f:
            for c,line in zip(jobs,f,strict=True):
                digest.update(line)
                r=check.parse(line)
                metadata(r,c,lock,proof["banks"][str(c["ds"])])
                require(r["trace_sha256"] not in ids,"Duplicated trace")
                ids.add(r["trace_sha256"])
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
    out.mkdir(exist_ok=True,parents=True)
    with open_gzip(out/"preflight.json.gz") as f:
        f.write(raw(proof))
    shards={}
    with ProcessPoolExecutor(workers) as pool:
        for key,jobs in groups.items():
            digest=hashlib.sha256()
            items=[(c,lock,banks[str(c["ds"])]) for c in jobs]
            with open_gzip(out/(key+".jsonl.gz")) as f:
                for n,line in enumerate(pool.map(extract,items),1):
                    digest.update(line)
                    f.write(line)
                    if n%8==0:
                        print("Verified",key,n,flush=True)
            shards[key]=dict(jobs=len(jobs),sha256=digest.hexdigest())
    doc=dict(lock=lock,jobs=96,input_certificate=proof["sha256"],shards=shards)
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
