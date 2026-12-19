"""Bind new solver outputs to the exact parent order, traces, starts and interventions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_resolution as study
from pde_wm.wave10.common import hashes, load, ident, sha
from scripts import run_wave10_resolution as reg, export_wave10_signed_replay as original
from scripts import check_wave10_phase_signs as check
from scripts.export_wave10_phase import raw,open_gzip

DEST=ROOT/"results/wave10_archive/resolution"
require=reg.require


def read(p):
    return check.parse(p.read_bytes())


def layout(lock):
    cfg=list(reg.tasks())
    require(len(cfg)==lock["jobs"]==192 and ident(cfg)==lock["config_sha256"] and
            reg.digest(reg.DOC)==lock["protocol_sha256"],"Changed resolution study")
    return {z:[k for k in cfg if k["scheme"]==z] for z in study.CASES}


def metadata(r,c,lock,proof):
    check.check_attempts(r,c,lock)
    m=r["metrics"]
    require(r["parent_trace_sha256"]==proof["trace_sha256"] and
            check.sha(r["trace_sha256"]) and r["checkpoint"]==proof["action_source"] and
            (r["training_seed"],r["dataset_seed"],r["test_seed"],r["evaluation_seed"])==
            (42,42,c["ds"],c["evaluation"]) and r["environment"]==c["env"] and
            r["hypothesis"]==c["hypothesis"] and m["source"]==ident(proof) and
            set(m["sha256"])=={"field","tail"} and all(map(check.sha,m["sha256"].values())) and
            set(m["rows"])==set(study.TAGS),"Incomplete resolution evidence")


def parent_link(proof,r):
    m=r["metrics"]
    q=r["configuration"]
    require(r["experiment_id"]==proof["parent"] and q["checkpoint"]==proof["checkpoint"] and
            m["source"]["path"]==proof["action_source"] and
            r["trace_validation"]["trace_sha256"]==proof["trace_sha256"] and
            proof["input_id"]==m["bank"]["input_id"] and
            [m["bank"]["starts"][j] for j in study.OFFSETS]==proof["starts"] and
            all(proof["action_ids"][arm]==m["rows"][f"{v}_{arm}"]["action_sha256"]
                for arm in study.TAGS for v in (2,4)),"Changed parents or donor assignments")


def extract(item):
    import torch
    torch.set_num_threads(1)
    c,prior,lock,proof=item
    folder=study.STUDY/"jobs"/c["experiment_id"]
    r=read(folder/"status.json")
    attempt=folder/Path(r["artifact_path"]).name
    file=attempt/"trace.pt"
    require(not (folder/"active").exists() and read(folder/"config.json")==c and
            read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],
            "Changed attempts")
    earlier=[]
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            v=read(p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json"))
            v.pop("launch",None)
            earlier.append(v)
    r.pop("launch",None)
    r.update(environment=c["env"],hypothesis=c["hypothesis"],earlier_attempts=earlier,
             test_seed=c["ds"],training_seed=42,dataset_seed=42,evaluation_seed=c["evaluation"],
             checkpoint=proof["action_source"],parent_trace_sha256=proof["trace_sha256"],
             trace_sha256=sha(file))
    metadata(r,c,lock,proof)
    bank,info=reg.prepare(prior)
    z=load(file)
    require(info==proof and z["scheme"]==c["scheme"] and z["source"]==ident(proof) and
            hashes(z["trace"])==r["metrics"]["sha256"] and
            study.audit(bank,z["trace"],c["scheme"])==r["metrics"]["rows"],
            "Independent cost or input reconstruction failed")
    return raw(r)


def records(folder=DEST):
    lock=read(reg.PIN)
    shards=layout(lock)
    doc=read(folder/"manifest.json")
    require(doc["lock"]==lock and doc["jobs"]==192 and set(doc["shards"])==set(shards),"Release incomplete")
    with gzip.open(folder/"preflight.json.gz","rb") as f:
        pre=check.parse(f.read())
    reg.validate(pre)
    require(pre["sha256"]==doc["input_certificate"],"Wrong input proof")
    proof=pre["proof"]
    seen=set()
    for r in original.records(folder.parent/"signed_replay"):
        key=r["experiment_id"]
        require(key not in seen,"Repeated signed study")
        parent_link(proof[key],r)
        seen.add(key)
    require(set(proof)==seen,"Unmatched input")
    traces=set()
    for name,jobs in shards.items():
        h=hashlib.sha256()
        with gzip.open(folder/(name+".jsonl.gz"),"rb") as f:
            for c,line in zip(jobs,f,strict=True):
                h.update(line)
                r=check.parse(line)
                metadata(r,c,lock,proof[c["parent"]])
                require(r["trace_sha256"] not in traces,"Repeated resolution trace")
                traces.add(r["trace_sha256"])
                yield r,proof[c["parent"]]
        require(doc["shards"][name]==dict(jobs=len(jobs),sha256=h.hexdigest()),"Changed shard")


def export(out,workers):
    lock=read(reg.PIN)
    tasks=layout(lock)
    for jobs in tasks.values():
        for c in jobs:
            folder=study.STUDY/"jobs"/c["experiment_id"]
            require(not (folder/"active").exists() and (folder/"status.json").is_file(),"Missing execution")
            with (folder/"status.json").open(encoding="utf-8") as f:
                status=next((line.split('"')[3] for line in f if line.startswith('  "status":')),None)
            require(status=="complete","Open assignment")
    pre=read(study.STUDY/"preflight.json")
    reg.validate(pre)
    out.mkdir(parents=True,exist_ok=True)
    with open_gzip(out/"preflight.json.gz") as f:
        f.write(raw(pre))
    parent={p["experiment_id"]:p for p in reg.parent.tasks()}
    shards={}
    with ProcessPoolExecutor(workers) as pool:
        for name,group in tasks.items():
            items=[(c,parent[c["parent"]],lock,pre["proof"][c["parent"]]) for c in group]
            h=hashlib.sha256()
            with open_gzip(out/(name+".jsonl.gz")) as f:
                for n,line in enumerate(pool.map(extract,items),1):
                    f.write(line)
                    h.update(line)
                    if n%8==0:
                        print("Verified",name,n,flush=True)
            shards[name]=dict(jobs=len(items),sha256=h.hexdigest())
    doc=dict(jobs=192,lock=lock,shards=shards,input_certificate=pre["sha256"])
    (out/"manifest.json").write_bytes(raw(doc))
    print(doc)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        print("Verified",sum(1 for _ in records(args.out)))
    else:
        export(args.out,args.workers)
