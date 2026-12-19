"""Reconstruct free-state differences from a closed parent study without policy inference."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
from pathlib import Path
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_separation as sep, wave10_margin as margin
from pde_wm.wave10.common import atomic, hashes, ident, load, sha
from pde_wm.wave10_galerkin import require
from scripts import export_wave10_margin as parent, run_wave10_margin as registry
from scripts.replay_wave10_crossing import assigned, save_npz

PROTOCOL="966432d2d225344e20d7eb86d01b23ab4ad9b21596f6d1e8b00609ddfd54c696"
DOC=ROOT/"docs/WAVE10_SEPARATION_PROTOCOL.md"
WORK=Path("outputs/wave10_separation/receipts")
MARGIN=Path("outputs/wave10_margin/publicFinal")
VETO=Path("outputs/wave10_veto/publicFinal")
TOTAL=192


def version():
    digest=registry.parent.digest
    require(digest(DOC)==PROTOCOL,"Incorrect distance protocol")
    files=(Path(__file__),Path(sep.__file__),Path(parent.__file__), Path(margin.__file__),
           Path(margin.source.__file__),Path(margin.spectral.__file__),ROOT/"scripts/replay_wave10_crossing.py")
    return ident({p.name:digest(p) for p in files})


def assignments(folder, veto):
    lock=parent.read(registry.PIN)
    groups=parent.plan(lock)
    proof=parent.veto.certificate(veto)
    registry.parent.validate(proof)
    doc=parent.read(folder/"manifest.json")
    require(proof["publication"]==parent.read(registry.parent.PIN) and doc["parent_certificate"]==ident(proof)
            and doc["jobs"]==TOTAL and doc["lock"]==lock and set(doc["shards"])==set(groups),
            "Incomplete parent studies")
    jobs,seen={},set()
    for tag,cfgs in groups.items():
        h=hashlib.sha256()
        with gzip.open(folder/(tag+".jsonl.gz"),"rb") as f:
            for c,line in zip(cfgs,f,strict=True):
                h.update(line)
                row=parent.check.parse(line)
                parent.metadata(row,c,lock,proof["banks"][parent.veto.bkey(c)])
                name=c["experiment_id"]
                require(c==row["configuration"] and name not in jobs and row["trace_sha256"] not in seen,
                        "Changed schedule")
                jobs[name]=row
                seen.add(row["trace_sha256"])
        require(doc["shards"][tag]==dict(jobs=32,sha256=h.hexdigest()),"Parent shard mismatch")
    require(len(jobs)==TOTAL,"Missing assignment")
    return [jobs[c["experiment_id"]] for c in registry.tasks()]


def inputs(study, row):
    c=row["configuration"]
    folder=study/"jobs"/c["experiment_id"]
    require(not (folder/"active").exists() and parent.read(folder/"config.json")==c,"Open parent job")
    path=folder/Path(row["artifact_path"]).name/"trace.pt"
    require(sha(path)==row["trace_sha256"],"Parent trace changed")
    trace=load(path)
    require(set(trace)==parent.TRACE,"Missing parent field")
    audit=margin.audit(trace)
    require(audit=={k:row["metrics"][k] for k in audit},"Parent actions or costs changed")
    bank,info=margin.source.inputs(c["env"],c["ds"],c["evaluation"])
    bank=margin.subset(bank)
    require(info["input_id"]==row["metrics"]["parent_id"] and
            ident(hashes(bank))==row["metrics"]["input_id"],"Input fingerprint mismatch")
    return bank,trace


def binding(row,source,hardware):
    c=row["configuration"]
    return dict(protocol=PROTOCOL, source=source, task=c["experiment_id"], configuration=ident(c),
                parent=row["trace_sha256"], trace=row["metrics"]["trace"], inputs=row["metrics"]["input_id"],
                hardware=hardware)


def receipt(row, folder, source, hardware):
    r=parent.read(folder/"receipt.json")
    require(r["binding"]==binding(row,source,hardware) and r["seconds"]>0
            and r["result"]==sha(folder/"distance.npz") and r["method"] in ("expanded","paired")
            and r["checks"]==25*margin.N*margin.H,"Incomplete separation replay")
    if r["method"]=="expanded":
        require((folder/"compact_failure.json").is_file(),"Missing earlier attempt")
    return r


def one(row, study, work, device, source):
    c=row["configuration"]
    dest=work/c["experiment_id"]
    hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu"
    if (dest/"receipt.json").exists():
        receipt(row,dest,source,hardware)
        return
    dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    bank,trace=inputs(study,row)
    def replay(expanded):
        return sep.replay(bank,trace,c["env"],c["scheme"],device,expanded)
    expanded=(dest/"compact_failure.json").exists()
    if not expanded:
        try:
            data=replay(False)
        except sep.ReplayMismatch as err:
            print("Retry with all original candidates",str(err),flush=True)
            atomic(dest/"compact_failure.json",dict(error=str(err),elapsed=time.monotonic()-start))
            expanded=True
    if expanded:
        data=replay(True)
    save_npz(dest/"distance.npz",**{k:v.numpy() for k,v in data.items()})
    atomic(dest/"receipt.json",dict(binding=binding(row,source,hardware), seconds=time.monotonic()-start,
           method="expanded" if expanded else "paired", checks=25*margin.N*margin.H,
           result=sha(dest/"distance.npz"), pid=os.getpid(), version=os.environ.get("WAVE10_COMMIT",""),
           card=os.environ.get("HIP_VISIBLE_DEVICES",""), pytorch=str(torch.__version__)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents",type=Path,default=MARGIN)
    p.add_argument("--veto",type=Path,default=VETO)
    p.add_argument("--study",type=Path,default=margin.STUDY)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--tasks",type=int,nargs="+")
    p.add_argument("--shard",type=int,nargs=2,default=(0,1))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    opts=p.parse_args()
    torch.set_num_threads(1)
    index,total=opts.shard
    require(0<=index<total<=TOTAL,"Invalid shard")
    if opts.tasks is not None:
        require(len(set(opts.tasks))==len(opts.tasks) and min(opts.tasks)>=0 and max(opts.tasks)<TOTAL,
                "Invalid task IDs")
    if opts.device=="cuda":
        require(torch.cuda.device_count()==1,"Expected one visible card")
    source=version()
    jobs=assignments(opts.parents,opts.veto)
    for i,r in enumerate(jobs):
        if not (i in opts.tasks if opts.tasks is not None else assigned(i,index,total)):
            continue
        start=time.monotonic()
        print("start",i,r["configuration"]["experiment_id"],flush=True)
        one(r,opts.study,opts.work,opts.device,source)
        print("complete",i,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    main()
