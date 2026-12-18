"""Verify command substitution and archive the full-PDE part of the paired replay."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_crossflow as cross
from scripts.export_wave10_phase import require,raw,read,open_gzip
from pde_wm.wave10.public_arrays import pack,unpack

REV = "6f71fa0c31818a5c8385e069b25b840a671249c1"
SHA = "5d853701da345bc0234702c690bd4bf0bff825ed8adb6dac4846938b77b8dca3"
DEST = ROOT/"results/wave10_archive/crossflow"


def registry(final):
    return [c for split in (("development","independent") if final else ("development",))
            for c in cross.recipe(split)]


def check(r,c):
    require(r["configuration"]==c and r["experiment_id"]==c["experiment_id"],"Mismatched replay")
    require(r["git_commit"]==REV and r["source_sha256"]==SHA,"Wrong calculation revision")
    require(r["device"]=="cuda" and r["card"] is not None and r["pid"]>0 and r["runtime"]>0,"Missing device evidence")


def check_header(r,c):
    check(r,c)
    require(r["status"]=="complete" and r["failure_reason"] is None and r["exit_code"]==0,"Incomplete replay")
    for old in r["earlier_attempts"]:
        check(old,c)
        require(old["status"]=="failed" and old["failure_reason"],"Hidden successful attempt")
    m = r["metrics"]
    labels = cross.layout(c)
    wanted = {tag:("g"+tag[4:] if tag.startswith("same") else tag)
              for tag in labels if not tag.startswith("pure")}
    require(list(m["rows"])==labels and m["comparators"]==wanted,"Missing command comparator")
    require(set(m["mismatches"])==set(wanted),"Incomplete comparator audit")
    for counts in m["mismatches"].values():
        require(set(counts)=={"action","field","effort","cost","cumulative","physical_flag"} and
                all(type(v) is int and v>=0 for v in counts.values()),"Invalid mismatch counts")
    validation = r["trace_validation"]
    require(validation["steps"]==len(labels)*c["n"]*c["horizon"] and
            validation["checked_references"]==len(wanted)*c["n"]*c["horizon"],"Truncated trace audit")


def extract(item):
    import torch
    from pde_wm import wave10_parity as parity, wave10_phase as ph
    from pde_wm.wave10.common import ident,tensor_id,sha,hashes,load
    from pde_wm.wave10.load_filter import restore_observer
    from pde_wm.wave10.telemetry import summarize
    torch.set_num_threads(1)
    root,c = item
    folder = root/c["experiment_id"]
    r = read(folder/"status.json")
    check(r,c)
    require(read(folder/"config.json")==c and not (folder/"active").exists(),"Live replay")
    attempt = folder/Path(r["artifact_path"]).name
    require(read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],"Attempt record changed")
    prior = [read(p/"run.json") for p in sorted(folder.glob("attempt_*")) if p!=attempt]
    e,j,n,h = c["env"],c["jet"],c["n"],c["horizon"]
    m = r["metrics"]
    pm,old,digest = cross.load_parent(c)
    require(m["parent_trace"]==digest,"Wrong paired trace")
    file = attempt/"trace.pt"
    obj = load(file)
    labels = cross.layout(c)
    data = obj["trace"]
    require(labels==obj["labels"] and all(list(v.shape[:2])==[n*len(labels),h] for v in data.values()),
            "Wrong time grid")
    zero = data["field"][:n]
    x,fp,noise,seed = ph.inputs(e,c["ds"],n,h,c["split"])
    require(hashes(dict(initial=x,forcing=fp,noise=noise))==m["inputs"]==obj["inputs"]==pm["inputs"] and
            seed==m["evaluation_seed"]==pm["evaluation_seed"],"Input mismatch")
    net,src = restore_observer(e,42,42,"load_filter","forcing","cosine_grid","cpu")
    require(src["state_id"]==c["checkpoint"],"Training mismatch")
    pde,ops,design,arms = parity.operators(e,j,2,"cpu",c["split"]=="development")
    require(design==pm["design"] and old["labels"]==arms,"Different actuator or sensor design")
    a,shared = cross.replay_commands(c,net,fp,noise,pde,ops,old,pm["rows"])
    require(cross.equal(a,data["action"]) and shared==m["comparators"],"Command reconstruction failed")
    require(cross.compare(data,labels,old,shared,n)==m["mismatches"],"Mismatch record changed")
    common = dict(pm["common"],zero=tensor_id(zero))
    require(m["common"]==common and not torch.count_nonzero(a[:n]),"Wrong zero reference")
    require(cross.equal(data["field"]+data["effort"],data["cost"]),"Cost mismatch")
    charge = torch.zeros(len(a))
    for t in range(h):
        charge += data["cost"][:,t]
        require(cross.equal(charge,data["cumulative"][:,t]),"Cumulative cost mismatch")
    bank = dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),eval_seed=seed,
                offset=0,zero=zero)
    for i,tag in enumerate(labels):
        segment = {k:v[i*n:i*n+n] for k,v in data.items()}
        summary = summarize(segment,bank)
        summary.update(action_sha256=tensor_id(segment["action"]),field_sha256=tensor_id(segment["field"]))
        require(summary==m["rows"][tag],"Different replay metrics")
    proof = dict(steps=len(a)*h,checked_references=n*h*len(shared),trace_sha256=sha(file))
    r.update(trace_validation=proof,earlier_attempts=prior,environment=e,hypothesis=c["hypothesis"],
             dataset_seed=c["ds"],training_seed=42,evaluation_seed=seed,checkpoint=c["checkpoint"])
    check_header(r,c)
    return raw(pack(r))


def records(out,final):
    manifest = read(out/"manifest.json")
    planned = registry(final)
    require(manifest["jobs"]==len(planned) and manifest["final"] is final,"Incomplete assignment")
    digest = hashlib.sha256()
    with gzip.open(out/"records.jsonl.gz","rb") as f:
        for line,c in zip(f,planned,strict=True):
            r = unpack(json.loads(line))
            digest.update(line)
            check_header(r,c)
            yield r
    require(digest.hexdigest()==manifest["sha256"],"Altered replay ledger")


def export(root,out,workers,final):
    tasks = registry(final)
    for c in tasks:
        folder = root/c["experiment_id"]
        require((folder/"status.json").is_file() and not (folder/"active").exists(),"Unfinished assignment")
    out.mkdir(exist_ok=False,parents=True)
    digest = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool, open_gzip(out/"records.jsonl.gz") as f:
        for i,line in enumerate(pool.map(extract,((root,c) for c in tasks)),1):
            digest.update(line)
            f.write(line)
            if i%8==0:
                print("Validated",i,flush=True)
    (out/"manifest.json").write_bytes(raw(dict(jobs=len(tasks),sha256=digest.hexdigest(),final=final)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=cross.JOBS)
    parser.add_argument("--out",type=Path,default=DEST)
    parser.add_argument("--development-only",action="store_true")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if not args.verify:
        export(args.root,args.out,args.workers,not args.development_only)
    print("Verified",sum(1 for _ in records(args.out,not args.development_only)))
