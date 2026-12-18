#!/usr/bin/env python3
"""Lossless public records and a check against on-disk auxiliary-study traces."""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_alignment as align,run_wave10_decoder as decoder,run_wave10_parity as parity
from pde_wm.wave10.public_arrays import pack,unpack

PLANNING=ROOT/"results/wave10_archive/planning"
DEST=ROOT/"results/wave10_archive/phase"
ORIGINS={
    "alignment":("8841e4e843ec4126927df8a4bb9ab2971586ddc7","75945dac35e8bca4cd174e6a30bb5d94ba811dc3fde0df5e3c621f92492a77b6"),
    "decoder":("c8ccbe4adec99807a623c84b6441640dd30f523e","0040285c974182e58ea44849e342668ad6df7066bcbf58698482bf989fdc2d83"),
    "parity":("c1e89172c233db91ec9b04a91746d03d25005658","86e911c26685b76b607b93d945f3c585e42de220d73136d05818549a54caf922"),
    "moments":("62933f574549c454add74c528e3819128b4f2ecf","848829a0cbfcfd3031c21bbabbdc0dc60c395b7789c1fa420afca7c051866d55"),
}
SUB={"alignment":"jobs","decoder":"probes","moments":"geometry","parity":"geometry"}


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def raw(obj):
    return (json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n").encode()


def registry(final):
    jobs=[]
    for mode in ("pilot","development"):
        jobs.extend(align.recipe(mode))
    for r in (2,4):
        jobs.extend(decoder.recipe(r))
    for k in ("parity","moments"):
        jobs.extend(parity.recipe("development",k))
        if final:
            jobs.extend(parity.recipe("independent",k))
    require(len({c["experiment_id"] for c in jobs})==len(jobs)==(236 if final else 44),"Incorrect allocation")
    return jobs


def check_config(c,r,pins):
    if c.get("split")=="independent":
        require(pins is not None and c["preregistration"]==pins["protocol_sha256"],"Wrong registration")
        want=pins["git_commit"],pins["source_sha256"]
    else:
        want=ORIGINS[c["kind"]]
    require(r["configuration"]==c and r["experiment_id"]==c["experiment_id"],"Configuration mismatch")
    require((r["git_commit"],r["source_sha256"])==want,"Unexpected simulation revision")
    require(r["device"]==c["device"] and (r["card"] is not None)==(r["device"]=="cuda"),"Incorrect device")
    require(r["pid"]>0 and r["node"] and r["launch"] and r["runtime"]>0,"Incomplete resource evidence")


def same_tensor(x,y):
    import torch
    return x.shape==y.shape and bool(torch.all((x==y)|(x.isnan()&y.isnan())))


def check_trace(c,m,path):
    """Rebuild every path cost and diagnostic, including nonfinite observations."""
    import torch
    from pde_wm.wave10.common import tensor_id,ident,sha
    from pde_wm.wave10.telemetry import signed_first,summarize
    src=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    trace=src["trace"]
    n,h=c["n"],c["horizon"]
    names=src["labels"]
    require(list(m["rows"])==names and len(names)==len(set(names)) and names[0]=="zero","Wrong arm labels")
    require(src.get("inputs",src.get("paths"))==m["inputs"],"Incorrect trace inputs")
    require(all(list(t.shape[:2])==[n*len(names),h] for t in trace.values()),"Short trace")
    reference=trace["field"][:n]
    common=m["common"]
    require(tensor_id(reference)==common["zero"] and ident(m["inputs"])==common["input_id"],
            "Bank digest disagrees")
    bank=dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),eval_seed=m["evaluation_seed"],
              offset=0,zero=reference)
    def slice_of(tag,field):
        j=names.index(tag)
        return trace[field][n*j:n*(j+1)]
    require(not torch.count_nonzero(slice_of("zero","action")),"Nonzero untreated action")
    for name in names:
        rec=m["rows"][name]
        arm={k:slice_of(name,k) for k in trace}
        require(tensor_id(arm["action"])==rec["action_sha256"],"Control digest mismatch")
        require(signed_first(arm["readout_flag"]).tolist()==rec["first_readout"],"First readout alarm differs")
        # Energy and charge are device-computed. Regeneration uses the exact
        # stored per-step values and the actual order of accumulation.
        require(same_tensor(arm["cost"],arm["field"]+arm["effort"]),"Stage cost differs")
        distinct=summarize(arm,bank)
        require(all(v==rec[k] for k,v in distinct.items()),f"Trace telemetry differs for {name}")
        for t,summary in distinct["by_horizon"].items():
            v=torch.zeros(n)
            for step in arm["cost"][:,:int(t)].unbind(1):
                v+=step
            require(same_tensor(v,arm["cumulative"][:,int(t)-1]),"Charge does not telescope")
    proof=dict(rows=n*len(names),horizon=h,checked_horizons=[20,50,100,200,500],trace_bytes=path.stat().st_size,
               trace_sha256=sha(path))
    if c["kind"]=="parity":
        tag=f"g{c['jet']}"
        for key,factor in (("action",-1.),("effort",1.)):
            require(same_tensor(factor*slice_of(tag,key),slice_of("reverse",key)),"Unequal sign replay")
        require(tensor_id(-slice_of(tag,"action"))==m["replay"]["negated_source"]
                and tensor_id(slice_of(tag,"effort"))==m["replay"]["exact_effort"],"Wrong replay receipt")
        proof["verified_reverse_steps"]=n*h
    if c["kind"]=="moments":
        # Compare in NumPy, independently of the online PyTorch assertion.
        import numpy as np
        u,v=(slice_of("yoke_"+k,"effort").numpy() for k in ("nominal","supervised"))
        keep=np.isfinite(u)&np.isfinite(v)
        with np.errstate(invalid="ignore"):
            excess=np.abs(u-v)-(np.float32(5.e-9)+np.float32(2.e-6)*np.abs(v))
            w=np.where(keep,excess,-np.inf).max(1)
        require(np.all(w<=0.),"Unequal yoked path expense")
        worst=[float(x) if np.isfinite(x) else None for x in w]
        tally=(~keep).sum(1).tolist()
        r=m["yoke"]
        require(int((~keep).sum())==r["unevaluable"] and u.size==r["pairs"],"Effort denominator differs")
        if c["split"]=="independent":
            require(r["max_excess_by_start"]==worst and r["unevaluable_by_start"]==tally,
                    "Unevaluable pairs or tolerance margins differ")
        proof.update(verified_yoke_steps=int(keep.sum()),unevaluable_by_start=tally,max_excess_by_start=worst)
    return proof


def one(arg):
    import torch
    torch.set_num_threads(1)
    root,c,pins=arg
    folder=root/SUB[c["kind"]]/c["experiment_id"]
    r=read(folder/"status.json")
    check_config(c,r,pins)
    require(r["status"]=="complete" and r["exit_code"]==0 and r["failure_reason"] is None,"Unfinished")
    require(read(folder/"config.json")==c and not (folder/"active").exists(),"Live or substituted task")
    attempt=folder/Path(r["artifact_path"]).name
    require(read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],"Run record changed")
    prior=[]
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            old=read(p/"run.json")
            check_config(c,old,pins)
            require(old["status"]=="failed" and old["failure_reason"],"Unknown superseded trial")
            prior.append(old)
    m=r["metrics"]
    r["trace_validation"]=check_trace(c,m,attempt/"trace.pt")
    r.update(earlier_attempts=prior,hypothesis=c["hypothesis"],dataset_seed=c["ds"],
             calibration_dataset=42,training_seed=42,evaluation_seed=m["evaluation_seed"],environment=c["env"],
             checkpoint=m["source"].get("state_id") or m["source"]["frozen_id"])
    return raw(pack(r))


def open_gzip(p):
    return gzip.GzipFile(filename=str(p),mode="wb",compresslevel=6,mtime=0)


def shard(c):
    suffix=""
    if c.get("split")=="independent":
        from pde_wm.wave10_phase import BLOCKS
        suffix="_"+str(BLOCKS.index(c["ds"])//8)
    return f"records/{c['kind']}_{c.get('split','development')}_{c['env']}{suffix}.jsonl.gz"


def verify(root,expect_final=True):
    """Iterate each record once and verify the decompressed JSON-lines hashes."""
    manifest=read(root/"manifest.json")
    final=manifest["status"]=="complete"
    require(final or not expect_final,"Earlier development archive")
    seen=set()
    plans={c["experiment_id"]:c for c in registry(final)}
    for name,meta in manifest["files"].items():
        h=hashlib.sha256()
        count=0
        require(Path(name).parent==Path("records") and Path(name).suffix==".gz","Unsafe evidence path")
        with gzip.open(root/name,"rb") as f:
            for line in f:
                h.update(line)
                r=unpack(json.loads(line))
                key=r["experiment_id"]
                require(key in plans and key not in seen and shard(plans[key])==name,"Duplicated or foreign record")
                seen.add(key)
                count+=1
                check_config(plans[key],r,manifest.get("pins"))
                require(r["status"]=="complete" and r["trace_validation"]["rows"]==
                        r["configuration"]["n"]*len(r["metrics"]["rows"]),"Missing validation")
                for old in r["earlier_attempts"]:
                    check_config(plans[key],old,manifest.get("pins"))
                    require(old["status"]=="failed" and old["failure_reason"],"Attempt history missing")
                yield r
        require(h.hexdigest()==meta["uncompressed_sha256"] and count==meta["records"],"Evidence hash mismatch")
    require(len(seen)==manifest["jobs"]==len(plans),"Missing assignments")


def export(root,out,workers,final,pin_file):
    from collections import defaultdict
    from pde_wm.wave10.common import ident
    import torch
    torch.set_num_threads(1)
    pins=read(pin_file) if final else None
    jobs=registry(final)
    out.mkdir(exist_ok=True,parents=True)
    (out/"records").mkdir(exist_ok=True)
    groups=defaultdict(list)
    for c in jobs:
        folder=root/SUB[c["kind"]]/c["experiment_id"]
        require((folder/"status.json").exists() and not (folder/"active").exists(),"Ledger not closed")
        groups[shard(c)].append(c)
    manifest=dict(status="complete" if final else "development",jobs=len(jobs),pins=pins,files={})
    if final:
        cert=read(root/"preflight.json")
        require(cert["publication"]==pins and cert["sha256"]==ident({k:v for k,v in cert.items() if k!="sha256"}),
                "Missing preflight")
        manifest["input_certificate"]=cert["sha256"]
        with open_gzip(out/"preflight.json.gz") as f:
            f.write(raw(cert))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for name,configs in sorted(groups.items()):
            target=out/name
            tmp=target.with_suffix(".part")
            h=hashlib.sha256()
            with open_gzip(tmp) as f:
                for line in pool.map(one,[(root,c,pins) for c in configs]):
                    f.write(line)
                    h.update(line)
            os.replace(tmp,target)
            manifest["files"][name]=dict(records=len(configs),uncompressed_sha256=h.hexdigest(),bytes=target.stat().st_size)
            print(name,len(configs),target.stat().st_size,flush=True)
    align.runner.dump(out/"manifest.json",manifest)
    require(sum(1 for _ in verify(out,final))==len(jobs),"Read-back failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=align.STUDY)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--pins",type=Path,default=PLANNING/"phase_lock.json")
    choices=p.add_mutually_exclusive_group(required=True)
    choices.add_argument("--development-only",action="store_true")
    choices.add_argument("--final",action="store_true")
    choices.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        print("Verified",sum(1 for _ in verify(args.out)))
        return
    export(args.root,args.out,args.workers,args.final,args.pins)


if __name__=="__main__":
    main()
