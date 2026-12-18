"""Verify the six integration conditions at fixed controller/episode identities.

On the simulation node read all five extra trajectories per historical run.
The sixth history is already in the public E4 and growth ledgers. The
portable release contains lossless float32 costs at every decision period,
a signed dyadic level and the source and controller identities.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_substeps as run
from scripts.audit_wave10_enstrophy import encode,decode
from scripts.export_wave10_phase import open_gzip,raw,read,require,same_tensor
from scripts.export_wave10_poles import record,validate
from pde_wm import wave10_substeps as study,wave10_enstrophy as law
from pde_wm.wave10.bank import energy,effort,case
from pde_wm.wave10.common import ROOT as HIST,ident,load,sha,tensor_id
from pde_wm.wave10.public_arrays import pack,unpack
from pde_wm.wave10.telemetry import summarize

DEST=ROOT/"results/wave10_archive/substeps"
ORIGINAL=("c35b2e59a4ce2237c8a27bb2f272a851c0db4ddb",
          "dc61c68d0d2f6923f724ae751e880338ca5bcec44053ba907db5391a3d0a047d")
FACTORIAL=("6fb81adfe267b117ef581fd1eab7a08f97a61072",
           "aaa2e98bc2b43e0c5449506ca480cd0f492d78ce78171d11621e64cb949d03e9")
PHASES=("zero","zero_precision","control","control_precision")
LEVELS=(1,2,4,8,16,32,64)


def trials(zero_only=False):
    for phase in PHASES:
        if not zero_only or phase.startswith("zero"):
            yield from run.tasks(phase)


def origin(c):
    return FACTORIAL if c["phase"].endswith("_precision") else ORIGINAL


def factors(values,hit):
    x=np.asarray(values)
    flags=np.asarray(hit,bool)
    require(x.shape==flags.shape==(32,500) and np.isin(x,LEVELS).all(),"Wrong timestep levels")
    # The bit flag is retained even if a nonfinite field makes a level unavailable.
    data=x.astype(np.uint8)+128*flags.astype(np.uint8)
    return base64.b64encode(data.tobytes()).decode()


def levels(payload,m):
    data=np.frombuffer(base64.b64decode(payload,validate=True),np.uint8).reshape(32,500)
    history=(data%128).astype(np.int64)
    clipped=data>=128
    require(np.isin(history,LEVELS).all() and m["factor_hash"]==tensor_id(torch.from_numpy(history)),
            "Time level digest differs")
    require(m["limit_steps"]==clipped.sum(1).tolist() and m["max_factor"]==history.max(1).tolist() and
            m["steps"]==(history.sum(1)*m["nominal_substeps"]).tolist() and
            m["histogram"]=={str(k):int((history==k).sum()) for k in LEVELS},"Incorrect effort or cap record")
    if m["rule"]=="fixed64":
        require((history==1).all() and not clipped.any(),"Unexpected refinement in a fixed treatment")
    return history,clipped


def audit_one(task):
    torch.set_num_threads(1)
    root,c=task
    r,d=record(root/"jobs"/c["experiment_id"],c,origin(c))
    m=r["metrics"]
    hist=read(HIST/"jobs"/c["source"]/"status.json")
    bank=case(c["env"],42,c["schedule"],"e4",1)
    p=load(d/"trace.pt")
    t=p["trace"]
    a=t["action"]
    y=t["field"]
    b=hist["metrics"]
    require(hist["status"]=="complete" and m["source"]==c["source"] and
            m["reference_action"]==b["action_sha256"] and m["checkpoint"]==b.get("checkpoint_state") and
            m["input_id"]==b["input_id"]==bank["input_id"]==p["inputs"] and
            b["pair_id"]==bank["pair_id"] and m["action_sha256"]==tensor_id(a),"Incorrect historical parent")
    require(a.shape==(32,500,8) and y.shape==(32,500) and
            same_tensor(t["effort"],effort(a.reshape(-1,8)).view(32,500)) and
            same_tensor(t["cost"],y+t["effort"]),"Incorrect actuator charge")
    x0=energy(bank["initial"])
    require(same_tensor(t["state_energy"],torch.cat((x0[:,None],y[:,:-1]),dim=1)),
            "Incorrect pre-action field timestamps")
    zero=load(root/"zero"/f"{c['env']}_{c['schedule']}_{c['rule']}.pt")
    require(tensor_id(zero["field"])==m["zero"]==zero["zero"] and zero["input_id"]==m["input_id"] and
            zero["rule"]==c["rule"],"Incorrect untreated reference")
    if c["method"]=="zero":
        require(not a.count_nonzero() and same_tensor(y,zero["field"]),"Nonzero untreated policy")
    bank["zero"]=zero["field"]
    bank["pair_id"]=ident(dict(parent=b["pair_id"],zero=m["zero"],rule=c["rule"],precision=m["precision"]))
    require(p["pair_id"]==m["pair_id"]==bank["pair_id"],"Invalid solver pairing")
    baseline=summarize(t,bank)
    baseline["nominal_dt"]=baseline.pop("pde_dt")
    baseline["nominal_substeps"]=baseline.pop("pde_substeps")
    require(all(m[k]==v for k,v in baseline.items()),"Changed telemetry")
    costs=t["cost"]
    running=torch.zeros(32)
    for j in range(500):
        running+=costs[:,j]
        require(same_tensor(running,t["cumulative"][:,j]),"Charge accounting mismatch")
    r.update(trace_sha256=sha(d/"trace.pt"),dataset_seed=c["ds"],training_seed=c["seed"],
             evaluation_seed=m["evaluation_seed"],hypothesis=c["hypothesis"],environment=c["env"],
             checkpoint=hist.get("metrics",{}).get("checkpoint"),parent=b["pair_id"],
             field=encode(torch.cat((x0[:,None],y),1).numpy()),
             effort=encode(torch.cat((x0[:,None]*0.,t["effort"]),1).numpy()),
             factors=factors(t["refinement"],t["ceiling"]))
    return raw(pack(r))


def confirm(r,c):
    validate(c,r,origin(c))
    for other in r["earlier_attempts"]:
        validate(c,other,origin(c))
        require(other["status"]=="failed" and other["failure_reason"],"Invalid prior attempt")
    m=r["metrics"]
    require(r["status"]=="complete" and r["exit_code"]==0 and m["source"]==c["source"] and
            m["rule"]==c["rule"] and (m["n"],m["horizon"],m["evaluation_seed"])==(32,500,9600) and
            m["precision"]==("fp32" if c["rule"].endswith("32") else "fp64_to_fp32") and
            m["margin"]==study.LocalClock(c["rule"]).margin and
            m["nominal_dt"]*m["nominal_substeps"]==m["period"] and
            m["pair_id"]==ident(dict(parent=r["parent"],zero=m["zero"],rule=c["rule"],precision=m["precision"])),
            "Unrecognized solver condition")
    history,hit=levels(r["factors"],m)
    y,e=decode(r["field"]),decode(r["effort"])
    require((e[:,0]==0).all() and not (e<0).any(),"Negative charge")
    energy_check=law.check(y[:,1:],y[:,0],m["bound"])
    require(energy_check["first"].tolist()==m["first_excess"] and
            energy_check["checked"].tolist()==m["finite_steps"],"Excess event mismatch")
    with np.errstate(over="ignore",invalid="ignore"):
        cost=(y[:,1:]+e[:,1:]).cumsum(axis=1,dtype=np.float32)
    for h,v in m["by_horizon"].items():
        a=cost[:,int(h)-1]
        require(np.array_equal(np.where(np.isfinite(a),a,np.nan),np.asarray(v["raw_cost"],float),equal_nan=True),
                "Inconsistent public costs")
    if c["method"]=="zero":
        require(not np.count_nonzero(e) and tensor_id(torch.from_numpy(y[:,1:]))==m["zero"],"Changed zero")
    return y,history,hit


def records(out,zero_only=False):
    doc=read(out/"manifest.json")
    registry=list(trials(zero_only))
    require(doc["jobs"]==len(registry)==(20 if zero_only else 180) and doc["zero_only"]==zero_only,
            "Incomplete time sensitivity")
    h=hashlib.sha256()
    with gzip.open(out/"records.jsonl.gz","rb") as f:
        for c,line in zip(registry,f,strict=True):
            h.update(line)
            row=unpack(json.loads(line))
            fields,substeps,hit=confirm(row,c)
            yield row,fields,substeps,hit
    require(h.hexdigest()==doc["sha256"],"Altered integration records")


def export(root,out,workers,zero_only):
    keys=list(trials(zero_only))
    out.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256()
    with ProcessPoolExecutor(max_workers=workers) as pool,open_gzip(out/"records.jsonl.gz") as f:
        for i,b in enumerate(pool.map(audit_one,[(root,c) for c in keys])):
            h.update(b)
            f.write(b)
            if (i+1)%10==0:
                print(i+1,flush=True)
    run.runner.dump(out/"manifest.json",dict(jobs=len(keys),zero_only=zero_only,sha256=h.hexdigest(),
                                            paths=len(keys)*32,periods=len(keys)*32*500))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.STUDY)
    parser.add_argument("--out",type=Path,default=DEST)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--zero-only",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if not args.verify:
        export(args.root,args.out,args.workers,args.zero_only)
    print("Verified",sum(1 for _ in records(args.out,args.zero_only)))
