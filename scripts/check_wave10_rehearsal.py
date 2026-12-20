"""Link the fixed anonymous CPU reconstruction to block zero of the published Jets study."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import export_wave10_precision as ref
from scripts import check_wave10_refit_inputs as inputs
from scripts.wave10_stream_jobs import require,read,digest,put
from pde_wm.wave10.recipes import job

VERSION="2fe14a218a48d946a949a998bd6c27cf6af71ab7"
FILES={"example.py":"712122a75ddeb08775d127b604d9b378c3fa42f7dcbfc717fdf0ebd8f056f8c5",
       "from_seed.py":"5628b819c0cade569ff7e16a9055e8f2ffd24d0304a440bfcebc2365333a4ebe"}
PROTOCOL=ROOT/"docs/WAVE10_REFIT_REHEARSAL.md"
HOME=ROOT/"results/wave10_archive"
PRIMARY=ref.job.roster("evaluate")[0]
DS,SEED=ref.s.BLOCKS[0]
COMMAND=["-I","-B","from_seed.py","train","--block","0","--inputs","inputs.zip","--out","cpu"]


def key():
    return job("jets_rehearsal","Reconstruct the first assigned panel from the anonymous CPU code",
               env="jets",ds=DS,seed=SEED,evaluation=DS+740000,device="cpu",
               protocol=sha256(PROTOCOL.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
               block=0,n=256,horizon=500,training_shards=8,updates=800,threads=1,
               parent=PRIMARY["experiment_id"],code=FILES)


def schedule():
    c=key()
    return dict(configuration=c,experiment_id=c["experiment_id"],hypothesis=c["hypothesis"],
                dataset_seed=DS,training_seed=SEED,evaluation_seed=DS+740000,environment="jets",
                git_commit=VERSION,device="cpu",arguments=COMMAND)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def launch(base,packet,archive):
    """Run only the two digest-locked programs and give them input certificates, never scores."""
    base.mkdir(parents=True,exist_ok=True)
    prior=[]
    for folder in sorted(base.glob("attempt_*")):
        v=read(folder/"attempt.json")
        require(v["configuration"]==key() and v["status"]=="failed" and v["exit_code"]!=0 and
                v.get("failure_reason"),"Unresolved or previously completed attempt")
        prior.append({k:v[k] for k in ("started","finished","exit_code","failure_reason","pid")})
    folder=base/f"attempt_{len(prior)+1:03d}"
    folder.mkdir()
    with ZipFile(packet) as z:
        for filename,h in FILES.items():
            raw=z.read(filename)
            require(sha256(raw).hexdigest()==h,"Wrong simulation source")
            (folder/filename).write_bytes(raw)
    with ZipFile(archive) as z:
        raw=z.read("refits.json")
    with ZipFile(folder/"inputs.zip","x") as z:
        z.writestr("refits.json",raw)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             HIP_VISIBLE_DEVICES="-1",ROCR_VISIBLE_DEVICES="-1",CUDA_VISIBLE_DEVICES="",PYTHONUNBUFFERED="1")
    record=dict(**schedule(),started=now(),node=os.getenv("WAVE10_NODE","local"),earlier_attempts=prior,
                inputs=digest(json.loads(raw)),failure_reason=None)
    with (folder/"run.log").open("xb") as log:
        process=subprocess.Popen([sys.executable,*COMMAND],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT)
        record.update(pid=process.pid,status="running",exit_code=None)
        put(folder/"started.json",record)
        print(now(),record["experiment_id"],process.pid,flush=True)
        result=process.wait()
    record.update(finished=now(),exit_code=result,status="complete" if result==0 else "failed")
    if result!=0:
        tail=(folder/"run.log").read_text(encoding="utf8",errors="replace").splitlines()
        record["failure_reason"]=tail[-1][:220] if tail else "Abnormal process exit"
    else:
        cpu=folder/"cpu"
        stamp=read(cpu/"receipt.json")
        record.update(runtime=stamp["seconds"],metrics=digest(stamp),checkpoint=stamp["models"],
                      artifact_path="wave10_archive/rehearsal/endpoints.npz")
        put(cpu/"assignment.json",record)
    put(folder/"attempt.json",record)
    print(now(),record["status"],flush=True)
    if result!=0:
        raise SystemExit(result)


def verify_run(root):
    r=read(root/"assignment.json")
    cert=read(root/"receipt.json")
    require(all(r[k]==v for k,v in schedule().items()) and r["pid"]>0 and r["node"] and
            r["exit_code"]==0 and r["status"]=="complete" and r["failure_reason"] is None and
            r["runtime"]==cert["seconds"] and 0<r["runtime"]<math.inf and digest(cert)==r["metrics"]
            and r["checkpoint"]==cert["models"] and r["artifact_path"]=="wave10_archive/rehearsal/endpoints.npz",
            "Unlinked reconstruction metadata")
    require(all(x["failure_reason"] and x["exit_code"]!=0 and x["pid"]>0 for x in r["earlier_attempts"]),
            "Unreported earlier trial")
    require(cert["source"]==FILES and cert["device"]=="cpu" and cert["threads"]==1 and
            (cert["updates"],cert["continuation"],cert["shards"],cert["test_starts"],cert["horizon"])==
            (800,192,8,256,500) and 0<cert["valid_frames"]<=8*256*193 and
            cert["checks"]["total_local"]==4*256*500 and
            set(cert["models"])==set(ref.s.ARMS[1:]) and
            all(ref.checksum(x) for x in [cert["basis_id"],cert["teacher_id"],*cert["models"].values()]),
            "Incorrect CPU budget or identity")
    for k in ("endpoints.npz","identity.json"):
        require(sha256((root/k).read_bytes()).hexdigest()==cert["files"][k],"File digest mismatch")
    identity=read(root/"identity.json")
    require(identity["observed"]==identity["expected"]==cert["matched"],"Changed input checks")
    with np.load(root/"endpoints.npz",allow_pickle=False) as z:
        require(sorted(z.files)==["code","costs","first"],"Wrong CPU array inventory")
        values={k:z[k] for k in z.files}
    ref.validate_arrays(dict(**values,aborted=np.array(0,"u1")),False)
    return r,cert,values


def parent(archive):
    entries=[]
    first=None
    for i,(jobs,arrays) in enumerate(ref.records(archive/"jets_precision")):
        entry=inputs.reference(ref.s.BLOCKS[i][0],*jobs)
        entries.append(entry)
        if i==0:
            require(jobs[1]["experiment_id"]==PRIMARY["experiment_id"],"Changed parent")
            first=arrays
    require(len(entries)==320,"Incomplete reference")
    x=entries[0]
    spec=dict(block=0,dataset=DS,label=SEED,teachers=x["teachers"],train_id=x["fields"]["train_100"],
              input_id=x["input_id"],train_starts=x["starts"]["train_100"]["ordered"],
              test_starts=x["starts"]["test_id"]["ordered"])
    return first,spec,digest(entries)


def summarize(base,local):
    out=[]
    for pos,h in enumerate(ref.s.ENDS):
        a,b=[(np.where(q["first"]<0,501,q["first"]).min(-1)<=h) for q in (base,local)]
        for i,k in enumerate((*ref.s.ARMS,"union")):
            u,v=(m.any(0) if k=="union" else m[i] for m in (a,b))
            row=dict(horizon=h,policy=k,starts=len(u),published=int(u.sum()),cpu=int(v.sum()),
                     added=int((v&~u).sum()),lost=int((u&~v).sum()))
            if k!="union":
                for col,metric in ((0,"cost"),(3,"gain")):
                    x,y=(q["costs"][i,pos,:,col].astype("f8") for q in (base,local))
                    same=(x==y)|(np.isnan(x)&np.isnan(y))
                    row[metric+"_changed"]=int((~same).sum())
                    for field,t in (("published",x),("cpu",y)):
                        row[metric+"_invalid_"+field]=int((~np.isfinite(t)).sum())
                    for field,t in (("published",x),("cpu",y),("delta",y-x)):
                        row[metric+"_"+field]=float(np.mean(t)) if np.isfinite(t).all() else None
            out.append(row)
    return out


def check(archive):
    root=archive/"rehearsal"
    record,cert,values=verify_run(root)
    original,expected,all_inputs=parent(archive)
    require(cert["matched"]==expected and record["inputs"]==all_inputs,"Wrong dataset or training labels")
    return summarize(original,values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch",type=Path)
    p.add_argument("--example",type=Path)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--archive",type=Path,default=HOME)
    args=p.parse_args()
    if args.launch:
        if not (args.example and args.inputs):
            p.error("Specify the two anonymous input archives")
        return launch(args.launch,args.example,args.inputs)
    rows=check(args.archive)
    dest=args.archive/"rehearsal/comparison.csv"
    with dest.open("w",encoding="ascii",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Checked block zero",len(rows),rows[-1])


if __name__=="__main__":
    main()
