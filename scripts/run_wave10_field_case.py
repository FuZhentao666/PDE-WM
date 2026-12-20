"""Numerical replication at a selected start. All run records stay separate from the parent study."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import field_trial as solver
from scripts.wave10_review_storage import write_arrays
from paper.wave10.review.field_trial import need

HOME=Path("outputs/wave10_field_case")
IDENTITY="d215914f3ec0d35125c547483328252484fbd4637a64b88f57c593a7e67b1413"
SOURCES=("docs/WAVE10_FIELD_CASE_PROTOCOL.md","paper/wave10/review/field_trial.py",
         "scripts/run_wave10_field_case.py","pde_wm/wave10_veto.py","pde_wm/wave10_galerkin.py")
SLOT=15


def jobs():
    for device,table in (("cuda",range(8)),("cpu",solver.CPU)):
        for j in table:
            n,k,steps=solver.GRIDS[j]
            yield dict(experiment_id=f"field_{device}_{j}",environment="turb",device=device,grid_id=j,
                       grid=n,cutoff=k,substeps=steps,starts=[SLOT] if device=="cpu" else list(range(16)),
                       dataset_seed=211621411,evaluation_seed=221625919,training_seed=None,checkpoint=None,
                       hypothesis="Do four individually improving charges still allow a long loss under refinement?",
                       periods=500,proposal="field",preview=4,action_fractions=[0,.25,.5,.75,1.])


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    tmp=path.with_name(path.name+".new")
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,indent=2)+"\n",encoding="ascii",newline="\n")
    os.replace(tmp,path)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity():
    return {name:sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for name in SOURCES}


def commit():
    token=os.environ.get("WAVE10_COMMIT")
    if not token:
        token=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    need(re.fullmatch("[0-9a-f]{40}",token),"Missing source revision")
    return token


def prepare(folder):
    from pde_wm.wave10_veto import inputs
    from pde_wm.wave10.common import ident
    import torch
    torch.set_num_threads(1)
    bank,base=inputs("turb",211621411,221625919,n=16)
    need(base["input_id"]==IDENTITY and ident(base["inputs"])==IDENTITY,"Different source bank")
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"fields.npz"
    if not path.exists():
        write_arrays(path,{k:bank[k].numpy() for k in solver.DATA})
    solver.inputs(path)
    plan=dict(git_commit=commit(),source=identity(),jobs=list(jobs()),input_id=IDENTITY,
              input_file=digest(path),selected=SLOT)
    if (folder/"plan.json").exists():
        need(plan==read(folder/"plan.json"),"Frozen plan changed")
    else:
        save(folder/"plan.json",plan)
    print("Checked field bank and ten assignments",flush=True)


def bound(folder):
    plan=read(folder/"plan.json")
    need(plan==dict(git_commit=commit(),source=identity(),jobs=list(jobs()),input_id=IDENTITY,
                    input_file=digest(folder/"fields.npz"),selected=SLOT),"Changed plan, inputs or code")
    return plan


def worker(folder,name,attempt,short):
    import numpy
    plan=bound(folder)
    job=next(c for c in plan["jobs"] if c["experiment_id"]==name)
    data=solver.inputs(folder/"fields.npz")
    g,k,s=(job[v] for v in ("grid","cutoff","substeps"))
    versions=dict(python=platform.python_version(),numpy=numpy.__version__)
    if job["device"]=="cuda":
        import torch
        need(torch.cuda.device_count()==1,"Expected a single accelerator")
        versions.update(torch=str(torch.__version__),hardware=torch.cuda.get_device_name(0))
        engine=solver.Flux(g,k)
    else:
        import scipy
        versions.update(scipy=scipy.__version__,hardware=platform.machine())
        engine=solver.Gradient(g,k)
    begin=time.monotonic()
    arrays=solver.simulate(data,engine,s,job["starts"],6 if short else 500,solver.announce)
    seconds=time.monotonic()-begin
    path=attempt/"trace.npz"
    write_arrays(path,arrays)
    save(attempt/"receipt.json",dict(job=job,smoke=short,git_commit=plan["git_commit"],versions=versions,
                                    seconds=seconds,sha256=digest(path),pid=os.getpid()))


def assigned_environment(card):
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    for key in ("HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES"):
        env.pop(key,None)
    if card is None:
        env.update(HIP_VISIBLE_DEVICES="-1",ROCR_VISIBLE_DEVICES="-1",CUDA_VISIBLE_DEVICES="")
    else:
        env["HIP_VISIBLE_DEVICES"]=str(card)
    return env


def run(folder,job,card,short=False):
    name=job["experiment_id"]
    base=folder/("smoke" if short else "jobs")/name
    base.mkdir(exist_ok=True,parents=True)
    active=base/"running"
    with active.open("x") as f:
        f.write(f"{os.getpid()} {socket.gethostname()}\n")
    try:
        status=base/"status.json"
        if status.exists() and read(status)["status"]=="complete":
            ready=read(status)
            need(ready["configuration"]==job and
                 digest(base/ready["attempt"]/"trace.npz")==ready["sha256"],"Completed artifact changed")
            return True
        previous=sorted(base.glob("attempt_*"))
        attempt=base/f"attempt_{len(previous):03d}"
        attempt.mkdir()
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--root",str(folder),"--worker",name,
             "--attempt",str(attempt)]
        if short:
            cmd.append("--smoke")
        with (attempt/"run.log").open("xb") as stream:
            child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=assigned_environment(card))
            row=dict(configuration=job,started=stamp(),command=cmd,pid=child.pid,node=socket.gethostname(),
                     card=card,git_commit=commit(),status="running",attempt=attempt.name,smoke=short)
            save(attempt/"status.json",row)
            save(status,row)
            print("Started",name,child.pid,flush=True)
            rc=child.wait()
        row.update(ended=stamp(),exit_code=rc,status="failed" if rc else "complete",
                   failure_reason=f"exit {rc}" if rc else None)
        if not rc:
            result=read(attempt/"receipt.json")
            need(result["job"]==job and result["smoke"]==short and result["pid"]==child.pid
                 and result["sha256"]==digest(attempt/"trace.npz"),"Worker record changed")
            row.update(sha256=result["sha256"],runtime=result["seconds"])
        save(attempt/"status.json",row)
        save(status,row)
        print(name,row["status"],flush=True)
        return rc==0
    finally:
        active.unlink()


def dispatch(folder,cards,short):
    plan=bound(folder)
    need(len(set(cards))==len(cards) and len(cards)>0 and min(cards)>=0,"Specify distinct available devices")
    if not short:
        for j in plan["jobs"]:
            base=folder/"smoke"/j["experiment_id"]
            row=read(base/"status.json")
            need(row["status"]=="complete" and row["configuration"]==j and row["smoke"]
                 and row["sha256"]==digest(base/row["attempt"]/"trace.npz"),"Check engineering jobs")
    groups=[[j for j in plan["jobs"] if j["device"]=="cuda" and j["grid_id"]%len(cards)==i]
            for i in range(len(cards))]
    def group(tasks,card):
        passed=[run(folder,job,card,short) for job in tasks]
        return all(passed)
    with ThreadPoolExecutor(max_workers=len(cards)+2) as executor:
        futures=[executor.submit(group,t,c) for t,c in zip(groups,cards)]
        futures.extend(executor.submit(group,[j],None) for j in plan["jobs"] if j["device"]=="cpu")
        ok=[worker.result() for worker in futures]
        need(all(ok),"One or more attempts failed")
    print("All assignments complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HOME)
    parser.add_argument("--cards",type=int,nargs="+")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--worker",help=argparse.SUPPRESS)
    parser.add_argument("--attempt",type=Path,help=argparse.SUPPRESS)
    opts=parser.parse_args()
    if opts.worker:
        worker(opts.root,opts.worker,opts.attempt,opts.smoke)
    else:
        if opts.prepare:
            prepare(opts.root)
        if opts.cards:
            dispatch(opts.root,opts.cards,opts.smoke)
        elif not opts.prepare:
            parser.error("Specify --prepare or --cards")


if __name__=="__main__":
    main()
