"""Isolated, restartable technical checks of earlier training assignments."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def put(path,value):
    temp=path.with_suffix(".partial."+str(time.time_ns()))
    with temp.open("x",encoding="ascii",newline="\n") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def bind(path,value):
    if not path.exists():
        put(path,value)
    require(read(path)==value,"Reused path has another assignment")


def utc():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def lease(root,label):
    root.mkdir(parents=True,exist_ok=True)
    path=root/label
    path.mkdir()
    try:
        yield
    finally:
        path.rmdir()


def configuration(script,other,version,base,plan):
    require(re.fullmatch("[0-9a-f]{40}",version) is not None,"Expected immutable source revision")
    files=[Path(script),Path(__file__),Path(other)]
    sig={p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files}
    return dict(commit=version,base=base,source=digest(sig),design=digest(plan))


def process(driver,args,index,spec,pin,validate,extra=()):
    root=args.out/"jobs"/spec["id"]
    root.mkdir(parents=True,exist_ok=True)
    bind(root/"assignment.json",dict(spec=spec,pin=pin,index=index))
    final=root/"result.json"
    if final.is_file():
        validate(read(final),spec,pin)
        print("reused",index,spec["id"],flush=True)
        return True
    attempt=root/("attempt_"+str(time.time_ns()))
    attempt.mkdir()
    argv=[sys.executable,"-u",str(Path(driver).resolve()),"--frozen",str(args.frozen),
          "--out",str(args.out),"--revision",args.revision,"--index",str(index),"--attempt",str(attempt),*extra]
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
         "NUMEXPR_NUM_THREADS":"1","PYTHONUTF8":"1","PYTHONDONTWRITEBYTECODE":"1"}
    log=attempt/"run.log"
    with log.open("xb") as out:
        p=subprocess.Popen(argv,env=env,stdout=out,stderr=subprocess.STDOUT)
        put(attempt/"pid.json",dict(pid=p.pid,utc=utc(),argv=argv,device=env.get("HIP_VISIBLE_DEVICES")))
        print("started",index,spec["id"],p.pid,flush=True)
        stale=False
        while True:
            try:
                rc=p.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                if not stale and time.time()-log.stat().st_mtime>2400:
                    print("no output for 40 minutes",spec["id"],p.pid,flush=True)
                    stale=True
    put(attempt/"exit.json",dict(code=rc,utc=utc()))
    if rc:
        print("failed",index,spec["id"],rc,flush=True)
        return False
    result=read(attempt/"checked.json")
    validate(result,spec,pin)
    put(final,result)
    print("complete",index,spec["id"],round(result["receipt"]["seconds"],2),flush=True)
    return True


def child(args,plan,pin,run,validate):
    require(0<=args.index<len(plan),"Unbound child")
    job=plan[args.index]
    task=args.out/"jobs"/job["id"]
    require(args.attempt.resolve().parent==task.resolve() and
            read(task/"assignment.json")==dict(spec=job,pin=pin,index=args.index),"Unexpected attempt folder")
    start=time.monotonic()
    stamp=dict(**pin,job=job["id"],parameters=digest(job),started=utc())
    print(json.dumps(stamp),flush=True)
    result=run(job,task,args.attempt)
    stamp.update(seconds=time.monotonic()-start,finished=utc(),metrics=digest(result))
    record=dict(receipt=stamp,data=result)
    validate(record,job,pin)
    put(args.attempt/"checked.json",record)


def checked(record,spec,pin):
    r=record["receipt"]
    require({k:r[k] for k in pin}==pin and r["job"]==spec["id"] and
            r["parameters"]==digest(spec) and r["metrics"]==digest(record["data"]) and r["seconds"]>0,
            "Unbound check")
    return record["data"]


def stage(driver,args,order,plan,pin,validate):
    def submit(i):
        return process(driver,args,i,plan[i],pin,validate)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        done=list(pool.map(submit,order))
    require(len(done)==len(order) and all(done),"Technical jobs incomplete")
    print("Verified",len(done),"assignments",flush=True)


def cli(parser):
    parser.add_argument("--frozen",type=Path,required=True,help="Export of the original implementation")
    parser.add_argument("--revision",required=True,help="Commit containing this driver")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--index",type=int,help="Single child index")
    parser.add_argument("--attempt",type=Path)
    return parser
