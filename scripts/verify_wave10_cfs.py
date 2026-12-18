#!/usr/bin/env python3
"""Recheck file contents when CFS changes mtime after private tensor mappings.

Keep every prior certificate. Only the timestamp field may be renewed. This
administrative wrapper never modifies a dataset, protocol, worker, or score.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def validate_payload(path,stamp,info):
    n,t,expected=stamp
    if digest(info)!=expected or info["path"]!=path.as_posix() or path.stat().st_size!=n:
        raise ValueError("Changed file, byte length or attestation")
    if sha(path)!=info["actual_sha256"]:
        raise ValueError("Reserved payload bytes differ from the generated data")
    status=path.stat()
    if status.st_size!=n:
        raise ValueError("Inconsistent file size")
    return [n,status.st_mtime_ns,expected]


def certify(prefix,pins,log_root):
    import fcntl
    from pde_wm.wave10 import internal_study as reg
    from pde_wm.wave10.common import base,dataset,ROOT
    from scripts.run_wave10_orchestrator import source
    folder=ROOT/"certificates"
    with (folder/(prefix+".certification.lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=folder/(prefix+".json")
        before=target.read_bytes()
        previous=json.loads(before)
        if (not reg.sealed() or reg.LOCK!=previous["registration"] or reg.LOCK!=pins["protocol_sha256"]
                or source()!=previous["source"] or any(pins[k]!=v for k,v in source().items())
                or reg.config_digest()!=pins["config_sha256"]):
            raise ValueError("Unexpected code or registration")
        tasks={dataset(c["env"],c["ds"]).as_posix():c for c in reg.recipes(prefix+"_generate")}
        if set(tasks)!=set(previous["files"]):
            raise ValueError("Unexpected input list")
        def verify(path):
            c=tasks[path]
            info=json.loads((base(c["env"],c["ds"])/"generated.json").read_text())
            status=json.loads((ROOT/"jobs"/c["experiment_id"]/"status.json").read_text())
            if (status["status"]!="complete" or status["configuration"]!=c or status["metrics"]!=info
                    or any(status[k]!=v for k,v in previous["source"].items())):
                raise ValueError("Unregistered generator")
            new=validate_payload(Path(path),previous["files"][path],info)
            return path,new,info["actual_sha256"]
        with ThreadPoolExecutor(max_workers=6) as pool:
            checks=list(pool.map(verify,sorted(tasks)))
        files={f:g for f,g,h in checks}
        changed={f:[previous["files"][f][1],g[1]] for f,g,h in checks if g!=previous["files"][f]}
        after={**previous,"files":files}
        directory=log_root/(prefix+"_"+str(time.time_ns()))
        directory.mkdir(parents=True)
        (directory/"before.json").write_bytes(before)
        log=dict(time_utc=dt.datetime.now(dt.timezone.utc).isoformat(),series=prefix,
                 before=digest(previous),after=digest(after),mtime_ns=changed,
                 payloads={f:h for f,g,h in checks},pins=pins,checker=sha(Path(__file__)))
        (directory/"audit.json").write_text(json.dumps(log,indent=2)+"\n")
        if target.read_bytes()!=before:
            raise ValueError("Concurrent change to CFS certificate")
        if changed:
            tmp=target.with_name(f".{prefix}-{os.getpid()}.new")
            with tmp.open("x") as out:
                json.dump(after,out,indent=2)
                out.write("\n")
            os.replace(tmp,target)
        print(prefix,len(files),"payload digests matched,",len(changed),"timestamp differences",directory,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-dir",type=Path,required=True)
    ap.add_argument("--pins",type=Path,required=True)
    ap.add_argument("--phase",nargs="+",required=True)
    ap.add_argument("--log-root",type=Path,default=Path("outputs/wave10/cfs_audit"))
    ap.add_argument("--check-only",action="store_true")
    args,options=ap.parse_known_args()
    src=args.source_dir.resolve()
    sys.path.insert(0,str(src))
    from pde_wm.wave10 import internal_study as reg
    pins=json.loads(args.pins.read_text())
    for phase in args.phase:
        if phase not in reg.ALL_PHASES or phase.endswith(("_prepare","_generate")):
            raise ValueError("Use only after the original generation and preparation gates")
        certify(phase.split("_")[0],pins,args.log_root)
        if not args.check_only:
            cmd=[sys.executable,"-u",str(src/"scripts"/"run_wave10_orchestrator.py"),"--phase",phase,*options]
            subprocess.run(cmd,check=True)


if __name__=="__main__":
    main()
