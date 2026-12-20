"""Regenerate the additional Jets inputs in isolation, without access to study scores."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(17150033+1103*i for i in range(320))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def regenerate(args):
    import regenerate as g
    import torch
    seed, dest = args
    path = dest/(str(seed)+".json")
    if path.is_file():
        entry = json.loads(path.read_bytes())
        rec, ids = entry["inputs"], entry["starts"]
        need(entry["dataset"]==rec["dataset"]==seed and entry["receipt"]==g.ident(rec) and
             entry["threads"]==1 and entry["device"]=="cpu" and entry["elapsed"]>0 and
             len(ids)==len(set(ids))==1056, "Broken saved draw")
        offset=0
        for key, n in (("train_100",256),("val_id",32),("test_id",256),("test_ood",256),("test_drift",256)):
            need(rec["starts"][key]["ordered"]==g.ident(ids[offset:offset+n]), "Saved start order changed")
            offset+=n
        return ids, entry["receipt"], entry["elapsed"]
    tic = time.monotonic()
    rec, ids = g.simulate(("jets",seed))
    need(len(ids)==len(set(ids))==1056 and len(rec["teachers"])==8, "Incomplete draw")
    info = dict(dataset=seed, elapsed=time.monotonic()-tic, pid=os.getpid(), device="cpu",
                threads=torch.get_num_threads(), receipt=g.ident(rec), inputs=rec, starts=ids)
    tmp=path.with_suffix("."+str(os.getpid())+".partial")
    with tmp.open("x",encoding="utf8",newline="\n") as f:
        json.dump(info,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
    tmp.replace(path)
    return ids, info["receipt"], info["elapsed"]


def isolated(dest, workers, pilot):
    # The isolated interpreter imports one freshly extracted source file. It does
    # not load reference values, saved trajectories or an experimental driver.
    sys.path.insert(0,str(dest))
    import regenerate as g
    need(Path(g.__file__).resolve()==dest/"regenerate.py" and g.REFITS == SEEDS, "Different input recipe")
    seeds = SEEDS[:2] if pilot else SEEDS
    need(1<=workers<=len(seeds), "Invalid worker count")
    unique = set()
    rows = {}
    seconds = 0.
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        work = pool.map(regenerate,[(d,dest) for d in seeds])
        for ds,(ids,receipt,elapsed) in zip(seeds,work,strict=True):
            need(unique.isdisjoint(ids),"Duplicate start")
            unique.update(ids)
            rows[str(ds)] = receipt
            seconds += elapsed
            print("Generated",len(rows),ds,len(ids),round(elapsed,3),flush=True)
    info = dict(complete=not pilot, workers=workers, python=platform.python_version(),
                torch=str(g.torch.__version__), numpy=g.np.__version__, threads=1,
                generated=len(rows), starts=len(unique), splits=5*len(rows), teachers=8*len(rows),
                process_seconds=seconds, source=sha256((dest/"regenerate.py").read_bytes()).hexdigest(),
                receipts=rows)
    with (dest/"generated.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(info,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
    print("Input generation finished",len(rows),len(unique),"awaiting comparison")


def draw(dest, workers, pilot, resume=False):
    sys.path.insert(0,str(ROOT))
    from scripts import build_wave10_input_packet as package
    src = package.code()
    if resume:
        need(not (dest/"generated.json").exists() and (dest/"regenerate.py").read_bytes()==src,
             "Resume only unfinished runs with the same generator")
    else:
        dest.mkdir(exist_ok=False,parents=True)
        (dest/"regenerate.py").write_bytes(src)
    cmd = [sys.executable,"-I","-B",str(Path(__file__).resolve()),
           "--isolated","--out",str(dest),"--workers",str(workers)]
    if pilot:
        cmd.append("--pilot")
    subprocess.run(cmd,cwd=dest,check=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="New directory for digests only")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--pilot",action="store_true",help="Engineering check on the first two recipes only")
    p.add_argument("--isolated",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--resume",action="store_true",help="Continue a stopped run with the same generator")
    args = p.parse_args()
    if args.isolated:
        isolated(args.out.resolve(),args.workers,args.pilot)
    else:
        draw(args.out.resolve(),args.workers,args.pilot,args.resume)
