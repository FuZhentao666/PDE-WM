#!/usr/bin/env python3
"""Matched KS controllers with known physics and no training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_orchestrator as runner
from pde_wm.wave10.recipes import job

BASE = runner.source
ORIGINAL = Path(runner.__file__).resolve()
PHASES = ("development","independent")


def source():
    saved = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = BASE()
    finally:
        runner.HERE = saved
    h = hashlib.sha256(info["source_sha256"].encode())
    for f in (ORIGINAL, ROOT/"pde_wm/wave10_ks_analytic.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+f.read_bytes().replace(b"\r\n", b"\n"))
    info["source_sha256"] = h.hexdigest()
    return info


def tasks(phase):
    from pde_wm.wave10_ks_analytic import ARMS
    if phase not in PHASES:
        raise ValueError(phase)
    dev = phase=="development"
    for d in ((42,202709) if dev else tuple(871211+151*j for j in range(32))):
        yield job("analytic","How far can fixed actuator geometry and sparse instantaneous feedback go?",
                  env="ks",ds=d,phase=phase,arms=list(ARMS),device="cpu",cohort="dev" if dev else "confirm",
                  schedule="stationary",n=64 if dev else 256,horizon=500,limit=.6,rank=7,protocol=1)


def worker(c,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_ks_analytic import execute
    if c not in list(tasks(c["phase"])):
        raise ValueError("Unknown baseline")
    runner.dump(out/"metrics.json",execute(out,c))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--phase", choices=PHASES, nargs="+")
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--stall", type=int, default=3600)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.worker:
        return worker(runner.read(args.worker), args.out)
    i, n = args.shard
    if not 0 <= i < n or args.slots < 1 or not args.phase:
        p.error("Invalid assignment")
    runner.HERE = Path(__file__).resolve()
    runner.JOBS = Path("outputs/wave10_ks_analytic/jobs")
    runner.source = source
    for phase in args.phase:
        selected = list(tasks(phase))[i::n]
        if args.plan:
            print(json.dumps(selected, indent=2))
            continue
        print(runner.timestamp(), runner.NODE, phase, len(selected), flush=True)
        if runner.dispatch(selected, args):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
