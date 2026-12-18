#!/usr/bin/env python3
"""Matched KS reidentification sweep with frozen linear observers and joint refits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_orchestrator as runner
from pde_wm.wave10.recipes import job, recipe

BASE = runner.source
PHASES = ("calibration", "planning", "joint")
DATA = (42, 202709)
POWERS = tuple(range(-4, 4))


def source():
    saved = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = BASE()
    finally:
        runner.HERE = saved
    h = hashlib.sha256(info["source_sha256"].encode())
    for f in (Path(runner.__file__).resolve(), ROOT/"pde_wm/wave10_ridge.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+f.read_bytes().replace(b"\r\n", b"\n"))
    info["source_sha256"] = h.hexdigest()
    return info


def endpoints(ds):
    if ds not in DATA:
        raise ValueError("Development data required")
    refs = []
    for phase in ("mechanism", "subspace_state"):
        for c in recipe(phase, ["ks"], [ds], [101, 102, 103]):
            if c["method"] != "linear" or c["mode"] not in ("adaptive", "observer", "subspace"):
                continue
            if c.get("scale", 1.) != 1.:
                continue
            if c["seed"] != 42 or c["steps"] != 6 or c["n"] != 64 or c["horizon"] != 500:
                raise ValueError("Wrong baseline")
            refs.append(c)
    if len(refs) != 13 or len({x["experiment_id"] for x in refs}) != 13:
        raise ValueError("Unbalanced endpoint bank")
    return refs


def fit_task(ds):
    return job("ridgefit", "Measure sensitivity to identification with the usual squared penalty.",
               env="ks", ds=ds, device="cpu", phase="calibration", powers=list(POWERS), seed=42)


def tasks(phase):
    if phase not in PHASES:
        raise ValueError(phase)
    if phase == "calibration":
        for d in DATA:
            yield fit_task(d)
        return
    for power in POWERS[1:]:
        for d in DATA:
            for c in endpoints(d):
                if phase == "joint" and c["mode"] != "adaptive":
                    continue
                yield job("ridge", "Separate changes in the planning model from changes in state estimation.",
                          env="ks", ds=d, phase=phase, device="cpu", seed=42, power=power, method="linear",
                          n=64, horizon=500, length=6, steps=6, fit=fit_task(d)["experiment_id"],
                          source=c["experiment_id"], baseline=c)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--phase", choices=PHASES, nargs="+")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--stall", type=int, default=3600)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.worker:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from pde_wm import wave10_ridge as assay
        c = runner.read(args.worker)
        if c not in list(tasks(c["phase"])):
            raise ValueError("Unknown experiment")
        fn = assay.calibrate if c["phase"] == "calibration" else assay.run
        return runner.dump(args.out/"metrics.json", fn(args.out, c))
    i, n = args.shard
    if not 0 <= i < n or args.slots < 1 or not args.phase:
        p.error("Invalid assignment")
    runner.HERE, runner.JOBS, runner.source = (Path(__file__).resolve(), Path("outputs/wave10_ridge/jobs"), source)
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
