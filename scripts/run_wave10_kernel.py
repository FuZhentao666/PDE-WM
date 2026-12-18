#!/usr/bin/env python3
"""KS complement interventions and solver mixed derivatives on development data."""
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
ORIGINAL = Path(runner.__file__).resolve()
PHASES = ("sensitivity", "zero", "reflect", "shadow", "oracle")


def source():
    saved = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = BASE()
    finally:
        runner.HERE = saved
    h = hashlib.sha256(info["source_sha256"].encode())
    for f in (ORIGINAL, ROOT/"pde_wm/wave10_kernel.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+f.read_bytes().replace(b"\r\n", b"\n"))
    info["source_sha256"] = h.hexdigest()
    return info


def parents():
    pairs = {}
    for stage in ("mechanism", "subspace_state"):
        for cfg in recipe(stage, ["ks"], [42, 202709], [101, 102, 103]):
            mode = cfg["mode"]
            if mode not in ("observer", "subspace"):
                continue
            key = tuple(cfg[k] for k in ("method", "objective", "ds", "observer_seed"))
            if mode in pairs.setdefault(key, {}):
                raise ValueError("Repeated endpoint")
            pairs[key][mode] = cfg
    if len(pairs) != 48:
        raise ValueError("Unbalanced design")
    for pair in pairs.values():
        x, y = pair["observer"], pair["subspace"]
        for a in (x, y):
            if (a["env"], a["cohort"], a["n"], a["steps"], a["horizon"], a["policy"]) != (
                    "ks", "dev", 64, 6, 500, "original"):
                raise ValueError("Wrong task")
        if dict(x, mode=y["mode"], experiment_id=y["experiment_id"]) != y:
            raise ValueError("Unmatched endpoints")
        yield [x, y]


def tasks(phase):
    if phase not in PHASES:
        raise ValueError(phase)
    if phase == "sensitivity":
        for ds in (42, 202709):
            yield job("mixed", "Compare the sensitivity of the linear plan and the physical solver.",
                      env="ks", ds=ds, phase=phase, device="cpu", horizons=[1, 6], n=64)
        return
    for pair in parents():
        c = pair[0]
        fields = {k: c[k] for k in ("env", "ds", "method", "seed", "observer_seed", "objective", "n", "horizon")}
        yield job("kernel", "Distinguish the actuator readout from its complementary state in closed loop.",
                  **fields, device="cpu", phase=phase, treatment=phase, steps=6, length=6, parents=pair)


def worker(c, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm.wave10_kernel import run, sensitivity
    if c not in list(tasks(c["phase"])):
        raise ValueError("Unknown intervention")
    measure = sensitivity if c["kind"] == "mixed" else run
    runner.dump(out/"metrics.json", measure(out, c))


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
    runner.JOBS = Path("outputs/wave10_kernel/jobs")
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
