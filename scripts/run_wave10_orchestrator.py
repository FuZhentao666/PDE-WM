#!/usr/bin/env python3
"""Bounded, restartable task runner for a shared filesystem. No privileged operations."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pde_wm.wave10.recipes import ENV, TRAIN, recipe
from pde_wm.wave10.internal_study import ALL_PHASES, RESERVED, sealed

ROOT = Path(os.getenv("WAVE10_OUTPUT", "outputs/wave10"))
JOBS = ROOT / "jobs"
NODE = os.getenv("WAVE10_NODE", socket.gethostname())
HERE = Path(__file__).resolve()


def dump(p, obj):
    tmp = p.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def source():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = os.getenv("WAVE10_COMMIT", "unversioned")
    paths = [HERE, *sorted((REPO / "pde_wm/wave10").glob("*.py")),
             REPO / "scripts/run_experiment.py", REPO / "scripts/run_wave9_long_closed_loop.py",
             REPO / "pde_wm/models/route_b_ph_wm.py", REPO / "pde_wm/envs/spectral_control_envs.py"]
    lock = REPO / "docs/WAVE10_INTERNAL_PREREGISTRATION.md"
    if lock.is_file():
        paths.extend([lock,REPO/"scripts/generate_datasets.py"])
    h = hashlib.sha256()
    for p in paths:
        h.update(p.relative_to(REPO).as_posix().encode() + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return dict(git_commit=commit, source_sha256=h.hexdigest())


def run_worker(task, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = {k: v for k, v in task.items() if k not in ("kind", "hypothesis", "experiment_id")}
    kind = task["kind"]
    if "preregistration" in cfg or cfg.get("ds") in RESERVED or cfg.get("train_ds") in RESERVED:
        from pde_wm.wave10.internal_study import validate
        validate(task)
        del cfg["preregistration"]
    if kind == "generate":
        from pde_wm.wave10.holdout import generate
        metrics = generate(out, **cfg)
    elif kind in ("prepare", "train"):
        from pde_wm.wave10 import training
        metrics = getattr(training, kind)(**cfg)
    elif kind == "bank":
        from pde_wm.wave10.bank import generate
        metrics = generate(**cfg)
    elif kind in ("eval", "replay"):
        from pde_wm.wave10.experiment import run
        metrics = run(kind, out, **cfg)
    elif kind == "feedback":
        from pde_wm.wave10.feedback import run
        metrics = run(out, **cfg)
    elif kind == "panel":
        from pde_wm.wave10.panel import run
        metrics = run(out, **cfg)
    elif kind == "transport":
        from pde_wm.wave10.transport import run
        metrics = run(out,**cfg)
    elif kind == "withdrawal_refine":
        from pde_wm.wave10.withdrawal_refine import run
        metrics = run(out,**cfg)
    elif kind == "switch":
        from pde_wm.wave10.switching import run
        metrics = run(out, **cfg)
    elif kind == "continuation":
        from pde_wm.wave10.continuation_filter import train
        metrics = train(out, **cfg)
    elif kind == "load_filter":
        from pde_wm.wave10.load_filter import train
        metrics = train(out, **cfg)
    elif kind == "fir":
        from pde_wm.wave10.fir import train
        metrics = train(out, **cfg)
    elif kind == "observer":
        from pde_wm.wave10.observer import train
        metrics = train(out, **cfg)
    elif kind == "design":
        from pde_wm.wave10.design import fit
        metrics = fit(out, **cfg)
    elif kind == "teach":
        from pde_wm.wave10.teaching import run
        metrics = run(out, **cfg)
    elif kind == "physical":
        from pde_wm.wave10.physical import run
        metrics = run(out, **cfg)
    elif kind == "external_confirm":
        from pde_wm.wave10.external_confirm import run
        metrics = run(out, **cfg)
    elif kind == "external_candidate":
        from pde_wm.wave10.external_candidate import run
        metrics = run(out, **cfg)
    elif kind == "external":
        from pde_wm.wave10.external import run
        metrics = run(out, **cfg)
    elif kind == "decision":
        from pde_wm.wave10.decision import run
        metrics = run(out, **cfg)
    else:
        raise ValueError(f"Unsupported worker {kind}")
    dump(out / "metrics.json", metrics)


def available(slots, n):
    # Respect cgroup quota, leave at least 20% of quota available for fluctuations.
    quota = os.cpu_count() or 1
    cg = Path("/sys/fs/cgroup/cpu.max")
    if cg.is_file():
        lim, period = cg.read_text().split()
        if lim != "max":
            quota = min(quota, int(lim) // int(period))
    if hasattr(os, "getloadavg") and quota >= 32:
        reserve = max(8, int(quota * .20))
        slots = min(slots, max(0, int(quota - reserve - os.getloadavg()[0]) + n))
    mem = Path("/proc/meminfo")
    if mem.is_file():
        kb = int(re.search(r"MemAvailable:\s+(\d+)", mem.read_text()).group(1))
        if kb < 8_000_000:
            return 0
    return max(0, slots - n)


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def cause(log, rc):
    txt = log.read_text(encoding="utf-8", errors="replace")[-5000:]
    for key, pattern in [("oom", "out of memory|cannot allocate memory|bad_alloc"),
                         ("numerical", "nonfinite|nan|overflow|singular"),
                         ("missing_input", "filenotfounderror")]:
        if re.search(pattern, txt, re.I):
            return key
    return f"exit_{rc}"


def dispatch(tasks, args):
    JOBS.mkdir(parents=True, exist_ok=True)
    rev = source()
    pending = list(tasks)
    live, failures = {}, []
    retries = {x["experiment_id"]: args.retries for x in pending}
    while pending or live:
        for eid, item in list(live.items()):
            p, task, folder, attempt, start, record = item
            rc = p.poll()
            log = attempt / "run.log"
            if rc is None:
                inactive = time.time() - log.stat().st_mtime
                if inactive < args.stall:
                    continue
                # Only the child created by this process is eligible.
                p.terminate()
                try:
                    rc = p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    rc = p.wait()
                reason = "no_progress"
            elif rc != 0 or not (attempt / "metrics.json").exists():
                reason = cause(log, rc)
            else:
                reason = None
            record.update(runtime=round(time.monotonic() - start, 3), exit_code=rc,
                          status="failed" if reason else "complete", failure_reason=reason, ended=timestamp())
            if not reason:
                record["metrics"] = read(attempt / "metrics.json")
            dump(attempt / "run.json", record)
            dump(folder / "status.json", record)
            (folder / "active").rmdir()
            print(timestamp(), eid, record["status"], record["runtime"], reason, flush=True)
            del live[eid]
            if reason:
                if retries[eid] and reason != "numerical":
                    retries[eid] -= 1
                    pending.append(task)
                else:
                    failures.append(eid)
        capacity = available(args.slots, len(live))
        # Limit startup spikes when several nodes import PyTorch together.
        limit = min(4, capacity)
        while pending and limit > 0:
            task = pending.pop(0)
            eid = task["experiment_id"]
            folder = JOBS / eid
            folder.mkdir(exist_ok=True)
            if (folder / "status.json").is_file() and read(folder / "status.json")["status"] == "complete":
                if read(folder / "config.json") != task:
                    raise ValueError(f"ID collision {eid}")
                if "preregistration" in task:
                    original = read(folder / "status.json")
                    if original.get("configuration")!=task or any(original.get(k)!=v for k,v in rev.items()):
                        raise ValueError(f"Independent trial previously used different code {eid}")
                continue
            try:
                (folder / "active").mkdir()
            except FileExistsError:
                print("Reserved by another worker, verify at aggregation", eid, flush=True)
                continue
            if (folder / "status.json").exists() and read(folder / "status.json")["status"] == "complete":
                (folder / "active").rmdir()
                continue
            cfg = folder / "config.json"
            dump(cfg, task)
            attempt = folder / ("attempt_" + str(time.time_ns()))
            attempt.mkdir()
            child_env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                             OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            if task.get("device", "cpu") == "cpu":
                child_env.update(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="")
            assigned = None
            if task.get("device") == "cuda":
                if not args.cards:
                    raise ValueError("GPU jobs need --cards with the allocated local indices")
                used = {r[-1]["card"] for r in live.values()}
                assigned = next(i for i in args.cards if i not in used)
                # The worker inherits exactly one BW1000. CPU workers never inherit this setting.
                for name in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                    child_env.pop(name, None)
                child_env["HIP_VISIBLE_DEVICES"] = str(assigned)
            command = [sys.executable, "-u", str(HERE), "--worker", str(cfg), "--out", str(attempt)]
            start = time.monotonic()
            with open(attempt / "run.log", "wb") as log:
                p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=child_env)
            record = dict(**rev, experiment_id=eid, pid=p.pid, node=NODE, started=timestamp(), status="running",
                          launch=command[2:], device=task.get("device", "cpu"), artifact_path=str(attempt),
                          configuration=task, failure_reason=None, runtime=None, card=assigned)
            dump(attempt / "run.json", record)
            dump(folder / "status.json", record)
            live[eid] = p, task, folder, attempt, start, record
            print(timestamp(), "started", eid, p.pid, flush=True)
            limit -= 1
        if pending or live:
            time.sleep(2 if live else 10)
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", default=["prepare", "train"])
    ap.add_argument("--env", nargs="+", choices=list(ENV), default=["ks", "jets", "turb"])
    ap.add_argument("--datasets", type=int, nargs="+", default=[42])
    ap.add_argument("--seeds", type=int, nargs="+", default=TRAIN)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--cards", nargs="+", type=int, help="Dedicated free ROCm devices on this host")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--stall", type=int, default=3600)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--worker", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"))
    args = ap.parse_args()
    if args.worker:
        run_worker(read(args.worker), args.out)
        return 0
    if args.cards:
        if len(set(args.cards)) != len(args.cards) or min(args.cards) < 0:
            ap.error("Each device must be a distinct nonnegative index")
        args.slots = min(args.slots, len(args.cards))
    if args.slots < 1 or not 0 <= args.shard[0] < args.shard[1]:
        ap.error("Invalid slot count or shard")
    if hasattr(os, "nice") and os.nice(0) < 15:
        os.nice(15 - os.nice(0))
    for phase in args.phase:
        all_tasks = list(recipe(phase, args.env, args.datasets, args.seeds))
        if phase in ALL_PHASES and not args.plan:
            if not sealed():
                raise ValueError("Unsealed independent study")
            if not phase.endswith("_generate"):
                from pde_wm.wave10.holdout import preflight
                preflight(phase,source())
        tasks = list({t["experiment_id"]: t for t in all_tasks}.values())[args.shard[0]::args.shard[1]]
        if args.plan:
            print(json.dumps(tasks, indent=2))
            continue
        print(timestamp(), NODE, phase, len(tasks), flush=True)
        failures = dispatch(tasks, args)
        if failures:
            print("Failed tasks", failures, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
