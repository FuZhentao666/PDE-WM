"""Execute the preregistered external batch study in its own data and job tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    os.environ["WAVE10_OUTPUT"] = "outputs/wave10_cg_blocks"
    os.environ["WAVE10_DATA"] = "data/wave10_cg_blocks"

from scripts import run_wave10_orchestrator as runner

PINS = ROOT/"results/wave10_archive/planning/cg_blocks_lock.json"
STUDY = Path("outputs/wave10_cg_blocks")
CHECK = STUDY/"preflight.json"


def source():
    commit = os.getenv("WAVE10_COMMIT")
    if not commit:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = [Path(__file__).resolve(), runner.REPO/"scripts/run_wave10_orchestrator.py",
             ROOT/"scripts/run_experiment.py", ROOT/"pde_wm/envs/spectral_control_envs.py",
             ROOT/"pde_wm/models/route_b_ph_wm.py", ROOT/"pde_wm/wave10_cg_blocks.py",
             ROOT/"docs/WAVE10_CG_BLOCKS_PREREGISTRATION.md",
             *sorted((ROOT/"pde_wm/wave10").glob("*.py"))]
    parts = hashlib.sha256()
    for path in paths:
        parts.update(path.relative_to(ROOT).as_posix().encode()+b"\0")
        parts.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return dict(git_commit=commit, source_sha256=parts.hexdigest())


def pins():
    from pde_wm import wave10_cg_blocks as ex
    all_tasks = [t for stage in ex.STAGES for t in ex.recipes(stage)]
    ex.require(len(all_tasks) == len({r["experiment_id"] for r in all_tasks}) == 2112, "Wrong assignment size")
    return dict(**source(), config_sha256=ex.ident(all_tasks), plan_id=ex.ident(ex.design()),
                protocol_sha256=ex.previous.lf_digest(ex.DOCUMENT), jobs=len(all_tasks))


def verify():
    if not PINS.is_file() or runner.read(PINS) != pins():
        raise ValueError("Use the exact published ControlGym replication source and receipt")


def preflight():
    from pde_wm import wave10_cg_blocks as ex
    from pde_wm.wave10 import common
    fresh = {}
    for cfg in ex.recipes("prepare"):
        d, e, name = cfg["ds"], cfg["env"], cfg["experiment_id"]
        status = runner.read(STUDY/"jobs"/name/"status.json")
        ex.require(status["status"] == "complete" and status["configuration"] == cfg and
                   all(status[k] == v for k, v in source().items()), "Incomplete or changed preparation")
        pack = ex.checked_pack(e, d)
        info = pack["info"]
        data = ex.load(ex.dataset(e, d))
        ex.require(data["meta"] == info["meta"], "Changed native bank")
        for tag, label in (("train_100", "train"), ("val_id", "validation"), ("test_id", "test")):
            split = data[tag]
            f = ex.starts(split["initial"])
            ex.require(ex.hashes(split) == info[label] and info["initial_ids"][label] == f["f64"]
                       and info["initial_ids_f32"][label] == f["f32"], "Initial-state or split hash mismatch")
        record = runner.read(Path(status["artifact_path"])/"batch.json")
        ex.require(record == {"task": cfg, "protocol_info": info} and
                   ex.ident(record) == status["metrics"]["canonical_sha256"], "Changed preparation evidence")
        fresh[f"{e}_{d}"] = info
    old = {e: ex.old_starts(e) for e in ex.cg.ENV_IDS}
    receipt = ex.eligible(old, fresh)
    payload = dict(history=old, check=receipt, lock=pins())
    if CHECK.exists():
        ex.require(runner.read(CHECK) == payload, "Previous audit differs")
    else:
        common.atomic(CHECK, payload)
    print("Verified", receipt["fresh"], "new reset fields and", receipt["distinct_split_noise"],
          "noise banks against", receipt["resets"]-receipt["fresh"], "prior fields", flush=True)


def permits():
    from pde_wm import wave10_cg_blocks as ex
    grant = runner.read(CHECK)
    ex.require(grant["lock"] == runner.read(PINS) and grant["check"]["history"] == ex.ident(grant["history"])
               and grant["check"]["design"] == ex.ident(ex.design()) and len(grant["check"]["banks"]) == 96,
               "Missing or damaged eligibility receipt")
    return grant["check"]["banks"]


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm import wave10_cg_blocks as ex
    from pde_wm.wave10 import common
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--pins", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--phase", choices=ex.STAGES, nargs="+")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--cards", type=int, nargs="+")
    p.add_argument("--stall", type=int, default=10800)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--retries", type=int, default=1)
    args = p.parse_args()
    if args.pins:
        return print(json.dumps(pins(), indent=2))
    if args.plan:
        return print(json.dumps([t for st in args.phase or ex.STAGES for t in ex.recipes(st)], indent=2))
    verify()
    ex.require(common.ROOT == STUDY and common.DATA == Path("data/wave10_cg_blocks"), "Unexpected data roots")
    if args.preflight:
        return preflight()
    if args.worker:
        cfg = runner.read(args.worker)
        approval = None if cfg["stage"] == "prepare" else permits()[f"{cfg['env']}_{cfg['ds']}"]
        metrics = ex.run(args.out, cfg, approval)
        return runner.dump(args.out/"metrics.json", metrics)
    i, n = args.shard
    if not args.phase or not 0 <= i < n or args.slots < 1 or args.retries < 0:
        p.error("Supply a registered phase and valid resources")
    if args.cards:
        if len(set(args.cards)) != len(args.cards) or min(args.cards) < 0:
            p.error("Supply distinct allocated devices")
        args.slots = len(args.cards)
    runner.HERE, runner.JOBS, runner.source = Path(__file__).resolve(), STUDY/"jobs", source
    for st in args.phase:
        tasks = list(ex.recipes(st))[i::n]
        if st != "prepare":
            permits()
        if not tasks or any((t["device"] == "cuda") != bool(args.cards) for t in tasks):
            p.error("Use separate CPU and accelerator commands and nonempty shards")
        print(runner.timestamp(), runner.NODE, st, len(tasks), flush=True)
        if runner.dispatch(tasks, args):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
