"""Fresh KS identification and feedback interventions, gated by a public receipt."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_orchestrator as runner
from pde_wm.wave10.recipes import job
from pde_wm.wave10 import internal_study as prior, replication

BASE = runner.source
DOC = ROOT/"docs/WAVE10_KS_BLOCKS_PREREGISTRATION.md"
LOCK = ROOT/"results/wave10_archive/planning/ks_blocks_lock.json"
BLOCKS = tuple((871211+151*i, 1701+2*i) for i in range(32))
PHASES = ("draw", "prepare", "train", "teach", "observer", "fir", "derivative", "feedback", "eval")
EDITS = ("pde_wm/wave10_kernel.py", "pde_wm/wave10_ridge.py", "pde_wm/wave10_ks_blocks.py",
         "scripts/run_wave10_orchestrator.py", "docs/WAVE10_KS_BLOCKS_PREREGISTRATION.md")


def source():
    saved = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        info = BASE()
    finally:
        runner.HERE = saved
    h = hashlib.sha256(info["source_sha256"].encode())
    for item in EDITS:
        h.update(item.encode()+b"\0"+(ROOT/item).read_bytes().replace(b"\r\n", b"\n"))
    info["source_sha256"] = h.hexdigest()
    return info


def signature():
    return hashlib.sha256(DOC.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tasks(phase):
    from pde_wm import wave10_ks_blocks as ex
    if phase not in PHASES:
        raise ValueError(phase)
    stamp = signature()
    for d, t in BLOCKS:
        def make(**kw):
            return job("ksblocks", "Test same-readout interventions under matched and altered identification.",
                       env="ks", ds=d, label=t, phase=phase, preregistration=stamp,
                       device="cuda" if phase in ("teach", "observer") else "cpu", **kw)
        if phase == "draw":
            yield make(n=256, train=400, validation=32, horizon=20)
        elif phase == "prepare":
            yield make(powers=[-4, -3, 1], n=256, horizon=500)
        elif phase == "train":
            for m, q in [*product(ex.MODELS, (-4, -3)), ("linear", 1)]:
                yield make(method=m, power=q, seed=42 if m == "linear" else t, epochs=0 if m == "linear" else 60)
        elif phase == "teach":
            for j in range(8):
                yield make(n=256, shard=j, horizon=192)
        elif phase == "observer":
            for obj in (*ex.OBJECTIVES, "direct"):
                yield make(seed=t, updates=800, objective=obj, coverage="extended")
        elif phase == "fir":
            yield make(seed=42, objective="fir", coverage="extended")
        elif phase == "derivative":
            yield make(n=256, length=6, eps=2.e-4)
        elif phase == "feedback":
            yield make(n=256, horizon=500, arms=ex.FEEDBACK)
        else:
            for v in ex.controllers():
                yield make(arm=list(v), n=256, horizon=500, length=6, steps=6)


def validate_seeds():
    data = (42, 202709, *prior.RESERVED, *(d for d, _ in BLOCKS))
    labels = (101, 102, 103, *prior.SEEDS, *(t for _, t in replication.BLOCKS), *(t for _, t in BLOCKS))
    return replication.seed_audit(data, labels)


def pins():
    h = hashlib.sha256()
    counts, ids = {}, set()
    for phase in PHASES:
        group = list(tasks(phase))
        counts[phase] = len(group)
        for c in group:
            ids.add(c["experiment_id"])
            h.update(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()+b"\n")
    if len(ids) != sum(counts.values()):
        raise ValueError("Duplicate KS assignment")
    return dict(**source(), protocol_sha256=signature(), config_sha256=h.hexdigest(), jobs=len(ids),
                phases=counts, streams=validate_seeds())


def verify_pins():
    if not LOCK.exists() or runner.read(LOCK) != pins():
        raise ValueError("Use the published identification protocol source and receipt")


def validate(earlier, new):
    from pde_wm.wave10.common import ENVS
    from pde_wm.wave10.holdout import verify_independence
    if set(earlier) != {42, 202709, *prior.RESERVED} or set(new) != {d for d, _ in BLOCKS}:
        raise ValueError("Missing or overlapping data keys")
    for d, item in [*earlier.items(), *new.items()]:
        if d != item["ds"] or item["dataset_env"] != ENVS["ks"]:
            raise ValueError("Wrong problem key")
        if d in new and item["sizes"] != {"train_100":400, "val_id":32, "test_id":256, "test_ood":256}:
            raise ValueError("Unregistered split size")
    return verify_independence([*earlier.values(), *new.values()])


def preflight():
    from pde_wm import wave10_ks_blocks as ex
    from pde_wm.wave10.common import dataset, ident, load, sha, tensor_id, base, atomic
    import torch
    torch.set_num_threads(1)
    verify_pins()
    evidence = runner.read(LOCK)
    earlier, new = {}, {}
    for d in (42, 202709, *prior.RESERVED):
        file = dataset("ks", d)
        data = load(file)
        starts = {k: [tensor_id(x) for x in data[k]["u"][:, 0]]
                  for k in ("train_100", "val_id", "test_id", "test_ood")}
        earlier[d] = dict(ds=d, dataset_env=data["meta"]["env"], starts=starts,
                          sizes={k: len(v) for k, v in starts.items()}, actual_sha256=sha(file))
        if d in prior.RESERVED:
            old = runner.read(base("ks", d)/"generated.json")
            if any(old[k] != v for k, v in earlier[d].items()):
                raise ValueError("Prior training or test input changed")
    for c in tasks("draw"):
        f = ex.STUDY/"jobs"/c["experiment_id"]
        s = runner.read(f/"status.json")
        d = c["ds"]
        if s["configuration"] != c or s["status"] != "complete" or any(
                s[k] != evidence[k] for k in ("git_commit", "source_sha256")):
            raise ValueError("Uncertified independent generation")
        new[d] = ex.holdout.inspect_bank("ks", d, ex.N, dataset("ks", d))
        if new[d] != s["metrics"]:
            raise ValueError("Input certificate failed")
    counts = validate(earlier, new)
    payload = dict(publication=evidence, earlier={str(d): v for d, v in earlier.items()},
                   new={str(d): v for d, v in new.items()}, distinct=counts)
    receipt = dict(**payload, sha256=ident(payload))
    path = ex.STUDY/"preflight.json"
    if path.exists():
        if runner.read(path) != receipt:
            raise ValueError("Eligibility record differs")
    else:
        atomic(path, receipt)
    print("KS eligibility", counts, receipt["sha256"], flush=True)


def eligibility():
    from pde_wm.wave10.common import ident
    from pde_wm.wave10_ks_blocks import STUDY
    v = runner.read(STUDY/"preflight.json")
    h = v.pop("sha256")
    if h != ident(v) or v["publication"] != runner.read(LOCK):
        raise ValueError("Eligibility gate changed")
    return v["new"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--phase", choices=PHASES, nargs="+")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--cards", type=int, nargs="+")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--stall", type=int, default=10800)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--plan", action="store_true")
    p.add_argument("--pins", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    from pde_wm import wave10_ks_blocks as ex
    if args.worker:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        c = runner.read(args.worker)
        verify_pins()
        if c not in list(tasks(c["phase"])):
            raise ValueError("Unregistered KS intervention")
        expected = None if c["phase"] == "draw" else eligibility()[str(c["ds"])]
        return runner.dump(args.out/"metrics.json", ex.execute(c, args.out, expected))
    if args.pins:
        return print(json.dumps(pins(), indent=2))
    if args.preflight:
        return preflight()
    i, n = args.shard
    if not args.phase or not 0 <= i < n or args.slots < 1:
        p.error("Invalid assignment")
    if args.plan:
        return print(json.dumps([c for phase in args.phase for c in list(tasks(phase))[i::n]], indent=2))
    if args.cards:
        if min(args.cards) < 0 or len(set(args.cards)) != len(args.cards):
            p.error("Assign each device once")
        args.slots = len(args.cards)
    verify_pins()
    runner.HERE, runner.JOBS, runner.source = Path(__file__).resolve(), ex.STUDY/"jobs", source
    for phase in args.phase:
        if phase != "draw":
            eligibility()
        group = list(tasks(phase))[i::n]
        if any((r["device"] == "cuda") != bool(args.cards) for r in group):
            p.error("Separate host and accelerator phases")
        print(runner.timestamp(), runner.NODE, phase, len(group), flush=True)
        if runner.dispatch(group, args):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
