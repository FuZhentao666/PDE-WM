"""Fixed, fresh precision study for the five matched Jets policies.

The preparation and training roots are always different from the original
study. Membership, source checks, and all-block clearance are in the runner.
"""
from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import time

from pde_wm.wave10.recipes import job

FOLDER = Path(os.getenv("WAVE10_PRECISION", "outputs/wave10_precision"))
BLOCKS = tuple((17150033+1103*i, 130019+37*i) for i in range(320))
N = 256
H = 500
ENV = "jets"
SCHEDULE = "multi_jump"
ARMS = ("zero", "contrast", "state", "direct", "fir")
POLICIES = [[k, "extended", .25, "history"] for k in ARMS[1:]]
SIZES = dict(train_100=256, val_id=32, test_id=N, test_ood=N, test_drift=N)
ROLES = ("prepare", "evaluate")
ENDS = (20, 50, 100, 200, H)
SOURCES = {"return": "51c1ee8fd8d639811a785cd07732820a6ef0d2a87699f22d97af76c78496b0e0",
           "veto": "cfdf1de9871cbf69602ebbd1663c50885aaa61649ffa4f1e47f3cd327b333994",
           "charge": "f50945c12d97e6974ca2490df273e7a2a6109b9bc5d38a42ab9af0b8af19edfb"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def tasks(stage, digest):
    need(stage in ROLES, "Unknown stage")
    for b, (ds, seed) in enumerate(BLOCKS):
        yield job("precision_"+stage, "Bound the fraction with any failure after a new matched Jets fit.",
                  env=ENV, ds=ds, seed=seed, evaluation=740000+ds, n=N, horizon=H,
                  schedule=SCHEDULE, block=b, teacher_shards=8, periods=192, updates=800,
                  arms=POLICIES, gain=.25, mask="all", sensors="default", noise=.02,
                  device="cuda" if stage == "evaluate" else "cpu", stage=stage,
                  preregistration=dict(study="jets_precision", protocol=digest))


def streams(blocks=BLOCKS):
    """One draw for each purpose, shared draws across training objectives counted once."""
    seen = set()
    for ds, label in blocks:
        seeds = [ds, label, ds+740000, ds+740017]
        for j in range(8):
            a = 5_000_000+100*ds+j
            seeds.extend([a, a+17])
        seeds.extend(range(8_000_000+label*10000, 8_000_000+label*10000+800))
        need(min(seeds) > 0 and max(seeds) < 2**31 and len(seeds) == len(set(seeds)) == 820
             and not seen.intersection(seeds) and not {20301, 20302}.intersection(seeds),
             "Overlapping or invalid random streams")
        seen.update(seeds)
    return len(seen)


def unique(initial, seen):
    need(set(initial) == set(SIZES), "Wrong splits")
    for k, n in SIZES.items():
        v = initial[k]
        need(len(v) == len(set(v)) == n and not seen.intersection(v), "Start overlap")
        need(all(len(x) == 64 and len(bytes.fromhex(x)) == 32 for x in v), "Bad initial field hash")
        seen.update(v)


def verify_paths():
    from pde_wm.wave10 import common
    need(common.ROOT == FOLDER and common.DATA == FOLDER/"data" and
         FOLDER.resolve() not in (Path("outputs/wave10").resolve(), Path("data/wave10").resolve()),
         "Isolate the precision study")


def generate(out, ds):
    """Exclusive publication within this study only, following the matched CPU generator."""
    from pde_wm.wave10 import holdout as data
    from pde_wm.wave10.common import dataset, load, base, sha, atomic, ident
    import json
    dest = dataset(ENV, ds)
    dest.parent.mkdir(exist_ok=True, parents=True)
    pending = base(ENV, ds)/"generation.json"
    if not pending.exists():
        need(not dest.exists(), "Unregistered data")
        work = dest.parent/(".generation_"+out.name)
        work.mkdir(exist_ok=False)
        args = data.generator_args(ENV, ds, N, work)
        subprocess.run([sys.executable, "-u", str(data.SOURCE/"scripts/generate_datasets.py"),
                        *args], check=True)
        raw = work/dest.name
        fingerprint = data.fingerprint(ENV, load(raw), N)
        atomic(pending, dict(staging=work.name, sha256=sha(raw), id=ident(fingerprint), args=args))
    ref = json.loads(pending.read_bytes())
    name = ref["staging"]
    need(Path(name).name == name and name.startswith(".generation_attempt_"), "Unexpected staging area")
    raw = dest.parent/name/dest.name
    need(ref["args"] == data.generator_args(ENV, ds, N, raw.parent) and sha(raw) == ref["sha256"],
         "Different generated dataset")
    info = data.fingerprint(ENV, load(raw), N)
    need(ident(info) == ref["id"] and info["sizes"] == SIZES, "Different generated splits")
    unique(info["starts"], set())
    data.publish(raw, dest)
    side = raw.with_name(data.ENVS[ENV]+"_meta.json")
    data.publish(side, dest.with_name(side.name))
    return dict(input_fingerprint=ref["id"], dataset_sha256=ref["sha256"], split_hashes=info["hashes"],
                initial_id=info["initial_id"], starts=info["starts"])


def numerical(summary, phase, exc):
    return dict(summary, numerical_abort=dict(phase=phase, error=type(exc).__name__, detail=str(exc)))


def prepare(out, config):
    from pde_wm.wave10 import bank, training
    from pde_wm.wave10.common import ident, load, dataset, hashes, tensor_id
    import torch
    verify_paths()
    ds = config["ds"]
    tic = time.monotonic()
    note = generate(out, ds)
    print("Prepared dataset", ds, flush=True)
    clocks = dict(generate=round(time.monotonic()-tic, 4))
    summary = dict(**note, runtime_seconds=clocks, numerical_abort=None)
    try:
        mark = time.monotonic()
        meta = training.prepare(ENV, ds)
        clocks["prepare"] = round(time.monotonic()-mark, 4)
    except (FloatingPointError, torch.linalg.LinAlgError) as exc:
        return numerical(summary, "prepare", exc)
    need(meta["dataset_sha256"] == note["dataset_sha256"] and
         ident(hashes(load(dataset(ENV, ds))["train_100"])) == meta["split_id"], "Preparation mismatch")
    summary.update(anchor=meta)
    print("Prepared anchor", ds, flush=True)
    mark = time.monotonic()
    inputs = bank.generate(env=ENV, ds=ds, schedule=SCHEDULE, cohort="confirm", refine=1, intensity=1.)
    scenario = bank.case(ENV, ds, SCHEDULE, cohort="confirm")
    need(inputs["hashes"]["initial"] == note["initial_id"]["test_id"] == tensor_id(scenario["initial"]) and
         inputs["eval_seed"] == config["evaluation"] and inputs["n"] == N and inputs["horizon"] == H and
         inputs["dt"] == .01 and inputs["substeps"] == 5, "Wrong test assignment")
    clocks["bank"] = round(time.monotonic()-mark, 4)
    return dict(summary, bank={k: inputs[k] for k in ("input_id", "zero_id", "hashes", "eval_seed",
                                                     "n", "period", "dt", "substeps", "horizon")})


def teacher(out, ds, j, anchor):
    from pde_wm.wave10 import teaching
    from pde_wm.wave10.common import hashes, ident, load
    file = teaching.file_for(ENV, ds, j)
    if not file.exists():
        teaching.run(out, env=ENV, ds=ds, shard=j, n=N, horizon=192)
    x = load(file)
    m = x["meta"]
    need((m["env"], m["ds"], m["training_seed"], m["n"], m["horizon"], m["anchor_id"], m["split"]) ==
         (ENV, ds, 5_000_000+100*ds+j, N, 192, anchor, "train_100") and
         m["stream_id"] == ident(hashes(x["fields"])), "Unmatched continuation")
    return m


def evaluate(out, config, note):
    import torch
    from pde_wm.wave10 import fir, observer, panel
    from pde_wm.wave10.common import atomic, dataset, sha, ident, base, hashes, load
    from pde_wm.wave10.physical import _device
    verify_paths()
    ds, seed = config["ds"], config["seed"]
    hardware = _device("cuda")
    need(sha(dataset(ENV, ds)) == note["dataset_sha256"], "Changed dataset")
    clocks = {}
    study = dict(prepare_id=ident(note), device_name=hardware, runtime_seconds=clocks,
                 numerical_abort=note["numerical_abort"], continuations=[], fits={})
    if note["numerical_abort"]:
        return study
    anchor = note["anchor"]["anchor_id"]
    ck = load(base(ENV, ds)/"anchor.pt")
    need(ck["id"] == ident(hashes(ck["anchor"])) == anchor, "Changed fitted basis")
    try:
        for j in range(8):
            phase = f"teacher_{j}"
            tic = time.monotonic()
            study["continuations"].append(teacher(out, ds, j, anchor))
            clocks[phase] = round(time.monotonic()-tic, 4)
        stream = ident([v["stream_id"] for v in study["continuations"]])
        for name in ARMS[1:]:
            phase = name
            tic = time.monotonic()
            if name == "fir":
                model = fir.train(out, env=ENV, ds=ds)
            else:
                model = observer.train(out, env=ENV, ds=ds, seed=seed, objective=name,
                                       coverage="extended", updates=800)
            need(model["stream_id"] == stream and model["anchor_id"] == anchor and
                 model["objective"] == name and model["seed"] == (42 if name == "fir" else seed),
                 "Unmatched training data")
            study["fits"][name] = model
            clocks[name] = round(time.monotonic()-tic, 4)
    except (FloatingPointError, torch.linalg.LinAlgError) as exc:
        return numerical(study, phase, exc)
    mark = time.monotonic()
    panel_metrics = panel.run(out, env=ENV, ds=ds, schedule=SCHEDULE, seed=seed, n=N, horizon=H,
                              arms=POLICIES, cohort="confirm", device="cuda")
    clocks["panel"] = round(time.monotonic()-mark, 4)
    labels = [panel.arm_id(x) for x in POLICIES]
    need(panel_metrics["input_id"] == note["bank"]["input_id"] and
         panel_metrics["evaluation_seed"] == config["evaluation"] and
         list(panel_metrics["rows"]) == ["zero", *labels] and
         panel_metrics["observer"] == {k: study["fits"][name] for k, name in zip(labels, ARMS[1:], strict=True)},
         "Panel differs from assigned inputs or fits")
    atomic(out/"panel.json", panel_metrics)
    study.update(input_id=panel_metrics["input_id"], zero_id=panel_metrics["zero_id"],
                 coordinate_id=panel_metrics["coordinate_id"], trace_sha256=sha(out/"panel.pt"),
                 scores_sha256=sha(out/"panel.json"), periods=len(ARMS)*N*H)
    return study
