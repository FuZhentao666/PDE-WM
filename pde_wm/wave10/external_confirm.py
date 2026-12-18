"""Locked independent ControlGym confirmation. Importing this module draws no samples.

The scheduler is the only production entry point. All four stages are
disjoint from the development recipes and have their own job identity.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from . import external as cg
from . import external_candidate as candidate
from . import observer, training
from .common import ENVS, atomic, base, dataset, hashes, ident, load, sha, tensor_id
from .recipes import job

VERSION = "cg_independent_confirm_v1"
PREREG_SHA256 = "480e9f241ea885adcc6bbbde49de2f28fa20641e10151afa888699c99b3cffeb"
DATA_SEEDS = (412213, 412229, 412241)
TRAIN_SEEDS = (211, 223, 227, 229, 233)
N = 256
PHASES = ("external_confirm_prepare", "external_confirm_train",
          "external_confirm_observer", "external_confirm_eval")
FAMILIES = ("linear", "ph", "gru", "free", "lowrank")
ARMS = {
    "half.state": ("observer", "state"),
    "half.contrast": ("observer", "contrast"),
    "half.direct": ("observer", "direct"),
    "half.adaptive_linear": ("linear", "adaptive"),
    "linear": ("linear", "adaptive"),
    "ph": ("ph", "adaptive"),
    "ph.fixed": ("ph", "fixed"),
    "gru": ("gru", "adaptive"),
    "free": ("free", "adaptive"),
    "lowrank": ("lowrank", "adaptive"),
    "dmdc16": ("dmdc16", "adaptive"),
}
FIXED = frozenset(("half.adaptive_linear", "linear", "dmdc16", "zero"))
PRIMARY = (("half.direct", "half.adaptive_linear"), ("half.contrast", "half.state"),
           ("half.direct", "zero"))
HORIZONS = (20, 100)


def plan():
    return dict(protocol=VERSION, native=cg.VERSION, observer=candidate.VERSION, prereg_sha256=PREREG_SHA256,
                envs=cg.ENV_IDS, datasets=DATA_SEEDS, model_seeds=TRAIN_SEEDS, fixed_seed=42,
                arms=ARMS, primary=PRIMARY, primary_h=100, secondary_h=20, layout="all",
                train_n=cg.TRAIN_SIZE, validation_n=cg.VAL_SIZE, test_n=N, train_steps=cg.TRAIN_LENGTH,
                noise_std=cg.NOISE_STD, horizon=cg.EVAL_LENGTH, mpc_length=cg.LENGTH, mpc_steps=cg.STEPS,
                epochs=60, updates=candidate.UPDATES, coverage="offline", sensor_model=candidate.SENSORS,
                bootstrap_B=20_000, bootstrap_seed=20261217, primary_family_size=9)


def recipes(phase):
    if phase not in PHASES:
        raise ValueError(phase)
    stage = phase.removeprefix("external_confirm_")
    pid = ident(plan())
    for ds in DATA_SEEDS:
        for env in cg.ENV_IDS:
            cfg = dict(stage=stage, env=env, ds=ds, protocol=VERSION, plan_id=pid,
                       device="cuda" if stage == "observer" else "cpu")
            if stage == "prepare":
                yield job("external_confirm", "Prepare independent native episodes with no development reuse.",
                          method="data", seed=ds, n=N, **cfg)
            elif stage == "train":
                for method in FAMILIES:
                    for seed in ((42,) if method == "linear" else TRAIN_SEEDS):
                        yield job("external_confirm", "Identify dynamics on the new training split only.",
                                  method=method, seed=seed, epochs=0 if method == "linear" else 60, **cfg)
            elif stage == "observer":
                for obj in candidate.OBJECTIVES:
                    for seed in TRAIN_SEEDS:
                        yield job("external_confirm", "Train the preselected causal observer on offline data.",
                                  method=obj, objective=obj, seed=seed, updates=candidate.UPDATES,
                                  coverage="offline", sensors=candidate.SENSORS, **cfg)
            else:
                for arm, (method, intervention) in ARMS.items():
                    for seed in ((42,) if arm in FIXED else TRAIN_SEEDS):
                        mode = dict(mode=intervention)
                        if arm.startswith("half."):
                            mode = dict(controller="half", objective=intervention, updates=candidate.UPDATES,
                                        coverage="offline", sensors=candidate.SENSORS)
                        yield job("external_confirm", "Evaluate the locked paired H20 and H100 endpoints.",
                                  arm=arm, method=method, seed=seed, n=N, layout="all", horizon=cg.EVAL_LENGTH,
                                  length=cg.LENGTH, steps=cg.STEPS, **mode, **cfg)


def task_config(task):
    return {k: v for k, v in task.items() if k not in ("experiment_id", "hypothesis", "kind")}


def lf_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def execution_sources():
    root = Path(__file__).resolve().parents[2]
    files = [f"pde_wm/wave10/{name}.py" for name in (
        "external", "external_candidate", "external_confirm", "observer", "common",
        "training", "planning", "filters", "telemetry", "bank")]
    files.extend(["scripts/run_experiment.py", "pde_wm/models/route_b_ph_wm.py"])
    return {name: lf_digest(root / name) for name in files}


def _validate_cache(env, ds, path, dest):
    pack = load(dest)
    info = pack["info"]
    if (info["plan_id"] != ident(plan()) or info["dataset_seed"] != ds
            or info["meta"]["env"] != ENVS[env] or info["version"] != cg.VERSION
            or pack["id"] != info["anchor_id"] or ident(hashes(pack["anchor"])) != pack["id"]
            or hashes(pack["classical"]) != info["classical"] or sha(path) != info["dataset_sha256"]):
        raise ValueError("Existing cache differs from the sealed ControlGym protocol")
    return info


def _prepare(env, ds):
    path = dataset(env, ds)
    dest = base(env, ds) / "anchor.pt"
    if dest.exists():
        return _validate_cache(env, ds, path, dest)
    audit = cg._native_audit(env)
    train = cg._split(env, ds, "train", cg.TRAIN_SIZE, cg.TRAIN_LENGTH)
    val = cg._split(env, ds, "val", cg.VAL_SIZE, cg.TRAIN_LENGTH)
    test = cg._split(env, ds, "test", N, cg.EVAL_LENGTH)
    splits = {"train": train, "validation": val, "test": test}
    row_ids = {name: [tensor_id(x) for x in split["initial"]] for name, split in splits.items()}
    initial = torch.cat([s["initial"] for s in splits.values()])
    unique = {key: len(torch.unique(initial.to(dtype), dim=0))
              for key, dtype in (("f64", torch.float64), ("f32", torch.float32))}
    if unique["f64"] != len(initial) or unique["f32"] != len(initial):
        raise ValueError("Repeated reset state. Preserve the failed job without replacing any seed")
    meta = dict(env=ENVS[env], spatial_dim=1, spatial_shape=[256], channels=1, num_sensors=10,
                observable_dim=3, action_dim=8, noise_std=cg.NOISE_STD, horizon=cg.TRAIN_LENGTH,
                test_horizon=cg.EVAL_LENGTH, protocol=cg.VERSION, sensor_idx=audit["sensors"],
                confirmation=VERSION)
    atomic(path, dict(meta=meta, train_100=train, val_id=val, test_id=test))
    anc, classical = cg._anchor(train, 32), cg._anchor(train, 16)
    if not torch.equal(anc["pod_basis"][:, :16], classical["pod_basis"]):
        raise ValueError("DMDc16 POD basis is misaligned")
    hid = hashes(anc)
    w, h = candidate.maps(anc["b_lin"])
    paired_noise = test["noise"][:, :cg.EVAL_LENGTH]
    pairing = hashes(dict(initial=test["initial"], reset_seeds=test["reset_seeds"], C=test["C"],
                          noise=paired_noise, zero=test["zero"], zero_native=test["zero_native"]))
    sensors = hashes(dict(C=test["C"].float(), mask=cg._mask("all", N, cg.EVAL_LENGTH), noise=paired_noise))
    info = dict(version=cg.VERSION, plan_id=ident(plan()), anchor=hid, anchor_id=ident(hid),
                classical=hashes(classical), dataset_sha256=sha(path), dataset_seed=ds, meta=meta, audit=audit,
                map_id=ident(hashes(dict(W=w, H=h))), pairing=pairing, sensor=sensors,
                initial_ids=row_ids, all_initial_unique=unique, split_sizes=[len(v) for v in row_ids.values()],
                test_unique=len(row_ids["test"]), evaluation_seed=test["obs_seed"],
                **{name: hashes(s) for name, s in splits.items()})
    atomic(dest, dict(id=info["anchor_id"], anchor=anc, classical=classical, info=info))
    atomic(base(env, ds) / "protocol.json", info)
    return info


def run(out, **cfg):
    stage = cfg["stage"]
    if cfg["ds"] not in DATA_SEEDS or cfg["ds"] == cg.DATA_SEED:
        raise ValueError("Confirmation uses separate, preallocated data seeds")
    if not any(task_config(t) == cfg for t in recipes("external_confirm_"+stage)):
        raise ValueError("Unregistered confirmation configuration")
    sources = execution_sources()
    env, ds = cfg["env"], cfg["ds"]
    path = Path(out) / "external_confirm.json"
    if stage == "prepare":
        info = _prepare(env, ds)
        record = dict(protocol_info=info)
        metrics = dict(anchor_id=info["anchor_id"], dataset_sha256=info["dataset_sha256"])
    else:
        pack = load(base(env, ds) / "anchor.pt")
        if pack["info"]["plan_id"] != cfg["plan_id"]:
            raise ValueError("Different confirmation anchor provenance")
        if stage in ("train", "observer"):
            if stage == "train":
                trained = training.train(env, ds, cfg["method"], cfg["seed"], epochs=cfg["epochs"],
                                         device=cfg["device"])
            else:
                options = {k: cfg[k] for k in ("env", "ds", "objective", "seed", "coverage", "sensors",
                                                "device", "updates")}
                trained = observer.train(out, **options)
            record = dict(training=trained)
            if stage == "observer":
                record["map_id"] = pack["info"]["map_id"]
            metrics = dict(state_id=trained["state_id"], anchor_id=trained["anchor_id"])
        else:
            if cfg["arm"].startswith("half."):
                record = candidate._evaluate(cfg)
            else:
                options = {k: cfg[k] for k in ("env", "ds", "method", "seed", "mode", "layout", "stage",
                                                "n", "horizon", "steps", "length")}
                record = cg._evaluate(**options, protocol=cg.VERSION)
            # The job ledger stores identities only. Scoring waits for the complete matrix.
            metrics = dict(anchor_id=record["anchor_id"], pair_id=record["pair_id"], sensor_id=record["sensor_id"])
    record["task"] = cfg
    record["execution_sources"] = sources
    atomic(path, record)
    return dict(**metrics, plan_id=cfg["plan_id"], execution_id=ident(sources),
                sha256=lf_digest(path), canonical_sha256=ident(record))
