"""Versioned recipes. All hyperparameter searches use development data only."""
from __future__ import annotations

import hashlib
import itertools
import json

ENV = dict(ks="ks1d_burnin", jets="ns2d_jets_switch", turb="ns2d_turb_switch", legacy="ns2d_jets")
FIXED = {"linear", "zero_res", "zero", "dmdc", "oracle"}
TRAIN = [101, 102, 103]


def job(kind, hypothesis, **cfg):
    key = dict(kind=kind, **cfg)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    label = "_".join(str(cfg[k]) for k in ("env", "ds", "method", "seed") if k in cfg)
    return dict(experiment_id=f"{kind}_{label}_{digest}", hypothesis=hypothesis, **key)


def schedules(env):
    return ["multi_jump", "drift"] if env in ("turb", "jets") else ["stationary"]


def recipe(phase, envs=("ks", "jets", "turb"), datasets=(42,), seeds=TRAIN):
    for env, ds in itertools.product(envs, datasets):
        if phase == "prepare":
            yield job("prepare", "One train-only anchor and classical controller for all arms.", env=env, ds=ds)
        elif phase == "train":
            for method in ("ph", "free", "gru", "linear", "zero_res", "lowrank"):
                for seed in ([42] if method in FIXED else seeds):
                    yield job("train", "Freeze representation and minibatch random stream before evaluation.",
                              env=env, ds=ds, method=method, seed=seed,
                              epochs=0 if method in FIXED else 60, device="cpu")
        else:
            yield from evaluation(phase, env, ds, seeds)


def evaluation(phase, env, ds, seeds):
    raise ValueError(f"Unknown phase: {phase}")
    yield
