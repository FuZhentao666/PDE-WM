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
        elif phase in ("banks", "solver_banks", "stress_banks", "confirm_banks"):
            spec = []
            if phase == "banks":
                spec.extend((s, "dev", 1, 1.) for s in schedules(env))
                spec.extend((s, "short", 1, 1.) for s in ["id", "ood"])
                if ds == 42 and env != "legacy":
                    spec.extend((s, "e4", 1, 1.) for s in schedules(env))
            if phase == "solver_banks":
                spec.extend((s, "e4", r, 1.) for s in schedules(env) for r in (2, 4))
            if phase == "stress_banks" and env in ("jets", "turb"):
                spec.extend(("drift", "dev", 1, x) for x in (.5, 1.5, 2.))
            if phase == "confirm_banks":
                spec.extend((s, "confirm", 1, 1.) for s in schedules(env))
            for sched, cohort, r, intensity in spec:
                yield job("bank", "Hold physical time, initial states and exogenous inputs fixed.",
                          env=env, ds=ds, schedule=sched, cohort=cohort, refine=r, intensity=intensity)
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
