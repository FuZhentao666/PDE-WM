"""External transfer of causal observers using fitted DMDc input directions.

The actuator map of the nonlinear PDE is never queried. Current full training
fields supply labels. At deployment only C x + noise, masks and past actions
enter the observer, including in the blackout and open-loop MPC ablations.
"""
from __future__ import annotations

from pathlib import Path
import time

import torch

from . import external as cg
from . import observer
from .common import atomic, base, dataset, hashes, ident, load, sha, tensor_id
from .filters import FrozenFilter
from .planning import optimize, shifted
from .recipes import job
from .telemetry import event_codes, list_finite

VERSION = "cg_offline_dmdc_v1"
SENSORS = "cg_dmdc_v1"
OBJECTIVES = ("state", "contrast", "direct")
UPDATES = 800


def recipes(phase):
    if phase not in ("external_candidate_train", "external_candidate_eval"):
        raise ValueError(phase)
    for env in cg.ENV_IDS:
        cfg = dict(env=env, ds=cg.DATA_SEED, protocol=VERSION, coverage="offline", sensors=SENSORS,
                   updates=UPDATES)
        if phase == "external_candidate_train":
            for objective in OBJECTIVES:
                for seed in cg.MODEL_SEEDS:
                    yield job("external_candidate", "Fit one offline observer with a training-only DMDc proxy.",
                              stage="train", device="cuda", method=objective, objective=objective,
                              seed=seed, **cfg)
            continue
        cfg.update(stage="eval", device="cpu", n=cg.TEST_SIZE, horizon=cg.EVAL_LENGTH,
                   length=cg.LENGTH, steps=cg.STEPS)
        for layout in ("all", "blackout"):
            # Same action law for the learned observers and the frozen adaptive Kalman filters.
            controls = [("observer", obj, "half") for obj in OBJECTIVES]
            controls += [(dynamics, "adaptive", "half") for dynamics in ("linear", "ph")]
            if layout == "all":
                controls += [(d, obj, "mpc") for d in ("linear", "ph") for obj in ("state", "contrast")]
            for method, objective, controller in controls:
                seeds = (42,) if method == "linear" and objective == "adaptive" else cg.MODEL_SEEDS
                for seed in seeds:
                    yield job("external_candidate", "Separate observer loss, dynamics and action law on ControlGym.",
                              method=method, objective=objective, controller=controller, layout=layout,
                              seed=seed, **cfg)


def maps(b_lin):
    """Fit no PDE parameters here. Minimize ||z+B u||²+.01 mean(u²) with B from train DMDc."""
    b = b_lin.double()
    m = b.shape[1]
    h = b.T @ b + .01 / m * torch.eye(m, dtype=b.dtype, device=b.device)
    w = torch.linalg.solve(h, b.T).T
    return w.float(), h.float()


def _pack(env, ds, coverage, sensors):
    if env not in cg.ENV_IDS or coverage != "offline" or sensors != SENSORS:
        raise ValueError("Only the ten-sensor offline ControlGym bank is supported")
    pack = load(base(env, ds) / "anchor.pt")
    if (pack["info"]["version"] != cg.VERSION or pack["info"]["dataset_seed"] != ds
            or ident(hashes(pack["anchor"])) != pack["id"] or pack["id"] != pack["info"]["anchor_id"]):
        raise ValueError("ControlGym anchor mismatch")
    return pack


@torch.no_grad()
def labels(env, ds, coverage, sensors=SENSORS):
    """Called by observer.train on the matched train split only."""
    pack = _pack(env, ds, coverage, sensors)
    train = load(dataset(env, ds))["train_100"]
    if hashes(train) != pack["info"]["train"]:
        raise ValueError("Unexpected training split")
    basis = pack["anchor"]["pod_basis"]
    w, h = maps(pack["anchor"]["b_lin"])
    field = train["u"].flatten(2)
    z = field @ basis / len(basis)
    clean = field @ train["C"].float().T
    if not torch.equal(clean + train["noise"], train["y_sparse"]):
        raise ValueError("Official observation operator disagrees with training bank")
    payload = dict(clean=clean, z=z, work=z @ w, action=train["a"],
                   valid=torch.ones_like(z[:, :, 0], dtype=torch.bool))
    return payload, w, h, ident(pack["info"]["train"]), pack["id"], pack["info"]["meta"]["noise_std"]


def run(out, **cfg):
    task = dict(cfg)
    if task["protocol"] != VERSION or task["ds"] != cg.DATA_SEED or task["env"] not in cg.ENV_IDS:
        raise ValueError("Unregistered external observer task")
    path = Path(out) / "external_candidate.json"
    if task["stage"] == "train":
        if task["method"] != task["objective"] or task["objective"] not in OBJECTIVES:
            raise ValueError("Unknown observer objective")
        options = {k: task[k] for k in ("env", "ds", "seed", "objective", "coverage", "sensors",
                                         "device", "updates")}
        info = observer.train(out, **options)
        pack = _pack(task["env"], task["ds"], task["coverage"], task["sensors"])
        w, h = maps(pack["anchor"]["b_lin"])
        record = dict(task=task, training=info, map_id=ident(hashes(dict(W=w, H=h))))
        summary = dict(state_id=info["state_id"], final=info["final"], anchor_id=info["anchor_id"])
    elif task["stage"] == "eval":
        record = _evaluate(task)
        summary = dict(summary=record["summary"], pair_id=record["pair_id"],
                       observer_id=record["observer_id"], dynamics_id=record["dynamics_id"])
    else:
        raise ValueError(task["stage"])
    atomic(path, record)
    return dict(**summary, map_id=record["map_id"], sha256=sha(path))
