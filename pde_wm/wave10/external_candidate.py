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


def half_action(p):
    """Apply the common policy, clipping BEFORE halving."""
    return -.5 * p.clamp(-1.2, 1.2)


class Policy:
    """The deployment interface exposes observations, masks and past actions only."""

    def __init__(self, task, pack, meta, w, h):
        env, ds, seed = task["env"], task["ds"], task["seed"]
        objective, method = task["objective"], task["method"]
        self.task, self.w = task, w
        self.net = self.filt = self.causal = self.warm = None
        self.dynamics_id = self.observer_id = None
        if method in ("linear", "ph"):
            self.net, ids = cg._controller(env, ds, method, 42 if method == "linear" else seed,
                                           pack, meta, cg.KEEP["all"])
            self.dynamics_id = ids["state_id"]
        if objective == "adaptive":
            if self.net is None or task["controller"] != "half":
                raise ValueError("Adaptive MPC is already present in the locked reference panel")
            self.filt = FrozenFilter(self.net)
        elif objective in OBJECTIVES:
            net, info = observer.restore_observer(env, ds, seed, objective, task["coverage"], task["sensors"])
            expected = {k: task[k] for k in ("env", "ds", "seed", "objective", "coverage", "sensors", "updates")}
            expected.update(anchor_id=pack["id"], stream_id=ident(pack["info"]["train"]))
            if any(info[k] != v for k, v in expected.items()):
                raise ValueError("Observer protocol differs from the training package")
            direction = torch.eye(w.shape[1]) if objective == "direct" else w
            if not torch.equal(net.direction, direction) or not torch.equal(net.hess, h/h.diagonal().mean()):
                raise ValueError("Observer learned a different projection")
            self.observer_id = info["state_id"]
            self.causal = observer.Causal(net)
        else:
            raise ValueError(objective)
        if task["controller"] == "mpc" and (objective == "direct" or self.net is None):
            raise ValueError("Latent MPC requires a state estimate and frozen dynamics")

    @torch.no_grad()
    def step(self, k, y, mask, prev):
        if self.causal is not None:
            post, p = self.causal.update(k, y, mask, prev)
            ok = torch.isfinite(self.causal.memory).all(0).all(-1)
            aux = dict(prior=torch.zeros_like(post), posterior=post, covariance_finite=ok)
        else:
            post, aux = self.filt.update(k, y, mask, prev)
            p = post @ self.w
        aux["covariance_finite"] &= torch.isfinite(p).all(-1)
        if self.task["controller"] == "half":
            action = half_action(p)
            planner = None
        elif self.task["controller"] == "mpc":
            plan, planner, _ = optimize(self.net, post, prev, self.warm, self.task["steps"], self.task["length"])
            action, self.warm = plan[:, 0], shifted(plan)
        else:
            raise ValueError(self.task["controller"])
        return action, post, p, aux, planner

    def mask_failed(self, alive):
        if self.filt is not None:
            self.filt.z = self.filt.z.masked_fill(~alive[:, None], 0.)
        if self.causal is not None:
            self.causal.memory.masked_fill_(~alive[None, :, None], 0.)
        if self.warm is not None:
            self.warm.masked_fill_(~alive[:, None, None], 0.)


def _evaluate(task):
    start = time.monotonic()
    env, ds, layout, n, horizon = (task[k] for k in ("env", "ds", "layout", "n", "horizon"))
    if task["device"] != "cpu" or layout not in ("all", "blackout"):
        raise ValueError("Expected the native CPU panel with ten sensors")
    pack = _pack(env, ds, task["coverage"], task["sensors"])
    info = pack["info"]
    data = load(dataset(env, ds))
    s = data["test_id"]
    if data["meta"] != info["meta"] or hashes(s) != info["test"]:
        raise ValueError("Test split mismatch")
    if not (0 < n <= len(s["initial"]) and 0 < horizon <= s["zero"].shape[1]):
        raise ValueError("Missing paired reference data")
    ids = s["reset_seeds"][:n]
    episodes, x = cg._initial(env, ids)
    mat = s["C"].float()
    if (not torch.equal(x, s["initial"][:n]) or not torch.equal(torch.from_numpy(episodes[0].C), s["C"])
            or horizon > episodes[0].n_steps):
        raise ValueError("Native reset, horizon or sensor mismatch")
    noise = s["noise"][:n, :horizon]
    mask = cg._mask(layout, n, horizon)
    pairing = hashes(dict(initial=x, reset_seeds=ids, C=s["C"], noise=noise,
                          zero=s["zero"][:n, :horizon], zero_native=s["zero_native"][:n, :horizon]))
    sensor = hashes(dict(mask=mask, C=mat, noise=noise))
    w, h = maps(pack["anchor"]["b_lin"])
    basis = pack["anchor"]["pod_basis"]
    policy = Policy(task, pack, data["meta"], w, h)
    direct = task["objective"] == "direct"
    prev, alive = torch.zeros(n, 8), torch.ones(n, dtype=torch.bool)
    threshold = 100. * x.square().mean(-1).clamp_min(1.)
    trace, control_s = [], 0.
    for k in range(horizon):
        y = ((x.float() @ mat.T) + noise[:, k]) * mask[:, k]
        tic = time.monotonic()
        action, post, p, aux, plan = policy.step(k, y, mask[:, k], prev)
        control_s += time.monotonic() - tic
        code = event_codes(y, aux, plan, action, x, x.new_zeros(n))
        execute = alive & (code == 0)
        x1, native, done, trunc, bad = cg._advance(episodes, x, action, execute, k+1)
        if done.any() and k+1 != horizon:
            raise ValueError("Unexpected episode termination")
        field = x1.square().mean(-1)
        effort = .01 * action.double().square().mean(-1)
        cost = field + effort
        code = event_codes(y, aux, plan, action, x1, cost)
        code[~alive] = 0
        physical = bad | (execute & (~torch.isfinite(cost) | (field > threshold)))
        # Direct observers have a task coordinate p and no latent field. Name this explicitly in the record.
        output_bad = alive & (~torch.isfinite(post).all(-1) | (post.abs() > 100.).any(-1))
        # Post hoc diagnostics use x_k only AFTER the action has been executed.
        residual = (p - (x.float() @ basis / len(basis)) @ w).double()
        proxy_regret = ((residual @ h.double()) * residual).sum(-1)
        l2 = x.new_full((n,), torch.nan)
        if not direct:
            l2 = ((post @ basis.T).double()-x).norm(dim=-1) / x.norm(dim=-1).clamp_min(1.e-12)
        saturation = (action.abs() >= 1.199999).float().mean(-1)
        trace.append(dict(field=field, effort=effort.masked_fill(~execute, torch.nan),
                          cost=cost, native=native, done=done, trunc=trunc, module=code,
                          physical=physical, latent=output_bad, saturated=saturation.masked_fill(~execute, torch.nan),
                          relative_l2=l2.masked_fill(~execute, torch.nan),
                          proxy_error=proxy_regret.masked_fill(~execute, torch.nan),
                          proxy_clip=(p.abs() >= 1.2).float().mean(-1).masked_fill(~execute, torch.nan),
                          action=action.masked_fill(~execute[:, None], torch.nan)))
        alive &= code == 0
        policy.mask_failed(alive)
        prev = action.masked_fill(~alive[:, None], 0.)
        x = x1.masked_fill(~alive[:, None], 0.)
        if (k+1) % 10 == 0:
            print(env, task["objective"], task["controller"], layout, k+1, int(alive.sum()), flush=True)
    panels, summary = {}, {}
    for length in sorted({min(20, horizon), horizon}):
        key = str(length)
        panels[key], summary[key] = cg._prefix(trace, s, length)
        for stat in ("proxy_error", "proxy_clip"):
            panels[key][stat] = list_finite(torch.stack([r[stat] for r in trace[:length]], 1).mean(1))
    return dict(task=task, pair_id=ident(pairing), pairing=pairing, sensor_id=ident(sensor), sensor=sensor,
                anchor_id=pack["id"], stream_id=ident(info["train"]), dataset_sha256=info["dataset_sha256"],
                map_id=ident(hashes(dict(W=w, H=h))), dynamics_id=policy.dynamics_id, observer_id=policy.observer_id,
                sensors=info["audit"]["sensors"], noise_std=cg.NOISE_STD, audit=info["audit"],
                evaluation_seed=s["obs_seed"], reset_seeds=ids.tolist(), native_limit=episodes[0].n_steps,
                initial_ids=[tensor_id(v) for v in s["initial"][:n]], output_space="p" if direct else "z",
                action_sha256=tensor_id(torch.stack([r["action"] for r in trace], 1)),
                control_s=control_s, elapsed_s=time.monotonic()-start, summary=summary, by_horizon=panels)
