"""External development panel using unmodified ControlGym 1.0.0 reset and step.

Each episode owns an independent instance. We query C x_k + paired sensor
noise before deciding a_k. ControlGym's step returns an observation of the
PRE-transition field, so feeding it to the next decision would add a lag.
Neither the future state nor the native step observation enters the policy.
"""
from __future__ import annotations

import importlib.metadata
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pde_wm.models.route_b_ph_wm import fit_pod_dmdc_anchor
from scripts.run_experiment import build_method
from .common import (ENVS, METHODS, atomic, attach, base, dataset, hashes,
                     ident, load, restore, sha, tensor_id, verify_anchor)
from .filters import FrozenFilter
from .planning import optimize, shifted
from .recipes import job
from .telemetry import MODULES, list_finite, describe, event_codes, signed_first

ENV_IDS = dict(cg_burgers="burgers", cg_ac="allen_cahn", cg_ks="kuramoto_sivashinsky")
VERSION = "controlgym_1.0.0_official_reset_v1"
DATA_SEED = 361027
MODEL_SEEDS = (101, 102, 103)
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 160, 32, 64
TRAIN_LENGTH, EVAL_LENGTH = 20, 100
NOISE_STD = .5
LENGTH, STEPS = 6, 20
KEEP = {"all": list(range(10)), "partial4": [0, 3, 6, 9], "blackout": list(range(10)),
        "unobserved": list(range(10)), "offset4": [1, 3, 5, 7]}
BASELINES = ("linear", "dmdc16", "lqr32")
LEARNED = ("ph", "free", "lowrank", "gru")


def recipes(phase):
    """Boundary between phases is a global barrier on a sharded cluster."""
    if phase not in ("external_prepare", "external_train", "external_pilot",
                     "external_eval", "external_layout"):
        raise ValueError(phase)
    for env in ENV_IDS:
        cfg = dict(env=env, ds=DATA_SEED, protocol=VERSION, device="cpu")
        if phase == "external_prepare":
            yield job("external", "Lock native reset distributions, train-only POD and paired noise.",
                      stage="prepare", method="data", seed=DATA_SEED, **cfg)
            continue
        if phase == "external_train":
            for method in (*LEARNED, "linear"):
                for seed in ((42,) if method == "linear" else MODEL_SEEDS):
                    yield job("external", "Fit one checkpoint per dynamics seed without test information.",
                              stage="train", method=method, seed=seed, epochs=0 if method == "linear" else 60, **cfg)
            continue
        pilot = phase == "external_pilot"
        layouts = ("all", "partial4", "blackout", "unobserved")
        if pilot:
            layouts = ("partial4",)
        elif phase == "external_layout":
            layouts = ("offset4",)
        for layout in layouts:
            arms = [(m, "adaptive") for m in (*BASELINES, *LEARNED)]
            arms += [("ph", "fixed"), ("ph", "no_history")]
            if layout == "unobserved":
                arms = [("linear", "prior_only"), ("ph", "prior_only")]
            if pilot:
                arms = [(m, "adaptive") for m in ("linear", "dmdc16", "ph", "free", "gru")]
            for method, mode in arms:
                seeds = (42,) if method in BASELINES else MODEL_SEEDS
                for seed in seeds[:1] if pilot else seeds:
                    yield job("external", "Test transfer to native ControlGym tasks under paired partial observation.",
                              stage="pilot" if pilot else "eval", method=method, mode=mode, seed=seed,
                              layout=layout, n=16 if pilot else TEST_SIZE, horizon=20 if pilot else EVAL_LENGTH,
                              length=LENGTH, steps=STEPS, **cfg)


def native(env, seed):
    """Load the official implementation or fail. No surrogate or synthetic fallback."""
    import controlgym
    if importlib.metadata.version("controlgym") != "1.0.0":
        raise RuntimeError("This protocol requires controlgym==1.0.0")
    raw = controlgym.make(ENV_IDS[env], seed=int(seed))
    measured = (raw.n_state, raw.n_action, raw.n_observation, raw.process_noise_cov,
                raw.sensor_noise_cov, raw.action_limit)
    if measured != (256, 8, 10, 0., NOISE_STD**2, np.inf):
        raise ValueError(f"Unexpected default ControlGym parameters {measured}")
    if not (np.array_equal(raw.Q, np.eye(256)) and np.array_equal(raw.R, np.eye(8))
            and not np.any(raw.target_state) and np.array_equal(raw.C, np.eye(256)[::25][:10])):
        raise ValueError("ControlGym cost or sensor matrix has changed")
    return raw


def _initial(env, ids):
    episodes, states = [], []
    for index in ids:
        raw = native(env, int(index))
        _, info = raw.reset(seed=int(index))
        if raw.step_count != 0 or not np.array_equal(raw.state, info["state"]):
            raise ValueError("Unexpected reset semantics")
        episodes.append(raw)
        states.append(np.array(info["state"], dtype=np.float64, copy=True))
    return episodes, torch.from_numpy(np.stack(states))


def _advance(episodes, current, action, alive, count):
    """Return x_(k+1), -native reward, terminal flags and policy-independent solver failures."""
    values = torch.full_like(current, torch.nan)
    reward_cost = current.new_full((len(current),), torch.nan)
    terminated = torch.zeros(len(current), dtype=torch.bool)
    truncated, failed = terminated.clone(), terminated.clone()
    controls = action.detach().double().numpy()
    expected = current.square().sum(-1) + action.double().square().sum(-1)
    for i in alive.nonzero().flatten().tolist():
        raw = episodes[i]
        if raw.step_count != count-1 or not np.array_equal(raw.state, current[i].numpy()):
            raise ValueError("Trajectory/state timestamp mismatch")
        if not np.isfinite(controls[i]).all() or np.max(np.abs(controls[i])) > 1.200001:
            raise ValueError("Action violates the project bound")
        try:
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                _, reward, done, trunc, info = raw.step(controls[i])
        except (FloatingPointError, OverflowError):
            failed[i] = True
            continue
        terminated[i], truncated[i] = bool(done), bool(trunc)
        if bool(done) != (count == raw.n_steps) or raw.step_count != count:
            raise RuntimeError("ControlGym termination timestamp changed")
        if trunc or not np.isfinite(reward) or not np.isfinite(info["state"]).all():
            failed[i] = True
            continue
        if not np.isclose(-reward, float(expected[i]), atol=1e-9, rtol=1e-11):
            raise RuntimeError("ControlGym changed its pre-transition reward")
        reward_cost[i] = -float(reward)
        values[i].copy_(torch.from_numpy(info["state"]))
    return values, reward_cost, terminated, truncated, failed


def _seeds(env, ds, split, n):
    # Nonoverlapping blocks of 1,000 official resets per split in each task.
    origin = ds * 10000 + 3000 * list(ENV_IDS).index(env) + {"train": 0, "val": 1000, "test": 2000}[split]
    if not 0 < n <= 1000:
        raise ValueError(n)
    return torch.arange(origin, origin+n, dtype=torch.int64), origin + 101, origin + 211


def _fields(x):
    return torch.stack((x.square().mean(-1), (x.roll(-1, -1)-x).square().mean(-1), x.abs().amax(-1)), -1)


def _split(env, ds, split, n, horizon, *, reference=False):
    ids, act_seed, obs_seed = _seeds(env, ds, split, n)
    raws, u = _initial(env, ids)
    start = u.clone()
    mat = torch.from_numpy(raws[0].C.copy())
    zero = reference or split == "test"
    controls = torch.zeros(n, horizon, 8)
    if not zero:
        controls.uniform_(-1.1, 1.1, generator=torch.Generator().manual_seed(act_seed))
    noise = NOISE_STD * torch.randn(n, horizon+1, 10, generator=torch.Generator().manual_seed(obs_seed))
    alive = torch.ones(n, dtype=torch.bool)
    states = [u]
    native_cost, stops, clipped, failed = [], [], [], []
    for k in range(horizon):
        u, cost, done, trunc, bad = _advance(raws, u, controls[:, k], alive, k+1)
        if done.any() and k+1 != horizon:
            raise ValueError("Requested horizon extends past termination")
        if bad.any() and not zero:
            raise FloatingPointError(f"Nonfinite {split} rows, no dropping or resampling")
        states.append(u)
        native_cost.append(cost)
        stops.append(done)
        clipped.append(trunc)
        failed.append(bad)
        alive &= ~bad
        if (k+1) % 10 == 0:
            print(env, split, "step", k+1, flush=True)
    x = torch.stack(states, dim=1)
    out = dict(initial=start, reset_seeds=ids, obs_seed=obs_seed, noise=noise, C=mat)
    if zero:
        ref = x[:, 1:].square().mean(-1)
        out.update(zero=ref, zero_native=torch.stack(native_cost, 1),
                   zero_done=torch.stack(stops, 1), zero_truncated=torch.stack(clipped, 1),
                   zero_failure=torch.stack(failed, 1) | (ref > 100 * start.square().mean(-1).clamp_min(1)[:, None]))
    else:
        y = x.float() @ mat.float().T + noise
        out.update(a=controls, u=x.float().unsqueeze(2), q=_fields(x.float()), act_seed=act_seed,
                   y_sparse=y, mask=torch.ones_like(y))
    return out


def _native_audit(env):
    """Check two runs of the same reset and bounded action stream using the public API."""
    a = native(env, 717)
    b = native(env, 718)
    first = a.reset(seed=739)[0]
    duplicate = b.reset(seed=739)[0]
    if not np.array_equal(first, duplicate) or not np.array_equal(a.state, b.state):
        raise RuntimeError("Equal reset seeds produced inconsistent outcomes")
    actions = np.random.default_rng(731).uniform(-1.2, 1.2, size=(3, 8))
    errors = []
    for act in actions:
        before = a.state.copy()
        obs, reward, term, trunc, info = a.step(act)
        obs2, reward2, term2, trunc2, info2 = b.step(act)
        if not (np.array_equal(obs, obs2) and np.array_equal(info["state"], info2["state"])
                and (reward, term, trunc) == (reward2, term2, trunc2)):
            raise ValueError("Official step not deterministic under paired resets")
        errors.append(float(abs(-reward - (before @ before + act @ act))))
    return dict(solver=type(a).__name__, controlgym="1.0.0", steps=int(a.n_steps),
                observation_std=float(a.sensor_noise_cov**.5), process_cov=float(a.process_noise_cov),
                sample_time=float(a.sample_time), integration_time=float(a.integration_time),
                actual_substeps=int(a.sample_time // a.integration_time), repeated_steps=len(errors),
                max_reward_error=max(errors), sensors=np.argmax(a.C, axis=1).tolist())


def _anchor(train, d):
    torch.manual_seed(20301)
    return fit_pod_dmdc_anchor(train["u"], train["a"],
                               lambda u: u.flatten(1) @ train["C"].float().T, d, NOISE_STD)


def _prepare(env, ds):
    path = dataset(env, ds)
    panel = base(env, ds) / "anchor.pt"
    if panel.exists() and path.exists():
        saved = load(panel)
        info = saved["info"]
        if info["version"] != VERSION or info["dataset_sha256"] != sha(path):
            raise ValueError("A different cache already occupies this location")
        if ident(hashes(saved["anchor"])) != saved["id"] or hashes(saved["classical"]) != info["classical"]:
            raise ValueError("Damaged cached anchor")
        return info
    audit = _native_audit(env)
    train = _split(env, ds, "train", TRAIN_SIZE, TRAIN_LENGTH)
    val = _split(env, ds, "val", VAL_SIZE, TRAIN_LENGTH)
    test = _split(env, ds, "test", TEST_SIZE, EVAL_LENGTH)
    init = torch.cat([s["initial"] for s in (train, val, test)])
    unique = {precision: len(torch.unique(init.to(dtype), dim=0))
              for precision, dtype in (("f64", torch.float64), ("f32", torch.float32))}
    if unique["f64"] != len(init):
        raise ValueError("Repeated initial states require clustered inference and a leakage check")
    meta = dict(env=ENVS[env], spatial_dim=1, spatial_shape=[256], channels=1, num_sensors=10,
                observable_dim=3, action_dim=8, noise_std=NOISE_STD, horizon=TRAIN_LENGTH,
                test_horizon=EVAL_LENGTH, protocol=VERSION, sensor_idx=audit["sensors"])
    atomic(path, dict(meta=meta, train_100=train, val_id=val, test_id=test))
    anc, classical = _anchor(train, 32), _anchor(train, 16)
    # The first 16 POD directions must agree exactly up to the fit's FP32 cast.
    if not torch.equal(anc["pod_basis"][:, :16], classical["pod_basis"]):
        raise RuntimeError("Different POD basis in classical fit")
    hid = hashes(anc)
    info = dict(version=VERSION, train=hashes(train), validation=hashes(val), test=hashes(test),
                anchor_id=ident(hid), anchor=hid, classical=hashes(classical), dataset_sha256=sha(path),
                all_initial_unique=unique, split_sizes=[TRAIN_SIZE, VAL_SIZE, TEST_SIZE],
                test_unique=len(torch.unique(test["initial"], dim=0)), meta=meta, audit=audit,
                evaluation_seed=test["obs_seed"], dataset_seed=ds,
                zero_nonfinite=int((~torch.isfinite(test["zero"])).any(1).sum()))
    atomic(panel, dict(id=info["anchor_id"], anchor=anc, classical=classical, info=info))
    atomic(base(env, ds) / "protocol.json", info)
    return info


def run(out, *, stage, env, ds, method, seed, protocol, device="cpu", **cfg):
    from .training import train

    if protocol != VERSION or env not in ENV_IDS or ds != DATA_SEED or device != "cpu":
        raise ValueError("Unknown external protocol or device")
    path = Path(out) / "external.json"
    task = dict(stage=stage, protocol=protocol, env=env, ds=ds, method=method, seed=seed, **cfg)
    if stage == "prepare":
        info = _prepare(env, ds)
        atomic(path, dict(task=task, protocol_info=info))
        return {k: info[k] for k in ("anchor_id", "dataset_sha256", "all_initial_unique",
                                      "test_unique", "zero_nonfinite", "evaluation_seed")}
    if stage == "train":
        res = train(env, ds, method, seed, device=device, **cfg)
        atomic(path, dict(task=task, training=res))
        return res
    if stage not in ("eval", "pilot"):
        raise ValueError(stage)
    record = _evaluate(**task)
    atomic(path, record)
    return dict(summary=record["summary"], pair_id=record["pair_id"],
                anchor_id=record["anchor_id"], state_id=record["state_id"], sha256=sha(path))


@torch.no_grad()
def _restrict(net, anc, rows):
    """Use the exact marginal observation model, including correlated POD error."""
    f = net.belief_filter
    rows = list(rows)
    if len(set(rows)) != len(rows) or not rows:
        raise ValueError("A nonempty subset of distinct sensor rows is required")
    sub = dict(anc, c_site=anc["c_site"][rows], r_obs_cov=anc["r_obs_cov"][rows][:, rows],
               r_obs_var=anc["r_obs_var"][rows])
    if rows != list(range(len(anc["c_site"]))):
        f.obs_dim = len(rows)
        for name in ("c_site", "r_obs_cov", "r_obs_var"):
            setattr(f, name, sub[name].clone())
        f.k_fixed = sub["c_site"].T.new_zeros(f.latent_dim, len(rows))
        f.set_linear_anchor(sub)  # DARE gain must use the reduced C and R as well
    verify_anchor(net, sub)
    return ident(hashes(dict(C=f.c_site, R=f.r_obs_cov, K=f.k_fixed)))


def _controller(env, ds, method, seed, pack, meta, rows):
    classical = method == "dmdc16"
    anc = pack["classical" if classical else "anchor"]
    if hashes(anc) != pack["info"]["classical" if classical else "anchor"]:
        raise ValueError("Anchor does not match the prepared protocol")
    if classical:
        torch.manual_seed(42)
        net = build_method(METHODS["linear"], meta, torch.device("cpu"), latent_dim=16)
        attach(net, anc)
        net.eval().requires_grad_(False)
        state_id = ident(hashes(anc))
    else:
        base_method = "linear" if method == "lqr32" else method
        net, ckpt, _ = restore(env, ds, base_method, seed)
        if ckpt["split_id"] != ident(pack["info"]["train"]) or ckpt["dataset_seed"] != ds:
            raise ValueError("Checkpoint trained on another dataset")
        state_id = ckpt["state_id"]
        if ident(hashes(net.state_dict())) != state_id:
            raise ValueError("Checkpoint tensor hash mismatch")
    measurement_id = _restrict(net, anc, rows)
    return net, dict(state_id=state_id, anchor_id=ident(hashes(anc)),
                     measurement_id=measurement_id, latent_dim=net.belief_filter.latent_dim)


@torch.no_grad()
def _affine_lqr(a, b, f, length):
    """First affine feedback for sum(||z_next||^2 + .01 mean(a^2))."""
    if length < 1:
        raise ValueError(length)
    a, b, f = a.double(), b.double(), f.double()
    d, m = b.shape
    q, r = torch.eye(d, dtype=a.dtype), .01 / m * torch.eye(m, dtype=a.dtype)
    p, v = torch.zeros_like(a), torch.zeros_like(f)
    for _ in range(length):
        w = q + p
        t = v + w @ f
        h = r + b.T @ w @ b
        gain = torch.linalg.solve(h, b.T @ w @ a)
        bias = torch.linalg.solve(h, b.T @ t)
        closed = a - b @ gain
        p, v = a.T @ w @ closed, closed.T @ t
        p = .5 * (p + p.T)
    return gain, bias


def _mask(layout, n, horizon):
    mask = torch.ones(n, horizon, len(KEEP[layout]))
    if layout == "unobserved":
        mask.zero_()
    elif layout == "blackout":
        # The first block is inside H20. H100 includes two further blocks and recovery.
        for start in (10, 40, 70):
            mask[:, start:start+10] = 0.
    return mask


@torch.no_grad()
def _observe(filt, k, previous, field, mat, noise, mask):
    """Take a pre-action measurement. The prior-only arm never reads field."""
    if filt.mode == "prior_only":
        if k:
            post = filt.net.dynamics.forward_step(filt.z, previous, return_aux=False)[0]
        else:
            post = filt.f.mu0_prior.expand(len(previous), -1)
        filt.z = post
        aux = dict(prior=post, posterior=post, covariance_finite=torch.ones(len(post), dtype=torch.bool))
        return None, post, aux
    y = ((field.float() @ mat.T) + noise) * mask
    post, aux = filt.update(k, y, mask, previous)
    return y, post, aux


def _prefix(rows, ref, h):
    def part(key):
        return torch.stack([row[key] for row in rows[:h]], dim=1)

    def zero(key):
        return ref[key][:len(rows[0]["field"]), :h]

    j = part("cost").sum(1)
    j0 = zero("zero").sum(1)
    native_j = part("native").sum(1)
    native_j0 = zero("zero_native").sum(1)
    valid = torch.isfinite(j0) & (j0 > 0) & torch.isfinite(j)
    gain = torch.where(valid, 100. * (j0-j) / j0, torch.nan)
    fail = ~torch.isfinite(gain)
    module = part("module")
    first = signed_first(module != 0)
    cause = module[torch.arange(len(first)), (first - 1).clamp(min=0)]
    phys, lat = part("physical").any(1), part("latent").any(1)
    data = dict(raw_cost=list_finite(j), zero_cost=list_finite(j0),
                native_cost=list_finite(native_j), zero_native=list_finite(native_j0),
                field_cost=list_finite(part("field").sum(1)), effort_cost=list_finite(part("effort").sum(1)),
                saturation=list_finite(part("saturated").mean(1)),
                relative_l2=list_finite(part("relative_l2").mean(1)),
                gain_pct=list_finite(gain), first_invalid=first.tolist(),
                first_module=[MODULES[c] for c in cause.tolist()],
                first_physical=signed_first(part("physical")).tolist(),
                first_latent=signed_first(part("latent")).tolist(),
                physical_failure=phys.tolist(), latent_failure=lat.tolist(),
                terminated=part("done").any(1).tolist(), truncated=part("trunc").any(1).tolist(),
                zero_failure=zero("zero_failure").any(1).tolist(),
                zero_terminated=zero("zero_done").any(1).tolist(),
                zero_truncated=zero("zero_truncated").any(1).tolist())
    totals = dict(mean_gain_pct=describe(gain), mean_cost=describe(j), mean_zero_cost=describe(j0),
                  n=len(gain), nonfinite=int(fail.sum()), latent=int(lat.sum()), physical=int(phys.sum()),
                  negative_or_nonfinite=int(((gain < 0) | fail).sum()), terminated=sum(data["terminated"]),
                  truncated=sum(data["truncated"]), modules=dict(Counter(data["first_module"])))
    return data, totals


def _evaluate(*, env, ds, method, seed, mode, stage, layout, n, horizon, length, steps, protocol):
    t0 = time.monotonic()
    pilot = stage == "pilot"
    if method not in (*BASELINES, *LEARNED) or (mode == "prior_only") != (layout == "unobserved"):
        raise ValueError("Unknown method or inconsistent sensing")
    task = dict(stage=stage, protocol=protocol, env=env, ds=ds, method=method, seed=seed, mode=mode,
                layout=layout, n=n, horizon=horizon, length=length, steps=steps)
    pack = load(base(env, ds) / "anchor.pt")
    info = pack["info"]
    data = load(dataset(env, ds))
    s = data["val_id" if pilot else "test_id"]
    if (info["version"] != protocol or data["meta"] != info["meta"] or
            hashes(s) != info["validation" if pilot else "test"]):
        raise ValueError("Evaluation bank differs from the frozen protocol")
    if not (0 < n <= len(s["initial"]) and 0 < horizon < s["noise"].shape[1]):
        raise ValueError("Evaluation exceeds prepared bank")
    ref = _split(env, ds, "val", n, horizon, reference=True) if pilot else s
    ids = s["reset_seeds"][:n]
    episodes, x = _initial(env, ids)
    if (not torch.equal(x, s["initial"][:n]) or not torch.equal(x, ref["initial"][:n])
            or not torch.equal(torch.from_numpy(episodes[0].C), s["C"])):
        raise ValueError("Native reset or sensors differ across paired arms")
    if horizon > episodes[0].n_steps:
        raise ValueError("Cannot evaluate beyond the native episode")
    keep = KEEP[layout]
    full_noise = s["noise"][:n, :horizon]
    noise, mat = full_noise[:, :, keep], s["C"].float()[keep]
    mask = _mask(layout, n, horizon)
    pairing = hashes(dict(initial=x, reset_seeds=ids, C=s["C"], noise=full_noise,
                          zero=ref["zero"][:n, :horizon], zero_native=ref["zero_native"][:n, :horizon]))
    sensor = hashes(dict(mask=mask, C=mat, noise=noise))
    net, identity = _controller(env, ds, method, seed, pack, data["meta"], keep)
    filt = FrozenFilter(net, mode)
    lqr = method in ("dmdc16", "lqr32")
    if lqr:
        f = filt.f
        gain, bias = _affine_lqr(f.a_lin, f.b_lin, f.f_lin, length)
    alive = torch.ones(n, dtype=torch.bool)
    prev = torch.zeros(n, 8)
    warm = None
    threshold = 100. * x.square().mean(-1).clamp_min(1.)
    trace, planning_s = [], 0.
    for k in range(horizon):
        y, post, aux = _observe(filt, k, prev, x, mat, noise[:, k], mask[:, k])
        start = time.monotonic()
        if lqr:
            action = (-(post.double() @ gain.T + bias)).clamp(-1.2, 1.2).float()
            planner = None
        else:
            plan, planner, _ = optimize(net, post, prev, warm, steps, length, covariance=filt.p)
            action = plan[:, 0]
            warm = shifted(plan)
        planning_s += time.monotonic()-start
        # Exclude invalid planner rows before stepping. Keep them in every denominator.
        code = event_codes(y, aux, planner, action, x, x.new_zeros(n))
        execute = alive & (code == 0)
        x1, native_cost, done, trunc, bad = _advance(episodes, x, action, execute, k+1)
        if done.any() and k+1 != horizon:
            raise ValueError("Unexpected native early termination")
        field = x1.square().mean(-1)
        effort = .01 * action.double().square().mean(-1)
        cost = field + effort
        code = event_codes(y, aux, planner, action, x1, cost)
        code[~alive] = 0  # Only the original failure contributes an event.
        physical = bad | (execute & (~torch.isfinite(cost) | (field > threshold)))
        latent = alive & (~torch.isfinite(post).all(-1) | (post.abs() > 100.).any(-1))
        reconstructed = post @ net.pod_basis.T  # post hoc only, never passed to a controller
        error = (reconstructed.double()-x).norm(dim=-1) / x.norm(dim=-1).clamp_min(1.e-12)
        saturation = (action.abs() >= 1.199999).float().mean(-1)
        trace.append(dict(field=field, effort=effort.masked_fill(~execute, torch.nan),
                          cost=cost, native=native_cost, done=done, trunc=trunc, module=code,
                          physical=physical, latent=latent, saturated=saturation.masked_fill(~execute, torch.nan),
                          relative_l2=error.masked_fill(~execute, torch.nan),
                          action=action.masked_fill(~execute[:, None], torch.nan)))
        alive &= (code == 0)
        prev = action.masked_fill(~alive[:, None], 0.)
        x = x1.masked_fill(~alive[:, None], 0.)
        filt.z = post.masked_fill(~alive[:, None], 0.)
        if warm is not None:
            warm = warm.masked_fill(~alive[:, None, None], 0.)
        if (k+1) % 10 == 0:
            print(env, method, mode, layout, k+1, "alive", int(alive.sum()), flush=True)

    by_horizon, summary = {}, {}
    for h in sorted({min(20, horizon), horizon}):
        by_horizon[str(h)], summary[str(h)] = _prefix(trace, ref, h)
    return dict(task=task, **identity, pair_id=ident(pairing), pairing=pairing, sensor_id=ident(sensor),
                sensor=sensor, sensors=[info["meta"]["sensor_idx"][i] for i in keep],
                evaluation_seed=s["obs_seed"], reset_seeds=ids.tolist(),
                initial_ids=[tensor_id(u) for u in s["initial"][:n]], dataset_sha256=info["dataset_sha256"],
                action_sha256=tensor_id(torch.stack([r["action"] for r in trace], 1)),
                native_limit=episodes[0].n_steps, audit=info["audit"], noise_std=NOISE_STD,
                planner="affine_lqr_clipped" if lqr else "projected_adam",
                planning_s=planning_s, elapsed_s=time.monotonic()-t0, summary=summary, by_horizon=by_horizon)
