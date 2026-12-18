"""Time-aligned closed-loop, action replay and solver diagnostics for Wave 10."""
from __future__ import annotations

import time
from pathlib import Path

import torch
from .bank import case, energy, effort, f_at, finite, step
from .common import (ROOT, atomic, base, checkpath, environment, hashes, ident, load, restore,
                     tensor_id)
from .filters import ClassicalFilter, FrozenFilter, norm
from .planning import optimize, shifted
from .telemetry import Spectrum, describe, event_codes, summarize


def _l2(pred, true):
    return norm(pred-true) / norm(true).clamp_min(1e-6)


def observation(pde, u, bank, k):
    return pde.observe_sparse(u, bank["meta"]["num_sensors"], noise_std=0.,
                              noise_override=bank["noise"][:, k], dropout_mask=bank["mask"][:, k],
                              sensor_coords=bank.get("sensor_coords"))


def simulate(bank, model=None, dmdc=None, *, mode="adaptive", policy="original", reg=None, scale=1.,
             steps=20, length=6, detail=True, oracle=False, actions=None, calibrated=None,
             save_states=False, observer=None):
    """A row indexed by k stores pre-action x_k/prior/posterior and post-action cost c(x_{k+1},a_k)."""
    pde = environment(bank["meta"], bank["refine"])
    n, h = bank["n"], bank["horizon"]
    u = bank["initial"].clone()
    fp, param = bank["forcing"], bank["param"]
    threshold = 100. * energy(u).clamp_min(1.)
    spec = Spectrum(pde) if detail else None
    filt = FrozenFilter(model, mode, calibrated, observer=observer) if model is not None else None
    if policy == "work":
        from .physical import maps
        project = maps(pde)[0]
        direction = model.pod_basis.T @ project
    classical = ClassicalFilter(dmdc) if dmdc is not None else None
    if policy == "fallback" and (filt is None or classical is None):
        raise ValueError("A fallback requires both controllers")
    prev = u.new_zeros(n, pde.action_dim)
    warm = None
    tracks, snapshots = {}, {}
    t0 = time.monotonic()
    if actions is not None and actions.shape != (n, h, pde.action_dim):
        raise ValueError("Replay action dimensions differ")
    j = u.new_zeros(n)
    for k in range(h):
        row = {}
        y = aux = planner = None
        with torch.no_grad():
            if k % 50 == 0:
                print(f"step {k}/{h} elapsed {time.monotonic()-t0:.1f}s", flush=True)
            if save_states and (k in (0, 1, 10, 20, 45, 50, 99, 100, 200, 250, 400, 480, 494) or k == h-6):
                snapshots[k] = u.clone()
            if detail:
                row.update(spec.measure(u))
                row.update(state_norm=norm(u), state_energy=energy(u))
                row["peak"] = u.abs().flatten(1).amax(-1)
            if filt is not None or classical is not None:
                y, mask = observation(pde, u, bank, k)
                if classical is not None:
                    classical_action, aux = classical.update(k, y, mask, prev)
                if filt is not None:
                    post, aux = filt.update(k, y, mask, prev, u if mode == "projection" else None)
                    pred = model.decode(post)
                    target = model.encode_privileged(u)
                    row["control_error"] = norm((post - target) @ filt.W.T)
                    row["latent_error"] = _l2(post, target)
                    row["prior_l2"] = _l2(model.decode(aux["prior"]), u)
                else:
                    pred = (aux["posterior"][:, :dmdc["d0"]] @ dmdc["D_pod"].T).float().view_as(u)
                row["rel_l2"] = _l2(pred, u)
                z = aux["posterior"]
                row["latent_flag"] = ~finite(z) | (z.abs() > 100.).any(-1)
                row.update({k1: v.float() for k1, v in aux.items() if v.ndim == 1})
                if detail:
                    row.update(prior=aux["prior"].float(), posterior=aux["posterior"].float(), y=y)
        if model is not None and policy == "work":
            estimate = post @ direction
            act = -scale * estimate.clamp(-1.2, 1.2)
            row["work_error"] = norm(estimate-u.flatten(1) @ project)
        elif model is not None or oracle:
            planner_length = length
            info = None
            if oracle:
                planner_length = min(length, bank["noise"].shape[1]-1-k)
                if fp is not None and fp.ndim == 3:
                    planner_length = min(planner_length, fp.shape[1]-k)
                suffix = fp[:, k:k+planner_length] if fp is not None and fp.ndim == 3 else fp
                info = pde, suffix, param
            plan, planner, _ = optimize(model, u if oracle else post, prev, warm=warm, steps=steps,
                                        length=planner_length, policy=policy, reg=reg,
                                        covariance=filt.p if filt is not None else None, oracle=info)
            warm = shifted(plan)
            act = plan[:, 0] * scale
            row.update(planner)
            if policy == "fallback":
                # Classical LQR is a deployable comparator. Use the common linear anchor
                # to veto first actions predicted to cost more than the LQR first action.
                f = model.belief_filter
                baseline = post @ f.a_lin.T + f.f_lin
                factor = .5 if pde.spatial_dim == 2 else 1.

                def one(a):
                    return factor * (baseline+a @ f.b_lin.T).square().sum(-1) + effort(a)

                use_lqr = one(act) > one(classical_action)
                act = torch.where(use_lqr[:, None], classical_action, act)
                row["fallback"] = use_lqr.float()
            if detail:
                row["plan"] = plan
        elif actions is not None:
            act = actions[:, k] * scale
        elif classical is not None:
            act = classical_action * scale
        else:
            act = torch.zeros_like(prev)

        with torch.no_grad():
            if filt is not None:
                forecast = model.dynamics.forward_step(post, act, return_aux=False)[0]
                factor = .5 if pde.spatial_dim == 2 else 1.
                row["predicted_one"] = factor*forecast.square().sum(-1) + effort(act)
            u1 = step(pde, u, act, f_at(fp, k), param)
            field, fee = energy(u1), effort(act)
            cost = field + fee
            j += cost
            row.update(field=field, cost=cost, effort=fee, cumulative=j.clone(), realized_one=cost,
                       action=act, action_norm=norm(act), action_change=norm(act-prev),
                       saturation=torch.where(finite(act), (act.abs() >= 1.2 - 1.e-5).float().mean(1), torch.nan),
                       physical_flag=~finite(u1) | ~torch.isfinite(j) | (field > threshold),
                       module=event_codes(y, aux, planner, act, u1, j))
            if filt is not None:
                row["forecast_l2"] = _l2(model.decode(forecast), u1)
            for key, val in row.items():
                tracks.setdefault(key, []).append(val.detach())
            prev, u = act, u1
    trace = {k: torch.stack(v, 1) for k, v in tracks.items()}
    # H comparisons use the actual posterior at H. No hidden use of x_{k+1} during planning.
    if filt is not None and bank["noise"].shape[1] > h:
        y, m = observation(pde, u, bank, h)
        end, _ = filt.update(h, y, m, prev, u if mode == "projection" else None)
        trace["terminal_rel_l2"] = _l2(model.decode(end), u)
    if save_states:
        snapshots[h] = u
    return trace, snapshots


@torch.no_grad()
def openloop_bound(net, initial, actions):
    """Stop only the diagnostic at the first invalid input per trajectory."""
    z = net.encode_privileged(initial)
    h0 = .5*z.square().sum(-1)
    total = torch.zeros_like(h0)
    live = finite(z)
    ratios, keep = [], []
    for a in actions.unbind(1):
        live = live & finite(a)
        z, aux = net.dynamics.forward_step(z, a, return_aux=True)
        total = total + aux["b_norm_sq_sample"]
        denom = h0 + net.dt_default/(4.*net.alpha_diss) * total
        ratio = (.5*z.square().sum(-1))/denom.clamp_min(1e-12)
        keep.append(live)
        ratios.append(torch.where(live, ratio, torch.nan))
    ok = torch.stack(keep, 1)
    ratio = torch.stack(ratios, 1)
    val = ratio[ok]
    return dict(finite_action_prefix=ok.sum(1).tolist(), observed_steps=len(val),
                nonfinite_prediction_steps=int((~torch.isfinite(val)).sum()),
                max_ratio=float(val.max()) if len(val) and torch.isfinite(val).all() else None,
                bound_violations=int((val > 1.0001).sum()))


def run(kind, out, *, env, ds, schedule, method, seed, cohort="dev", refine=1, intensity=1.,
        n=None, horizon=None, mask="all", noise_std=None, offset=0, train_ds=None,
        legacy=False, mode="adaptive", policy="original", reg=None, scale=1., steps=20, length=6,
        detail=True, save_states=False, source=None, objective="contrast", coverage="extended",
        observer_seed=None, sensors="default"):
    bank = case(env, ds, schedule, cohort, refine, intensity, n, horizon, mask, noise_std, offset)
    fit_ds = ds if train_ds is None else train_ds
    model, dmdc, actions = None, None, None
    extra = {}
    if kind == "replay":
        ref = ROOT / "jobs" / source / "status.json"
        import json
        status = json.loads(ref.read_text())
        assert status["status"] == "complete"
        origin = load(Path(status["artifact_path"]) / "trace.pt")
        if origin["input_id"] != bank["input_id"] or origin["offset"] != offset:
            raise ValueError("Action replay requires identical input IDs")
        actions = origin["trace"]["action"][:, :bank["horizon"]]
        extra["original_action_sha256"] = tensor_id(actions)
    else:
        if method not in ("zero", "dmdc", "oracle"):
            model, summary, path = restore(env, fit_ds, method, seed, legacy)
            extra.update(checkpoint=str(path), checkpoint_state=ident(hashes(model.state_dict())),
                         anchor_id=summary.get("anchor_id"), selected_epoch=summary["best_epoch"],
                         filter_id=ident(hashes(model.belief_filter.state_dict())))
        if method == "dmdc" or policy == "fallback":
            dmdc = load(base(env, fit_ds) / "anchor.pt")["dmdc"]
            extra["classical_id"] = ident(hashes(dmdc))
    if sensors != "default" or noise_std is not None:
        if legacy or mode in ("gate_state", "gate_task"):
            raise ValueError("Use matched models and an explicitly adapted filter with modified sensors")
        from .sensing import configure
        extra["measurement_model"] = configure(bank, fit_ds, model, dmdc, sensors, noise_std)
        if model is not None:
            extra.update(filter_id=ident(hashes(model.belief_filter.state_dict())))
    calibrated = observer = None
    if mode in ("gate_task", "gate_state"):
        from .calibration import fit
        calibrated, info = fit(model, env, fit_ds, mode)
        extra.update(info)
    if mode in ("observer", "subspace"):
        from .observer import Causal, restore_observer
        obs, info = restore_observer(env, fit_ds, observer_seed or seed, objective, coverage, sensors)
        if info["anchor_id"] != extra["anchor_id"]:
            raise ValueError("Observer must use the identical POD basis")
        extra["observer"] = info
        observer = Causal(obs, no_action=coverage == "noact")
    trace, snapshots = simulate(bank, model, dmdc, mode=mode, policy=policy, reg=reg, scale=scale,
                                steps=steps, length=length, detail=detail, oracle=method=="oracle",
                                actions=actions, save_states=save_states, calibrated=calibrated,
                                observer=observer)
    metrics = summarize(trace, bank)
    metrics.update(extra)
    metrics["action_sha256"] = tensor_id(trace["action"])
    if model is not None and method == "ph" and detail:
        metrics["openloop"] = openloop_bound(model, bank["initial"], trace["action"])
    if kind == "replay":
        # Count reliable replay length. Never complete a dead policy's suffix with substitute actions.
        finite_prefix = finite(actions.flatten(0,1)).reshape(len(actions), -1).int().cumprod(1).sum(1)
        metrics["valid_action_prefix"] = finite_prefix.tolist()
        if scale == 1. and refine == 1:
            expected = origin["trace"]["field"][:, :bank["horizon"]]
            obs = trace["field"]
            metrics["replay_bitwise_including_nan"] = bool(((expected == obs) | (expected.isnan() & obs.isnan())).all())
    atomic(out / "trace.pt", dict(trace=trace, snapshots=snapshots, input_id=bank["input_id"],
                                   pair_id=bank["pair_id"], offset=offset))
    print("end", metrics["module_counts"], metrics["by_horizon"][str(bank["horizon"])]["mean_gain"], flush=True)
    return metrics
