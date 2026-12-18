"""Common-state action selection and optimization-path diagnostics for Wave 10.

The planner and all filters consume only the chosen physical history. Solver
labels, analytic decomposition and the POD oracle are evaluated afterwards.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import time
from pathlib import Path

METHODS = ("linear", "free", "gru", "ph")
BUDGETS = (1, 2, 5, 10, 20, 40)
PH_MODES = ("adaptive", "fixed", "fixed0", "adaptive0", "mix0.25", "mix0.5", "mix0.75",
            "clip", "no_history", "no_update")
PROTOCOL = "decision-v1"


def recipes(phase, envs, datasets, seeds):
    """Keep the torch runtime out of the orchestration process."""
    from .recipes import job, schedules
    if phase not in {"decision_pilot", "decision_dev", "decision_dmdc", "decision_long"}:
        raise ValueError(phase)
    ref = "dmdc" if phase == "decision_dmdc" else "zero"
    span = 500 if phase in {"decision_dmdc", "decision_long"} else 100
    size = 64 if phase == "decision_dev" else 16
    for offset in range(0, size, 4):
        for ds in datasets:
            for seed in (seeds if phase == "decision_dev" else seeds[:1]):
                for env in envs:
                    yield job("decision", "Separate common-state action selection, filter compensation "
                              "and planner exploitation from closed-loop distribution shift.",
                              env=env, ds=ds, schedule=schedules(env)[0], seed=seed, n=4,
                              offset=offset, span=span, reference=ref, cohort="dev",
                              length=6, iterations=40, random_count=23, local_count=8,
                              protocol=PROTOCOL)


def _windows(span, length):
    """State indices, before the action. Match the registered blackout window."""
    if length < 1 or span < 2*length or span < 8:
        raise ValueError("Need a complete forecast window at each decision")
    start, end = (40, 50) if span >= 50 else (span//4, 3*span//4)
    t = min((start+end)//2, span-length)
    if not start <= t < end:
        raise ValueError("Insufficient available forcing at blackout")
    return {"early": 1, "middle": span//2, "late": span-length,
            "blackout": t, "paired_clean": t}, start


def _roles():
    for model in METHODS:
        for mode in (PH_MODES if model == "ph" else ("adaptive", "fixed")):
            yield model, mode


def _states(bank, models, reference, length, dmdc):
    """Replay a behavior path shared by every model, with matched masked states.

    In paired_clean, replay the actions of the *masked* path but reveal samples.
    This avoids leaking unmasked DMDc actions to the blackout filters.
    """
    import torch
    from .bank import f_at, step
    from .common import environment, tensor_id
    from .experiment import observation
    from .filters import ClassicalFilter, FrozenFilter

    pde = environment(bank["meta"], bank["refine"])
    times, mask_start = _windows(bank["horizon"], length)
    cases = {}
    for masked in (False, True):
        labels = [key for key in times if (key in ("blackout", "paired_clean")) == masked]
        controller = ClassicalFilter(dmdc) if reference == "dmdc" else None
        roles = list(_roles())
        filters = {(model, mode): FrozenFilter(models[model], mode) for model, mode in roles}
        unmasked = {(model, mode): FrozenFilter(models[model], mode) for model, mode in roles} if masked else {}
        x = bank["initial"].clone()
        prev = x.new_zeros(len(x), pde.action_dim)
        observations, masks, clean_obs, clean_masks, executed = [], [], [], [], []
        for k in range(max(times[key] for key in labels)+1):
            raw, available = observation(pde, x, bank, k)
            y, m = (torch.zeros_like(raw), torch.zeros_like(available)) if masked and k >= mask_start else (raw, available)
            observations.append(y)
            masks.append(m)
            clean_obs.append(raw)
            clean_masks.append(available)
            for filt in filters.values():
                filt.update(k, y, m, prev)
            for filt in unmasked.values():
                filt.update(k, raw, available, prev)
            for label in labels:
                if times[label] != k:
                    continue
                paired = label == "paired_clean"
                f = unmasked if paired else filters
                fp = bank["forcing"]
                if fp is not None and fp.ndim == 3:
                    fp = fp[:, k:k+length]
                    if fp.shape[1] != length:
                        raise ValueError("Refusing to pad unavailable forcing")
                cases[label] = dict(t=k, x=x, previous=prev, forcing=fp,
                                    latent={f"{a}/{b}": filt.z for (a, b), filt in f.items()},
                                    mask_hash=tensor_id(torch.stack(clean_masks if paired else masks, 1)),
                                    obs_hash=tensor_id(torch.stack(clean_obs if paired else observations, 1)),
                                    action_hash=tensor_id(torch.stack(executed, 1)))
            if k < max(times[key] for key in labels):
                prev = controller.update(k, y, m, prev)[0] if controller else torch.zeros_like(prev)
                executed.append(prev)
                x = step(pde, x, prev, f_at(bank["forcing"], k), bank["param"])
    return cases


def _noise(n, offset, dim, length, count, key):
    """Independent per-trajectory draws. Neither train seed nor shard size enter."""
    import torch
    from .common import ident
    rows = []
    for i in range(offset, offset+n):
        rng = torch.Generator().manual_seed(int(ident([key, i])[:15], 16))
        rows.append(torch.rand(count, length, dim, generator=rng)*2.-1.)
    return torch.stack(rows)


def _plans(models, sample, length, iterations):
    """No planner receives labels or future forcing. Warm starts are all zero."""
    import torch
    from .planning import optimize
    paths, budgets, endpoints = {}, {}, {}
    endpoint = min(20, iterations)
    for method in METHODS:
        model = models[method]
        prev = sample["previous"]
        start = sample["latent"][method+"/adaptive"]
        last, _, history = optimize(model, start, prev, length=length, steps=iterations, capture=True)
        paths[method] = {k: torch.stack([row[k] for row in history], 1) for k in ("plan", "pred")}
        paths[method]["clock"] = [row["elapsed_ms"] for row in history]
        # j=iterations has no next update. Evaluate the post-final gradient too.
        paths[method]["grad"] = torch.stack([row["grad"] for row in history[:-1]], 1)
        budgets[method] = {}
        for budget in sorted({*BUDGETS, iterations}):
            if budget > iterations:
                continue
            if budget == iterations:
                budgets[method][budget] = (last, history[-1]["elapsed_ms"], history[-1]["pred"])
            else:
                a, aux, _ = optimize(model, start, prev, length=length, steps=budget)
                budgets[method][budget] = (a, float(aux["planning_ms"][0]), aux["predicted"])
        endpoints[method+"/adaptive"] = budgets[method][endpoint][0]
        endpoints[method+"/fixed"] = optimize(model, sample["latent"][method+"/fixed"], prev,
                                                length=length, steps=endpoint)[0]
    return paths, budgets, endpoints


def _pool(paths, endpoints, random_count, local_count, key, offset):
    """Zero, uniform actions, optimizer prefixes, independent endpoints, local pairs."""
    import torch
    from .planning import BOUND
    first = paths[METHODS[0]]["plan"]
    n, count, length, dim = first.shape
    seq = [torch.zeros_like(first[:, 0])]
    labels = ["zero"]
    random = _noise(n, offset, dim, length, random_count, [key, "random"])
    for j in range(random_count):
        labels.append(f"random_{j}")
        seq.append(BOUND*random[:, j])
    for method in METHODS:
        for budget in sorted({*BUDGETS, count-1}):
            if budget < count:
                labels.append(f"path_{method}_{budget}")
                seq.append(paths[method]["plan"][:, budget])
    for role, action in endpoints.items():
        labels.append(f"individual_{role}")
        seq.append(action)
    if local_count % (2*len(METHODS)):
        raise ValueError("Local perturbations must be balanced antithetic pairs")
    around = _noise(n, offset, dim, length, local_count//2, [key, "local"])
    for j in range(local_count//2):
        method = METHODS[j % len(METHODS)]
        best = paths[method]["pred"].argmin(1)
        center = paths[method]["plan"][torch.arange(n), best]
        for sign in (-1, 1):
            labels.append(f"local_{method}_{j}_{sign}")
            seq.append((center + .12*sign*around[:, j]).clamp(-BOUND, BOUND))
    return torch.stack(seq, 1), labels


def _truth(pde, sample, actions, param, *, grad=False, fields=False):
    """Evaluate every candidate, including nonfinite ones, without shortening the horizon."""
    import torch
    from .planning import true_rollout
    n, count, horizon, adim = actions.shape
    flat = actions.flatten(0, 1)
    t = sample["x"]
    fp = sample["forcing"]
    chunk = 128 if pde.spatial_dim == 1 else 32
    if grad and pde.spatial_dim == 2:
        chunk = 1 if pde.substeps > 10 else 4
    costs, derivatives, states = [], [], []
    for lo in range(0, len(flat), chunk):
        acts = flat[lo:lo+chunk].detach().requires_grad_(grad)
        idx = torch.arange(lo, lo+len(acts))//count
        forcing = fp[idx] if fp is not None else None
        with torch.set_grad_enabled(grad):
            c, traj = true_rollout(pde, t[idx], acts, forcing, param, fields=fields)
            if grad:
                derivatives.append(torch.autograd.grad(c.sum(), acts)[0].detach())
            costs.append(c.detach())
            if fields:
                states.append(traj.detach())
    result = {"steps": torch.cat(costs).view(n, count, horizon)}
    result["cost"] = result["steps"].double().sum(-1)
    if fields:
        result["fields"] = torch.cat(states).view(n, count, horizon, *t.shape[1:])
    if grad:
        result["grad"] = torch.cat(derivatives).view(n, count, horizon, adim)
    return result


def _forecast(model, z, actions, actual):
    """Return unregularized evaluation cost and full-field relative forecast errors."""
    import torch
    n, count, horizon, adim = actions.shape
    latent = z[:, None].expand(-1, count, -1).flatten(0, 1)
    c = .5 if len(model.spatial_shape) == 2 else 1.
    step_costs, rel_full, rel_last = [], [], []
    with torch.no_grad():
        for zi, u, truth in zip(latent.split(64), actions.flatten(0, 1).split(64),
                                actual.flatten(0, 1).split(64)):
            tr = model.rollout_latent(zi, u)
            costs = c*tr.square().sum(-1) + .01*u.square().mean(-1)
            step_costs.append(costs)
            decoded = model.decode(tr.flatten(0, 1)).view_as(truth)
            dif = (decoded-truth).flatten(2)
            rel_full.append(dif.flatten(1).norm(dim=1)/truth.flatten(1).norm(dim=1).clamp_min(1e-6))
            rel_last.append(dif[:, -1].norm(dim=1)/truth[:, -1].flatten(1).norm(dim=1).clamp_min(1e-6))
    return dict(cost=torch.cat(step_costs).double().sum(-1).view(n, count),
                rollout=torch.cat(rel_full).view(n, count), terminal=torch.cat(rel_last).view(n, count))


def _gradient(model, z, actions):
    import torch
    from .planning import latent_cost
    n, count, horizon, adim = actions.shape
    with torch.enable_grad():
        a = actions.detach().flatten(0, 1).requires_grad_(True)
        latent = z[:, None].expand(-1, count, -1).flatten(0, 1)
        preds = latent_cost(model, latent.detach(), a)[0]
        return torch.autograd.grad(preds.sum()*horizon, a)[0].view(n, count, horizon, adim)


def _cos(a, b):
    import torch
    a, b = a.flatten(1).double(), b.flatten(1).double()
    denom = a.norm(dim=1)*b.norm(dim=1)
    return torch.where(denom > 0, (a*b).sum(-1)/denom, torch.nan)


def _partial_top(cost, k):
    """Inclusion weights when breaking an exact tie uniformly at random."""
    import numpy as np
    k = min(k, len(cost))
    v = np.partition(cost, k-1)[k-1]
    low, tie = cost < v, cost == v
    return low.astype(float) + tie*(k-low.sum())/tie.sum()


def _rank(pred, truth):
    """Average-rank correlations and regret under uniform predicted-minimum ties."""
    import numpy as np
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    prob = np.full(len(truth), np.nan)
    values = {k: math.nan for k in ("spearman", "kendall", "top1", "hit5", "recall5", "regret",
                                   "regret_pct_best", "worst_tie_regret", "chosen_cost", "min_ties")}
    if not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        return values, prob
    if np.ptp(pred) > 0 and np.ptp(truth) > 0:
        # Half the row sum of pairwise signs equals centered average rank.
        # Summing both triangles doubles numerator and denominator of tau-b.
        sx = np.sign(pred[:, None]-pred[None, :])
        sy = np.sign(truth[:, None]-truth[None, :])
        rx, ry = sx.sum(1), sy.sum(1)
        values["spearman"] = float((rx*ry).sum()/math.sqrt((rx*rx).sum()*(ry*ry).sum()))
        values["kendall"] = float((sx*sy).sum()/math.sqrt((sx*sx).sum()*(sy*sy).sum()))
    prob = _partial_top(pred, 1)
    top = _partial_top(truth, 5)
    k = min(5, len(truth))
    regret = float((prob*(truth-truth.min())).sum())
    values.update(top1=float((prob*(truth == truth.min())).sum()), hit5=float((prob*top).sum()),
                  recall5=float((_partial_top(pred, 5)*top).sum()/k), regret=regret,
                  regret_pct_best=100.*regret/max(1e-6, truth.min()),
                  worst_tie_regret=float(truth[prob > 0].max()-truth.min()), chosen_cost=float((prob*truth).sum()),
                  min_ties=int((prob > 0).sum()))
    return values, prob


def _decomposition(pred, oracle, truth):
    """Errors after removing each predictor's own all-zero-plan cost."""
    center = lambda z: z-z[:, :1]
    dm = center(oracle)-center(truth)
    df = center(pred)-center(oracle)
    crossed = (2*dm*df).mean(1)
    mf = df.square().mean(1)
    return dict(dm_mse=dm.square().mean(1), df_mse=mf, twice_cross=crossed,
                relcost_mse=(dm+df).square().mean(1), excess_over_projection=mf+crossed,
                relcost_mae=(dm+df).abs().mean(1)), df


def _indicators(pred, truth):
    """Pathwise optimizer error, with a separate scale tolerance for tiny changes."""
    import torch
    def flip(dp, dt, eps):
        return (dp < -eps) & (dt > eps)
    dp, dt = pred.diff(dim=1), truth.diff(dim=1)
    valid = torch.isfinite(pred).all(1) & torch.isfinite(truth).all(1)
    tol = 1e-5*truth[:, :1].abs().clamp_min(1.)
    strict = flip(dp, dt, 0.)
    robust = flip(dp, dt, tol)
    longest = torch.zeros(len(pred), dtype=torch.long)
    run = longest
    for col in robust.unbind(1):
        run = (run+1)*col.long()
        longest = torch.maximum(longest, run)
    out = dict(strict_flip_rate=strict.double().mean(1), flip_rate=robust.double().mean(1),
               longest_run=longest.double(), n_declines=(dp < -tol).sum(1).double(),
               n_flips=robust.sum(1).double())
    for j in (1, 5, 20):
        if j < pred.shape[1]-1:
            out[f"flip_from_{j}"] = flip(pred[:, -1]-pred[:, j], truth[:, -1]-truth[:, j],
                                          tol[:, 0]).double()
    return {name: torch.where(valid, value, torch.nan) for name, value in out.items()}


def _path_audit(pde, sample, param, models, paths, budgets):
    """Separate same-path prefixes from fully reoptimized budgets."""
    import torch
    from .planning import BOUND
    together = []
    for method in METHODS:
        rows = paths[method]
        together.append(rows["plan"])
        together.append(torch.stack([x[0] for x in budgets[method].values()], 1))
    all_cost = _truth(pde, sample, torch.cat(together, 1), param)["cost"]
    data, metrics, begin = {}, {}, 0
    for method in METHODS:
        hist = paths[method]
        plans = hist["plan"]
        n, count, horizon, adim = plans.shape
        z = sample["latent"][method+"/adaptive"]
        true = all_cost[:, begin:begin+count]
        pred = hist["pred"].double()*horizon
        post_grad = _gradient(models[method], z, plans[:, -1:]).flatten(2).norm(dim=2)
        grad = torch.cat((hist["grad"]*horizon, post_grad), 1)
        begin += count
        path = dict(pred=pred, true=true, gap=true-pred,
                    optimism_relative=(true-true[:, :1])-(pred-pred[:, :1]),
                    gradient_norm=grad, action_norm=plans.flatten(2).norm(dim=2),
                    first_action_norm=plans[:, :, 0].norm(dim=-1),
                    saturation=(plans.abs() >= BOUND-1e-5).double().mean((-2, -1)),
                    batch_ms=hist["clock"])
        own = {}
        for k, (plan, elapsed, predicted) in budgets[method].items():
            gradient = _gradient(models[method], z, plan[:, None]).flatten(1).norm(dim=1)
            jt = all_cost[:, begin]
            jh = predicted.double()*horizon
            own[k] = dict(pred=jh, true=jt, gap=jt-jh, gradient_norm=gradient,
                          action_norm=plan.flatten(1).norm(dim=1),
                          first_action_norm=plan[:, 0].norm(dim=1),
                          saturation=(plan.abs() >= BOUND-1e-5).double().mean((1, 2)),
                          batch_ms=elapsed)
            begin += 1
        data[method] = {"path": path, "independent": own}
        metrics[method] = _indicators(pred, true)
    return data, metrics


def _state_scores(model, role, z, sample, pool, labels, actual, projected, gradient_truth,
                  probe_indices, control, random_control):
    import torch
    import numpy as np
    from .planning import BOUND
    truth, true_steps = actual["cost"], actual["steps"]
    n, count, length, adim = pool.shape
    is_projection = role.endswith("/projection")
    response = projected if is_projection else _forecast(model, z, pool, actual["fields"])
    pred = response["cost"]
    zero = truth[:, 0]
    x = sample["x"]
    target = model.encode_privileged(x)
    e = z-target
    w = e @ control.T
    out = dict(rel_l2=(model.decode(z)-x).flatten(1).norm(dim=1)/x.flatten(1).norm(dim=1).clamp_min(1e-6),
               latent_l2=e.norm(dim=1), control_error=w.norm(dim=1),
               matched_random_error=(e @ random_control.T).norm(dim=1),
               rollout_l2=response["rollout"].mean(1), final_l2=response["terminal"].mean(1),
               cost_mae=(pred-truth).abs().mean(1), cost_bias=(pred-truth).mean(1),
               true_bad=(~torch.isfinite(truth)).sum(1), pred_bad=(~torch.isfinite(pred)).sum(1))
    delta, df = _decomposition(pred, projected["cost"], truth)
    out.update(delta)
    if role.startswith("linear/"):
        factor = 1. if len(model.spatial_shape) == 2 else 2.
        direct = factor*(pool.flatten(2).double()*w[:, None].double()).sum(-1)
        out["linear_identity_max_abs"] = (direct-df).abs().amax(dim=1)
    # Evaluate state-independent and concentrated subsets separately.
    subsets = {"": list(range(count)),
               "random_": [i for i,s in enumerate(labels) if s == "zero" or s.startswith("random_")],
               "local_": [i for i,s in enumerate(labels) if s.startswith(("local_", "individual_"))]}
    for prefix, idx in subsets.items():
        results, prob = zip(*(_rank(row[idx], target_row[idx]) for row, target_row in
                              zip(pred.numpy(), truth.numpy())))
        for key in results[0]:
            out[prefix+key] = torch.as_tensor([r[key] for r in results], dtype=torch.float64)
        out[prefix+"regret_pct_zero"] = torch.where(zero > 0., 100.*out[prefix+"regret"]/zero, torch.nan)
        if not prefix:
            picks = torch.from_numpy(np.stack(prob))
            fraction = (pool.abs() >= BOUND-1e-5).double().mean((-2, -1))
            out["saturation"] = (picks*fraction).sum(1)
            out["selection_gain"] = torch.where(zero > 0., 100.*(zero-out["chosen_cost"])/zero, torch.nan)
            true_first = true_steps[:, 0, 0].double()
            chosen_first = (picks*true_steps[:, :, 0]).sum(1)
            out["first_gain"] = torch.where(true_first > 0., 100.*(true_first-chosen_first)/true_first,
                                             torch.nan)
    probes = pool[:, probe_indices]
    gradients = _gradient(model, z, probes)
    for col, title in enumerate(("zero", "random", "common_ph")):
        g, gt = gradients[:, col], gradient_truth[:, col]
        out["cos_"+title] = _cos(g, gt)
        out["first_cos_"+title] = _cos(g[:, 0], gt[:, 0])
        out["gradient_error_"+title] = (g-gt).flatten(1).norm(dim=1)/gt.flatten(1).norm(dim=1).clamp_min(1e-12)
    if "individual_"+role in labels:
        idx = labels.index("individual_"+role)
        col = probe_indices.index(idx)
        g, gt = gradients[:, col], gradient_truth[:, col]
        out["cos_own"] = _cos(g, gt)
        out["first_cos_own"] = _cos(g[:, 0], gt[:, 0])
        out["own_gain"] = torch.where(zero > 0., 100.*(zero-truth[:, idx])/zero, torch.nan)
        out["own_pred"] = pred[:, idx]
        out["own_true"] = truth[:, idx]
        out["own_saturation"] = (pool[:, idx].abs() >= BOUND-1e-5).double().mean((1, 2))
    return out, pred, gradients


def _finite(obj):
    """Strict JSON. Missing metrics remain null throughout aggregation."""
    import torch
    if isinstance(obj, torch.Tensor):
        return _finite(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _publish(path, obj):
    payload = json.dumps(_finite(obj), separators=(",", ":"), allow_nan=False).encode()
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    os.replace(tmp, path)


def _brief(record):
    import torch
    def avg(x):
        return float(x.double().mean())
    return _finite({
        "t": record["t"], "state_hash": record["state_hash"],
        "pool_hash": record["pool_hash"], "candidate_count": len(record["labels"]),
        "invalid_state_rows": int((~torch.isfinite(record["true_cost"])).any(1).sum()),
        "common": {role: {name: avg(row[name]) for name in
                          ("rel_l2", "control_error", "rollout_l2", "cos_zero", "spearman",
                           "kendall", "regret_pct_zero", "excess_over_projection")}
                   for role, row in record["scores"].items()},
        "optimizer": {key: {name: avg(v) for name, v in row.items()}
                      for key, row in record["path_scores"].items()}
    })


def _audit_sample(pde, sample, models, pool, labels, actual, probes, gradient_truth,
                  control, random_control):
    from .common import tensor_id
    scores, predictions, gradients = {}, {}, {}
    for method in METHODS:
        model = models[method]
        z = model.encode_privileged(sample["x"])
        projected = _forecast(model, z, pool, actual["fields"])
        for mode in ("projection", *(PH_MODES if method == "ph" else ("adaptive", "fixed"))):
            role = method+"/"+mode
            latent = z if mode == "projection" else sample["latent"][role]
            scores[role], predictions[role], gradients[role] = _state_scores(
                model, role, latent, sample, pool, labels, actual, projected, gradient_truth, probes,
                control, random_control)
    return dict(t=sample["t"], state_hash=tensor_id(sample["x"]),
                forcing_hash=tensor_id(sample["forcing"]), mask_hash=sample["mask_hash"],
                obs_hash=sample["obs_hash"], action_hash=sample["action_hash"],
                labels=labels, pool_hash=tensor_id(pool), scores=scores,
                true_cost=actual["cost"], predicted_cost=predictions), gradients


def run(out, env, ds, seed, schedule, n=16, cohort="dev", offset=0, reference="zero",
        span=100, length=6, iterations=40, random_count=23, local_count=8, protocol=PROTOCOL):
    """Run one balanced slice. Every state, plan and unabridged cost stays in the artifact."""
    import torch
    from .bank import case
    from .common import atomic, base, environment, hashes, ident, load, restore, tensor_id
    from .filters import projections
    if protocol != PROTOCOL or reference not in {"zero", "dmdc"} or cohort not in {"dev", "short", "val"}:
        raise ValueError("Invalid diagnostic protocol, reference or split")
    from .internal_study import RESERVED
    if ds in RESERVED:
        raise ValueError("Reserved confirmation data are outside this diagnostic")
    if iterations < 1 or random_count < 1 or local_count < 0:
        raise ValueError("Need positive optimization budget, random pool and nonnegative local count")
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(protocol=protocol, env=env, ds=ds, seed=seed, schedule=schedule, offset=offset, n=n,
               reference=reference, span=span, length=length, iterations=iterations, cohort=cohort,
               random_count=random_count, local_count=local_count)
    bank = case(env, ds, schedule, cohort=cohort, n=n, horizon=span, offset=offset)
    pde = environment(bank["meta"], bank["refine"])
    models, ids, paths, anchors = {}, {}, {}, set()
    for method in METHODS:
        model, info, path = restore(env, ds, method, seed)
        anchors.add(info["anchor_id"])
        models[method] = model
        ids[method] = ident(hashes(model.state_dict()))
        if ids[method] != info["state_id"]:
            raise ValueError("Checkpoint identity mismatch")
        paths[method] = path.as_posix()
    if len(anchors) != 1:
        raise ValueError("Decision comparison requires a common anchor")
    cache = load(base(env, ds)/"anchor.pt")
    control = projections(cache["anchor"], horizon=length)
    # Right rotation preserves every singular value and leaves the control rank unchanged.
    q, r = torch.linalg.qr(torch.randn(control.shape[1], control.shape[1], dtype=torch.float64,
                                       generator=torch.Generator().manual_seed(284121)))
    random_control = control @ (q*r.diagonal().sign()).float()
    samples = _states(bank, models, reference, length, cache["dmdc"])
    meta = dict(configuration=cfg, evaluation_seed=bank["eval_seed"], pair_id=bank["pair_id"],
                input_id=bank["input_id"], anchor_id=cache["id"], checkpoint_ids=ids,
                checkpoint_paths=paths, control_hash=tensor_id(control), rotation_hash=tensor_id(random_control),
                dmdc_id=ident(hashes(cache["dmdc"])) if reference == "dmdc" else None,
                trajectory_ids=list(range(offset, offset+n)), step_cost="post-state energy + 0.01 mean(a^2)")
    records, brief = {}, {}
    for label, sample in samples.items():
        print(f"{env} {label} t={sample['t']} planning, elapsed {time.perf_counter()-start:.2f}s", flush=True)
        paths, budgets, endpoints = _plans(models, sample, length, iterations)
        path_data, path_scores = _path_audit(pde, sample, bank["param"], models, paths, budgets)
        # The paired clean diagnostic scores the *same* plans as blackout. No hidden
        # actions generated using clean history are made available during blackout.
        if label != "paired_clean":
            key = [protocol, env, ds, schedule, cohort, sample["t"], length]
            pool, labels = _pool(paths, endpoints, random_count, local_count, key, offset)
            probes = [0, 1, labels.index("individual_ph/adaptive")]
            probes.extend(i for i, l in enumerate(labels) if l.startswith("individual_") and i not in probes)
            print(f"{env} {label} evaluating {len(labels)} actions and {len(probes)} gradients", flush=True)
            actual = _truth(pde, sample, pool, bank["param"], fields=True)
            grad_data = _truth(pde, sample, pool[:, probes], bank["param"], grad=True)
            gradient_truth = grad_data["grad"]
            gradient_check = (actual["cost"][:, probes]-grad_data["cost"]).abs().amax(1)
        else:
            previous = records["blackout"]
            if (tensor_id(sample["x"]) != previous["state_hash"]
                    or tensor_id(sample["forcing"]) != previous["forcing_hash"]
                    or sample["action_hash"] != previous["action_hash"]):
                raise ValueError("Blackout matching failed")
        record, gradients = _audit_sample(pde, sample, models, pool, labels, actual, probes, gradient_truth,
                                           control, random_control)
        record.update(path_data=path_data, path_scores=path_scores, gradient_replay_max_abs=gradient_check)
        if label == "paired_clean":
            # Own endpoints in the shared pool come from blackout, not clean. Keep
            # the same common probes but never label them as a clean self-plan.
            for row in record["scores"].values():
                for key in ("cos_own", "first_cos_own", "own_gain", "own_pred", "own_true", "own_saturation"):
                    row.pop(key, None)
        records[label] = record
        brief[label] = _brief(record)
        atomic(out / f"{label}.pt", dict(meta=meta, sample=sample, pool=pool, paths=paths, budgets=budgets,
                                         probes=probes, true_gradients=gradient_truth, predicted_gradients=gradients,
                                         true_steps=actual["steps"], record=record))
        print(f"{env} {label} saved, elapsed {time.perf_counter()-start:.2f}s", flush=True)
    _publish(out / "decision.json.gz", dict(meta=meta, records=records))
    return dict(**meta, regimes=brief)
