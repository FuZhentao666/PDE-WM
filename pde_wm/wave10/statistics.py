"""Paired bootstrap for balanced PDE-control panels.

Arrays have axes [dataset, training, trajectory]. A 2-D array has one
dataset. A vector represents a *single* model on a single dataset. The
caller must match trajectory IDs, training IDs, forcing, masks and noise
before passing arrays. Only a single model may be shared along the training
axis. Repeated evaluations of such a model should be supplied just once.

Draw dataset seeds and training labels independently with replacement.
Within each sampled dataset, draw trajectory indices with replacement and
share them across all training seeds and methods. Training labels are
crossed across datasets. Trajectories are nested in datasets. The data
generator must produce independent test sets for this last assumption.

All intervals are pointwise percentile intervals, conditional on any
singleton axes. A bootstrap with few training seeds cannot establish
between-training reproducibility, even with a very large B. A zero-width
interval for an unobserved event is not evidence of zero population risk.
"""

from __future__ import annotations

import operator

import numpy as np


DEFAULT_B = 20_000
DEFAULT_SEED = 20261217


def _panel(values, label: str) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if not 1 <= a.ndim <= 3 or not a.size:
        raise ValueError(f"{label} needs a non-empty 1-D, 2-D or 3-D balanced panel")
    return a.reshape((1,) * (3 - a.ndim) + a.shape)


def _flags(values, shape, label: str):
    if values is None:
        return None
    a = _panel(values, label)
    if a.shape != shape or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{label} must be a 0/1 mask matching its own method")
    return a.astype(bool)


def _paired_shape(a, b):
    if a.shape[::2] != b.shape[::2]:
        raise ValueError("dataset and trajectory counts must match exactly")
    sa, sb = a.shape[1], b.shape[1]
    if sa != sb and min(sa, sb) != 1:
        raise ValueError("training labels must match unless one side is a single fixed model")
    return a.shape[0], max(sa, sb), a.shape[2]


def _zero(zero, shape):
    z = _panel(zero, "zero")
    if z.shape[::2] != shape[::2]:
        raise ValueError("one common zero-control trajectory vector is required per dataset")
    if z.shape[1] != 1:
        if z.shape[1] != shape[1] or not np.array_equal(
            z, np.broadcast_to(z[:, :1], z.shape), equal_nan=True
        ):
            raise ValueError("zero-control costs must be identical across training seeds")
        z = z[:, :1]
    return z


def _gain(cost, zero):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(np.isfinite(zero) & (zero > 0), 100 * (zero - cost) / zero, np.nan)


def _tail(g, indices=None):
    """Lower ceil(N/10)-sample mean and exact lower 10% expected shortfall."""
    n = g.shape[-1]
    k = (n + 9) // 10
    samples = g if indices is None else g[:, indices].transpose(1, 0, 2)
    a = np.partition(samples, k - 1, axis=-1)[..., :k]
    total = a.sum(axis=-1)
    # The kth order statistic contributes only the remaining fraction of mass.
    return total / k, (10 * total - (10 * k - n) * a[..., -1]) / n


def _counts(draws, width):
    offset = np.arange(len(draws), dtype=np.int64)[:, None] * width
    return np.bincount((draws + offset).ravel(), minlength=len(draws) * width).reshape(-1, width)


def _replicates(features, tails, B, seed):
    """Bounded-memory crossed draws. Every column shares the same indices."""
    d, s, n, m = features.shape
    out = np.zeros((B, m + 2 * len(tails)), dtype=np.float64)
    rng_d, rng_s, rng_n = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    step = min(B, max(1, 1_000_000 // (d * s * n)))
    # Vectorize means by multiplying trajectory counts by trajectory values.
    # This avoids allocating a B x D x S x N x metrics tensor.
    by_data = np.ascontiguousarray(features.transpose(0, 2, 1, 3)).reshape(d, n, s * m)
    for start in range(0, B, step):
        size = min(B - start, step)
        ds = rng_d.integers(d, size=(size, d))
        sw = _counts(rng_s.integers(s, size=(size, s)), s) / s
        ts = rng_n.integers(n, size=(size, d, n))
        block = out[start : start + size]
        for i in range(d):
            rows, occurrences = np.nonzero(ds == i)
            if not len(rows):
                continue
            ix = ts[rows, occurrences]
            means = np.empty((len(rows), s, out.shape[1]))
            if m:
                values = (_counts(ix, n) / n) @ by_data[i]
                means[:, :, :m] = values.reshape(len(rows), s, m)
            for j, g in enumerate(tails):
                w, c = _tail(g[i], ix)
                means[:, :, m + 2 * j] = w
                means[:, :, m + 2 * j + 1] = c
            weighted = np.einsum("ij,ijk->ik", sw[rows], means)
            # Repetitions of the same dataset have independent inner draws.
            np.add.at(block, rows, weighted / d)
    return out


def _missing():
    return {"estimate": None, "ci95": None}


def _estimates(linear, shape, B, seed, tails=()):
    B, seed = operator.index(B), operator.index(seed)
    if B < 1 or seed < 0:
        raise ValueError("B must be positive and seed nonnegative")
    d, s, n = shape
    result = {
        "design": {"datasets": d, "training": s, "trajectories_per_dataset": n, "B": B, "seed": seed}
    }
    keys, data = [], []
    for name, x in linear.items():
        if x is None or not np.isfinite(x).all():
            result[name] = _missing()
            continue
        x = np.broadcast_to(x, shape)
        result[name] = {"estimate": float(x.mean()), "ci95": None}
        if x.min() == x.max():
            if d * s * n > 1:
                result[name]["ci95"] = [float(x.min())] * 2
        else:
            keys.append(name)
            data.append(x)
    matrix = np.stack(data, axis=-1).astype(np.float64) if data else np.empty((*shape, 0))
    tail_arrays = []
    for prefix, g in tails:
        names = [prefix + "worst10_pct", prefix + "cvar10_pct"]
        if not np.isfinite(g).all():
            result.update({name: _missing() for name in names})
            continue
        for name, t in zip(names, _tail(g)):
            result[name] = {"estimate": float(t.mean()), "ci95": None}
        keys.extend(names)
        tail_arrays.append(g)
    if keys and d * s * n > 1:
        dist = _replicates(matrix, tail_arrays, B, seed)
        limits = np.quantile(dist, (0.025, 0.975), axis=0)
        for j, name in enumerate(keys):
            result[name]["ci95"] = limits[:, j].tolist()
    return result


def _group(g, cost, zero, physical_failure, latent_failure, B, seed, numerical_failure=None):
    p = _flags(physical_failure, g.shape, "physical_failure")
    l = _flags(latent_failure, g.shape, "latent_failure")
    bad = ~np.isfinite(g)
    observed = bad.copy()
    numerical = _flags(numerical_failure,g.shape,"numerical_failure")
    if numerical is not None:
        observed |= numerical
    if p is not None:
        observed |= p
    if l is not None:
        observed |= l
    linear = {
        "mean_cost": cost,
        "mean_zero_cost": zero,
        "mean_gain_pct": g,
        "negative_rate": None if bad.any() else g < 0,
        "negative_or_nonfinite_rate": (g < 0) | bad,
        "nonfinite_rate": bad,
        "physical_failure_rate": p,
        "latent_failure_rate": l,
        "observed_failure_rate": observed,
    }
    if numerical is not None:
        linear["numerical_failure_rate"]=numerical
    result = _estimates(linear,g.shape,B,seed,tails=[("",g)])
    result.update(n=int(g.size), n_nonfinite=int(bad.sum()), n_observed_failure=int(observed.sum()))
    if bad.any():
        valid = g[~bad]
        result["finite_only"] = {
            "n": int(valid.size),
            "mean_gain_pct": float(valid.mean()) if valid.size else None,
            "negative_rate": float((valid < 0).mean()) if valid.size else None,
        }
    return result


def group_summary(
    cost, zero, *, physical_failure=None, latent_failure=None, numerical_failure=None,
    B=DEFAULT_B, seed=DEFAULT_SEED
):
    """Summarize a method. Rates are fractions. Gains and tails are percentages.

    Any undefined gain invalidates the full-panel gain, negative rate and
    tail estimands. The adverse-event rate counts all undefined gains.
    Finite costs that trigger a diagnostic threshold stay in the estimates.
    Unavailable physical/latent flags remain unknown. The observed failure
    rate is the union of supplied flags and invalid gains.
    """
    cost = _panel(cost, "cost")
    zero = _zero(zero, cost.shape)
    return _group(_gain(cost, zero), cost, zero, physical_failure, latent_failure, B, seed, numerical_failure)


def group_gain_summary(
    gain_pct, *, physical_failure=None, latent_failure=None, B=DEFAULT_B, seed=DEFAULT_SEED
):
    """For archives that preserved gains without per-trajectory costs."""
    g = _panel(gain_pct, "gain_pct")
    return _group(g, None, None, physical_failure, latent_failure, B, seed)


def _pair(a, b, saving, physical, latent, ref_physical, ref_latent, B, seed):
    shape = _paired_shape(a, b)
    with np.errstate(invalid="ignore", over="ignore"):
        delta = a - b
    valid = np.isfinite(delta)
    adverse_a = (a < 0) | ~np.isfinite(a)
    adverse_b = (b < 0) | ~np.isfinite(b)
    linear = {
        "delta_gain_pp": delta,
        "absolute_cost_saving": saving,
        "win_rate": (delta > 0) if valid.all() else None,
        "tie_rate": (delta == 0) if valid.all() else None,
        "delta_negative_or_nonfinite_rate": adverse_a.astype(float) - adverse_b,
        "delta_nonfinite_rate": (~np.isfinite(a)).astype(float) - ~np.isfinite(b),
    }
    for kind, mask, ref_mask in [("physical", physical, ref_physical), ("latent", latent, ref_latent)]:
        p = _flags(mask, a.shape, kind + "_failure")
        q = _flags(ref_mask, b.shape, "reference_" + kind + "_failure")
        linear["delta_" + kind + "_failure_rate"] = None if p is None or q is None else p.astype(float) - q
    result = _estimates(linear, shape, B, seed)
    result["design"].update(method_rows=a.shape[1], reference_rows=b.shape[1])
    result.update(n=int(valid.size), n_nonfinite_pairs=int((~valid).sum()))
    if not valid.all():
        paired = delta[valid]
        result["finite_only"] = {
            "n": int(paired.size),
            "delta_gain_pp": float(paired.mean()) if paired.size else None,
            "win_rate": float((paired > 0).mean()) if paired.size else None,
        }
    return result


def paired_summary(
    cost, reference, zero, *, physical_failure=None, latent_failure=None,
    reference_physical_failure=None, reference_latent_failure=None, B=DEFAULT_B, seed=DEFAULT_SEED
):
    """Positive savings (reference - cost) and gain differences favor the method.

    Differences in adverse rates are method minus reference. A negative
    difference means lower risk. Ties do not count as wins. If either side
    fails numerically, all-pair gain and win statistics are undefined.
    """
    a = _panel(cost, "cost")
    b = _panel(reference, "reference")
    z = _zero(zero, _paired_shape(a, b))
    with np.errstate(invalid="ignore", over="ignore"):
        saving = b - a
    return _pair(_gain(a, z), _gain(b, z), saving, physical_failure, latent_failure,
                 reference_physical_failure, reference_latent_failure, B, seed)


def paired_gain_summary(gain_pct, reference_gain_pct, *, B=DEFAULT_B, seed=DEFAULT_SEED):
    """Paired contrast for archived gain vectors. No cost difference is inferred."""
    a = _panel(gain_pct, "gain_pct")
    b = _panel(reference_gain_pct, "reference_gain_pct")
    return _pair(a, b, None, None, None, None, None, B, seed)
