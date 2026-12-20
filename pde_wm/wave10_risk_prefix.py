"""Causal, mixed-condition forecasts on the released Wave-10 veto panels.

Only the sensor traces and already executed commands enter the projected
increment model. Run membership and split metadata never enter the design.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import numpy as np

from .wave10_risk_forecast import CALIBRATION, METRICS
from .wave10_risk_panels import PANELS, config, v
from .wave10_risk_predict import fit_prefix, metrics


DATES = (20, 50)
TASKS = ("loss20", "loss50", "reversal20", "reversal50")
METHODS = ("constant", "sensor_norm", "action_norm", "ridge", "increments", "projected", "true_gap")
PRIMARY = "projected"
PRIVILEGED = tuple(m == "true_gap" for m in METHODS)
FEATURES = ("sensor_rms", "command_rms", "nonzero_rate", "early_step_rms", "late_step_rms",
            "coherence", "lagged_work")
HEADS = ("loss", "logit")
ALPHA = .05
_SHAPE = len(TASKS), len(METHODS)


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _arrays(c, r):
    _need(c["horizon"] == 500 and c["policy"] == "veto" and c["proposal"] == "contrast"
          and c["n"] > 0, "Expected a C veto path at H500")
    shape = (500, c["n"])
    flags = ("bad", "physical", "reference", "latent", "accepted")
    ledger = ("cost", "zero", "initial_free", "proposed")
    a = {k: np.asarray(r[k]) for k in ("y", "executed", *flags, *ledger)}
    for k in flags:
        _need(a[k].shape == shape and a[k].dtype == np.bool_, "Wrong flag layout "+k)
    for k in ledger:
        _need(a[k].shape == shape, "Wrong charge layout "+k)
    _need(a["y"].ndim == 3 and a["y"].shape[:2] == shape
          and a["executed"].shape == (*shape, 8), "Wrong temporal axes")
    return a


def _project(y):
    """Orthogonal projection onto row-plus-column fields on a complete grid."""
    side = isqrt(y.shape[-1])
    _need(side >= 2 and side*side == y.shape[-1], "Expected a square sensor lattice")
    grid = y.reshape(*y.shape[:-1], side, side)
    additive = (grid.mean(-1, keepdims=True)+grid.mean(-2, keepdims=True)
                -grid.mean((-1, -2), keepdims=True))
    return additive.reshape(y.shape)


def _rms(x):
    return np.sqrt(np.mean(x*x, (0, 2)))


def _increments(y):
    # Two-period differences reduce high-frequency sensor noise. A unit
    # directional mean separates persistence from a changing scalar amplitude.
    change = .5*(y[2:]-y[:-2])
    half = len(change)//2
    size = np.sqrt(np.mean(change**2, -1, keepdims=True))
    unit = np.divide(change, size, out=np.zeros_like(change), where=size > 0.)
    coherence = (unit.mean(0)**2).mean(-1).clip(0., 1.)
    # Pair each increment with a field measured one step BEFORE both
    # endpoints. The two factors never share a sample of measurement noise.
    work = (y[:-3]*change[1:]).mean((0, 2))
    return _rms(change[:half]), _rms(change[half:]), coherence, work


def _causal(y, executed):
    """The entire nonprivileged design. Arguments end at date t, inclusive."""
    y, u = np.asarray(y, float), np.asarray(executed, float)
    _need(y.ndim == u.ndim == 3 and len(y) in DATES and y.shape[:2] == u.shape[:2]
          and u.shape[2] == 8, "Wrong prefix")
    scalar = np.column_stack((_rms(y), _rms(u), np.any(u != 0., -1).mean(0)))
    linear = np.column_stack((scalar, y[-1], u[-1], y.mean(0), u.mean(0)))
    return (np.ones((y.shape[1], 1)), scalar[:, :1], scalar[:, 1:2], linear,
            np.column_stack((scalar, *_increments(y))),
            np.column_stack((scalar, *_increments(_project(y)))))


def _targets(a):
    # Same strict local-reversal convention as the original fixed forecasts.
    cost = a["cost"].astype(float)
    gap = cost-a["zero"]
    selected = np.where(a["accepted"], a["proposed"], a["initial_free"])
    local = a["initial_free"].astype(float)-selected
    mismatch = (np.isfinite(selected) & np.isfinite(cost)
                & ~np.isclose(selected, cost, atol=1.e-9, rtol=2.e-10))
    numeric = a["bad"] | ~np.isfinite(gap) | ~np.isfinite(local) | ~np.isfinite(a["proposed"])

    def totals(t):
        numerator = gap[:t].sum(0)
        denominator = a["zero"][:t].sum(0, dtype=float)
        ok = (np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
              & ~numeric[:t].any(0) & ~mismatch[:t].any(0))
        return numerator, denominator, ok

    num, den, valid = totals(500)
    favorable = (local >= 0).all(0) & (local.sum(0) > 0)
    reversal = np.where(valid, (num > 0) & favorable, np.nan)
    loss = np.where(valid, num, np.nan)
    event = np.where(valid, num > 0, np.nan)
    ahead = [np.where(ok, s < 0., np.nan) for s, _, ok in map(totals, DATES)]
    return dict(loss=np.stack([loss]*4), event=np.stack([event]*2+[reversal]*2),
                subset=np.stack(ahead*2), numerator=num, denominator=den, valid=valid,
                numeric=numeric.any(0), feedback_mismatch=mismatch.any(0),
                local_total=local.sum(0), favorable=favorable & valid,
                alarm=(a["latent"] | a["physical"] | a["reference"]).any(0))


def _sample(c, r):
    a = _arrays(c, r)
    with np.errstate(invalid="ignore", over="ignore"):
        design = []
        for t in DATES:
            x = _causal(a["y"][:t], a["executed"][:t])
            gap = (a["cost"][:t].astype(float)-a["zero"][:t]).sum(0)
            design.append((*x, gap[:, None]))
        return design*2, _targets(a)


@dataclass(frozen=True)
class _Group:
    heads: dict
    counts: dict
    seeds: frozenset
    observers: frozenset


def _observer(c):
    if "refit" in c:
        _need(len(c["refit"]) == 2, "Expected a dataset and refit seed")
        return tuple(c["refit"])
    return tuple(v.SOURCES[c["fit"]])


def _fit_group(panels, sample=_sample):
    blocks = frozenset(_observer(c) for c, _ in panels)
    seeds = frozenset(c[k] for c, _ in panels for k in ("initial", "noise"))
    _need(len(panels) == len(blocks)*len(PANELS) and len(seeds) == 2*len(blocks),
          "Keep all six paired conditions of each training fit")
    data = [sample(c, r) for c, r in panels]
    counts = dict(fit_size=np.array(sum(c["n"] for c, _ in panels)),
                  fit_starts=np.array(sum(c["n"] for c, _ in panels if c["variant"] == "base")),
                  fit_blocks=np.array(len(blocks)), fit_invalid=np.zeros(_SHAPE, dtype=np.int64),
                  fit_failed=np.zeros(_SHAPE, dtype=bool))
    heads = {}
    for i in range(len(TASKS)):
        loss = np.concatenate([r["loss"][i] for _, r in data])
        event = np.concatenate([r["event"][i] for _, r in data])
        for j in range(len(METHODS)):
            x = np.concatenate([z[i][j] for z, _ in data])
            bad = ~np.isfinite(x).all(1) | ~np.isfinite(loss) | ~np.isfinite(event)
            counts["fit_invalid"][i, j] = bad.sum()
            if bad.any():
                continue
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    heads[i, j] = fit_prefix(x, loss, event, alpha=ALPHA, components=128)
            except (np.linalg.LinAlgError, FloatingPointError):
                counts["fit_failed"][i, j] = True
    return _Group(heads, counts, seeds, blocks)


def fit(samples):
    """Fit one frozen group per environment on complete v2b factors assignments."""
    roster = {(c["env"], c["fit"], c["variant"]): c for c in config("factors")}
    groups = {}
    for c, r in samples:
        key = c["env"], c["fit"], c["variant"]
        _need(dict(c, periods=tuple(c["periods"])) == roster.get(key),
              "Only exact factors assignments may train")
        group = groups.setdefault(c["env"], {})
        _need(key not in group, "Duplicate factors assignment")
        group[key] = (c, r)
    _need(bool(groups), "Empty training sample")
    return {env: _fit_group([group[k] for k in sorted(group)]) for env, group in groups.items()}


def _summaries(out, conditional):
    scores = np.full((*_SHAPE, len(METRICS)), np.nan)
    bins = np.full((*_SHAPE, 10, len(CALIBRATION)), np.nan)
    for i in range(len(TASKS)):
        if conditional and out["subset_unknown"][i]:
            continue
        mask = out["subset"][i] == 1 if conditional else np.ones(out["event"].shape[1], bool)
        if not mask.any():
            for key in ("n", "invalid", "invalid_loss", "invalid_event", "positives"):
                scores[i, :, METRICS.index(key)] = 0
            bins[i, :, :, 0] = 0
            continue
        for j in range(len(METHODS)):
            s = metrics(out["loss"][i, mask], out["pred"][i, j, mask], out["event"][i, mask],
                        out["prob"][i, j, mask], bins=10)
            scores[i, j] = [s[k] for k in METRICS]
            if s["calibration"] is not None:
                bins[i, j] = [[v[k] for k in CALIBRATION] for v in s["calibration"]]
    return scores, bins


def _coefficients(head):
    """Raw-unit intercept and slopes. The logit of a one-class fit is undefined."""
    state = head.state_dict()
    slopes = state["basis"] @ np.column_stack((state["linear"], state["logit"]))
    offset = np.array([state["offset"], state["intercept"]])-state["mean"] @ slopes
    coef = np.vstack((offset, slopes)).T
    constant = float(state["constant"])
    if constant >= 0.:
        coef[1] = np.nan
    return coef, constant


def evaluate(model, c, y):
    """Score an unseen observer and starts. Return a pickle-free numeric NPZ payload."""
    return _evaluate(model, c, y, _sample)


def _evaluate(model, c, y, sample):
    _need(c["env"] in model, "Missing environment-specific fit")
    group = model[c["env"]]
    _need(not group.seeds.intersection((c["initial"], c["noise"])), "Training seed overlap")
    _need(_observer(c) not in group.observers, "Hold out the entire fitted observer")
    design, out = sample(c, y)
    pred = np.full((*_SHAPE, c["n"]), np.nan)
    prob = np.full_like(pred, np.nan)
    primary = METHODS.index(PRIMARY)
    coef = np.full((len(TASKS), len(HEADS), 1+len(FEATURES)), np.nan)
    constant = np.full(len(TASKS), np.nan)
    for (i, j), head in group.heads.items():
        x = design[i][j]
        ok = np.isfinite(x).all(1)
        f, p = head.predict(np.where(ok[:, None], x, 0.))
        pred[i, j] = np.where(ok & np.isfinite(f), f, np.nan)
        prob[i, j] = np.where(ok & np.isfinite(p), p, np.nan)
        if j == primary:
            coef[i], constant[i] = _coefficients(head)
    out.update({k: v.copy() for k, v in group.counts.items()})
    out.update(pred=pred, prob=prob, features=np.stack([d[primary] for d in design[:2]]),
               coefficients=coef, constant_prob=constant,
               subset_unknown=(~np.isfinite(out["subset"])).sum(1))
    out["metrics"], out["calibration"] = _summaries(out, False)
    out["conditional"], out["conditional_calibration"] = _summaries(out, True)
    return out
