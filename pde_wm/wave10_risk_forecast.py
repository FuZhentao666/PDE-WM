"""Fixed-date, one-pulse and H500 forecasts on released Wave-10 panels.

The only predictor inputs are assembled in _features, before outcome construction.
All arrays returned by evaluate can be written directly to an allow_pickle=False NPZ.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wave10_risk_panels import config
from .wave10_risk_predict import fit_prefix, metrics


TASKS = ("d20", "d50", "d250", "loss20", "loss50", "reversal20", "reversal50",
         "failure20", "failure50")
METHODS = ("constant", "sensor_norm", "action_norm", "ridge", "temporal",
           "true_norm", "true_local", "true_gap", "true_error")
PRIVILEGED = tuple(m.startswith("true_") for m in METHODS)
METRICS = ("n", "invalid", "invalid_loss", "invalid_event", "mae", "sign_error",
           "base_rate", "positives", "auroc", "auprc", "brier", "ece")
CALIBRATION = ("n", "forecast", "observed")
_DATES = (20, 50, 250)
_PREFIX = (20, 50)
_H, _BINS = 500, 10
_ROWS = (len(TASKS), len(METHODS))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _records(c, y):
    """Check only the layout here. Outcome availability never gates a prediction."""
    n = c["n"]
    dates = tuple(c["periods"])
    _check(c["horizon"] == _H and n > 0 and c["policy"] in ("raw", "veto"), "Expected H500 panel")
    _check(tuple(sorted(set(dates))) == dates and set(_DATES) <= set(dates)
           and 1 <= dates[0] and dates[-1] <= _H, "Wrong decision dates")
    _check(np.array_equal(np.asarray(y["positions"]), np.asarray(dates)-1), "Misaligned branch labels")
    fields = ("y", "direction", "action", "executed", "target")
    costs = ("energy", "cost", "zero", "initial_free", "proposed")
    flags = ("bad", "latent", "physical", "reference", "accepted")
    a = {k: np.asarray(y[k]) for k in (*fields, *costs, *flags, "branch")}
    for k in fields:
        _check(a[k].ndim == 3 and a[k].shape[:2] == (_H, n) and a[k].shape[2] > 0,
               f"Wrong panel layout for {k}")
    for k in ("action", "executed", "target", "direction"):
        _check(a[k].shape[-1] == 8, f"Expected eight components for {k}")
    for k in (*costs, *flags):
        _check(a[k].shape == (_H, n), f"Wrong panel layout for {k}")
    for k in flags:
        _check(a[k].dtype == np.bool_, f"Expected boolean flags for {k}")
    _check(a["branch"].shape == (len(dates), _H, 5, n, 3), "Wrong branch layout")
    return a


def _rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))


def _features(a, t, pulse):
    """At a pulse stop BEFORE action t. At a prefix stop AFTER action t."""
    i = t-1
    stop = i if pulse else t
    observations = a["y"][:t].astype(float, copy=False)
    commands = a["executed"][:stop].astype(float, copy=False)
    y, u = observations[-1], a["action"][i]
    direction = a["direction"][i]
    # Rebuild the history explicitly. No serialized future stack, admission flag,
    # next sensor, full-path normalization, outcome availability or block IDs.
    amplitude = _rms(u) if pulse else _rms(commands, (0, 2))
    scales = np.column_stack((_rms(y), amplitude, _rms(direction)))
    # Observer coordinates may rotate between refits. The physical readout
    # direction and commands retain their meaning across those fits.
    current = np.column_stack((y, direction, u, commands[-1], scales))
    past = np.concatenate((observations[-4:-1], commands[-4:-1]), axis=2)
    history = np.column_stack((current, *past, observations.mean(0), commands.mean(0)))
    # Privileged columns stop at the same information time. In particular no
    # hypothetical successor or current forcing enters a pulse score.
    paid = a["cost"][:stop].astype(float, copy=False)
    local = (a["initial_free"][:stop]-paid).sum(0)
    gap = (paid-a["zero"][:stop]).sum(0)
    energy = a["energy"][stop-1]
    norm = np.sqrt(np.where(energy >= 0., 2.*energy, np.nan))
    err = _rms(a["target"][i].astype(float)-direction)
    return (np.ones((len(y), 1)), scales[:, :1], amplitude[:, None], current, history,
            norm[:, None], local[:, None], gap[:, None], err[:, None])


def _event(value):
    return np.where(np.isfinite(value), value > 0, np.nan)


def _pulse_truth(c, a, t):
    """One full proposal at t, even if the actual veto rejected it. Fee paid once."""
    i = t-1
    f = a["branch"][tuple(c["periods"]).index(t), i:]
    full = f[:, -1].astype(float, copy=False)
    zero = f[:, 0, :, 2].astype(float, copy=False)
    fee = .01*np.square(a["action"][i], dtype=float).mean(-1)
    delta = full[..., 0]+full[..., 1]
    total = delta.sum(0)+fee
    free, proposed = a["initial_free"][i], a["proposed"][i]
    finite = (np.isfinite(full).all((0, 2)) & np.isfinite(zero).all(0)
              & np.isfinite(total) & np.isfinite(free) & np.isfinite(proposed))
    aligned = (np.isclose(delta, full[..., 2]-zero, atol=1.e-9, rtol=2.e-10).all(0)
               & np.isclose(zero[0], free, atol=1.e-9, rtol=2.e-10)
               & np.isclose(full[0, :, 2]+fee, proposed, atol=1.e-9, rtol=2.e-10))
    valid = finite & aligned & ~a["bad"][:t].any(0)
    loss = np.where(valid, total, np.nan)
    # A retrospective diagnostic stratum, excluded from all prediction features.
    tol = 1.e-9*np.maximum(1., np.maximum(free, proposed))
    known = np.isfinite(free) & np.isfinite(proposed) & ~a["bad"][:t].any(0)
    subset = np.where(known, free-proposed > tol, np.nan)
    return loss, _event(loss), subset, total, finite & ~aligned


def _truth(c, a):
    pulses = [_pulse_truth(c, a, t) for t in _DATES]
    gap = a["cost"].astype(float)-a["zero"]
    # Use the two original trials for the exact same-state comparison. A
    # rejection has exactly zero saving even if re-reducing the selected field
    # differs in the last bit. Selection flags are used only in these labels.
    selected = np.where(a["accepted"], a["proposed"], a["initial_free"])
    local = a["initial_free"].astype(float)-selected
    mismatch = (np.isfinite(selected) & np.isfinite(a["cost"])
                & ~np.isclose(a["cost"], selected, atol=1.e-9, rtol=2.e-10))
    alarm = a["latent"] | a["physical"] | a["reference"]
    numeric = a["bad"] | ~np.isfinite(gap) | ~np.isfinite(local) | ~np.isfinite(a["proposed"])

    def status(t):
        num = gap[:t].sum(0)
        den = a["zero"][:t].sum(0, dtype=float)
        valid = (np.isfinite(num) & np.isfinite(den) & (den > 0)
                 & ~numeric[:t].any(0) & ~mismatch[:t].any(0))
        return num, den, valid, alarm[:t].any(0) | ~valid

    num, den, valid, failure = status(_H)
    loss = np.where(valid, num, np.nan)
    favorable = (local >= 0).all(0) & (local.sum(0) > 0)
    reversal = np.where(valid, (num > 0) & favorable, np.nan)
    prefix = [status(t) for t in _PREFIX]
    ahead = [np.where(ok, paid < 0, np.nan) for paid, _, ok, _ in prefix]
    clear = [~failed for _, _, _, failed in prefix]
    return dict(
        loss=np.stack([p[0] for p in pulses]+[loss]*6),
        event=np.stack([p[1] for p in pulses]+[_event(loss)]*2+[reversal]*2+[failure]*2),
        subset=np.stack([p[2] for p in pulses]+ahead*2+clear),
        pulse_total=np.stack([p[3] for p in pulses]),
        pulse_mismatch=np.stack([p[4] for p in pulses]),
        numerator=num, denominator=den, valid=valid, numeric=numeric.any(0),
        alarm=alarm.any(0), feedback_mismatch=mismatch.any(0), local_total=local.sum(0),
        favorable=favorable & valid,
    )


def _sample(c, y):
    a = _records(c, y)
    # Preserve invalid values in-place for explicit per-target and per-head counts.
    with np.errstate(invalid="ignore", over="ignore"):
        pulse = [_features(a, t, True) for t in _DATES]
        prefix = [_features(a, t, False) for t in _PREFIX]
        return pulse+prefix*3, _truth(c, a)


@dataclass(frozen=True)
class _Group:
    heads: dict
    counts: dict


@dataclass(frozen=True)
class _Model:
    env: str
    proposal: str
    seeds: frozenset
    groups: dict


def _train(samples):
    data = [_sample(c, y) for c, y in samples]
    counts = {k: np.zeros(_ROWS, dtype=np.int64) for k in
              ("fit_invalid", "fit_invalid_loss", "fit_invalid_event", "fit_failed")}
    counts["fit_size"] = np.array(sum(c["n"] for c, _ in samples))
    heads = {}
    for i in range(len(TASKS)):
        loss = np.concatenate([q["loss"][i] for _, q in data])
        event = np.concatenate([q["event"][i] for _, q in data])
        for j, name in enumerate(METHODS):
            x = np.concatenate([features[i][j] for features, _ in data])
            invalid = ~np.isfinite(x).all(1)
            bad_loss = invalid | ~np.isfinite(loss)
            bad_event = invalid | ~np.isfinite(event)
            counts["fit_invalid"][i, j] = (bad_loss | bad_event).sum()
            counts["fit_invalid_loss"][i, j] = bad_loss.sum()
            counts["fit_invalid_event"][i, j] = bad_event.sum()
            if bad_loss.any() and bad_event.any():
                continue
            # A whole unavailable head stays disabled. A constant dummy target
            # lets the separate finite head use every start, never a subset.
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    heads[i, j] = fit_prefix(
                        x, np.zeros_like(loss) if bad_loss.any() else loss,
                        np.zeros_like(event) if bad_event.any() else event,
                        kind="nonlinear" if name == "temporal" else "ridge",
                        seed=42, components=24, alpha=.05)
            except (np.linalg.LinAlgError, FloatingPointError):
                counts["fit_failed"][i, j] = 1
    return _Group(heads, counts)


def fit(samples):
    """Train only on assigned labels (raw) and/or valuelabels (veto) panels."""
    samples = list(samples)
    _check(bool(samples), "Empty training set")
    first = samples[0][0]
    roster = {c["initial"]: c for g in ("labels", "valuelabels") for c in config(g)
              if (c["env"], c["proposal"]) == (first["env"], first["proposal"])}
    seeds, paths = set(), {}
    for c, y in samples:
        expected = roster.get(c["initial"])
        _check(expected is not None and dict(c, periods=tuple(c["periods"])) == expected,
               "Only exact labels or valuelabels assignments of one environment and proposal may train")
        _check(not {c["initial"], c["noise"]} & seeds, "Duplicate training assignment")
        seeds.update((c["initial"], c["noise"]))
        paths.setdefault(c["policy"], []).append((c, y))
    groups = {k: _train(sorted(v, key=lambda pair: pair[0]["initial"])) for k, v in paths.items()}
    return _Model(first["env"], first["proposal"], frozenset(seeds), groups)


def _summary(r, conditional):
    scores = np.full((*_ROWS, len(METRICS)), np.nan)
    bins = np.full((*_ROWS, _BINS, len(CALIBRATION)), np.nan)
    for i in range(len(TASKS)):
        member = r["subset"][i] if conditional else np.ones_like(r["subset"][i])
        if not np.isfinite(member).all():
            continue
        pick = member.astype(bool)
        if not pick.any():
            for k in ("n", "invalid", "invalid_loss", "invalid_event", "positives"):
                scores[i, :, METRICS.index(k)] = 0
            bins[i, :, :, 0] = 0
            continue
        for j in range(len(METHODS)):
            s = metrics(r["loss"][i, pick], r["pred"][i, j, pick],
                        r["event"][i, pick], r["prob"][i, j, pick], bins=_BINS)
            scores[i, j] = [s[k] for k in METRICS]
            if s["calibration"] is not None:
                bins[i, j] = [[b[k] for k in CALIBRATION] for b in s["calibration"]]
    return scores, bins


def evaluate(model, c, y):
    """Evaluate a released disjoint panel. Keys and axis names are documented in the study note."""
    _check((model.env, model.proposal) == (c["env"], c["proposal"]), "Wrong environment or proposal")
    _check(not model.seeds.intersection((c["initial"], c["noise"])), "Training seed overlap")
    features, r = _sample(c, y)
    source = c["policy"] if c["policy"] in model.groups else next(iter(model.groups))
    group = model.groups[source]
    pred = np.full((*_ROWS, c["n"]), np.nan)
    prob = np.full_like(pred, np.nan)
    r.update({k: v.copy() for k, v in group.counts.items()})
    r.update(pred=pred, prob=prob, fit_veto=np.array(source == "veto"),
             transfer=np.array(source != c["policy"]),
             subset_unknown=(~np.isfinite(r["subset"])).sum(1))
    for (i, j), head in group.heads.items():
        x = features[i][j]
        ok = np.isfinite(x).all(1)
        # Even a one-class head cannot silently rescue an invalid feature row.
        f, p = head.predict(np.where(ok[:, None], x, 0.))
        if not r["fit_invalid_loss"][i, j]:
            pred[i, j] = np.where(ok & np.isfinite(f), f, np.nan)
        if not r["fit_invalid_event"][i, j]:
            prob[i, j] = np.where(ok & np.isfinite(p), p, np.nan)
    r["metrics"], r["calibration"] = _summary(r, False)
    r["conditional"], r["conditional_calibration"] = _summary(r, True)
    return r
