"""Post-action cost audit for the Wave-10 zero-continuation triangle.

This reduction needs NumPy and the independent interval code. It never imports
the flow solver, controller, training data or checkpoint loaders.
"""
from __future__ import annotations

import numpy as np

from .risk_bounds import tree_diagnostics


PAIR = ("base", "paid", "alignment", "square", "slow_align", "slow_square", "load_projection")
ENDS = (20, 50, 100, 200, 500)
WINDOWS = (1, 2, 4, 8, 16)
PARTS = ("align", "square", "slow_align", "slow_square", "fast_align", "fast_square",
         "load_projection")
SPLIT = tuple(prefix+k for prefix in ("win_", "tail_") for k in PARTS)
BY_PULSE = ("S", "T", "D", *SPLIT, "amplification", "peak_amplification")
BY_START = ("J", "J0", "signed", "gain")
BY_DECISION = ("fee", "energy", "zero", "bad", "alarm", "take")
IDENTITY_ATOL, IDENTITY_RTOL = 2.e-8, 2.e-10


def need(ok, why):
    if not ok:
        raise ValueError(why)


def close(x, y, why, atol=1.e-10, rtol=2.e-10):
    need(np.allclose(x, y, atol=atol, rtol=rtol), why)


def _finite_match(x, y, why, **kwargs):
    keep = np.isfinite(x) & np.isfinite(y)
    close(x[keep], y[keep], why, **kwargs)


def _ledger(c, raw):
    h, n, policy = c["horizon"], c["n"], c["policy"]
    need(h > 0 and n > 0 and raw["policy"] == policy and policy in ("raw", "zero", "veto"),
         "Unexpected policy or tree dimensions")
    need(c.get("clock", "post") == raw.get("clock", "post") == "post", "Wrong charging clock")
    flags = ("take", "bad", "alarm", "latent", "physical", "baseline_alarm")
    costs = ("fee", "energy", "zero", "untreated_local", "proposed")
    a = {k: np.asarray(raw[k]) for k in (*flags, *costs, "initial", "executed", "proposal", "paired")}
    for k in flags:
        need(a[k].dtype == np.bool_ and a[k].shape == (h, n), "Bad flag "+k)
    for k in costs:
        need(a[k].shape == (h, n) and a[k].dtype == np.float64, "Bad charge "+k)
    need(a["initial"].shape == (n,) and np.isfinite(a["initial"]).all()
         and (a["initial"] >= 0.).all(), "Bad initial charge")
    need(a["executed"].shape == a["proposal"].shape == (h, n, 8), "Bad controls")
    pair = a["paired"]
    need(pair.dtype == np.float64 and pair.shape == (h, h, n, len(PAIR)), "Bad tree layout")
    t = np.arange(h)
    lower = t[:, None] >= t[None, :]
    need(not pair[~lower].any(), "Unexpected label before its decision")
    b, p = pair[..., 0], pair[..., 1]
    for k in (0, 1, 3, 5):
        need(not (pair[..., k] < 0.).any(), "Negative field or perturbation energy")
    _finite_match(p[t, t], a["energy"], "Selected successor is off clock")
    _finite_match(b[t, t], a["untreated_local"], "Local free successor is off clock")
    _finite_match(b[:, 0], a["zero"], "Untreated path is off clock")
    _finite_match(p[:, :-1][lower[:, 1:]], b[:, 1:][lower[:, 1:]], "Broken adjacent history")
    u = a["executed"].astype(float, copy=False)
    need((abs(u[np.isfinite(u)]) <= .300001).all(), "Command exceeds the cap")
    _finite_match(.01*np.square(u).mean(-1), a["fee"], "Wrong one-time price", atol=1.e-12)
    valid = ~a["bad"]
    free, offer = a["untreated_local"], a["proposed"]
    if policy == "veto":
        threshold = 1.e-9*np.maximum(1., np.maximum(free, offer))
        take = valid & (free-offer > threshold)
    else:
        take = np.full((h, n), policy == "raw")
    need(np.array_equal(a["take"], take), "Wrong selector decision")
    expected = np.where(take[..., None], a["proposal"].astype(float), 0.)
    _finite_match(u[valid], expected[valid], "Executed proposal mismatch", atol=1.e-12)
    _finite_match(a["energy"]+a["fee"], np.where(take, offer, free), "Selected price mismatch")
    limit = 100*np.maximum(1., a["initial"])
    need(np.array_equal(a["physical"], a["energy"] > limit)
         and np.array_equal(a["baseline_alarm"], a["zero"] > limit), "Alarm threshold mismatch")
    alarm = (np.maximum(a["energy"], a["zero"]) > limit) | a["latent"] | a["bad"]
    need(np.array_equal(alarm, a["alarm"]), "Alarm ledger mismatch")
    return a


def _ratio(num, den):
    return num/den if den else None


def _bands(v):
    align, square, low_a, low_q, force = v[:, 1:].T
    return align, square, low_a, low_q, align-low_a, square-low_q, force


def _pulse(x, fee, windows):
    """x[successor, origin, field]. Zero padding was checked before this call."""
    h = len(x)
    t = np.arange(h)
    v = np.concatenate(((x[..., 1]-x[..., 0])[..., None], x[..., 2:]), axis=2)
    before = np.cumsum(v, axis=0)
    after = np.zeros((h+1, h, v.shape[-1]))
    after[:h] = np.cumsum(v[::-1], axis=0)[::-1]
    q = x[..., 3]
    maximum = np.maximum.accumulate(q, axis=0)
    first = q[t, t]
    for m in windows:
        end = np.minimum(t+m, h)
        inside, outside = before[end-1, t], after[end, t]
        s, tail = -inside[:, 0]-fee, outside[:, 0]
        net = tail-s
        need(not outside[end == h].any(), "Tail charged after the deadline")
        close(-s, inside[:, 1]+inside[:, 2]+fee, "Window split failed", IDENTITY_ATOL, IDENTITY_RTOL)
        close(tail, outside[:, 1]+outside[:, 2], "Tail split failed", IDENTITY_ATOL, IDENTITY_RTOL)
        close(net, before[-1, :, 0]+fee, "Window changed the pulse cost", IDENTITY_ATOL, IDENTITY_RTOL)
        close(net, before[-1, :, 1]+before[-1, :, 2]+fee, "Alignment split failed",
              IDENTITY_ATOL, IDENTITY_RTOL)
        parts = dict(zip(SPLIT, (*_bands(inside), *_bands(outside)), strict=True))
        for k, values in (("amplification", q), ("peak_amplification", maximum)):
            ratio = np.divide(values[end-1, t], first, out=np.full(h, np.nan), where=first > 0.)
            parts[k] = np.sqrt(ratio)
            need(np.isfinite(parts[k][first > 0.]).all(), "Invalid amplification")
        yield dict(S=s, T=tail, D=net, **parts)


def _summarize(pulse, signed, active, h, m):
    out = {k: None for k in ("S", "T", "D", *SPLIT, "identity_error", "saved", "losses",
                            "saved_losses", "strict_reversal", "amp_n", "amplified", "amp_mean",
                            "amp_max", "peak_max", "untruncated")}
    if pulse is None:
        return out
    for k in ("S", "T", "D", *SPLIT):
        out[k] = float(pulse[k].sum())
    error = out["D"]-signed
    close(out["D"], signed, "Paired policy difference failed", IDENTITY_ATOL, IDENTITY_RTOL)
    save, loss = pulse["S"] > 0., pulse["D"] > 0.
    keep = active & np.isfinite(pulse["amplification"])
    amp = pulse["amplification"][keep]
    out.update(identity_error=error, saved=int((active & save).sum()), losses=int((active & loss).sum()),
               saved_losses=int((active & save & loss).sum()), amp_n=int(keep.sum()),
               amplified=int((amp > 1.).sum()), amp_mean=float(amp.mean()) if len(amp) else None,
               amp_max=float(amp.max()) if len(amp) else None,
               peak_max=float(pulse["peak_amplification"][keep].max()) if len(amp) else None,
               untruncated=int((active & (np.arange(h)+m <= h)).sum()))
    if m == 1:
        out["strict_reversal"] = bool((pulse["S"] >= 0.).all() and out["S"] > 0. and signed > 0.)
    return out


def _intervals(record, windows):
    rows = tree_diagnostics(record, windows=windows)
    for row in rows:
        good, n = row["valid"], row["eligible"]
        if good:
            need(0 <= row["covered"] <= n and 0 <= row["wrong"] <= row["decided"] <= n
                 and row["positive"]+row["negative"] == row["decided"], "Inconsistent interval counts")
            need((n == 0 and row["mean_width"] is None)
                 or (n and np.isfinite(row["mean_width"]) and row["mean_width"] >= 0.),
                 "Bad interval width")
        row.update(coverage=_ratio(row["covered"], n), decision_rate=_ratio(row["decided"], n),
                   error_rate=_ratio(row["wrong"], row["decided"]), wrong_rate=_ratio(row["wrong"], n))
    return rows


def reduce_tree(c, record):
    """Return start rows, retrospective interval rows and arrays for a single job."""
    a = _ledger(c, record)
    H, n = c["horizon"], c["n"]
    ends = tuple(sorted({e for e in ENDS if e <= H} | {H}))
    windows = [tuple(sorted({min(m, e) for m in WINDOWS} | {e})) for e in ends]
    r = dict(horizons=np.array(ends), windows=np.array(windows), t=np.arange(1, H+1),
             start=np.arange(n), command_norm=np.linalg.norm(a["executed"], axis=-1).T.copy(),
             first_displacement=np.sqrt(2*a["paired"][np.arange(H), np.arange(H), :, 3].T))
    r.update({k: a[k].T.copy() for k in BY_DECISION})
    r.update({k: np.full((n, len(ends)), np.nan) for k in BY_START})
    r.update({k: np.zeros((n, len(ends)), dtype=bool) for k in ("tree_valid", "gain_valid")})
    r.update({k: np.full((n, len(ends), len(windows[0]), H), np.nan) for k in BY_PULSE})
    starts, bounds = [], []
    for j, (h, ws) in enumerate(zip(ends, windows, strict=True)):
        # No later ledger entry or pair can invalidate an earlier, complete prefix.
        block = {k: a[k][:h] for k in ("fee", "executed", "bad", "alarm")}
        block["paired"] = a["paired"][:h, :h]
        block["bad"] = block["bad"] | ~np.isfinite(a["energy"][:h]+a["zero"][:h])
        block["bad"] |= ~np.isfinite(a["untreated_local"][:h]+a["proposed"][:h])
        block["bad"] |= ~np.isfinite(a["proposal"][:h]).all(axis=-1)
        rows = _intervals(block, ws)
        bounds.extend(rows)
        valid = {row["start"]: row["valid"] for row in rows}
        for i in range(n):
            fee = block["fee"][:, i]
            norm = r["command_norm"][i, :h]
            active = norm > 0.
            paid = a["energy"][:h, i]+fee
            zero = a["zero"][:h, i]
            J, J0 = float(paid.sum()), float(zero.sum())
            signed = float((paid-zero).sum())
            gain_ok = bool(np.isfinite([J, J0, signed]).all() and J0 > 0. and not a["bad"][:h, i].any())
            gain = 100*(J0-J)/J0 if gain_ok else None
            r["tree_valid"][i, j], r["gain_valid"][i, j] = valid[i], gain_ok
            for k, v in zip(BY_START, (J, J0, signed, gain), strict=True):
                r[k][i, j] = v
            common = dict(tree_valid=valid[i], gain_valid=gain_ok, alarm=bool(block["alarm"][:, i].any()),
                          bad=bool(a["bad"][:h, i].any()), take=int(a["take"][:h, i].sum()),
                          nonzero=int(active.sum()), effort=float(fee.sum()), mean_norm=float(norm.mean()),
                          nonzero_mean_norm=float(norm[active].mean()) if active.any() else None,
                          max_norm=float(norm.max()), J=J, J0=J0, signed=signed, gain=gain)
            pulses = _pulse(block["paired"][:, :, i], fee, ws) if valid[i] else [None]*len(ws)
            for k, (m, pulse) in enumerate(zip(ws, pulses, strict=True)):
                if pulse is not None:
                    for key in BY_PULSE:
                        r[key][i, j, k, :h] = pulse[key]
                starts.append(dict(start=i, horizon=h, window=m, **common,
                                   **_summarize(pulse, signed, active, h, m)))
    return starts, bounds, r
