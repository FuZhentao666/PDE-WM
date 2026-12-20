"""Paired half-amplitude consequences of previously computed work enclosures.

Both contrasts share directions, replacement magnitude before scaling, and
the same two switch states. No additional trajectories or model calls.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_rkreport as report
else:
    import risk_rkreport as report

rr, need = report.rr, report.need
cert = report.verify.cert
GUARD = 2.**-30


def predict(path):
    """Enclose D = B_full - B_half and |B_half - B_full/2| at once."""
    need(path.shape[-2:] == (2, len(cert.NAMES)), "Bad amplitude pairing")
    full, half = path[..., 0, :], path[..., 1, :]
    need(np.array_equal(full[..., 7:9], half[..., 7:9]), "Linear response drift")
    lo, hi = full[..., 7], full[..., 8]
    need(np.all(np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)), "Invalid linear range")
    q, e, h = full[..., 2], full[..., 3], half[..., 3]
    need(np.all((q >= 0) & (e >= 0) & (h >= 0)), "Invalid charge allowance")
    finite = np.isfinite(q)
    need(np.all(half[..., 2][finite] == .25*q[finite]), "Wrong quadratic scaling")
    # Same nominal b, same unknown phases. Homogeneous terms cancel partly.
    minimum, maximum = cert.MIN[0], cert.MAX[0]
    rad = (.75*q+e+h)*(1+GUARD)+GUARD
    lower = .5*np.minimum(minimum*lo, maximum*lo)-rad
    upper = .5*np.maximum(minimum*hi, maximum*hi)+rad
    departure = (.25*q+h+.5*e)*(1+GUARD)+GUARD
    # Require two strict signs. This directly proves ordered absolute magnitudes.
    pos = (lower > 0) & (half[..., 0] > 0)
    neg = (upper < 0) & (half[..., 1] < 0)
    strict = pos.astype(np.int8)-neg.astype(np.int8)
    return np.stack((lower, upper), axis=-1), departure, strict


def check(path, y):
    interval, departure, strict = predict(path)
    full, half = y[..., 0], y[..., 1]
    delta = full-half
    gap = abs(half-.5*full)
    report.check_interval(interval, delta)
    need(np.all(gap <= departure), "Response departure exceeds allowance")
    observed = (full*half > 0) & (abs(half) < abs(full))
    need(np.all((strict == 0) | ((strict*delta > 0) & observed)), "Failed strict contraction")
    return interval, departure, strict, gap, observed


def reduce(folder, compact, size, multi=None, flux=None, retry=None):
    starts, meta = rr.load(compact, "starts")
    jobs = rr.ledger(folder)["jobs"]
    need(meta["jobs"] == jobs and len(jobs) > 0, "Unpaired numerical input")
    multi, flux = multi or folder/"multi", flux or folder/"flux"
    panels = {}
    for i, lo, hi in rr.chunks(folder, size):
        name = rr.part(jobs[i]["name"], lo, hi)
        source = retry if retry is not None and (retry/(name+".json")).exists() else flux
        audit, a = rr.load(multi, name)
        validation, b = rr.load(source, name)
        need(a["job"] == b["job"] == jobs[i] and a["source"] == b["source"]
             and a["cert_sha256"] == meta["cert_sha256"] and
             b["bound_sha256"] in meta["diagnostic_versions"], "Amplitudes on different paths")
        curve, y = audit["path"], validation["observed"]
        interval, departure, strict, gap, observed = check(curve, y)
        sel = starts["steps"][i]-1
        np.testing.assert_array_equal(curve[:, sel, :, :2], starts["multi"][i, lo:hi])
        np.testing.assert_array_equal(y[:, sel], starts["observed"][i, lo:hi])
        panels.setdefault(i, []).append((lo, dict(difference=interval[:, sel], deviation=departure[:, sel],
            strict=strict[:, sel], error=gap[:, sel], observed=observed[:, sel],
            all_decisions=np.sum(strict != 0, axis=1), all_observed=observed.sum(1))))
    packed = {k: np.stack([np.concatenate([t[k] for _, t in sorted(panels[i])])
                          for i in range(len(jobs))]) for k in panels[0][0][1]}
    rows = []
    for env in ("turb", "jets"):
        for grid in ("low", "fine"):
            idx = [i for i, j in enumerate(jobs) if j["config"]["env"] == env and j["config"]["scheme"] == grid]
            idx.sort(key=lambda i: jobs[i]["config"]["fit"])
            for t, label in enumerate(report.LABELS):
                full, half = starts["observed"][idx, :, t].transpose(2, 0, 1)
                strict = packed["strict"][idx, :, t]
                delta, error = packed["difference"][idx, :, t], packed["error"][idx, :, t]
                exact = packed["observed"][idx, :, t]
                rows.append(dict(env=env, scheme=grid, endpoint=label, n=full.size,
                    positive=int((strict > 0).sum()), negative=int((strict < 0).sum()),
                    predicted=int((strict != 0).sum()), wrong=int(((strict != 0) & ~exact).sum()),
                    observed=int(exact.sum()), sign_change=int((full*half < 0).sum()),
                    same_sign_tie_or_growth=int(((full*half > 0) & (abs(half) >= abs(full))).sum()),
                    zero=int((full*half == 0).sum()), median_abs_departure=float(np.median(error)),
                    median_width=float(np.median(delta[..., 1]-delta[..., 0])),
                    by_fit="|".join(str(int(n)) for n in (strict != 0).sum(1))))
    report.write_csv(compact/"scale.csv", rows)
    rr.save(compact, "scale", packed, dict(parent=meta["sha256"], source=rr.sha(__file__),
            counts_sha256=rr.sha(compact/"scale.csv"), comparisons=meta["comparisons"]//2,
            decisions=int(packed["all_decisions"].sum()), realized=int(packed["all_observed"].sum())))
    for row in rows:
        if row["endpoint"] == "end":
            print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("--size", type=int, default=4)
    for k in ("multi", "flux", "retry"):
        parser.add_argument("--"+k, type=Path)
    reduce(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
