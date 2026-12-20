"""Rebuild paired pulse and prefix results, including every solver intersection."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

TASKS = ("jets", "turb")
SCHEMES = ("low", "wide", "fine")
ENDS = (20, 50, 100, 200, 500)
PROPOSALS = ("contrast", "oracle")
ACTIONS = ("sum2", "each2", "sum4", "each4")
ARMS = ("zero", *(p+"_"+k for p in PROPOSALS for k in ACTIONS))
ALARMS = ("numerical", "physical", "latent")
COLUMNS = ("cost", "fee", "instant", "preview", "prefix_min", "individual_min", "prefix_bad",
           "individual_bad", "nonzero", "slack", "changed", "trial_gap")
FIELDS = ("table", "env", "scheme", "horizon", "arm", "other", "metric", "mean", "ci_low", "ci_high")
BLOCKS = [[511013+137*i, 601+2*i, 211615303+509*i, 221619811+509*i] for i in range(32)]
SHAPES = {"alarms": (2, 32, 3, 9, 16, 3), "prefixes": (2, 32, 3, 9, 5, 16, 12),
          "initial": (2, 32, 3, 16), "identity": (2, 32, 2, 16, 32)}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_inputs(data):
    need(set(data) == set(SHAPES), "Unexpected input")
    for key, shape in SHAPES.items():
        v = data[key]
        fmt = {"alarms": "<i2", "identity": "|u1"}.get(key, "<f8")
        need(v.shape == shape and v.dtype.str == fmt, "Invalid "+key)
    init = data["initial"]
    need(np.all(np.isfinite(init) & (init >= 0.)), "Invalid initial energy")
    need(np.allclose(init[:, :, 1], init[:, :, 2], atol=1.e-11, rtol=1.e-10), "Wide and fine grids differ")
    for group in data["identity"]:
        for i in range(2):
            need(len(np.unique(group[:, i].reshape(-1, 32), axis=0)) == 512, "Reused start")
    a = data["alarms"]
    need(np.all((a == -1) | ((a > 0) & (a <= 500))), "Bad alarm time")
    need(np.all(a[:, :, :, 0, :, 2] == -1), "Latent alarm without reader")
    p = data["prefixes"]
    need(not np.isinf(p).any() and not p[:, :, :, 0, :, :, 1:].any(), "Invalid untreated record")
    need(not (np.diff(p[..., 0], axis=4) < -1.e-10).any(), "Decreasing paid cost")


def tails(x):
    # With 16 starts, the lower tenth gives weights 5/8 and 3/8.
    y = np.sort(x, axis=-1)
    good = np.isfinite(x).all(-1)
    return (np.where(good, y[..., :2].mean(-1), np.nan),
            np.where(good, (5*y[..., 0]+3*y[..., 1])/8, np.nan))


def paths(fields, alarms, i, reference=None):
    h = np.array(ENDS)[None, None, :, None]
    flags = {k: (t > 0) & (t <= h) for k, t in
             ((k, alarms[:, :, i, None, :, j]) for j, k in enumerate(ALARMS))}
    p = {k: fields[:, :, i, :, :, j] for j, k in enumerate(COLUMNS)}
    active = ~flags["numerical"]
    need(all(np.isfinite(x[active]).all() for x in p.values()), "Unreported missing value")
    cost, fee = (np.where(active, p[k], np.nan) for k in ("cost", "fee"))
    need(((cost >= fee) & (fee >= 0))[active].all(), "Negative field or effort")
    if reference is None:
        z, alarm = cost, flags["physical"] | ~active
    else:
        z, alarm = reference["cost"], reference["failed"]
    invalid_ref = ~np.isfinite(z) | (z <= 0)
    alarm = alarm | invalid_ref
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gain = np.where(invalid_ref, np.nan, (z-cost)/z*100.)
    valid = np.isfinite(gain)
    adverse = (gain < 0) | ~valid
    failed = ~valid | alarm | np.logical_or.reduce(list(flags.values()))
    worst, cvar = tails(gain)
    policy = {k: v.mean(-1) for k, v in
              dict(cost=cost, zero=z, gain=gain, state=cost-fee, effort=fee, adverse=adverse,
                   invalid=~valid, failure=failed, **flags, other=alarm, invalid_reference=invalid_ref,
                   savings=np.where(valid, z-cost, np.nan)).items()}
    policy.update(worst10=worst, cvar10=cvar)
    row = dict(policy=policy, gain=gain, cost=cost, failed=failed)
    if i == 0:
        return row
    arm = ARMS[i]
    m = int(arm[-1])
    cap = h*m-m*(m-1)//2
    for key, limit in (("nonzero", h), ("changed", h), ("individual_bad", cap), ("prefix_bad", cap)):
        x = p[key]
        need(((x == np.floor(x)) & (x >= 0) & (x <= limit))[active].all(), "Impossible "+key)
    for key in ("fee", "instant", "slack", "nonzero", "changed", "trial_gap", "individual_bad"):
        need(not (np.diff(p[key], axis=2)[active[:, :, 1:]] < -1.e-9).any(), "Decreasing "+key)
    for key in ("individual_min", "prefix_min"):
        need(not (np.diff(p[key], axis=2)[active[:, :, 1:]] > 1.e-9).any(), "Increasing minimum")
    need(((p["prefix_bad"] == 0) & (p["prefix_min"] >= 0) & (p["instant"] >= p["slack"])
          & (p["slack"] >= 0) & (p["trial_gap"] >= 0) & (p["preview"] >= 0)
          & ((p["changed"] > 0) | (p["trial_gap"] == 0))
          & ((p["individual_min"] < 0) == (p["individual_bad"] > 0)))[active].all(), "Invalid comparison")
    if "each" in arm:
        need((p["individual_bad"][active] == 0).all(), "Separate order violated")
    for k in p:
        p[k] = np.where(valid, p[k], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(valid, 100./z, np.nan)
    event = valid & (z < cost) & (p["instant"] > 0) & (p["preview"] > 0) & (p["prefix_min"] >= 0)
    every = event & (p["individual_min"] >= 0)
    values = dict(nonzero=p["nonzero"]/h, disagreement=p["changed"]/h,
                  remaining_pp=gain-scale*p["preview"], remaining=z-cost-p["preview"])
    for k in ("instant", "preview", "slack", "trial_gap"):
        values[k], values[k+"_pp"] = p[k], scale*p[k]
    for k in ("individual_min", "prefix_min", "individual_bad", "prefix_bad"):
        values[k] = p[k]
    preview = {k: x.mean(-1) for k, x in values.items()}
    preview.update(missing=(~valid).sum(-1), reversal=event.mean(-1), separate=every.mean(-1),
                   count=event.sum(-1), each_count=every.sum(-1))
    all_ok, joint, strong = (x.all(axis=1) for x in (valid, event, every))
    complete = all_ok.all(-1)
    shared = dict(valid_all=all_ok.sum(-1), missing=(~all_ok).sum(-1),
                  count=joint.sum(-1), each_count=strong.sum(-1),
                  reversal=joint.mean(-1), separate=strong.mean(-1),
                  majority=complete & (joint.sum(-1) > 8), each_majority=complete & (strong.sum(-1) > 8))
    return dict(**row, preview=preview, agreement=shared,
                matches=dict(valid=all_ok, joint=joint, separate=strong))


def comparisons():
    for name in ARMS[1:]:
        yield name, "zero"
    for k in ACTIONS:
        yield "contrast_"+k, "oracle_"+k
    for p in PROPOSALS:
        for x, y in (("each2", "sum2"), ("each4", "sum4"), ("sum4", "sum2"), ("each4", "each2")):
            yield p+"_"+x, p+"_"+y


def paired(x, y):
    delta = x["gain"]-y["gain"]
    cost = x["cost"]-y["cost"]
    valid = np.isfinite(delta)
    win = ((delta > 0) & valid).mean(-1)
    w, v = tails(delta)
    diff = {k+"_change": x["policy"][k]-y["policy"][k] for k in ("adverse", "failure", "worst10", "cvar10")}
    return dict(gain_pp=delta.mean(-1), savings=-cost.mean(-1), cost_change=cost.mean(-1),
                win=np.where(valid.all(-1), win, np.nan), strict_win_all=win,
                invalid=(~valid).mean(-1), alarm_union=(x["failed"] | y["failed"]).mean(-1),
                **diff, worst10_delta=w, cvar10_delta=v)


def matching(env, records):
    """Follow the same start through all four choices of window and constraint."""
    for j, (_, _, seed, _) in enumerate(BLOCKS):
        for p in PROPOSALS:
            for t in range(16):
                row = dict(env=env, dataset=seed, proposal=p, start=t)
                for k in ACTIONS:
                    values = records[p+"_"+k]["matches"]
                    for name, v in values.items():
                        row[k+"_"+name] = int(v[j, -1, t])
                yield row


def statistics(data, matches=None):
    check_inputs(data)
    result = {}
    for task, env in enumerate(TASKS):
        def emit(table, arm, values, other=""):
            for k, array in values.items():
                schemes = ("",) if table == "agreement" else SCHEMES
                for j, scheme in enumerate(schemes):
                    v = array if not scheme else array[:, j]
                    need(v.shape == (32, 5), "Missing block axis")
                    for h, col in zip(ENDS, v.T, strict=True):
                        key = table, env, scheme, str(h), arm, other, k
                        need(key not in result, "Repeated comparison")
                        result[key] = col
        records = {}
        for i, arm in enumerate(ARMS):
            r = records[arm] = paths(data["prefixes"][task], data["alarms"][task], i, records.get("zero"))
            emit("policy", arm, r["policy"])
            if i:
                emit("preview", arm, r["preview"])
                emit("agreement", arm, r["agreement"])
        if matches is not None:
            matches.extend(matching(env, records))
        for p, q in comparisons():
            emit("paired", p, paired(records[p], records[q]), q)
    return result


def intervals(blocks):
    # The same positions are drawn once per replicate across all paired comparisons.
    rng = np.random.Generator(np.random.PCG64(20261217))
    samples = rng.integers(32, size=(20000, 32))
    weights = np.stack([(samples == j).sum(1) for j in range(32)], axis=1)/32.
    labels = sorted(blocks)
    m = np.array([blocks[k] for k in labels], dtype=float)
    need(m.shape == (len(labels), 32), "Need 32 ordered block values")
    good = np.isfinite(m).all(-1)
    unique, inverse = np.unique(m[good], axis=0, return_inverse=True)
    bands = np.empty((len(unique), 2))
    for i in range(0, len(bands), 64):
        values = np.einsum("ab,cb->ca", weights, unique[i:i+64], optimize=False)
        bands[i:i+64] = np.quantile(values, [.025, .975], axis=1).T
    out = np.full((len(labels), 3), np.nan)
    out[good, 0] = m[good].mean(-1)
    out[good, 1:] = bands[inverse.reshape(-1)]
    return {k: tuple(float(x) for x in row) if ok else (None,)*3
            for k, row, ok in zip(labels, out, good, strict=True)}


def dump(path, rows):
    with path.open("x", newline="", encoding="ascii") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for k in sorted(rows):
            w.writerow((*k, *rows[k]))


def compare(path, actual):
    remaining = set(actual)
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.reader(f)
        need(tuple(next(reader)) == FIELDS, "Expected labelled estimates")
        for row in reader:
            k = tuple(row[:-3])
            need(k in remaining, "Unknown or duplicate result")
            remaining.remove(k)
            for x, y in zip(actual[k], row[-3:], strict=True):
                need((x is None and y == "") or
                     (x is not None and y != "" and abs(x-float(y)) <= 1.e-10+1.e-9*abs(x)),
                     "Different estimate for "+str(k))
    need(not remaining, "Missing result")


def metadata(path):
    hashes = {k: sha256((path/k).read_bytes()).hexdigest() for k in ("panel.npz", "reference.csv")}
    return dict(blocks=BLOCKS, arms=list(ARMS), tasks=list(TASKS), schemes=list(SCHEMES),
                ends=list(ENDS), fields=list(COLUMNS), alarms=list(ALARMS), sha256=hashes)


def main(path, out=None):
    need(json.loads((path/"inventory.json").read_bytes()) == metadata(path), "Wrong assignment or data")
    with np.load(path/"panel.npz", allow_pickle=False) as z:
        need(len(z.files) == len(SHAPES), "Duplicate array")
        data = {k: z[k] for k in z.files}
    matches = []
    table = intervals(statistics(data, matches))
    need(len(matches) == 2048, "Incomplete matched starts")
    compare(path/"reference.csv", table)
    if out:
        out.mkdir(parents=True, exist_ok=False)
        dump(out/"recomputed.csv", table)
        with (out/"matching.csv").open("x", encoding="ascii", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(matches[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(matches)
    print("Matched", len(table), "estimates including all three-solver intersections")
    for env in TASKS:
        for name in ARMS[1:]:
            key = ("agreement", env, "", "500", name, "")
            print(env, name, "of 512 starts across all schemes, valid / cumulative / separate",
                  *(round(32*table[key+(k,)][0]) for k in ("valid_all", "count", "each_count")))


    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    main(Path(__file__).resolve().parent, parser.parse_args().out)
