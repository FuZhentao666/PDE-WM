#!/usr/bin/env python3
"""KS actuator-readout complement interventions. Development data only."""
from __future__ import annotations

import argparse
import csv
from itertools import product, combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import read_records, timed_flag
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED
from scripts.export_wave10_phase import raw, require
from scripts import export_wave10_kernel as ex
from scripts.summarize_wave10_planners import Intervals, mean

MODELS = ("linear", "free", "ph", "gru")
LOSSES = ("state", "contrast")
TREATMENTS = ("whole", "carry", "zero", "reflect", "shadow", "oracle")
DATA = (42, 202709)
SEEDS = (101, 102, 103)
SHAPE = (2, 3, 64)


def write(dest, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def angles(plant, anchor):
    axes = (-1, -2)
    dot = (plant*anchor).sum(axis=axes)
    den = np.linalg.norm(plant, axis=axes)*np.linalg.norm(anchor)
    return dot/den


def metrics(plant, anchor, p):
    """Full gradient matrices, then the restrictions to the two orthogonal spaces."""
    q = np.eye(len(p))-p
    norm = lambda x: np.linalg.norm(x, axis=(-1, -2))
    full, null = norm(plant), norm(plant @ q)
    return dict(anchor_norm=norm(anchor), physical_norm=full, gap=norm(anchor-plant),
                anchor_fraction=norm(anchor @ q)/norm(anchor), physical_fraction=null/full,
                alignment=angles(plant, anchor), in_alignment=angles(plant @ p, anchor @ p),
                out_alignment=angles(plant @ q, anchor @ q),
                in_error=norm((anchor-plant) @ p), out_error=norm((anchor-plant) @ q))


def check_response(response):
    p = np.asarray(response["projection"])
    require(p.shape == (32, 32) and np.allclose(p, p.T, atol=1.e-11, rtol=1.e-11) and
            np.allclose(p @ p, p, atol=1.e-11, rtol=1.e-11) and np.linalg.matrix_rank(p) == 8,
            "Not a rank-eight orthogonal projection")
    for h in (1, 6):
        a, b, c = [np.asarray(response[key+str(h)]) for key in ("linear", "physical", "checks")]
        require(a.shape == (8*h, 32) and b.shape == (64, 8*h, 32) and c.shape == (64, 2) and
                all(np.isfinite(x).all() for x in (a, b, c)), "Mixed derivative shape or validity")
        delta = np.abs(c[:, 0]-c[:, 1])
        require(np.allclose(c[:, 0], c[:, 1], atol=2.e-6, rtol=1.e-4), "Failed directional derivative")
        for m in ([8] if h == 1 else [8, 48]):
            d = metrics(b[:, :m], a[:m], p)
            values = {k: np.broadcast_to(x, (64,)) for k, x in d.items()}
            require(all(np.isfinite(x).all() for x in values.values()), "Degenerate response")
            for j in range(64):
                yield dict(horizon=h, actions=m, path=j, fd_error=delta[j], **{k: v[j] for k, v in values.items()})


def vector(d):
    return np.asarray(d, dtype=np.float64)


def outcome(r):
    """Raw cumulative float32 costs are cast to float64 before subtraction."""
    s, m = r["paths"], r["metrics"]
    v = m["by_horizon"]["500"]
    a, b = vector(v["raw_cost"]), vector(v["zero_cost"])
    require(a.shape == b.shape == (64,), "Wrong number of paths")
    valid = np.isfinite(a) & np.isfinite(b) & (b > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(valid, 100.*(b-a)/b, np.nan)
    phys, lat, num = [timed_flag(m["first_"+name], 500) for name in ("physical", "latent", "nonfinite")]
    require(np.isfinite(g).sum() == 64-v["n_nonfinite"] and phys.sum() == v["physical_failures"] and
            lat.sum() == v["latent_failures"], "Missing invalid outcomes")
    out = dict(gain_pct=g, mean_cost=a, mean_zero_cost=b, price=vector(v["action_cost"]),
               adverse_rate=((g < 0) | ~valid).astype(float), nonfinite_rate=(~valid).astype(float),
               negative_rate=np.where(valid, g < 0, np.nan), physical_rate=phys.astype(float),
               latent_rate=lat.astype(float), numerical_rate=num.astype(float),
               observed_failure_rate=(~valid | phys | lat | num).astype(float))
    out.update({k: vector(x) for k, x in s.items()})
    require(all(x.shape == (64,) for x in out.values()), "Unequal sample")
    for a1, a2, x0, y0 in (("projected_power", "complementary_power", "twice_cross", "power"),
                           ("initial_model_component", "initial_filter_component", "initial_gradient_cross",
                            "initial_gradient_total")):
        ok = np.logical_and.reduce([np.isfinite(out[k]) for k in (a1, a2, x0, y0)])
        require(np.allclose((out[a1]+out[a2]+out[x0])[ok], out[y0][ok], atol=1.e-9, rtol=1.e-9),
                "Broken error decomposition")
    require(np.all(~np.isfinite(out["readout_residual"]) | (out["readout_residual"] <= 5.e-6)),
            "Broken readout equality")
    if r["treatment"] == "reflect":
        require(np.all(~np.isfinite(out["norm_residual"]) | (out["norm_residual"] <= 5.e-6)),
                "Broken reflection norm")
    return out


def collect(folder, results):
    fixed = {}
    originals, rows, resp, pair_map = {}, {}, [], {}
    counts = dict(steps=0, plan_checks=0, previous_attempts=0)
    for r in ex.records(folder):
        c = r["configuration"]
        counts["previous_attempts"] += len(r["earlier_attempts"])
        if c["kind"] == "mixed":
            ds = c["ds"]
            resp.extend(dict(dataset=ds, **v) for v in check_response(r["response"]))
            pair_map[ds] = r["metrics"]["pair_id"], r["metrics"]["anchor_id"]
            continue
        for v in (r, *r.get("endpoints", [])):
            cfg, m, t = v["configuration"], v["metrics"], v["validation"]
            key = (cfg["method"], cfg["objective"], v["treatment"], cfg["ds"], cfg["observer_seed"])
            require(key not in rows, "Duplicate cell")
            rows[key] = v
            if cfg["kind"] == "eval":
                originals[v["experiment_id"]] = v
            counts["steps"] += t["decisions"]
            counts["plan_checks"] += t["plan_checks"]
            d = cfg["ds"]
            require((m["pair_id"], m["anchor_id"]) == pair_map[d], "Derivative and controls use different inputs")
            def match(tag, expected):
                require(expected == fixed.setdefault(tag, expected), "Mismatched "+tag[0])
            match(("bank", d), [m["input_id"], t["first_y"], m["by_horizon"]["500"]["zero_cost"]])
            match(("policy", d, cfg["objective"], cfg["observer_seed"]),
                  [m["observer"]["state_id"], t["first_readout"]])
            match(("dynamics", d, cfg["method"], cfg["seed"]), m["checkpoint_state"])
    require(len(originals) == 96 and set(rows) == set(product(MODELS, LOSSES, TREATMENTS, DATA, SEEDS)),
            "Incomplete complement ledger")
    for record in read_records(results, {"dev_ks"}):
        other = originals.pop(record["experiment_id"], None)
        if other is None:
            continue
        require(all(record[k] == other[k] for k in ("git_commit", "configuration", "source_sha256", "metrics")),
                "Endpoint no longer agrees with public record")
    require(not originals, "Original endpoint missing")
    return rows, resp, counts


def paired(a, b):
    g = a["gain_pct"]-b["gain_pct"]
    ratio = lambda positive: np.where(np.isfinite(g), positive, np.nan)
    d = dict(delta_gain_pp=g, saving=b["mean_cost"]-a["mean_cost"],
             win_rate=ratio(g > 0), tie_rate=ratio(g == 0))
    for name in ("adverse_rate", "nonfinite_rate", "physical_rate", "latent_rate", "observed_failure_rate",
                 "field_error", "sensitivity_error", "saturation", "power", "initial_gradient_total",
                 "initial_model_alignment", "action_norm"):
        d["delta_"+name] = a[name]-b[name]
    d["worse_field_better_gain"] = np.where(
        np.isfinite(g) & np.isfinite(d["delta_field_error"]), (d["delta_field_error"] > 0) & (g > 0), np.nan)
    return d


def summarize(rows, B):
    ci = Intervals(B)
    data, per_seed, arms, pairs = {}, [], [], []
    for key, r in rows.items():
        model, loss, treatment, ds, t = key
        value = data[key] = outcome(r)
        per_seed.append(dict(model=model, loss=loss, treatment=treatment, dataset=ds, observer_seed=t,
                             model_seed=r["configuration"]["seed"], experiment_id=r["experiment_id"],
                             n=64, **{name: mean(x) for name, x in value.items()}))
    groups = {}
    for family in product(MODELS, LOSSES, TREATMENTS):
        group = [data[(*family, d, s)] for d, s in product(DATA, SEEDS)]
        a = groups[family] = {k: np.stack([v[k] for v in group]).reshape(SHAPE) for k in group[0]}
        label = dict(zip(("model", "loss", "treatment"), family))
        row = dict(**label, n=a["gain_pct"].size, invalid=int(a["nonfinite_rate"].sum()),
                   failures=int(a["observed_failure_rate"].sum()))
        ci.add(row, a, tail=a["gain_pct"])
        arms.append(row)

    def contrast(left, right):
        l, r = groups[left], groups[right]
        require(np.array_equal(l["mean_zero_cost"], r["mean_zero_cost"], equal_nan=True), "Different zero paths")
        row = dict(lhs="/".join(left), rhs="/".join(right))
        ci.add(row, paired(l, r))
        pairs.append(row)

    for model, loss in product(MODELS, LOSSES):
        for right, left in combinations(TREATMENTS, 2):
            contrast((model, loss, left), (model, loss, right))
    for model, t in product(MODELS, TREATMENTS):
        contrast((model, "contrast", t), (model, "state", t))
    for model, loss, t in product(MODELS[1:], LOSSES, TREATMENTS):
        contrast((model, loss, t), ("linear", loss, t))
    ci.finish()
    return per_seed, arms, pairs


def run(results, folder, out, B):
    rows, resp, proof = collect(folder, results)
    per_seed, arms, pairs = summarize(rows, B)
    proof.update(new_jobs=194, original_jobs=96, seed=DEFAULT_SEED, B=B, arms=len(arms), pairs=len(pairs),
                 response_rows=len(resp), first_state_paths=128)
    out.mkdir(exist_ok=True, parents=True)
    for name, table in (("by_seed", per_seed), ("arms", arms), ("pairs", pairs), ("response", resp)):
        write(out/(name+".csv"), table)
    (out/"validation.json").write_bytes(raw(proof))
    print(proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--folder", type=Path, default=ex.DEST)
    p.add_argument("--out", type=Path, default=ex.DEST)
    p.add_argument("--bootstrap", type=int, default=DEFAULT_B)
    args = p.parse_args()
    run(args.results, args.folder, args.out, args.bootstrap)
