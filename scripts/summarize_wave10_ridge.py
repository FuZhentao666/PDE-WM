"""Descriptive identification curves with forecasts, losses, and failures kept separate."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import read_records, timed_flag
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED
from scripts import export_wave10_ridge as ex, run_wave10_ridge as plan
from scripts import export_wave10_kernel as kernel
from scripts.export_wave10_phase import raw, require
from scripts.summarize_wave10_planners import Intervals, mean
from scripts.summarize_wave10_kernel import metrics, write

LEARNED = ("whole_state", "whole_contrast", "carry_state", "carry_contrast")
METHODS = ("recursive", "joint", *LEARNED)


def labels(method):
    return (101, 102, 103) if method in LEARNED else (42,)


def arm(c, phase):
    if phase == "joint":
        require(c["mode"] == "adaptive", "Unknown joint refit")
        return "joint"
    if c["mode"] == "adaptive":
        return "recursive"
    return {"observer": "whole", "subspace": "carry"}[c["mode"]]+"_"+c["objective"]


def fit_sensitivity(fits, responses):
    results = []
    for ds, q in product(plan.DATA, plan.POWERS):
        r = fits[ds]
        info = r["metrics"]["fits"][str(q)]
        m = np.asarray(r["response"][str(q)])
        sr = responses[ds]
        require(sr["metrics"]["anchor_id"] == r["metrics"]["original_id"] and
                np.isclose(np.linalg.norm(m), info["response_norm"], rtol=1.e-12), "Unmatched fit")
        ref = sr["response"]
        p = np.asarray(ref["projection"])
        if q == -4:
            require(np.allclose(m, ref["linear6"], atol=1.e-11, rtol=1.e-11), "Changed anchor")
        values = metrics(np.asarray(ref["physical6"]), m, p)
        require(np.isclose(values["anchor_fraction"], info["outside"], rtol=1.e-12), "Wrong projection")
        cols = {k: float(np.mean(v)) for k, v in values.items()}
        require(all(np.isfinite(x) for x in cols.values()), 'Invalid response')
        results.append(dict(dataset=ds, power=q, penalty=10.**q, **info, **cols,
                            normal_equation=r["normal_equation"][str(q)]))
    return results


def collect(results, folder, kfolder):
    refs = {x["experiment_id"]: x for ds in plan.DATA for x in plan.endpoints(ds)}
    baseline = {r["experiment_id"]: r for r in read_records(results, {"dev_ks"}) if r["experiment_id"] in refs}
    require(set(baseline) == set(refs), "Missing original estimates")
    proof = dict(reused=len(refs), jobs=0, steps=0, plans=0, previous_attempts=0)
    samples, fits = {}, {}
    locks = {}

    def match(k, v):
        require(locks.setdefault(k, v) == v, "Unmatched "+str(k))

    def put(cfg, name, q, m):
        d = cfg["ds"]
        key = q, name, d, cfg.get("observer_seed", 42)
        require(key not in samples, "Overlapping trajectory")
        match(("pair", d), (m["pair_id"], m["input_id"], m["by_horizon"]["500"]["zero_cost"]))
        samples[key] = m

    for key, record in baseline.items():
        c = refs[key]
        require(record["configuration"] == c, "Original endpoint changed")
        put(c, arm(c, "planning"), -4, record["metrics"])
        if c["mode"] == "adaptive":
            put(c, "joint", -4, record["metrics"])
    for v in ex.records(folder):
        c, m = v["configuration"], v["metrics"]
        proof["jobs"] += 1
        proof["previous_attempts"] += len(v["earlier_attempts"])
        d = c["ds"]
        if c["kind"] == "ridgefit":
            require(d not in fits, "Duplicate fit")
            fits[d] = v
            continue
        a = c["baseline"]
        q = c["power"]
        parent = baseline[c["source"]]
        source = parent["metrics"]
        require(a == parent["configuration"] and m["original_id"] == source["checkpoint_state"] and
                fits[d]["metrics"]["original_id"] == source["anchor_id"] and
                fits[d]["metrics"]["fits"][str(q)]["anchor_id"] == m["anchor_id"], "Different identification")
        if "observer" in source:
            require(m["observer"]["state_id"] == source["observer"]["state_id"], "Observer refit")
        match(("network", q, d), m["checkpoint_state"])
        val = v["validation"]
        match(("initial sensor", d), val["first_y"])
        if c["phase"] == "planning":
            require(m["filter_id"] == source["filter_id"], "Filter changed in planner-only arm")
            match(("prior", d), m["propagation_id"])
            match(("first post", c["source"]), val["first_post"])
        proof["steps"] += val["steps"]
        proof["plans"] += val["plans"]
        put(a, arm(a, c["phase"]), q, m)
    expected = {(p, t, ds, s) for p, t, ds in product(plan.POWERS, METHODS, plan.DATA) for s in labels(t)}
    require(set(samples) == expected and len(samples) == 224 and proof["jobs"] == 198, "Incomplete ridge grid")
    resp = {v["configuration"]["ds"]: v for v in kernel.records(kfolder) if v["configuration"]["kind"] == "mixed"}
    return samples, fit_sensitivity(fits, resp), proof


def numerical(m):
    s = m["by_horizon"]["500"]
    a, b = [np.asarray(s[k], dtype=float) for k in ("raw_cost", "zero_cost")]
    require(a.shape == b.shape == (64,), "Unexpected cohort")
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(ok, 100*(b-a)/b, np.nan)
    f, z, n = (timed_flag(m["first_"+k], 500) for k in ("physical", "latent", "nonfinite"))
    require(int((~ok).sum()) == s["n_nonfinite"] and f.sum() == s["physical_failures"] and
            z.sum() == s["latent_failures"], "Different failure record")
    return dict(gain_pct=g, cost=a, zero=b, field_cost=np.asarray(s["state_cost"], dtype=float),
                action_cost=np.asarray(s["action_cost"], dtype=float), invalid=(~ok).astype(float),
                negative=np.where(ok, g < 0., np.nan), adverse=(~ok | (g < 0.)).astype(float),
                physical=f.astype(float), latent=z.astype(float), numerical=n.astype(float),
                failure=(~ok | f | z | n).astype(float))


def difference(a, b):
    require(np.array_equal(a["zero"], b["zero"], equal_nan=True), "Different controls")
    g = a["gain_pct"]-b["gain_pct"]
    return dict(delta_gain_pp=g, absolute_saving=b["cost"]-a["cost"], win=np.where(np.isfinite(g), g > 0., np.nan),
                tie=np.where(np.isfinite(g), g == 0., np.nan), delta_adverse=a["adverse"]-b["adverse"],
                delta_failure=a["failure"]-b["failure"])


def summarize(samples, B):
    ci = Intervals(B)
    data, arms, pairs, seeds = {}, [], [], []
    diag = ("rel_l2", "action_norm", "saturation", "predicted", "gradient_first", "gradient_last")
    for q, method in product(plan.POWERS, METHODS):
        runs = {}
        # One ordinary controller row at the original penalty is shared across the two curves.
        for d, t in product(plan.DATA, labels(method)):
            m = samples[q, method, d, t]
            runs[d, t] = v = numerical(m)
            seeds.append(dict(method=method, power=q, penalty=10.**q, dataset=d, seed=t,
                              shared=(q == -4 and method == "joint"), **{k: mean(x) for k, x in v.items()},
                              **{k: m[k] for k in diag}))
        stack = {k: np.asarray([row[k] for row in runs.values()]).reshape(2, len(labels(method)), 64) for k in v}
        data[q, method] = stack
        row = dict(method=method, power=q, penalty=10.**q, n=stack["gain_pct"].size, n_fits=len(runs),
                   shared=(q == -4 and method == "joint"), n_failure=int(stack["failure"].sum()),
                   n_invalid=int(stack["invalid"].sum()),
                   **{k: mean([samples[q, method, d, t][k] for d, t in runs]) for k in diag})
        ci.add(row, stack, tail=stack["gain_pct"])
        arms.append(row)

    def add(q, m, k, t, note):
        row = dict(method=m, power=q, ref=t, ref_power=k, contrast=note)
        ci.add(row, difference(data[q, m], data[k, t]))
        pairs.append(row)

    for q in plan.POWERS:
        if q != -4:
            for method in METHODS:
                add(q, method, -4, method, "regularization")
            add(q, "joint", q, "recursive", "refit_filter")
        for loss in ("state", "contrast"):
            carried, whole = "carry_"+loss, "whole_"+loss
            add(q, carried, q, whole, "carry_effect")
            if q != -4:
                delta = difference(data[q, carried], data[q, whole])
                start = difference(data[-4, carried], data[-4, whole])
                row = dict(method=carried, power=q, ref=whole, ref_power=-4, contrast="change_in_carry_effect")
                ci.add(row, {k: delta[k]-start[k] for k in ("delta_gain_pp", "absolute_saving",
                                                            "delta_adverse", "delta_failure")})
                pairs.append(row)
        for mode in ("whole", "carry"):
            add(q, mode+"_contrast", q, mode+"_state", "change_loss")
    ci.finish()
    return seeds, arms, pairs


def run(results, folder, kfolder, out, B):
    samples, curves, proof = collect(results, folder, kfolder)
    seeds, arms, pairs = summarize(samples, B)
    out.mkdir(exist_ok=True, parents=True)
    for name, values in (("sensitivity", curves), ("by_seed", seeds), ("arms", arms), ("pairs", pairs)):
        write(out/(name+".csv"), values)
    proof.update(B=B, seed=DEFAULT_SEED, arm_rows=len(arms), paired_rows=len(pairs), unique_controllers=222,
                 repeated_baselines=2)
    (out/"validation.json").write_bytes(raw(proof))
    print(proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--folder", type=Path, default=ex.DEST)
    p.add_argument("--kernel", type=Path, default=kernel.DEST)
    p.add_argument("--out", type=Path, default=ex.DEST)
    p.add_argument("--bootstrap", type=int, default=DEFAULT_B)
    a = p.parse_args()
    run(a.results, a.folder, a.kernel, a.out, a.bootstrap)
