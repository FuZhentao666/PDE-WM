#!/usr/bin/env python3
"""Validate the entire ControlGym panel before computing crossed paired estimates."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path
import sys

if __name__ == "__main__":
    # Conda NumPy and a separate Windows PyTorch wheel may carry distinct OpenMP runtimes.
    if sys.platform == "win32":
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pde_wm.wave10.common import ENVS, METHODS, ROOT, atomic, ident, sha
from pde_wm.wave10.external import (
    BASELINES, DATA_SEED, ENV_IDS, KEEP, MODEL_SEEDS, NOISE_STD, TEST_SIZE,
    TRAIN_SIZE, VAL_SIZE, VERSION, _seeds, recipes,
)
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, group_summary, paired_summary

PHASES = ("external_prepare", "external_train", "external_pilot", "external_eval", "external_layout")
OUT = Path("results/wave10_archive/external")
ZERO = ("none", "zero", "none")
ORDER = (("linear", "adaptive"), ("dmdc16", "adaptive"), ("lqr32", "adaptive"),
         ("free", "adaptive"), ("lowrank", "adaptive"), ("gru", "adaptive"),
         ("ph", "adaptive"), ("ph", "fixed"), ("ph", "no_history"))
HORIZONS = (20, 100)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def _reject(x):
    raise ValueError(f"JSON contains a non-finite number {x}")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _expected(phases):
    return {t["experiment_id"]: t for phase in phases for t in recipes(phase)}


def collect(jobs, phases, *, candidate=False):
    records = {}
    tasks = _candidate_expected() if candidate else _expected(phases)
    artifact = "external_candidate.json" if candidate else "external.json"
    for eid, expected in tasks.items():
        d = jobs / eid
        status = _read(d / "status.json")
        check(status["configuration"] == expected and status["status"] == "complete",
              f"{eid} failed or configuration changed")
        attempt = status["artifact_path"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        check(attempt.startswith("attempt_") and attempt[8:].isdigit(), "Unknown attempt name")
        path = d / attempt / artifact
        if not path.is_file():
            path = d / artifact  # Transfer may flatten the selected completed attempt.
        digest = sha(path)
        if candidate or expected["stage"] in ("eval", "pilot"):
            check(digest == status["metrics"]["sha256"], f"{eid} attempt digest mismatch")
        record = _read(path)
        if expected["stage"] == "train" and not candidate:
            check(record["training"] == status["metrics"], f"{eid} checkpoint status mismatch")
        elif expected["stage"] == "prepare":
            metrics = status["metrics"]
            check(metrics == {k: record["protocol_info"][k] for k in metrics}, f"{eid} stale preparation")
        status_keys = ("git_commit", "source_sha256", "started", "ended", "runtime", "node")
        records[eid] = dict(data=record, sha256=digest, canonical_sha256=ident(record), attempt=attempt,
                            provenance={k: status.get(k) for k in status_keys})
    return records


def _dump_archive(path, records):
    with gzip.GzipFile(str(path), mode="wb", mtime=0) as stream:
        for eid, record in sorted(records.items()):
            text = json.dumps(dict(experiment_id=eid, **record), allow_nan=False, separators=(",", ":"))
            stream.write((text+"\n").encode("utf-8"))


def _load_archive(path):
    records = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line, parse_constant=_reject)
            eid = obj.pop("experiment_id")
            check(eid not in records, f"Repeated record {eid}")
            records[eid] = obj
    return records


def _prefix_audit(record, h):
    t = record["task"]
    d = record["by_horizon"][str(h)]
    n = t["n"]
    check(all(len(v) == n for v in d.values()), "A trajectory was lost or duplicated")
    j, z, g = (np.asarray(d[k], dtype=np.float64) for k in ("raw_cost", "zero_cost", "gain_pct"))
    fields = np.asarray(d["field_cost"], dtype=np.float64)
    actions = np.asarray(d["effort_cost"], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        expected = np.where(np.isfinite(z) & (z > 0) & np.isfinite(j), 100*(z-j)/z, np.nan)
    check(np.allclose(j, fields+actions, rtol=1e-11, atol=1e-10, equal_nan=True), "Cost components differ")
    check(np.allclose(g, expected, rtol=1e-11, atol=1e-9, equal_nan=True), "Paired gain mismatch")
    check(np.all((actions <= .01 * h * 1.200001**2) | np.isnan(actions)), "Action bound violation")
    check(np.all((fields >= 0.) | np.isnan(fields)), "Negative state cost")
    invalid = np.array(d["first_invalid"]) > 0
    check(np.array_equal(invalid, np.array(d["first_module"]) != "ok"), "Invalid module count")
    check(np.array_equal(invalid, ~np.isfinite(j)), "Invalid event dropped from raw cost")
    for key, ref in (("native_cost", j), ("zero_native", z)):
        native = np.asarray(d[key], dtype=np.float64)
        check(np.array_equal(np.isfinite(native), np.isfinite(ref)) and np.all(native[np.isfinite(native)] >= 0),
              "Native evaluation lost a trajectory or contains a negative cost")
    for source, label in [("first_physical", "physical_failure"), ("first_latent", "latent_failure")]:
        check(np.array_equal(np.array(d[source]) > 0, d[label]), "Failure timestamp mismatch")
    for k in ("first_invalid", "first_physical", "first_latent"):
        check(all(i == -1 or 1 <= i <= h for i in d[k]), f"Invalid {k}")
    for tag, cost in (("", j), ("zero_", z)):
        term = np.asarray(d[tag + "terminated"])
        trunc = np.asarray(d[tag + "truncated"])
        valid = np.isfinite(cost)
        check(np.all(term[valid] == (h == record["native_limit"])) and not trunc[valid].any(),
              "Unexpected native termination or truncation")
    return ident({key: val for key, val in d.items() if key.startswith("zero_")})


def audit(records, phases=PHASES):
    expected = _expected(phases)
    check(records.keys() == expected.keys(), "Incomplete panel or unregistered records")
    prep, state_ids, paired, sensors, measurements, actions = {}, {}, {}, {}, {}, {}
    rows, pilot = [], []
    for eid, t in expected.items():
        envelope = records[eid]
        r = envelope["data"]
        check(ident(r) == envelope["canonical_sha256"], f"Damaged archive entry {eid}")
        cfg = {k: v for k, v in t.items() if k not in ("kind", "hypothesis", "experiment_id", "device")}
        check(r["task"] == cfg, f"Task mismatch {eid}")
        env, stage = t["env"], t["stage"]
        if stage == "prepare":
            i = prep[env] = r["protocol_info"]
            check(i["version"] == VERSION and i["anchor_id"] == ident(i["anchor"]), "Damaged anchor")
            check(i["split_sizes"] == [TRAIN_SIZE, VAL_SIZE, TEST_SIZE], "Wrong data split")
            check(i["test_unique"] == TEST_SIZE and i["all_initial_unique"] ==
                  dict(f64=TRAIN_SIZE+VAL_SIZE+TEST_SIZE, f32=TRAIN_SIZE+VAL_SIZE+TEST_SIZE),
                  "Duplicated reset state or split overlap")
            check(i["meta"]["noise_std"] == i["audit"]["observation_std"] == NOISE_STD
                  and i["audit"]["process_cov"] == 0, "Different sensor or process noise")
            continue
        info = prep[env]
        if stage == "train":
            tr = r["training"]
            check(tr["anchor_id"] == info["anchor_id"] and tr["split_id"] == ident(info["train"])
                  and tr["dataset_seed"] == DATA_SEED and tr["seed"] == t["seed"]
                  and tr["env"] == ENVS[env] and tr["method"] == METHODS[t["method"]]
                  and tr["epochs"] == t["epochs"] and 0 <= tr["best_epoch"] <= tr["epochs"]
                  and tr["best_epoch"] % 5 == 0, "Training protocol mismatch")
            state_ids[(env, t["method"], t["seed"])] = tr["state_id"]
            continue
        layout, method, seed = t["layout"], t["method"], t["seed"]
        split = "val" if stage == "pilot" else "test"
        ids, _, obs_seed = _seeds(env, DATA_SEED, split, t["n"])
        check(r["reset_seeds"] == ids.tolist() and len(set(r["initial_ids"])) == len(r["initial_ids"]) == len(ids),
              "Reset indices or state hashes disagree")
        check(r["noise_std"] == NOISE_STD and r["evaluation_seed"] == obs_seed, "Unpaired observations")
        check(r["dataset_sha256"] == info["dataset_sha256"] and r["audit"] == info["audit"]
              and r["native_limit"] == info["audit"]["steps"], "Protocol differs across jobs")
        check(r["sensors"] == [info["audit"]["sensors"][i] for i in KEEP[layout]], "Wrong sensor subset")
        check(r["pair_id"] == ident(r["pairing"]) and r["sensor_id"] == ident(r["sensor"]),
              "Corrupt pair or sensor metadata")
        if stage == "eval":
            check(all(r["pairing"][k] == info["test"][k] for k in ("initial", "reset_seeds", "C",
                                                                    "zero", "zero_native")),
                  "Test split hashes differ from the locked bank")
        classical = method == "dmdc16"
        anchor_id = ident(info["classical"]) if classical else info["anchor_id"]
        parent_method = "linear" if method == "lqr32" else method
        state = anchor_id if classical else state_ids[(env, parent_method, seed)]
        check(r["state_id"] == state and r["anchor_id"] == anchor_id
              and r["latent_dim"] == (16 if classical else 32), "Model, dimension or POD mismatch")
        check(r["planner"] == ("affine_lqr_clipped" if method in ("lqr32", "dmdc16") else "projected_adam"),
              "Planner changed")
        key = (env, stage, layout)
        check(sensors.setdefault(key, r["sensor_id"]) == r["sensor_id"], "Sensor noise or mask mismatch")
        key = (env, tuple(KEEP[layout]), r["latent_dim"])
        check(measurements.setdefault(key, r["measurement_id"]) == r["measurement_id"], "C/R/K mismatch")
        horizons = (20,) if stage == "pilot" else HORIZONS
        check(set(r["by_horizon"]) == {str(h) for h in horizons}, "Incorrect horizon labels")
        zero_ids = [_prefix_audit(r, h) for h in horizons]
        if stage == "eval":
            short, long = (r["by_horizon"][str(h)] for h in horizons)
            for event in ("first_invalid", "first_physical", "first_latent"):
                check(short[event] == [v if v <= 20 else -1 for v in long[event]], "Inconsistent prefix event")
            for key in ("raw_cost", "zero_cost", "native_cost", "zero_native"):
                a, b = (np.asarray(row[key], dtype=np.float64) for row in (short, long))
                check(np.all(~np.isfinite(b) | (b >= a)), "Negative increment or missing prefix cost")
        pid = (r["pair_id"], r["initial_ids"], zero_ids)
        check(paired.setdefault((env, stage), pid) == pid, "Unpaired inputs or zero costs")
        actions[eid] = r["action_sha256"]
        (pilot if stage == "pilot" else rows).append(r)
    return rows, pilot, dict(protocol=VERSION, data_seed=DATA_SEED, prepared=prep,
                             training_jobs=len(state_ids), pilot_jobs=len(pilot), eval_jobs=len(rows),
                             manifest_id=ident({k: v["canonical_sha256"] for k, v in records.items()}),
                             pair_ids={f"{e}/{s}": x[0] for (e, s), x in paired.items()},
                             unique_action_streams=len(set(actions.values())))


def label(arm):
    layout, method, mode = arm
    return f"{layout}/{method}.{mode}" if arm != ZERO else "zero"


def _arms(rows, h):
    arms = defaultdict(list)
    for r in rows:
        t = r["task"]
        if str(h) in r["by_horizon"]:
            if "objective" in t:
                arms[_candidate_arm(t)].append(r)
            else:
                arms[(t["layout"], t["method"], t["mode"])].append(r)
    result = {}
    for arm, records in sorted(arms.items()):
        records.sort(key=lambda r: r["task"]["seed"])
        seeds = [r["task"]["seed"] for r in records]
        fixed = ((arm[1] in BASELINES and arm[2] not in ("state", "contrast"))
                 or arm[1:] == ("half", "adaptive_linear"))
        expected = [42] if fixed else list(MODEL_SEEDS)
        check(seeds == expected, f"Unbalanced training labels in {arm}")
        d = [r["by_horizon"][str(h)] for r in records]
        matrix = {k: np.array([e[k] for e in d], dtype=np.float64)
                  for k in ("raw_cost", "native_cost", "physical_failure", "latent_failure")}
        if arm[1:] == ("half", "direct"):
            matrix["latent_failure"] = None  # No field estimate in this arm.
        result[arm] = dict(**matrix, seeds=seeds)
    z = rows[0]["by_horizon"][str(h)]
    result[ZERO] = dict(raw_cost=np.array([z["zero_cost"]], dtype=np.float64),
                        native_cost=np.array([z["zero_native"]], dtype=np.float64),
                        physical_failure=np.array([z["zero_failure"]], dtype=np.float64),
                        latent_failure=None, seeds=[])
    return result


def _contrasts(arms):
    """Specified without looking at gains. Both sides share ordered trajectory IDs."""
    for arm in arms:
        if arm != ZERO:
            yield "relative_to_zero", arm, ZERO
    for layout in ("all", "partial4", "blackout", "offset4"):
        ph = (layout, "ph", "adaptive")
        linear = (layout, "linear", "adaptive")
        if ph not in arms:
            continue
        for m, mode in ORDER:
            ref = (layout, m, mode)
            if ref in arms and ref != ph:
                yield "ph_vs_comparator", ph, ref
            if ref in arms and ref not in (ph, linear):
                yield "vs_linear", ref, linear
            base = ("partial4" if layout == "offset4" else "all", m, mode)
            if ref in arms and layout != "all" and base in arms:
                yield "sensing_change", ref, base
            prior = ("unobserved", m, "prior_only")
            if ref in arms and mode == "adaptive" and prior in arms:
                yield "feedback_vs_prior", ref, prior
    left, right = ("unobserved", "ph", "prior_only"), ("unobserved", "linear", "prior_only")
    if left in arms and right in arms:
        yield "prior_only", left, right


def _estimate(arms, b, contrasts=_contrasts):
    groups, pairs = {}, []
    for name, cost in (("project", "raw_cost"), ("native", "native_cost")):
        zero = arms[ZERO][cost]
        for arm, scores in arms.items():
            g = groups.setdefault(label(arm), dict(seeds=scores["seeds"]))
            stats = group_summary(scores[cost], zero, B=b,
                                  physical_failure=scores["physical_failure"],
                                  latent_failure=scores["latent_failure"])
            # Conditional on these fitted models, at least one failure in a test row is a single event.
            if stats["n_observed_failure"] == 0:
                stats["any_model_failure_upper95_if_zero"] = 1 - .05 ** (1 / zero.shape[-1])
            g[name] = stats
    for kind, x, ref in contrasts(arms):
        a, c = arms[x], arms[ref]
        row = dict(kind=kind, method=label(x), reference=label(ref))
        for name, cost in (("project", "raw_cost"), ("native", "native_cost")):
            row[name] = paired_summary(
                a[cost], c[cost], arms[ZERO][cost], B=b,
                physical_failure=a["physical_failure"], latent_failure=a["latent_failure"],
                reference_physical_failure=c["physical_failure"], reference_latent_failure=c["latent_failure"])
        pairs.append(row)
    return dict(groups=groups, paired=pairs)


def _mean(values):
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()) if np.isfinite(a).all() else None


def _seed_rows(records):
    for r in records:
        t = r["task"]
        for h, d in r["by_horizon"].items():
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.asarray(d["zero_native"], dtype=np.float64)
                native_gain = np.where(z > 0, 100 * (z-np.asarray(d["native_cost"], dtype=float))/z, np.nan)
            candidate = "objective" in t
            fields = ("controller", "objective") if candidate else ("mode",)
            out = {k: t[k] for k in ("stage", "env", "layout", "method", *fields, "ds", "seed", "n")}
            out.update(horizon=h, mean_gain_pct=_mean(d["gain_pct"]), native_gain_pct=_mean(native_gain),
                       n_invalid=sum(i != -1 for i in d["first_invalid"]),
                       n_negative_or_undefined=sum(g is None or g < 0. for g in d["gain_pct"]),
                       n_physical_failure=sum(d["physical_failure"]),
                       n_latent_failure=None if r.get("output_space") == "p" else sum(d["latent_failure"]))
            for k in ("raw_cost", "zero_cost", "native_cost", "zero_native", "field_cost", "effort_cost",
                      "saturation", "relative_l2"):
                out[f"mean_{k}"] = _mean(d[k])
            out.update({k: r[k] for k in ("anchor_id", "pair_id", "sensor_id", "action_sha256", "evaluation_seed")})
            if candidate:
                out.update({k: r[k] for k in ("stream_id", "map_id", "observer_id", "dynamics_id", "output_space")})
                out.update(mean_proxy_error=_mean(d["proxy_error"]), mean_proxy_clip=_mean(d["proxy_clip"]),
                           n_output_failure=sum(d["latent_failure"]), job_control_s=r["control_s"])
            else:
                out.update(state_id=r["state_id"], measurement_id=r["measurement_id"], job_planning_s=r["planning_s"])
            out.update(job_elapsed_s=r["elapsed_s"])
            yield out


def _number(x, digits=3):
    if x is None:
        return "NA"
    if x and round(x, digits) == 0.:
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def _interval(metric):
    ci = metric["ci95"]
    value = _number(metric["estimate"])
    return value if not ci else f"{value} [{_number(ci[0])}, {_number(ci[1])}]"


def markdown(results, b):
    lines = [
        "# ControlGym development results",
        "",
        f"One dataset per task, {TEST_SIZE} paired native resets, three training seeds per learned model. "
        f"Pointwise 95% intervals use {b:,} crossed bootstrap draws. "
        "The same trajectories are shared across training labels and methods. "
        "Fixed models contribute one row. The intervals condition on the dataset.",
        "",
        "Gains are mean per-trajectory relative savings against zero. "
        "Project cost uses post-transition field energy and a 0.01 effort weight. "
        "Native cost is the negative of the official pre-transition reward on the same actions. "
        "The policies optimize the project objective. Native results are a secondary sensitivity check.",
        "",
        "The first 20 actions form the short horizon. The 100-step horizon is a full episode for "
        "Burgers and Allen–Cahn and the first fifth of the KS episode. "
        "Sensor standard deviation is 0.5. See [the protocol](../../../docs/WAVE10_EXTERNAL.md).",
    ]
    for env in results:
        short = results[env]["20"]["groups"]
        long = results[env]["100"]["groups"]
        effects = results[env]["100"]["paired"]
        lines.extend(["", f"## {ENV_IDS[env]}", "",
                      "| Sensor layout / arm | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | "
                      "H100 CVaR10 % | H100 negative or invalid % | Failures | H100 native gain % |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in ["zero", *sorted(k for k in long if k != "zero")]:
            p, n = long[arm]["project"], long[arm]["native"]
            s = short[arm]["project"]
            adverse = _number(p["negative_or_nonfinite_rate"]["estimate"] * 100., 1)
            lines.append(f"| {arm} | {_interval(s['mean_gain_pct'])} | {_interval(p['mean_gain_pct'])} | "
                         f"{_number(p['mean_cost']['estimate'])} | {_number(p['cvar10_pct']['estimate'])} | "
                         f"{adverse} | {p['n_observed_failure']}/{p['n']} | {_number(n['mean_gain_pct']['estimate'])} |")
        lines.extend(["", "### Paired H100 comparisons for adaptive pH", "",
                      "| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |",
                      "|---|---|---:|---:|---:|"])
        for row in effects:
            if row["kind"] != "ph_vs_comparator":
                continue
            p = row["project"]
            lines.append(f"| {row['method']} | {row['reference']} | {_interval(p['delta_gain_pp'])} | "
                         f"{_interval(p['absolute_cost_saving'])} | {_number(p['win_rate']['estimate'])} |")
    lines.extend(["", "A positive gain difference or cost saving favors the first method. "
                  "Failure counts are training-by-trajectory cells. "
                  "With no observed failures on 64 independent trajectories, the one-sided 95% upper limit for "
                  "a failure in any of the fitted models on a new trajectory is 4.57%, conditional on the models.",
                  "",
                  "The complete primary and secondary contrasts, including the two separate tail measures and "
                  "failure definitions, are in [statistics.json](statistics.json). "
                  "The [seed table](seed_metrics.csv) separates the validation pilot from development evaluations.",
                  ""])
    return "\n".join(lines)


def horizon_effects(rows, b):
    """Exploratory within-trajectory interactions and cost accounting for the native sensor layout."""
    from pde_wm.wave10.statistics import paired_gain_summary

    results = {}
    for env in ENV_IDS:
        selected = [r for r in rows if r["task"]["env"] == env and r["task"]["layout"] == "all"
                    and r["task"]["mode"] == "adaptive"]
        selected.sort(key=lambda r: r["task"]["seed"])
        costs = {}
        for method in ("ph", "linear", "dmdc16"):
            records = [r for r in selected if r["task"]["method"] == method]
            check([r["task"]["seed"] for r in records] == (list(MODEL_SEEDS) if method == "ph" else [42]),
                  "Missing horizon comparison rows")
            costs[method] = {
                h: {k: np.asarray([r["by_horizon"][str(h)][k] for r in records], dtype=np.float64)
                    for k in ("raw_cost", "field_cost", "effort_cost", "zero_cost")}
                for h in HORIZONS}
        zero = {h: costs["linear"][h]["zero_cost"] for h in HORIZONS}
        original = {m: {h: group[h]["raw_cost"] for h in HORIZONS} for m, group in costs.items()}
        original["zero"] = zero
        pairs, suffix = [], {}
        for method, ref in (("ph", "zero"), ("linear", "zero"), ("dmdc16", "zero"),
                            ("ph", "linear"), ("ph", "dmdc16")):
            difference = {}
            for h in HORIZONS:
                with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                    difference[h] = np.where(zero[h] > 0,
                                             100*(original[ref][h]-original[method][h])/zero[h], np.nan)
            effect = paired_gain_summary(difference[100], difference[20], B=b)
            pairs.append(dict(method=method, reference=ref, design=effect["design"],
                              short_pp=_mean(difference[20]), long_pp=_mean(difference[100]),
                              change_pp=effect["delta_gain_pp"], n_nonfinite=effect["n_nonfinite_pairs"]))
        for method, c in costs.items():
            segment = {k: c[100][k]-c[20][k] for k in c[20]}
            suffix[method] = {k: _mean(v) for k, v in segment.items()}
            suffix[method]["excess_field"] = _mean(segment["field_cost"]-segment["zero_cost"])
            suffix[method]["excess_total"] = _mean(segment["raw_cost"]-segment["zero_cost"])
        results[env] = dict(interactions=pairs, mean_cost_steps_21_100=suffix)
    return dict(status="exploratory_after_development", layout="all", B=b, bootstrap_seed=DEFAULT_SEED,
                estimand="H100 minus H20 change in paired project gain difference (percentage points)",
                results=results)



def _candidate_expected():
    from pde_wm.wave10.external_candidate import recipes as observer_jobs
    return {t["experiment_id"]: t for phase in ("external_candidate_train", "external_candidate_eval")
            for t in observer_jobs(phase)}


def _candidate_arm(task):
    if task["controller"] == "half":
        objective = task["objective"]
        if objective == "adaptive":
            objective += "_" + task["method"]
        return task["layout"], "half", objective
    return task["layout"], task["method"], task["objective"]


def candidate_audit(records, refs, reference):
    from pde_wm.wave10.external_candidate import VERSION as protocol
    expected = _candidate_expected()
    check(records.keys() == expected.keys(), "Incomplete observer matrix")
    controls, dynamics, observers, projections = {}, {}, {}, {}
    for r in refs:
        t = r["task"]
        if t["mode"] == "adaptive" and t["method"] in ("ph", "linear"):
            dynamics[(t["env"], t["method"], t["seed"])] = r["state_id"]
            if t["method"] == "linear":
                controls[(t["env"], t["layout"])] = r
    rows = []
    for eid, spec in expected.items():
        raw = records[eid]
        r = raw["data"]
        t = {k: v for k, v in spec.items() if k not in ("kind", "experiment_id", "hypothesis")}
        check(r["task"] == t and ident(r) == raw["canonical_sha256"], f"Wrong observer config {eid}")
        env, objective, seed = t["env"], t["objective"], t["seed"]
        check(projections.setdefault(env, r["map_id"]) == r["map_id"], "Different train-only B maps")
        anchor = reference["prepared"][env]
        stream = ident(anchor["train"])
        if t["stage"] == "train":
            info = r["training"]
            keys = ("env", "ds", "objective", "coverage", "sensors", "seed", "updates", "device")
            check(all(t[k] == info[k] for k in keys), "Candidate training fields differ")
            check(info["anchor_id"] == anchor["anchor_id"] and info["stream_id"] == stream
                  and info["final"]["step"] == t["updates"] and info["n"] == TRAIN_SIZE
                  and info["horizon"] == anchor["meta"]["horizon"]
                  and info["rows"] == TRAIN_SIZE*(info["horizon"]+1), "Wrong training subset or updates")
            observers[(env, objective, seed)] = info["state_id"]
            continue
        obs = None if objective == "adaptive" else observers[(env, objective, seed)]
        method = t["method"]
        dyn = None if method == "observer" else dynamics[(env, method, 42 if method == "linear" else seed)]
        check(r["observer_id"] == obs and r["dynamics_id"] == dyn and r["stream_id"] == stream,
              "Wrong observer or frozen dynamics")
        check(r["output_space"] == ("p" if objective == "direct" else "z"), "Output mismatch")
        baseline = controls[(env, t["layout"])]
        for key in ("pair_id", "pairing", "sensor_id", "sensor", "anchor_id", "dataset_sha256", "audit",
                    "sensors", "noise_std", "evaluation_seed", "reset_seeds", "native_limit", "initial_ids"):
            check(r[key] == baseline[key], f"Observer and original controls differ in {key}")
        for h in HORIZONS:
            check(_prefix_audit(r, h) == _prefix_audit(baseline, h), "Candidate zero costs differ")
            d = r["by_horizon"][str(h)]
            if t["controller"] == "half":
                check(all(v is None or 0. <= v <= h * .01 * .600001**2 for v in d["effort_cost"]),
                      "Half-action rule was violated")
            if objective == "direct":
                check(all(v is None for v in d["relative_l2"]), "Field error for a direct observer")
        rows.append(r)
    return rows, dict(protocol=protocol, data_seed=DATA_SEED, training_jobs=len(observers), eval_jobs=len(rows),
                      reference_manifest_id=reference["manifest_id"], map_ids=projections,
                      manifest_id=ident({k: v["canonical_sha256"] for k, v in records.items()}))


def _candidate_contrasts(arms):
    # Give equal standing to the preselected methods, independent of empirical rank.
    seen = set()

    def emit(kind, x, y):
        if x != y and (x, y) not in seen:
            check(x in arms and y in arms, f"Missing pair {x} {y}")
            seen.add((x, y))
            yield kind, x, y

    for layout in ("all", "blackout"):
        state, contrast, direct, al, ap = [
            (layout, "half", obj) for obj in ("state", "contrast", "direct", "adaptive_linear", "adaptive_ph")]
        for x, y in ((contrast, state), (direct, state), (direct, contrast), (ap, al)):
            yield from emit("observer_loss" if x != ap else "adaptive_dynamics", x, y)
        for x in (state, contrast, direct):
            for y in (al, ap):
                yield from emit("observer_vs_adaptive_half", x, y)
        new = [state, contrast, direct, al, ap]
        if layout == "all":
            for m in ("linear", "ph"):
                x, y = (layout, m, "contrast"), (layout, m, "state")
                new += [x, y]
                yield from emit("mpc_observer_loss", x, y)
                for arm in (x, y):
                    yield from emit("mpc_vs_adaptive", arm, (layout, m, "adaptive"))
                    yield from emit("mpc_vs_half", arm, (layout, "half", arm[2]))
            for obj in ("state", "contrast"):
                yield from emit("mpc_dynamics", (layout, "ph", obj), (layout, "linear", obj))
        else:
            for arm in new:
                yield from emit("blackout", arm, ("all", *arm[1:]))
        for x in new:
            yield from emit("relative_to_zero", x, ZERO)
            for r in ("linear", "ph", "lqr32", "dmdc16"):
                yield from emit("vs_original_control", x, (layout, r, "adaptive"))
            for r in ("linear", "ph"):
                yield from emit("vs_prior", x, ("unobserved", r, "prior_only"))


def _reference_subset(rows):
    return [r for r in rows if r["task"]["mode"] == "prior_only" or
            (r["task"]["mode"] == "adaptive" and r["task"]["layout"] in ("all", "blackout")
             and r["task"]["method"] in ("linear", "ph", "lqr32", "dmdc16"))]


def candidate_markdown(results, b):
    lines = [
        "# Offline observer transfer to ControlGym",
        "",
        "Every new arm uses 64 of the same paired resets per task as the reference panel. "
        "Training uses one offline dataset and three learned seeds. The adaptive linear reference is fixed. "
        f"Intervals use {b:,} crossed draws and are pointwise. Results are conditional on the dataset.",
        "",
        "The half-action controller clips the estimated task coordinate to ±1.2 and then multiplies by −0.5. "
        "Its task map comes from the fitted DMDc input matrix. "
        "The frozen MPC controls use the original six-step projected Adam planner. "
        "See [the protocol](../../../../docs/WAVE10_EXTERNAL.md) for the distinction between the proxy and physical cost.",
    ]
    for env, data in results.items():
        short, long = data["20"]["groups"], data["100"]["groups"]
        lines.extend(["", f"## {ENV_IDS[env]}", "",
                      "| Layout / controller.observer | H20 gain % [95% CI] | H100 gain % [95% CI] | "
                      "H100 cost | CVaR10 % | Negative or invalid % | Failures | Native gain % |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name in sorted(long):
            p, n = long[name]["project"], long[name]["native"]
            adverse = _number(100*p["negative_or_nonfinite_rate"]["estimate"], 1)
            lines.append(f"| {name} | {_interval(short[name]['project']['mean_gain_pct'])} | "
                         f"{_interval(p['mean_gain_pct'])} | {_number(p['mean_cost']['estimate'])} | "
                         f"{_number(p['cvar10_pct']['estimate'])} | {adverse} | "
                         f"{p['n_observed_failure']}/{p['n']} | {_number(n['mean_gain_pct']['estimate'])} |")
        lines.extend(["", "### Paired H100 observer and planner effects", "",
                      "| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |",
                      "|---|---|---:|---:|---:|"])
        for item in data["100"]["paired"]:
            if item["kind"] in ("vs_prior", "relative_to_zero", "vs_original_control"):
                continue
            p = item["project"]
            lines.append(f"| {item['method']} | {item['reference']} | {_interval(p['delta_gain_pp'])} | "
                         f"{_interval(p['absolute_cost_saving'])} | {_number(p['win_rate']['estimate'])} |")
    lines.extend(["", "A positive difference favors the first method. "
                  "Direct observers have no field estimate. Their latent failure rate is unavailable, "
                  "and their reported failures combine physical events and invalid gains. "
                  "All original-control, prior-only and zero contrasts are in [statistics.json](statistics.json).",
                  ""])
    return "\n".join(lines)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, default=ROOT / "jobs")
    parser.add_argument("--archive", type=Path, help="Recompute from records.jsonl.gz instead of job directories")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--B", type=int, default=DEFAULT_B)
    parser.add_argument("--audit-only", action="store_true", help="Validate and pack records without resampling")
    parser.add_argument("--pilot-only", action="store_true", help="Validate only preparation, training and pilot")
    parser.add_argument("--candidate", action="store_true", help="Score the separate offline observer panel")
    parser.add_argument("--reference-archive", type=Path, help="Locked ControlGym archive for --candidate")
    args = parser.parse_args()
    if args.B <= 0:
        parser.error("--B must be positive")
    if args.candidate and args.pilot_only:
        parser.error("The external observer study requires the complete reference archive")
    phases = PHASES[:3] if args.pilot_only else PHASES
    records = _load_archive(args.archive) if args.archive else collect(args.jobs, phases, candidate=args.candidate)
    controls = []
    if args.candidate:
        refs, _, reference = audit(_load_archive(args.reference_archive or args.out / "records.jsonl.gz"))
        rows, verified = candidate_audit(records, refs, reference)
        controls = _reference_subset(refs)
        pilot = []
    else:
        rows, pilot, verified = audit(records, phases)
    print(f"Audited {len(rows)} development jobs and {len(pilot)} validation pilots", flush=True)
    out = args.out / "pilot" if args.pilot_only else args.out
    if args.candidate:
        out = out / "candidate"
    out.mkdir(exist_ok=True, parents=True)
    archive = out / "records.jsonl.gz"
    if args.archive is None or args.archive.resolve() != archive.resolve():
        _dump_archive(archive, records)
    atomic(out / "audit.json", verified)
    table = list(_seed_rows([*pilot, *rows]))
    with (out / "seed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    artifacts = ["records.jsonl.gz", "audit.json", "seed_metrics.csv"]
    if not (args.audit_only or args.pilot_only):
        results = {}
        for env in ENV_IDS:
            results[env] = {}
            for h in HORIZONS:
                print(f"Summarizing {env} H{h} with B={args.B}", flush=True)
                arms = _arms([r for r in [*rows, *controls] if r["task"]["env"] == env], h)
                contrasts = _candidate_contrasts if args.candidate else _contrasts
                results[env][str(h)] = _estimate(arms, args.B, contrasts)
        atomic(out / "statistics.json", dict(protocol=verified["protocol"], B=args.B, bootstrap_seed=DEFAULT_SEED,
                                               manifest_id=verified["manifest_id"], results=results))
        render = candidate_markdown if args.candidate else markdown
        (out / "summary.md").write_text(render(results, args.B), encoding="utf-8")
        artifacts += ["statistics.json", "summary.md"]
        if not args.candidate:
            atomic(out / "horizon_diagnostics.json", horizon_effects(rows, args.B))
            artifacts.append("horizon_diagnostics.json")
    # The public data and their hashes must survive checkout on Windows and Linux.
    for name in artifacts:
        if name.endswith((".md", ".csv", ".json")):
            p = out / name
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    atomic(out / "manifest.json", dict(manifest_id=verified["manifest_id"], jobs=len(records),
                                       files={name: sha(out / name) for name in artifacts}))


if __name__ == "__main__":
    main()
