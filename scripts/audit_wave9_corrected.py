#!/usr/bin/env python3
"""Reaudit the frozen Wave-9 JSON archive without executing a trained model.

Run from the repository root with python scripts/audit_wave9_corrected.py.
The report records which comparisons are supported by stored cost vectors,
which rely on protocol order and which require a new controlled evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pde_wm.wave10.statistics import (
    DEFAULT_B,
    DEFAULT_SEED,
    group_gain_summary,
    group_summary,
    paired_gain_summary,
    paired_summary,
)

PH = "res_ph_cayley"
FREE = "res_free_exp_sat"
LINEAR = "res_linear_exact"
GRU = "res_gru_rssm"
FIXED = "res_ph_fixed_gain"
DMD = "DMDc_KF_LQR"
KS = "ks1d_burnin"
TURB = "ns2d_turb_switch"
JETS = "ns2d_jets_switch"
ENVS = (TURB, JETS, KS)
SEEDS = [42, 43, 44]
CONDITIONS = {
    "ID": "id_control", "D50": "sensor_dropout_50pct", "Blackout": "block_blackout_control",
    "OOD": "ood_control", "Drift": "drift_control", "ZSG_phys": "zero_shot_goal_phys_control",
}
CORE = ("ID", "Blackout", "OOD", "Drift")
FACTORIAL = {
    PH: ("ph", "explicit", True),
    "res_ph_exp_nosat": ("ph", "explicit", False),
    "res_ph_imp_sat": ("ph", "implicit", True),
    "res_ph_imp_nosat": ("ph", "implicit", False),
    FREE: ("free_lowrank", "explicit", True),
    "res_free_exp_nosat": ("free_lowrank", "explicit", False),
    "res_free_imp_sat": ("free_lowrank", "implicit", True),
    "res_free_lowrank": ("free_lowrank", "implicit", False),
}
EXPECTED_FILES = {
    "p0_attrib": 108, "p0_dmdc": 1, "p0_ep0": 3, "e4_long": 27, "e5_blind_eval": 9,
    "e5_blind_dmdc": 1, "e5_blind_retrain": 39, "e6_regret": 18, "e7_sensor": 9,
    "e8_nonstationary": 18, "e8_risk_mpc": 9, "e9_filter": 9, "e10_sample_eff": 90,
    "e11_controlgym": 8, "e12_latency": 3, "e13_capacity": 46, "e14_legacy": 20,
    "e14_legacy_dmdc": 1, "e14_pdebench": 1,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def mean(x):
    a = np.asarray(x, float)
    return float(a.mean()) if a.size and np.isfinite(a).all() else None


def inspect_values(node, name, key, counts, invalid):
    if isinstance(node, dict):
        if "per_traj_gain_pct" in node:
            g = np.asarray(node["per_traj_gain_pct"], float)
            require(g.ndim == 1 and len(g) > 0, f"Malformed gain vector in {name} {key}")
            counts["gain_vectors"] += 1
            counts["gain_records"] += len(g)
            if not np.isfinite(g).all():
                bad = np.flatnonzero(~np.isfinite(g)).tolist()
                counts["nonfinite_gains"] += len(bad)
                invalid.append({"file": name, "key": key, "indices": bad})
            if "per_traj_j_ctrl" in node:
                z = np.asarray(node["per_traj_j_unc"], float)
                c = np.asarray(node["per_traj_j_ctrl"], float)
                require(z.shape == c.shape == g.shape, f"Mismatched costs in {name} {key}")
                require(np.isfinite(z).all() and (z >= 1e-6).all(), f"Invalid J0 in {name} {key}")
                require(np.allclose(g, (z - c) * 100 / z, rtol=2e-6, atol=1e-5, equal_nan=True),
                        f"Archived gains disagree with costs in {name} {key}")
                counts["gain_vectors_with_costs"] += 1
        for k, x in node.items():
            inspect_values(x, name, f"{key}/{k}", counts, invalid)
    elif isinstance(node, list):
        for i, x in enumerate(node):
            inspect_values(x, name, f"{key}/{i}", counts, invalid)
    elif isinstance(node, float) and not math.isfinite(node):
        counts["nonfinite_scalars"] += 1


def read_archive(root):
    files, counts, invalid = {}, defaultdict(Counter), []
    sha = hashlib.sha256()
    for path in sorted(root.rglob("*.json"), key=lambda p: p.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix()
        family = name.split("/")[0].removeprefix("wave9_")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        sha.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
        d = json.loads(raw)
        counts[family]["files"] += 1
        inspect_values(d, name, "", counts[family], invalid)
        files[name] = d
    require({k: v["files"] for k, v in counts.items()} == EXPECTED_FILES,
            "Expected the complete Wave-9 JSON archive from 27ae684. Check the file inventory.")
    require(sha.hexdigest() == "82829332ab476909a97e0893f6ee88c49369e4916e3b85f958b301bc23307ede",
            "The Wave-9 JSON archive differs from Git commit 27ae684")
    return files, {"json_count": len(files), "sha256_lf": sha.hexdigest(),
                   "by_folder": dict(counts), "invalid_gain_vectors": invalid}


class Key(NamedTuple):
    study: str
    env: str
    setting: str
    condition: str
    method: str


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def check_duplicate(a, b):
    """Ignore timings but never silently select one of conflicting runs."""
    def without_timing(x):
        if isinstance(x, dict):
            return {k: without_timing(v) for k, v in x.items() if k not in ("latency_batch1", "plan_ms_per_step")}
        if isinstance(x, list):
            return [without_timing(i) for i in x]
        return x
    require(json.dumps(without_timing(a), sort_keys=True) == json.dumps(without_timing(b), sort_keys=True),
            "Conflicting repeated E13 key. Audit the two files instead of dropping either.")


def dmdc_name(env):
    return DMD + ("_H6_d48_drift4" if env.startswith("ns2d_") else "_H6_d13_drift0")


def collect(files):
    observations = defaultdict(list)
    e6, e9, dup, risk, sources = [], [], [], [], {}
    e13 = {}

    def add(study, env, setting, method, seed, row, dataset=None, conditions=CONDITIONS):
        for cond, field in conditions.items():
            if row.get(field):
                k = Key(study, env, setting, cond, method)
                observations[k].append((seed, row[field], dataset))

    for name, d in files.items():
        path = Path(name)
        family = path.parts[0].removeprefix("wave9_")
        if path.name.startswith("figure"):
            continue
        env, seed, method = d.get("env"), d.get("seed"), d.get("method")
        dataset = d.get("dataset_sha256")
        if path.name == "summary.json":
            require(path.parent.name == f"{env}__{method}__seed{seed}", f"Run ID mismatch in {name}")
            require(d["eval_split"] == "test_id/test_ood", f"Unexpected evaluation split in {name}")
            require((d["plan_horizon"], d["grad_steps"], d["mpc_mode"], d["planner_cost"]) == (6, 20, "grad", "decode"),
                    f"Unmatched planning budget in {name}")
        if family == "p0_attrib":
            if method in FACTORIAL:
                factors = (d["dynamics_structure"], d["s_pos_placement"], d["s_pos_saturate"])
                require(factors == FACTORIAL[method], f"Mislabeled factorial cell in {name}")
            add("P0", env, "original", method, seed, d, dataset)
            sources.setdefault((env, 42), dataset)
            require(dataset and dataset == sources[env, 42], f"Unmatched dataset in {name}")
        elif family == "p0_ep0":
            add("P0", env, "original", PH + "@ep0", seed, d, dataset)
        elif family in ("p0_dmdc", "e5_blind_dmdc", "e14_legacy_dmdc"):
            study, setting = {"p0_dmdc": ("P0", "original"), "e5_blind_dmdc": ("E5", "refit"),
                              "e14_legacy_dmdc": ("E14", "legacy")}[family]
            for row in d["full_results"]:
                if row["baseline"] == dmdc_name(row["env"]) and row["condition"] in CONDITIONS:
                    k = Key(study, row["env"], setting, row["condition"], DMD)
                    observations[k].append((0, row, row.get("dataset_sha256")))
        elif family == "e5_blind_retrain":
            add("E5", env, "refit" if method == LINEAR else "retrain", method, seed, d, dataset)
            sources.setdefault((env, 202709), dataset)
            require(dataset and dataset == sources[env, 202709], f"Unmatched dataset in {name}")
        elif family == "e5_blind_eval":
            for row in d["records"]:
                m = row["method"]
                require(row["eval_seed"] == seed and row["env"] == env and
                        row["ckpt_seed"] == (42 if m == LINEAR else seed), f"Bad E5 model ID in {name}")
                add("E5", env, "frozen", m, seed, row)
        elif family == "e4_long":
            for row in d["records"]:
                h = row["horizon"]
                require(row["seed"] == seed and row["num_trajs"] == {100: 64, 500: 32}[h],
                        f"Unexpected E4 design in {name}")
                for t, stats in row["gains_by_step"].items():
                    require(len(stats["per_traj_gain_pct"]) == row["num_trajs"], f"Missing trajectory in {name}")
                    extra = {k: row[k] for k in ("phys_blowup_rate", "latent_blowup_rate", "first_failure_step_min")}
                    k = Key("E4", env, f"{row['schedule']}/H{h}", "t" + t, row["method"])
                    observations[k].append((seed, {**stats, **(extra if int(t) == h else {})}, None))
        elif family == "e6_regret":
            for m, results in d["methods"].items():
                by = results["by_regime"]
                for mode in (["deployed", "oracle"] if m == PH else ["deployed"]):
                    vals = [by[f"{t}__{mode}"] for t in ("early", "mid", "late", "blackout")]
                    stats = {k: mean([v[k] for v in vals]) for k in vals[0]}
                    require(all(v is not None for v in stats.values()), f"Invalid E6 aggregate in {name}")
                    if mode == "deployed":
                        require(math.isclose(stats["regret_pct_mean"], results["aggregate_stabilize_deployed"]["regret_pct_mean"]),
                                f"Unexpected deployed aggregation in {name}")
                    e6.append({"env": env, "seed": seed, "method": m, "mode": mode,
                               "regret_pct_by_phase": [v["regret_pct_mean"] for v in vals], **stats})
        elif family == "e8_nonstationary":
            for row in d["schedules"]:
                cond = row.get("schedule", f"noise_x{row.get('noise_mult')}")
                k = Key("E8", env, f"H{row['horizon']}", cond, row["method"])
                observations[k].append((seed, row, None))
        elif family == "e8_risk_mpc":
            for row in d["rows"]:
                m = row["method"]
                setting = "original"
                if row["val_selection"] is not None:
                    candidates = [v for v in row["val_selection"] if math.isfinite(v["val_score"])]
                    require(row["risk_alpha"] == max(candidates, key=lambda v: v["val_score"])["alpha"],
                            f"Unexpected risk choice in {name}")
                    risk.append({"env": env, "method": m, "selection_seed": seed, "alpha": row["risk_alpha"]})
                    # Linear uses the same checkpoint. Alpha can vary with validation noise.
                    setting = "selected" if m != LINEAR else f"selected_val_seed{seed}"
                add("E8risk", env, setting, m, seed, row)
        elif family == "e9_filter":
            for row in d["rows"]:
                m = row["filter_method"]
                add("E9", env, "separate_training", m, seed, row)
                e9.append({"env": env, "method": m, "seed": seed,
                           "clean_post_rel_l2": row["filter_field_audit_clean"]["clean_post_rel_l2"],
                           "block_post_rel_l2": row["filter_field_audit_clean"]["block_post_rel_l2"]})
        elif family == "e11_controlgym":
            for row in d["runs"]:
                require(row["noise_std"] == d["noise_std"] and row["sensor_mode"] == d["sensor_mode"],
                        f"Unexpected sensor setting in {name}")
                add("E11", env, path.parent.name, row["method"], row["seed"], row,
                    conditions={"ID": "id_control", "D50": "dropout_50pct", "Blackout": "block_blackout_control"})
        elif family == "e14_legacy":
            add("E14", env, "legacy", method, seed, d, dataset)

        if family == "e10_sample_eff" or (
            family == "p0_attrib" and method in (PH, LINEAR, GRU, "res_free_exp_nosat")
        ):
            subsize = int(d["train_subsize"] or (256 if env == JETS else 400))
            add("E10", env, f"N{subsize}", method, seed, d, dataset,
                conditions={"ID": "id_control", "OOD": "ood_control"})
        if family == "e13_capacity" or (
            family == "p0_attrib" and env in (KS, TURB) and method in (PH, LINEAR, "res_free_exp_nosat")
        ):
            label = f"d{d['latent_dim']}_kj{d['gal_kj']}_kr{d['gal_kr']}"
            key = (env, label, method, seed)
            if key in e13:
                previous = e13[key]
                check_duplicate(files[previous], d)
                dup.append({"retained": previous, "duplicate": name})
            else:
                e13[key] = name
                add("E13", env, label, method, seed, d, dataset,
                    conditions={"ID": "id_control", "OOD": "ood_control"})
    require(len(dup) == 7 and all("ks1d_burnin" in x["retained"] for x in dup), "Unexpected E13 overlap")
    require(len(sources) == 6 and len(set(sources.values())) == 6, "Expected distinct dataset IDs")
    audits = {"e6_matched_regimes": e6, "e9_field": e9, "e13_duplicates": dup, "e8_selection": risk,
              "dataset_ids": {f"{env}/{seed}": h for (env, seed), h in sorted(sources.items())}}
    return observations, audits



class Panel:
    """One balanced setting. Only known deterministic repeats can be collapsed."""

    def __init__(self, k, rows):
        self.key = k
        rows = sorted(rows, key=lambda x: x[0])
        labels = [x[0] for x in rows]
        self.raw_rows = len(rows)
        self.dataset_id = rows[0][2]
        require(all(x[2] == self.dataset_id for x in rows), f"Inconsistent dataset IDs for {k}")
        self.fixed = (
            k.method in (LINEAR, PH + "@ep0", "res_zero_imp_nosat", "res_zero_exp_sat")
            or k.method == DMD and (k.env == KS or k.study not in ("E4", "E8"))
            or k.study == "E11" and labels == [0]
        )
        if not self.fixed:
            require(labels == SEEDS, f"Missing or duplicate training seed for {k}")
        elif len(rows) > 1:
            require(labels == SEEDS, f"Unexpected repeated baseline IDs for {k}")
            for _, row, _ in rows[1:]:
                for field in ("per_traj_gain_pct", "per_traj_j_unc", "per_traj_j_ctrl", "phys_blowup_rate",
                              "latent_blowup_rate", "first_failure_step_min", "failure_rate"):
                    if row.get(field) is not None or rows[0][1].get(field) is not None:
                        require(same(row[field], rows[0][1][field]), f"Fixed model outputs disagree for {k}")
            rows = rows[:1]
        self.labels = [x[0] for x in rows]
        if k.method == LINEAR:
            self.labels = [42]
        self.rows = [x[1] for x in rows]
        self.g = self.array("per_traj_gain_pct")
        self.cost = self.array("per_traj_j_ctrl")
        self.zero = self.array("per_traj_j_unc")
        require(self.g.ndim == 2, f"No gain vectors for {k}")
        expected = 32 if k.study in ("E11", "E8") or (k.study == "E4" and k.setting.endswith("H500")) else 64
        require(self.g.shape[1] == expected, f"Unexpected trajectory count for {k}")
        if self.cost is not None:
            require(self.zero is not None and self.cost.shape == self.g.shape == self.zero.shape, f"Bad cost for {k}")
            require(all(same(z, self.zero[0]) for z in self.zero), f"J0 varies with training seed for {k}")
            self.zero = self.zero[0]

    def array(self, field):
        present = [field in row for row in self.rows]
        require(all(present) or not any(present), f"Partially missing {field} for {self.key}")
        return np.asarray([row[field] for row in self.rows], float) if all(present) else None

    def summarize(self, B):
        g = self.g
        out = (group_summary(self.cost, self.zero, B=B) if self.cost is not None else group_gain_summary(g, B=B))
        if self.cost is None:
            for target, candidates in [("mean_cost", ("j_ctrl_mean", "j_controlled")),
                                       ("mean_zero_cost", ("j_unc_mean", "j_uncontrolled"))]:
                for field in candidates:
                    x = self.array(field)
                    if x is not None:
                        out[target]["estimate"] = mean(x)
                        break
        # Wave-9 mostly stores threshold flags only as rates. Their overlap
        # with each other and with numerical failures is unidentifiable.
        rates = [(~np.isfinite(g)).mean(axis=1)]
        per_seed = []
        for i, (seed, row) in enumerate(zip(self.labels, self.rows)):
            v = {"seed": seed, "gain_pct": mean(g[i]), "n_nonfinite": int((~np.isfinite(g[i])).sum())}
            if self.cost is not None:
                v["cost"] = mean(self.cost[i])
            else:
                v["cost"] = row.get("j_ctrl_mean", row.get("j_controlled"))
            if "first_failure_step_min" in row:
                v["first_failure_step_min"] = row["first_failure_step_min"]
            per_seed.append(v)
        failure_key = ("archive_nonfinite_cost_rate" if self.key.study == "E11" and self.cost is None
                       else "terminal_failure_rate")
        for target, field in (("physical_failure_rate", "phys_blowup_rate"),
                              ("latent_failure_rate", "latent_blowup_rate"),
                              (failure_key, "failure_rate")):
            x = self.array(field)
            if x is not None:
                require(np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all(), f"Bad rate for {self.key}")
                rates.append(x)
                out[target] = {"estimate": mean(x), "ci95": None}
                for v, rate in zip(per_seed, x):
                    v[target] = float(rate)
        # No observed individual failures beyond nonfinite gains can be
        # counted safely from these aggregate records.
        out.pop("observed_failure_rate")
        out.pop("n_observed_failure")
        out["observed_failure_union_bounds"] = [float(np.max(rates, axis=0).mean()),
                                                float(np.minimum(1.0, np.sum(rates, axis=0)).mean())]
        out.update(raw_rows=self.raw_rows, fixed=self.fixed, per_seed=per_seed)
        return out


def check_pair(a, b):
    require(a.key.env == b.key.env and a.key.condition == b.key.condition and a.key.study == b.key.study,
            f"Condition mismatch between {a.key} and {b.key}")
    if a.dataset_id and b.dataset_id:
        require(a.dataset_id == b.dataset_id, f"Dataset mismatch between {a.key} and {b.key}")
    if not a.fixed and not b.fixed:
        require(a.labels == b.labels, f"Unpaired seed IDs between {a.key} and {b.key}")
    require(a.g.shape[1] == b.g.shape[1], f"Trajectory count mismatch between {a.key} and {b.key}")
    if a.zero is None or b.zero is None:
        return "protocol_order_only"
    if same(a.zero, b.zero):
        return "ordered_J0_exact"
    require(DMD in (a.key.method, b.key.method) and np.allclose(a.zero, b.zero, rtol=1e-4, atol=1e-5),
            f"Unmatched trajectory J0 for {a.key} vs {b.key}")
    return "ordered_J0_tolerance"


def compare(a, b, B):
    match = check_pair(a, b)
    if match == "protocol_order_only":
        out = paired_gain_summary(a.g, b.g, B=B)
    else:
        out = paired_summary(a.cost, b.cost, a.zero, B=B)
        if match == "ordered_J0_tolerance":
            # CPU replay versus accelerated run. Retain the discrepancy, and
            # include the effect using each original denominator for comparison.
            out["max_relative_J0_gap"] = float(np.max(np.abs(b.zero - a.zero) / a.zero))
            out["with_original_denominators_pp"] = mean(a.g - b.g)
    out.update(reference=b.key.method, reference_setting=b.key.setting, pairing=match,
               seed_deltas_from_archive_pp=[mean(g) for g in a.g - b.g])
    return out


def contrasts(panels, B):
    by_condition = defaultdict(dict)
    for k, p in panels.items():
        by_condition[k[:-1]][k.method] = p
    pairs, factors = [], []

    def add(a, b):
        pairs.append({**a.key._asdict(), **compare(a, b, B)})

    for (study, env, setting, cond), by_method in sorted(by_condition.items()):
        if study == "E9":
            for method in sorted(set(by_method) - {PH}):
                add(by_method[method], by_method[PH])
            continue
        if study == "E8risk":
            if setting == "selected":
                add(by_method[PH], panels[Key(study, env, "original", cond, PH)])
            continue
        if study == "E5" and setting == "refit":
            continue
        if PH not in by_method:
            continue
        a = by_method[PH]
        if study == "E5" and setting == "retrain":
            for ref in (LINEAR, DMD):
                add(a, panels[Key(study, env, "refit", cond, ref)])
            if cond in ("ID", "D50", "Blackout", "OOD", "Drift"):
                add(a, panels[Key(study, env, "frozen", cond, PH)])
        if study in ("E10", "E13"):
            refs = (LINEAR, "res_free_exp_nosat", GRU)
        elif study == "P0":
            refs = (LINEAR, DMD, FREE, "res_free_lowrank", "res_ph_exp_nosat", GRU,
                    "res_ph_no_history", PH + "@ep0", "res_ph_cayley_do")
        elif study == "E11":
            refs = (LINEAR, "DMDc_KF_LQR_Hmatch", "DMDc_KF_LQR_Hfull", FREE, GRU, "fno_mpc")
        else:
            refs = (LINEAR, DMD, FREE, "res_free_lowrank", GRU)
        for ref in refs:
            if ref in by_method:
                add(a, by_method[ref])
        if study == "P0" and cond in CORE:
            for m in FACTORIAL:
                require(check_pair(a, by_method[m]) == "ordered_J0_exact", "Unpaired factorial cell")
            for i, (factor, high) in enumerate((("ph_minus_free", "ph"), ("explicit_minus_implicit", "explicit"),
                                                ("saturated_minus_unsaturated", True))):
                cells = [[by_method[m].cost for m, spec in FACTORIAL.items() if (spec[i] == high) == level]
                         for level in (True, False)]
                left, right = [np.mean(x, axis=0) for x in cells]
                factors.append({"env": env, "condition": cond, "contrast": factor,
                                **paired_summary(left, right, a.zero, B=B)})
    return pairs, factors


def across_datasets(panels, B):
    """Exploratory P0 and E5 panel. Never mix frozen with retrained models."""
    out = []
    for env in ENVS:
        for cond in CORE:
            if env == KS and cond == "Drift":
                continue
            for ref in (LINEAR, FREE, "res_free_lowrank", GRU):
                a = [panels[Key("P0", env, "original", cond, PH)], panels[Key("E5", env, "retrain", cond, PH)]]
                b = [panels[Key("P0", env, "original", cond, ref)],
                     panels[Key("E5", env, "refit" if ref == LINEAR else "retrain", cond, ref)]]
                for x, y in zip(a, b):
                    require(check_pair(x, y) == "ordered_J0_exact", "Unmatched cross-dataset comparison")
                require(a[0].dataset_id != a[1].dataset_id and not same(a[0].zero, a[1].zero),
                        f"Unverified second dataset for {env}")
                diff = paired_summary(np.stack([x.cost for x in a]), np.stack([x.cost for x in b]),
                                      np.stack([x.zero for x in a])[:, None, :], B=B)
                out.append({"env": env, "condition": cond, "method": PH, "reference": ref,
                            "dataset_seeds_by_protocol": [42, 202709], **diff})
    return out


def compare_old(pairs, old_path):
    old = json.loads(old_path.read_text(encoding="utf-8"))["paired_bootstrap_p0"]
    lookup = {(p["env"], p["condition"], p["reference"]): p for p in pairs if p["study"] == "P0"}

    def sign(ci):
        return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0

    changes = []
    for record in old:
        env, cond, ref = record["env"], record["condition"], record["comparator"]
        current = lookup[env, cond, ref]
        original = current.get("with_original_denominators_pp", current["delta_gain_pp"]["estimate"])
        require(abs(record["delta_mean"] - original) < 5e-5, f"Unexpected P0 mean drift for {env} {cond} {ref}")
        before = [record["ci95_lo"], record["ci95_hi"]]
        after = current["delta_gain_pp"]["ci95"]
        current["old_iid_ci95"] = before
        if sign(before) != sign(after):
            changes.append({"env": env, "condition": cond, "reference": ref, "original_ci95": before,
                            "crossed_ci95": after, "delta_gain_pp": current["delta_gain_pp"]["estimate"]})
    return {"num_original_intervals": len(old), "changes": changes}


def audit(root, old_path, B=DEFAULT_B):
    files, inventory = read_archive(root)
    observations, extra = collect(files)
    panels = {k: Panel(k, v) for k, v in sorted(observations.items())}
    print(f"Verified {len(files)} source files and {len(panels)} panels", flush=True)
    pairs, factorial = contrasts(panels, B)
    old = compare_old(pairs, old_path)
    print(f"Computed {len(pairs)} paired contrasts and {len(factorial)} factorial effects", flush=True)
    cross = across_datasets(panels, B)
    groups = []
    for i, (k, panel) in enumerate(panels.items()):
        if i % 200 == 0:
            print(f"Resampling panels {i}/{len(panels)}", flush=True)
        groups.append({**k._asdict(), **panel.summarize(B)})
    return {
        "schema": "wave9-corrected-v1", "source_commit": "27ae684", "B": B, "seed": DEFAULT_SEED,
        "units": {"gain": "percent of per-trajectory zero cost", "delta_gain_pp": "percentage points",
                  "rates": "fractions", "absolute_cost_saving": "reference cost minus method cost"},
        "inference": {
            "resampling": "paired, training labels crossed with trajectories nested in sampled datasets",
            "ci95": "pointwise percentile, nonfinite panels null, no multiplicity correction",
            "failure_union": "bounds from marginal rates, no overlap imputed",
            "tails": "within each seed, lower ceil(N/10) mean and exact lower decile CVaR",
            "unavailable": "null includes unlogged flags, missing cost vectors and invalid full-panel means",
            "provenance": "dataset seeds follow source commands. Per-trajectory identity hashes unavailable.",
            "fixed": "single observed fit, seed 0 is a classical label, not a training replicate",
        },
        "inventory": inventory, "groups": groups, "paired": pairs, "factorial": factorial,
        "across_datasets_exploratory": cross, "old_comparison": old, **extra,
    }



NAMES = {TURB: "Turb", JETS: "Jets", KS: "KS", PH: "pH", FREE: "Free-exp-sat", LINEAR: "Linear",
         GRU: "GRU", FIXED: "Fixed", DMD: "DMDc", "res_ph_exp_nosat": "pH-exp-nosat",
         "res_free_exp_nosat": "Free-exp-nosat", "res_free_lowrank": "Free-imp-nosat",
         "res_ph_no_history": "No-history"}


def label(x):
    return NAMES.get(x, x)


def fmt(x, n=3):
    if x is None:
        return "—"
    if abs(x) >= 1e4:
        return f"{x:.2e}"
    return f"{x:.{n}f}"


def interval(x, n=3):
    return "—" if x is None else f"[{fmt(x[0], n)}, {fmt(x[1], n)}]"


def effect(metric, n=3):
    if metric["estimate"] is None:
        return "—"
    return f"{fmt(metric['estimate'], n)} {interval(metric['ci95'], n)}"


def rate(metric):
    return "—" if metric["estimate"] is None else fmt(100 * metric["estimate"], 2)


def table(header, rows):
    cols = header.split("|")
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        require(len(row) == len(cols), f"Table row mismatch for {header}")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def main_report(q):
    groups = {(x["study"], x["env"], x["setting"], x["condition"], x["method"]): x for x in q["groups"]}
    pairs = {(x["study"], x["env"], x["setting"], x["condition"], x["method"],
              x["reference_setting"], x["reference"]): x for x in q["paired"]}
    old = q["old_comparison"]
    inv = q["inventory"]
    checks = inv["by_folder"].values()
    sections = [
        "# Wave-9 复算报告",
        f"审计基准为 27ae684。只读复核 {inv['json_count']} 个原始 JSON，扫描 "
        f"{sum(x.get('gain_vectors', 0) for x in checks):,} 个逐轨收益向量，其中 "
        f"{sum(x.get('gain_vectors_with_costs', 0) for x in checks):,} 个可直接用两侧代价复算。"
        f"本次输出 {len(groups):,} 组统计、{len(pairs):,} 组配对差、{len(q['factorial'])} 个因子主效应。"
        "不同表共用的路径与训练模型只构成各自对照，不能跨表累加样本量。",
        "## 审查结论",
        "1. 短时 ID 下，Turb 的 pH 相对 Linear 仍有正向证据。Jets 的同一对照在交叉重采样后，相对收益差的区间跨零，绝对代价节省的区间仍高于零。"
        "Turb 和 Jets 的 pH 相对显式、饱和 Free 的差值仍为正。KS 的结构优势没有同等证据。",
        "2. 长时反转成立。KS 和 Turb 的 pH 在 H500 出现负收益，即使归档的物理及潜变量阈值都未触发。"
        "Jets 在多跳变和漂移下分别出现 95/96、91/96 个非有限 pH 收益。无法基于余下记录报告总体收益。",
        "3. E9 的 Turb 数字可以复算。固定增益在 Jets 和 KS 上的短时收益更低。"
        "状态误差与控制收益在不同轨迹分布上测量，且各方法分开训练，历史记录不足以识别单一滤波因素。",
        "4. E5 的 DMDc 属于系统辨识重拟合。E6 的 Oracle 应按与部署模型相同的四个阶段比较。"
        "E7 缺少一致的量测模型、残差统计和测试噪声，原始布局差异暂不支持因果解释。",
        f"采用 {q['B']:,} 次、随机种子 {q['seed']} 的双侧 95% 百分位区间。每个训练种子共享同一批初始轨迹，"
        "在训练标签和轨迹两个维度分别有放回取样。两方法始终共用重采样索引。固定基线只保留一个模型。"
        "单数据集结论以该次数据生成为条件。多数实验只有三个训练种子。区间逐项计算，未做多重比较校正，"
        "没有覆盖模型筛选、随机 POD 未匹配及潜在的协议偏差。表内长横线表示未定义或未记录。",
        "## 1　短时配对贡献",
        "收益为逐轨 100 × (J₀ − J) / J₀ 的均值。配对差 Δ 以百分点计，正值表示 pH 较好。"
        "绝对节省为 J对照 − JpH。胜率按逐轨严格优于对照计算，平局不算胜。"
        "DMDc 使用 H6、二维 d48 加 4 个漂移变量、KS d13 无漂移。原 CPU 回放的 J₀ 与加速器结果有小量误差，"
        "同一比较统一使用 pH 的 J₀，原分母敏感性保存在 JSON。",
    ]
    rows = []
    for env in ENVS:
        for m in (LINEAR, DMD, FREE, GRU):
            key = ("P0", env, "original", "ID")
            p = pairs[(*key, PH, "original", m)]
            a, b = groups[(*key, PH)], groups[(*key, m)]
            rows.append([label(env), label(m), f"{p['design']['method_rows']} / {p['design']['reference_rows']}",
                         fmt(a["mean_zero_cost"]["estimate"]), fmt(a["mean_cost"]["estimate"]),
                         fmt(b["mean_cost"]["estimate"]), effect(p["absolute_cost_saving"]),
                         effect(p["delta_gain_pp"]), rate(p["win_rate"])])
    sections.append(table("任务|对照|两侧拟合数|J₀|JpH|J对照|绝对节省及区间|Δ 及区间|胜率 %", rows))
    sections.append(f"原报告的 {old['num_original_intervals']} 个配对区间中，"
                    f"{len(old['changes'])} 个对是否排除零的判断发生变化。下表列出所有变化。"
                    "原报告将 3×64 条记录视为独立，导致部分区间偏窄。")
    sections.append(table("任务|条件|对照|Δ|原区间|交叉区间", [
        [label(x["env"]), x["condition"], label(x["reference"]), fmt(x["delta_gain_pp"]),
         interval(x["original_ci95"]), interval(x["crossed_ci95"])] for x in old["changes"]
    ]))
    sections.append("### 结构、位置与饱和的正交因子")
    sections.append("每个条件内先对另外两个因素的四个匹配组合等权平均，再按训练种子与初态配对。"
                    "下表仅列 ID。其余条件与所有配对效应见 JSON。因子平均不能排除细分条件下的交互作用。")
    sections.append(table("任务|pH − Free|显式 − 隐式|饱和 − 无饱和", [
        [label(env)] + [effect(v["delta_gain_pp"]) for v in q["factorial"]
                        if v["env"] == env and v["condition"] == "ID"] for env in ENVS
    ]))
    sections.append("## 2　长时失败与尾部风险")
    sections.append("每行以 H500 本次运行的 32 个初态为一组，固定 Linear 和 KS DMDc 的重复输出合并为一行。"
                    "二维 DMDc 按三个独立随机投影拟合保留。物理率、潜变量率来自逐次运行的阈值汇总，"
                    "两类可重叠，也可能与非有限收益重叠。最早步为每次运行最先触发任一阈值的步号。"
                    "这些最小值无法重建逐轨生存曲线或给出首次出错模块。")
    rows = []
    for k, x in groups.items():
        if k[0] == "E4" and k[3] == "t500":
            first = " / ".join(str(v["first_failure_step_min"] or "—") for v in x["per_seed"])
            rows.append([label(k[1]), k[2].split("/")[0], label(k[4]), f"{x['n_nonfinite']}/{x['n']}",
                         effect(x["mean_gain_pct"], 2), rate(x["physical_failure_rate"]),
                         rate(x["latent_failure_rate"]), rate(x["negative_or_nonfinite_rate"]), first])
    sections.append(table("任务|计划|方法|非有限|收益 % 及区间|物理 %|潜变量 %|负或非有限 %|最早步", rows))
    sections.append("只要有未定义收益，完整均值、普通负收益率、胜率及尾部指标都留空。"
                    "另列负收益或非有限的并集比例。触发阈值但收益仍有限的轨迹完整计入均值。"
                    "历史短时实验的末端检查归入 terminal_failure_rate。E11 经典控制器只检查代价是否非有限，归入 archive_nonfinite_cost_rate。"
                    "长时物理和潜变量并集只能给出上下界，无法从两个边际比例重建交集。")
    rows = []
    for env, sched in ((TURB, "multi_jump"), (TURB, "drift"), (JETS, "multi_jump"), (JETS, "drift"), (KS, "stationary")):
        for m in (PH, LINEAR, GRU, DMD):
            setting = sched + "/H500"
            points = [groups["E4", env, setting, f"t{t}", m] for t in (20, 100, 500)]
            last = points[-1]
            rows.append([label(env), sched, label(m), *[fmt(v["mean_gain_pct"]["estimate"], 2) for v in points],
                         fmt(last["worst10_pct"]["estimate"], 2), fmt(last["cvar10_pct"]["estimate"], 2),
                         effect(last["nonfinite_rate"], 3)])
    sections.append("### 同一次 H500 运行的累积收益")
    sections.append("下表依次取同一 H500 运行的前 20、100 和 500 步。单独运行的 H100 使用另一组扰动和 64 个初态。"
                    "Worst10 为各种子最差 ⌈0.1N⌉ 条的收益均值再平均。CVaR10 对边界轨迹按分数加权，"
                    "恰好取最低 10% 的质量。两者越高越好。未观测事件的经验自助区间可能退化为零，不能据此宣称零风险。")
    sections.append(table("任务|计划|方法|t20 %|t100 %|t500 %|Worst10 %|CVaR10 %|非有限率及区间", rows))
    sections.append("## 3　E9 同化与决策")
    sections.append("重建指标取每种子前 16 个初态、零动作路径的 clean posterior relative L2。"
                    "控制指标取每种子 64 个初态的主动闭环。固定增益与当前模型的效应按训练标签和初态配对。"
                    "两种过滤策略使用不同训练任务产出的检查点，归档缺少参数相等的哈希证据。")
    rows = []
    for env in ENVS:
        for m in (PH, FIXED):
            a = groups["E9", env, "separate_training", "ID", m]
            o = groups["E9", env, "separate_training", "OOD", m]
            l2 = [x["clean_post_rel_l2"] for x in q["e9_field"] if x["env"] == env and x["method"] == m]
            rows.append([label(env), label(m), fmt(mean(l2), 4), effect(a["mean_gain_pct"]),
                         effect(o["mean_gain_pct"]), rate(a["negative_rate"]), fmt(a["worst10_pct"]["estimate"]),
                         fmt(a["cvar10_pct"]["estimate"])])
    sections.append(table("任务|方法|后验 L2|ID % 及区间|OOD % 及区间|ID 负收益 %|Worst10 %|CVaR10 %", rows))
    sections.append(table("任务|Fixed − pH，ID Δ|Fixed − pH，OOD Δ|ID 胜率 %|ID 绝对节省", [
        [label(env), *[effect(pairs["E9", env, "separate_training", c, FIXED, "separate_training", PH]["delta_gain_pp"])
                       for c in ("ID", "OOD")],
         rate(pairs["E9", env, "separate_training", "ID", FIXED, "separate_training", PH]["win_rate"]),
         effect(pairs["E9", env, "separate_training", "ID", FIXED, "separate_training", PH]["absolute_cost_saving"])]
        for env in ENVS
    ]))
    sections.append("## 4　E5 独立生成数据")
    sections.append("数据生成种子按脚本为 202709。Frozen 直接复用原始训练模型，Refit 在新训练集重新辨识，"
                    "Retrain 在新训练集重新训练。原表的 DMDc 改列 Refit。原表的重训 Linear 同样只是重新辨识。"
                    "冻结 Linear 使用同一个 seed42 检查点。这里的测试集已经公开，不能再用于 Wave-10 最终盲测。")
    rows = []
    for env in ENVS:
        for setting, m in (("frozen", PH), ("frozen", LINEAR), ("frozen", FREE), ("frozen", GRU),
                           ("refit", DMD), ("refit", LINEAR), ("retrain", PH), ("retrain", FREE), ("retrain", GRU)):
            a = groups["E5", env, setting, "ID", m]
            b = groups["E5", env, setting, "OOD", m]
            rows.append([label(env), setting, label(m), a["design"]["training"],
                         effect(a["mean_gain_pct"]), effect(b["mean_gain_pct"]),
                         rate(a["negative_rate"]), fmt(a["cvar10_pct"]["estimate"])])
    sections.append(table("任务|协议|方法|拟合数|ID % 及区间|OOD % 及区间|ID 负收益 %|ID CVaR10 %", rows))
    sections.append("### 两次数据生成的探索性合并")
    sections.append("P0 与 E5 只合并各自在本地训练集拟合、同环境同协议的模型。独立重采样两个数据集和三个训练标签，"
                    "在每次抽中的数据集内分别重采样 64 个初态。两次生成无法充分估计数据集间方差。"
                    "下面的 ID 差值只用于敏感性分析。不得把它当作跨数据集确认。")
    sections.append(table("任务|对照|pH Δ 及区间|绝对节省及区间|胜率 %", [
        [label(v["env"]), label(v["reference"]), effect(v["delta_gain_pp"]),
         effect(v["absolute_cost_saving"]), rate(v["win_rate"])]
        for v in q["across_datasets_exploratory"] if v["condition"] == "ID"
    ]))
    sections.append("## 5　E6 相同时间段的后悔值")
    sections.append("仅 pH 留有真状态投影 Oracle。两个模式对早、中、晚和 blackout 四个稳定控制阶段等权平均，"
                    "每阶段使用相同的 24 个参考状态和候选动作。原表的 Oracle 只取早期。"
                    "归档仅有分段均值，无法做逐轨交叉区间。下列数值为各训练种子均值的平均。")
    rows = []
    for env in ENVS:
        for mode in ("deployed", "oracle"):
            matched = [v for v in q["e6_matched_regimes"] if v["env"] == env and v["method"] == PH and v["mode"] == mode]
            rows.append([label(env), mode, *[fmt(mean([v["regret_pct_by_phase"][i] for v in matched])) for i in range(4)],
                         fmt(mean([v["regret_pct_mean"] for v in matched])), fmt(mean([v["regret_abs_mean"] for v in matched]))])
    sections.append(table("任务|初始化|早期 %|中期 %|后期 %|Blackout %|统一 %|绝对后悔值", rows))
    sections.append("## 6　E13 容量审计")
    sections.append("KS 默认维度为 32，Turb 为 48。旧表将 P0 与 E13 的相同配置合并后，"
                    "KS d32 的 pH 及 Free-exp-nosat 各有三条重复，Linear 有一条。"
                    "除计时外的全部字段逐项相等。保留一份后点估计不变，种子标准差恢复。"
                    "KS d128 的 Free-exp-nosat 在 OOD 出现一个非有限收益，原先仅剩两个种子均值被采用，"
                    "原报 52.66% 不再作为全组结果。")
    rows = []
    for k, x in groups.items():
        if k[0] != "E13" or k[3] != "ID":
            continue
        o = groups["E13", k[1], k[2], "OOD", k[4]]
        vals = [v["gain_pct"] for v in x["per_seed"]]
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 and None not in vals else None
        rows.append([label(k[1]), k[2], label(k[4]), len(vals), fmt(x["mean_gain_pct"]["estimate"]),
                     fmt(sd), fmt(o["mean_gain_pct"]["estimate"]), f"{o['n_nonfinite']}/{o['n']}"])
    sections.append(table("任务|容量|方法|有效拟合数|ID %|ID 种子 SD|OOD %|OOD 非有限", rows))
    sections.append("## 7　外部与历史任务")
    sections.append("E11 每个模型 32 个共同测试初态，噪声标准差 0.5。下表以相同标称规划时域的 DMDc 为对照，"
                    "其末段采用递减剩余时域。经典控制器归档仅含逐轨收益及总体代价，无法验证逐轨 J₀。"
                    "E14 历史数据没有保存数据集哈希，结果只作描述。")
    rows = []
    for k, x in groups.items():
        if k[0] in ("E11", "E14") and k[3] == "ID" and k[4] == PH:
            rows.append([k[1], k[2], effect(x["mean_gain_pct"]),
                         *[effect(pairs[(*k, k[2], m)]["delta_gain_pp"]) for m in
                           (LINEAR, "DMDc_KF_LQR_Hmatch" if k[0] == "E11" else DMD, GRU)]])
    sections.append(table("任务|设置|pH 收益 %|相对 Linear Δ|相对 DMDc Δ|相对 GRU Δ", rows))
    sections.append("E8 扰动和风险 MPC、E10 数据量等条件的逐组明细见 [统计文件](wave9_statistical_audit.json)。"
                    "E7 的测量协议、E12 的计时边界、未修复的可复现性缺口及运行方式见 [协议审计](wave9_protocol_audit.md)。"
                    "[原报告](wave9_analysis_report.md) 与 [归档](wave9_archive/) 保持不变。")
    return "\n\n".join(sections) + "\n"



def protocol_report(q):
    inv = q["inventory"]
    by = inv["by_folder"]
    pairing = Counter(v["pairing"] for v in q["paired"])
    max_gap = max(v.get("max_relative_J0_gap", 0.0) for v in q["paired"])
    rows = []
    for family, x in sorted(by.items()):
        rows.append([family, x["files"], x.get("gain_vectors", 0), x.get("gain_vectors_with_costs", 0),
                     x.get("gain_records", 0), x.get("nonfinite_gains", 0), x.get("nonfinite_scalars", 0)])
    inventory = table("归档目录后缀|JSON|收益向量|含逐轨双侧代价|收益条目|非有限收益|所有非有限数", rows)
    return f"""# Wave-9 统计与评测协议审计

[回到复算报告](wave9_corrected_analysis_report.md) · [统计明细](wave9_statistical_audit.json) · [原始归档](wave9_archive/)

本文件区分可由归档重算的数量、需由代码追踪的缺陷和需要新实验解决的混淆。基准为提交 27ae684。原始记录不作回写。

## 可复核范围

| 问题 | 源码证据 | 本次处理和剩余限制 |
|---|---|---|
| 训练种子与初态交叉 | [旧报告脚本](../scripts/build_wave9_report.py) 第 78–117、268–297 行先拼接训练种子，再逐条重采样，还允许截断至较短列表 | 先核查种子和轨迹数，固定模型只计一次。训练标签独立于初态重采样，各方法共用抽样结果。没有把 192 条记录当成 192 个独立初态 |
| E13 KS d32 重复 | [旧表合并逻辑](../scripts/build_wave9_report.py) 第 630–637 行同时追加 P0 和容量扫描 | 按环境、方法、种子、维度、秩匹配，除计时外逐字段核对。合并 {len(q['e13_duplicates'])} 条完全重复的非计时结果。若有冲突则报错 |
| 非有限值被忽略 | [原均值与区间](../scripts/build_wave9_report.py) 第 62–74、89–92 行过滤非有限值 | 未定义收益导致总体收益及尾部为空。仅在 finite_only 中保留有条件的描述性统计，记录完整分母及失败下标 |
| H500 失败漏计 | [长时评估](../scripts/run_wave9_long_closed_loop.py) 第 264–274、417–428 行对 NaN 使用大于比较，且排序后的前若干个可能仍为有限值 | 单列非有限率以及负收益或非有限的并集比例。每个运行的非有限、物理和潜变量率分别保留。未记录逐轨门限标记时，只给出已测事件并集的上下界 |
| 神经状态误差错位 | [长时评估](../scripts/run_wave9_long_closed_loop.py) 第 369–370、399–410、428–435 行 | 神经分支在执行动作之前取得 zₖ⁺，之后与 xₖ₊₁ 比较。撤回对应重建误差和预测谱。原始代价使用 xₖ₊₁ 与 aₖ，不因这个只读误差计算而改变。重跑时分别对齐 zₖ⁺ 和 xₖ，或 zₖ₊₁⁻ 和 xₖ₊₁ |
| E5 DMDc 迁移标签 | [调度脚本](../scripts/run_wave9_orchestrator.py) 的 e5_blind 阶段将新数据交给 [DMDc 拟合代码](../scripts/run_p0_replay_audit.py) 第 287–318 行。旧表第 438 行将它写作 zeroshot | 更正为新训练集系统辨识。Linear 在新数据上拟合也归入 refit。冻结测试的 Linear 只读 seed42，新数据重新训练的神经模型单列 |
| E6 Oracle 时段 | [旧表第 472–473 行](../scripts/build_wave9_report.py) 对比四阶段部署均值和早期 Oracle | 用同一 by_regime 记录中 early、mid、late、blackout 的均值，两个模式都排除目标追踪。只保留实际可比的 pH 投影 Oracle。没有逐状态统计时不计算交叉区间 |
| E7 布局与测量模型 | [传感器研究](../scripts/run_wave9_sensor_study.py) 第 293–310、372–385、426–455、514–515 行 | 原预训练模型沿用旧观测矩阵和噪声协方差，测试改了探针坐标。只能称为未校准布局变化。DMDc 使用设备端种子 777–779，神经模型使用 CPU 端 4200 加传感器数。前者首步不做随机掉点，黑窗索引采用 H 和 H+1 两种定义。此处不发布布局因果排序 |
| 随机 POD | [锚点拟合](../pde_wm/models/route_b_ph_wm.py) 第 122–131 行对至少 1024 维的状态调用随机低秩 PCA。[训练入口](../scripts/run_experiment.py) 第 1311、1330、1386 行附近先设全局种子，再构建模型，然后拟合 | 相同训练种子无法证明不同模型消耗了相同 RNG 序列。历史锚点无张量哈希，不能验证全等。KS 使用确定性对称特征分解，二维分解有混淆风险 |

### 进一步发现

- **E4 的失败定义**。[长时脚本](../scripts/run_wave9_long_closed_loop.py) 第 407–415 行中物理异常包括物理场或累计代价非有限，或能量超过 100 × max(初始能量, 1)。潜变量异常包括后验非有限或分量绝对值超过 100。DMDc 检查的是已传播均值。两者时间点与变量维数不同。第一步号按循环 k+1 记，无法确定同一循环内的模块先后。早期归档只有各种子的最早步，缺少逐轨生存时间。E4 的物理指标在二维是半均方涡量。真实执行代价另含 0.01 倍动作均方，见 [环境代码](../pde_wm/envs/spectral_control_envs.py) 第 103–122、437–447 行。
- **E4 的样本范围**。H100 和 H500 分别在前 64、32 个初态上运行，噪声种子取 9100+H，外力重新抽取。不同长度运行不可拼为单条轨迹。原固定 Linear 检查点始终为 seed42。KS DMDc 是同一确定拟合，二维 DMDc 有三次随机拟合。只有检查过重复向量完全一致的已知固定方法才会合并。
- **E6 候选集**。[决策审计](../scripts/run_wave9_decision_efficiency_audit.py) 第 38–50、144–169、224–230 行以 pH 参考控制器产生共享状态，候选中 48 个为随机序列，另 16 个围绕第一条参考轨迹的早期动作。所有阶段均使用该候选集，没有明确包含每个状态各控制器自己的规划。晚期越界外力重复最后一帧。统一时间段修复了表格聚合，无法消除候选集偏向、参考策略偏向或末端外力延拓。
- **E8 风险 MPC**。[风险分支](../scripts/run_wave9_nonstationary_and_filter_audit.py) 第 117–164 行同时改成 tanh 动作参数化和固定步长 Adam。预热动作直接作为 tanh 的输入。[标准规划器](../pde_wm/planners/latent_mpc.py) 直接对动作优化、裁剪并衰减学习率。验证分数选择已逐行复核。两个分支之间的差异无法单独归因于不确定性惩罚。Linear 的验证选择可能随验证噪声变化，按选择种子分列，未当成重复训练。
- **E9 的控制分布**。[滤波评估](../scripts/run_wave9_nonstationary_and_filter_audit.py) 第 413–429、463–478 行分别载入检查点，重建使用前 16 个初态。[场误差代码](../scripts/run_experiment.py) 第 970–980、1042–1052 行使用零控制、排除 t=0、比较同一物理步。历史反转在组级成立。缺少对相同状态、相同动作和相同模型的介入证据。固定、对角和全时先验模式由 [调度器](../scripts/run_wave9_orchestrator.py) 另行训练，参数是否逐项相同无法从归档断言。
- **E11 外部环境**。[ControlGym 入口](../scripts/run_controlgym_v2_benchmark.py) 第 128–151、314–335、481–560 行调整了部分初态分布并反复使用缓存。命中缓存时没有验证种子、时域、环境与坐标的完整身份。经典匹配 LQR 在末段缩短时域，见第 728–731 行。外部结果按适配后的控制任务解释。复跑时应锁定实际依赖、版本、初始化变换和缓存哈希，隔离合成冒烟测试。
- **E12 延迟**。[计时代码](../scripts/run_wave9_decision_efficiency_audit.py) 的 _measure_full_e2e_batch1_step 重用 s1、初始均值和状态，未把每轮更新后的状态写回。DMDc 路径还缺少完整的后验传播。保留为固定输入微基准，不能据此声称同等端到端时延。
- **选择偏差**。[数据生成器](../scripts/generate_datasets.py) 第 336–354 行的 audit 来自 test_id。它不能再充当独立于该测试集的调参数据。所有已披露的 Wave-9 数据均按开发和审计资料处理。最终盲测需另行生成并在打开前冻结算法、评估协议和分析代码。

## 配对证据与边界

- 两种方法的逐轨零控制代价完全一致的比较有 {pairing['ordered_J0_exact']} 组。经典 CPU 回放仅在相对容差 1e−4、绝对容差 1e−5 内通过的比较有 {pairing['ordered_J0_tolerance']} 组。最大逐轨相对差为 {max_gap:.6g}。相对收益统一采用比较中第一种方法的逐轨 J₀，另存原始分母下的平均差。相同 J₀ 不能证明传感器噪声、掉点掩码或 POD 完全相同。
- 另有 {pairing['protocol_order_only']} 组只保存了收益，或至少一侧缺少逐轨代价。按源代码标示的同序初态进行有条件的敏感性分析。此类行标记为 protocol_order_only。双侧代价不全时，不推算绝对节省的逐轨区间。若仅有组均代价，JSON 将其作为无区间的描述量。
- 原始数据 ID 来自 [生成脚本](../scripts/generate_datasets.py) 第 390–393 行。写入哈希后又保存文件，因此元数据中的值指向第一次序列化，不能用于验证最终文件字节。P0 的数据种子 42 依据 [Wave-7](../scripts/run_pro5000_wave7.sh) 和 [Wave-8](../scripts/run_wave8_gate.py) 的生成命令，E5 的 202709 依据 [Wave-9](../scripts/run_wave9_orchestrator.py) 的生成命令。六个内嵌 ID 各异，不能仅凭摘要独立认证其生成历史。
- 新的受控实验应按数据生成种子固定训练、验证和测试切分，单独缓存 POD、A、B、f、C、Q、R、初始均值和协方差、归一化统计。比较前核对以上张量以及初态、噪声、掩码、外力、传感坐标、物理控制周期、目标代价和执行精度。改布局时按新坐标重新计算 C 及训练残差噪声统计，明确区分感知模型重校准与直接冻结迁移。除指定干预外任何不匹配都应阻止配对。
- E4 的物理与潜变量事件缺少单轨标记。若种子 s 有已测边际比例 pₛ、lₛ、uₛ，分别代表物理、潜变量和非有限收益，则并集下界为 max(pₛ,lₛ,uₛ)，上界为 min(1,pₛ+lₛ+uₛ)，最后跨种子平均。未知类别不补零。非有限率的交叉区间由原始下标直接计算。原始短时末端异常率与长时全程异常率分别记录。

## 归档覆盖范围

{inventory}

表中条目均按存储位置计数，包含相同运行的中间检查点、重复固定基线和跨表重复。它们没有独立样本含义。最后一列包括开环诊断、能谱、均值及其他标量，不能直接解释成失败轨迹数。完整的非有限收益下标位于 inventory.invalid_gain_vectors。

读取全部 JSON 时按相对路径字典序，对各文件先标准化为 LF，计算相对路径字节、零字节和内容 SHA-256 二进制摘要的串接哈希。结果为 `{inv['sha256_lf']}`。审计过程未写入任何原始记录。

## 复算

在仓库根目录运行以下命令，仅需 Python 与 NumPy。

```sh
python scripts/audit_wave9_corrected.py
python -m unittest tests.test_wave10_statistics
```

默认只在 results 下生成 wave9_corrected_analysis_report.md、wave9_statistical_audit.json 和 wave9_protocol_audit.md。可用 --out-dir 指定其他目录进行独立复核。脚本对披露版本的目录清单、记录数量、训练种子、形状、重复键、原始代价与收益一致性及有记录的 J₀ 配对进行校验，发现冲突即终止。
"""


def compact_json(q):
    """Keep one self-contained observation per line in large arrays."""
    def rounded(x):
        if isinstance(x, float):
            return float(f"{x:.11g}")
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        return x

    def encode(x):
        return json.dumps(rounded(x), ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    fields = []
    for k, v in q.items():
        if isinstance(v, list) and v:
            value = "[\n    " + ",\n    ".join(encode(row) for row in v) + "\n  ]"
        elif k == "inventory":
            value = json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False).replace("\n", "\n  ")
        else:
            value = encode(v)
        fields.append(f"  {json.dumps(k)}: {value}")
    return "{\n" + ",\n".join(fields) + "\n}\n"


def render(q, destination):
    require(q["B"] == DEFAULT_B and q["seed"] == DEFAULT_SEED, "Use the registered bootstrap settings")
    contents = {
        "wave9_corrected_analysis_report.md": main_report(q),
        "wave9_protocol_audit.md": protocol_report(q),
        "wave9_statistical_audit.json": compact_json(q),
    }
    destination.mkdir(parents=True, exist_ok=True)
    for name, body in contents.items():
        path = destination / name
        path.write_bytes(body.encode("utf-8"))
        print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    results = ROOT / "results"
    archive = results / "wave9_archive"
    require(not args.out_dir.resolve().is_relative_to(archive.resolve()), "Keep the original archive read-only")
    render(audit(archive, results / "wave9_summary_stats.json"), args.out_dir)


if __name__ == "__main__":
    main()
