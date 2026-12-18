#!/usr/bin/env python3
"""Reconcile Wave-10 common-state decision shards and form paired mechanism contrasts.

Use a directory of successful jobs or a directory of copied decision.json.gz
files. No torch models, solver calls, held-out datasets or network are required.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pde_wm.wave10.decision import BUDGETS, METHODS, PROTOCOL, _roles, _windows, recipes
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _estimates, _tail

MAIN = ("early", "middle", "late", "blackout")
PHASES = MAIN + ("paired_clean",)
POINTS = ("rel_l2", "control_error", "matched_random_error", "rollout_l2", "final_l2",
          "cost_mae", "relcost_mae", "dm_mse", "df_mse", "twice_cross", "relcost_mse",
          "excess_over_projection", "spearman", "kendall", "top1", "hit5", "recall5", "regret",
          "regret_pct_zero", "regret_pct_best", "first_gain", "selection_gain", "saturation",
          "local_spearman", "local_regret_pct_zero", "random_spearman", "random_regret_pct_zero",
          "cos_zero", "first_cos_zero", "cos_random", "cos_common_ph", "cos_own",
          "first_cos_own", "own_gain", "own_true", "own_pred", "own_saturation",
          "min_ties", "true_bad", "pred_bad", "chosen_cost", "worst_tie_regret", "cost_bias",
          "latent_l2", "gradient_error_zero", "gradient_error_random", "gradient_error_common_ph",
          "first_cos_random", "first_cos_common_ph")
GROUP = ("protocol", "env", "ds", "schedule", "reference", "cohort", "span", "length",
         "iterations", "random_count", "local_count")
TRAJECTORY = ("state_hash", "forcing_hash", "mask_hash", "obs_hash", "action_hash", "pool_hash")
INFER = ("rel_l2", "control_error", "rollout_l2", "relcost_mae", "excess_over_projection",
         "spearman", "regret_pct_zero", "local_regret_pct_zero", "random_regret_pct_zero",
         "cos_zero", "selection_gain", "own_gain", "chosen_cost", "matched_random_error")
PAIRS = (
    ("ph/fixed", "ph/adaptive"),
    ("ph/fixed0", "ph/adaptive"),
    ("ph/adaptive0", "ph/adaptive"),
    ("ph/mix0.5", "ph/adaptive"),
    ("ph/projection", "ph/adaptive"),
    ("linear/fixed", "linear/adaptive"),
    ("free/fixed", "free/adaptive"),
    ("gru/fixed", "gru/adaptive"),
    ("ph/adaptive", "linear/adaptive"),
    ("ph/adaptive", "free/adaptive"),
    ("ph/adaptive", "gru/adaptive"),
)


def _invalid(token):
    raise ValueError(f"Nonstandard JSON number {token}")


def _read(path):
    with gzip.open(path, "rb") as stream:
        return json.load(stream, parse_constant=_invalid)


def _files(root):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*decision*.json.gz")):
        if p.parent.name.startswith("attempt_") and (p.parent.parent/"status.json").is_file():
            status = json.loads((p.parent.parent/"status.json").read_text(encoding="utf-8"))
            if status["status"] != "complete" or Path(status["artifact_path"]).name != p.parent.name:
                continue
        yield p


def _key(meta):
    config = meta["configuration"]
    return tuple(config[k] for k in GROUP)


def _finite_mean(x):
    a = np.asarray(x, dtype=float)
    return float(a.mean()) if a.size and np.isfinite(a).all() else None


def _rounded(x, *, full=False):
    if isinstance(x, np.ndarray):
        return _rounded(x.tolist(), full=full)
    if isinstance(x, dict):
        return {str(k): _rounded(v, full=full) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_rounded(t, full=full) for t in x]
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(x):
            return None
        return float(x) if full else float(f"{x:.9g}")
    if isinstance(x, np.integer):
        return int(x)
    return x


def _validate(data):
    meta, rows = data["meta"], data["records"]
    cfg = meta["configuration"]
    n, lo, iters = cfg["n"], cfg["offset"], cfg["iterations"]
    if cfg["protocol"] != PROTOCOL or cfg["cohort"] not in {"val", "dev", "short"}:
        raise ValueError("Unsupported data or protocol")
    if meta["trajectory_ids"] != list(range(lo, lo+n)) or n <= 0:
        raise ValueError("Trajectory labels do not match the requested slice")
    if set(rows) != set(PHASES) or set(meta["checkpoint_ids"]) != set(METHODS):
        raise ValueError("Missing regime or model")
    expected_roles = {a+"/"+b for a, b in _roles()} | {m+"/projection" for m in METHODS}
    times, _ = _windows(cfg["span"], cfg["length"])
    for phase in PHASES:
        x = rows[phase]
        if x["t"] != times[phase] or set(x["scores"]) != expected_roles:
            raise ValueError(f"Wrong time or methods in {phase}")
        if set(x["predicted_cost"]) != expected_roles or set(x["path_data"]) != set(METHODS):
            raise ValueError("Incomplete predictions or path records")
        labels = x["labels"]
        if labels[0] != "zero" or len(labels) != len(set(labels)):
            raise ValueError("Ambiguous candidate identity")
        expected = ["zero"]+[f"random_{i}" for i in range(cfg["random_count"])]
        expected += [f"path_{m}_{k}" for m in METHODS for k in sorted({*BUDGETS, iters}) if k <= iters]
        expected += [f"individual_{m}/{mode}" for m in METHODS for mode in ("adaptive", "fixed")]
        expected += [f"local_{METHODS[j % len(METHODS)]}_{j}_{sign}" for j in range(cfg["local_count"]//2)
                     for sign in (-1, 1)]
        if labels != expected:
            raise ValueError("Candidate sources do not match recipe")
        actual = np.asarray(x["true_cost"], dtype=float)
        if actual.shape != (n, len(labels)):
            raise ValueError("Ragged solver outcomes")
        for m in METHODS:
            path = x["path_data"][m]
            if np.shape(path["path"]["true"]) != (n, iters+1):
                raise ValueError("Missing intermediate optimizer point")
            if set(map(int, path["independent"])) != {k for k in (*BUDGETS, iters) if k <= iters}:
                raise ValueError("Incomplete independent budgets")
            current = path["path"]
            if any(np.shape(current[k]) != (n, iters+1) for k in
                   ("pred", "gap", "optimism_relative", "action_norm", "gradient_norm", "saturation")):
                raise ValueError("Ragged time series")
            if len(current["batch_ms"]) != iters+1 or np.any(np.diff(current["batch_ms"]) < 0.):
                raise ValueError("Inconsistent optimizer timestamps")
            np.testing.assert_allclose(np.asarray(current["true"], float)[:, 0], actual[:, 0],
                                       atol=2e-6, rtol=2e-5, equal_nan=True)
            for field in ("pred", "true", "gradient_norm", "action_norm"):
                np.testing.assert_allclose(np.asarray(current[field], float)[:, -1],
                                           np.asarray(path["independent"][str(iters)][field], float),
                                           atol=2e-6, rtol=2e-5, equal_nan=True)
        for role, score in x["scores"].items():
            if any(len(v) != n for v in score.values()):
                raise ValueError(f"Trajectory length mismatch in {role}")
            pred = np.asarray(x["predicted_cost"][role], dtype=float)
            if pred.shape != actual.shape:
                raise ValueError("Selection pool mismatch")
            ok = np.isfinite(actual).all(1) & np.isfinite(pred).all(1)
            regret = np.asarray(score["regret"], dtype=float)
            if not np.array_equal(ok, np.isfinite(regret)):
                raise ValueError("Invalid candidate omitted or finite selection lost")
            if ok.any():
                selected = pred[ok] == pred[ok].min(1)[:, None]
                check = ((actual[ok] - actual[ok].min(1)[:, None])*selected).sum(1)/selected.sum(1)
                np.testing.assert_allclose(regret[ok], check, rtol=1e-10, atol=1e-10)
                excess = np.asarray(score["excess_over_projection"], float)
                total = np.asarray(score["relcost_mse"], float)
                model = np.asarray(score["dm_mse"], float)
                np.testing.assert_allclose((model+excess)[ok], total[ok], atol=1e-9, rtol=1e-8)
    for key in ("state_hash", "forcing_hash", "action_hash", "pool_hash", "true_cost", "t", "labels"):
        if rows["blackout"][key] != rows["paired_clean"][key]:
            raise ValueError(f"Blackout paired state mismatch in {key}")
    if rows["blackout"]["mask_hash"] == rows["paired_clean"]["mask_hash"]:
        raise ValueError("Blackout did not change the mask")


def _headers(input_root, subset):
    found = defaultdict(dict)
    for path in _files(input_root):
        status_path = path.parent.parent/"status.json"
        if path.parent.name.startswith("attempt_") and status_path.is_file():
            meta = json.loads(status_path.read_text(encoding="utf-8"))
        else:
            meta = _read(path)["meta"]
        c = meta["configuration"]
        if subset in {"pilot", "dev"} and (c["span"] != 100 or c["reference"] != "zero"):
            continue
        if subset == "pilot" and (c["ds"] != 42 or c["seed"] != 101 or c["offset"] >= 16):
            continue
        if subset == "long" and c["span"] != 500:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        shards = found[_key(meta)]
        shard = (c["seed"], c["offset"])
        if shard in shards and shards[shard][1] != digest:
            raise ValueError(f"Conflicting copies for {shard} {_key(meta)}")
        shards[shard] = path, digest
    if not found:
        raise ValueError(f"No decision records in {input_root} for subset {subset}")
    if subset == "registered":
        want = defaultdict(set)
        for phase in ("decision_dev", "decision_long", "decision_dmdc"):
            datasets = [42, 202709] if phase == "decision_dev" else [42]
            for cfg in recipes(phase, ["ks", "jets", "turb"], datasets, [101, 102, 103]):
                key = tuple(cfg[k] for k in GROUP)
                want[key].add((cfg["seed"], cfg["offset"]))
        for group in set(want) | set(found):
            actual = set(found[group])
            if want[group] != actual:
                raise ValueError(f"Unbalanced panel {group}, missing {sorted(want[group]-actual)}, "
                                 f"extra {sorted(actual-want[group])}")
    return found


def _assemble(shards, subset):
    seeds = sorted({k[0] for k in shards})
    if subset == "dev" and seeds != [101, 102, 103]:
        raise ValueError("The development panel requires three registered training seeds")
    if subset in {"pilot", "long"} and seeds != [101]:
        raise ValueError("The pilot and long-window diagnostics use the first training bundle")
    by_seed = []
    registrations, memberships = {}, []
    duration_samples, identity_errors, replay_errors = set(), [], []
    expected_n = {"pilot": 16, "dev": 64, "long": 16}.get(subset)
    anchor_digest = None
    reference = None
    sources = set()
    for seed in seeds:
        blocks, next_id, model_ids = [], 0, None
        for _, offset in sorted(k for k in shards if k[0] == seed):
            path, digest = shards[(seed, offset)]
            data = _read(path)
            _validate(data)
            meta, rows = data["meta"], data["records"]
            status_path = path.parent.parent/"status.json"
            origin = {}
            if path.parent.name.startswith("attempt_") and status_path.is_file():
                status = json.loads(status_path.read_text(encoding="utf-8"))
                matched = status["configuration"]
                if matched["kind"] != "decision" or any(matched[k] != v for k, v in meta["configuration"].items()):
                    raise ValueError(f"Status and payload disagree for {path}")
                origin = {k: status[k] for k in ("experiment_id", "git_commit", "source_sha256", "node",
                                                  "runtime", "artifact_path")}
                sources.add(status["source_sha256"])
            if offset != next_id:
                raise ValueError(f"Overlapping or absent shard at {next_id} for seed {seed}")
            n = len(meta["trajectory_ids"])
            next_id += n
            if model_ids is None:
                model_ids = meta["checkpoint_ids"]
            if model_ids != meta["checkpoint_ids"]:
                raise ValueError("A checkpoint changed within a seed")
            design = {k: meta[k] for k in ("evaluation_seed", "pair_id", "input_id", "anchor_id",
                                           "control_hash", "rotation_hash", "dmdc_id", "trajectory_ids")}
            design["linear_id"] = meta["checkpoint_ids"]["linear"]
            fixed = {k: v for k, v in design.items() if k not in {"pair_id", "trajectory_ids"}}
            if reference is None:
                reference = fixed
            if fixed != reference:
                raise ValueError("Evaluation inputs or invariant models changed across shards")
            design["states"] = {label: {k: x[k] for k in (*TRAJECTORY[:-1], "labels")} for label, x in rows.items()}
            if design != registrations.setdefault(offset, design):
                raise ValueError(f"Unpaired physical histories, masks, checkpoint or labels at offset {offset}")
            if anchor_digest is None:
                anchor_digest = meta["anchor_id"]
            if meta["anchor_id"] != anchor_digest:
                raise ValueError("Anchor changed across shards")
            duration_samples.add(n)
            for x in rows.values():
                replay_errors.extend(x["gradient_replay_max_abs"])
                for role, vals in x["scores"].items():
                    if role.startswith("linear/"):
                        identity_errors.extend(vals["linear_identity_max_abs"])
            memberships.append(dict(seed=seed, offset=offset, n=n, sha256=digest, checkpoint_ids=model_ids,
                                    **origin,
                                    pair_id=meta["pair_id"],
                                    state_hashes=[x["state_hash"] for x in rows.values()],
                                    pool_hashes=[x["pool_hash"] for x in rows.values()]))
            blocks.append(rows)
        if expected_n is not None and next_id != expected_n:
            raise ValueError(f"Expected {expected_n} trajectories but found {next_id}")
        expected_n = next_id
        by_seed.append(blocks)
    if len(duration_samples) != 1:
        raise ValueError("Unmatched batch latency measurements")
    def check(values):
        v = np.asarray(values, dtype=float)
        return dict(max_abs=float(v.max()) if np.isfinite(v).all() else None,
                    n_undefined=int((~np.isfinite(v)).sum()))
    audit = dict(train_labels=seeds, trajectories_per_seed=expected_n, latency_batch=duration_samples.pop(),
                 anchor_id=anchor_digest, solver_gradient_replay_check=check(replay_errors),
                 linear_formula_check=check(identity_errors), shards=memberships, source_hashes=sorted(sources),
                 fixed_inputs=reference, checkpoints_per_model={
                     m: len({block["checkpoint_ids"][m] for block in memberships}) for m in METHODS})
    return by_seed, audit


def _scores(blocks, section, who, fields):
    """Produce arrays [training, trajectory, state phase]."""
    result = {}
    for field in fields:
        panels = []
        for segments in blocks:
            pieces = []
            for rows in segments:
                values = []
                for phase in PHASES:
                    row = rows[phase][section][who]
                    n = len(rows[phase]["true_cost"])
                    values.append(np.asarray(row.get(field, [None]*n), float))
                pieces.append(np.stack(values, -1))
            panels.append(np.concatenate(pieces))
        result[field] = np.stack(panels)
    return result


def _bootstrap(deltas, B, tails=None):
    """Cross training labels, nest trajectories in datasets and retain each phase average."""
    shape = next(iter(deltas.values())).shape
    if len(shape) not in (2, 3) or any(v.shape != shape for v in deltas.values()):
        raise ValueError("Expected strictly paired [dataset,] training x trajectory arrays")
    arrays = {k: v[None] if len(shape) == 2 else v for k, v in deltas.items()}
    design = next(iter(arrays.values())).shape
    fixed = {}
    # A fixed Linear fit gives one trajectory vector per dataset. Shared-pool
    # rankings can still vary when another model submits a different proposal.
    static = {"linear/adaptive own_gain", "linear/adaptive blackout-clean rel_l2"}
    static.update("linear/fixed vs linear/adaptive "+field for field in
                  ("rel_l2", "control_error", "matched_random_error", "cos_zero", "own_gain",
                   "random_regret_pct_zero"))
    for key in list(arrays):
        if key.startswith("linear ") or key in static:
            v = arrays.pop(key)
            if not np.allclose(v, v[:, :1], rtol=1e-5, atol=1e-7, equal_nan=True):
                raise ValueError("Shared Linear path changed across training labels at "+key)
            fixed[key] = v[:, :1]
    tail_arrays = []
    for key, v in (tails or {}).items():
        if v.shape != shape:
            raise ValueError("Unpaired tail array")
        tail_arrays.append((key+" ", -v[None] if len(shape) == 2 else -v))
    results = _estimates(arrays, design, B, DEFAULT_SEED, tails=tail_arrays)
    if fixed:
        sub = _estimates(fixed, (design[0], 1, design[2]), B, DEFAULT_SEED)
        results["fixed_design"] = sub.pop("design")
        results.update(sub)
    for k, v in {**arrays, **fixed}.items():
        results[k]["n_undefined"] = int((~np.isfinite(v)).sum())
    # _estimates uses lower tails for gains. Convert back to upper tails of regret.
    for prefix, v in tail_arrays:
        for suffix in ("worst10_pct", "cvar10_pct"):
            r = results[prefix+suffix]
            if r["estimate"] is not None:
                r["estimate"] = -r["estimate"]
            if r["ci95"] is not None:
                r["ci95"] = [-x for x in r["ci95"][::-1]]
            r["n_undefined"] = int((~np.isfinite(v)).sum())
    return results


def _phase_mean(a):
    return a[:, :, :4].mean(2)


def _tails(values):
    if not np.isfinite(values).all():
        return {"worst10": None, "cvar10": None}
    worst, cvar = _tail(-values)
    return {"worst10": float(-worst.mean()), "cvar10": float(-cvar.mean())}


def _array_path(blocks, method, field, independent):
    """Training, trajectory, phase, optimizer iteration. Batch wall times repeat within shard."""
    by_seed = []
    for segments in blocks:
        pieces = []
        for rows in segments:
            phases = []
            for phase in MAIN:
                data = rows[phase]["path_data"][method]
                n = len(rows[phase]["true_cost"])
                if independent:
                    values = np.array([data["independent"][str(j)][field]
                                       for j in sorted(map(int, data["independent"]))], dtype=float).T
                else:
                    values = np.array(data["path"][field], dtype=float)
                if field == "batch_ms":
                    values = np.broadcast_to(values, (n, len(values)))
                phases.append(values)
            pieces.append(np.stack(phases, axis=1))
        by_seed.append(np.concatenate(pieces, axis=0))
    return np.stack(by_seed, axis=0)


def _path_extrema(series, seeds):
    """Expose finite outliers alongside counts of nonfinite values, without censoring the means."""
    audit = {}
    for field in ("pred", "true", "gradient_norm"):
        v = series[field]
        good = np.isfinite(v)
        entry = {"n_finite": int(good.sum()), "n_total": int(v.size)}
        if good.any():
            s, t, p, j = np.unravel_index(np.where(good, v, -np.inf).argmax(), v.shape)
            entry.update(max_finite=v[s, t, p, j], bundle_seed=seeds[s], trajectory=t, phase=MAIN[p],
                         update=j, predicted=series["pred"][s, t, p, j], truth=series["true"][s, t, p, j])
        audit[field] = entry
    return audit


def _candidate_source(label):
    if label == "zero" or label.startswith("random_"):
        return "random"
    for method in METHODS:
        if label.startswith((f"path_{method}_", f"individual_{method}/", f"local_{method}_")):
            return method
    raise ValueError("Unknown plan origin "+label)


def _cost_array(blocks, role=None):
    def rows(block):
        return np.stack([np.asarray(block[p]["true_cost"] if role is None else
                                    block[p]["predicted_cost"][role], dtype=float) for p in MAIN], axis=1)
    return np.stack([np.concatenate([rows(b) for b in segments]) for segments in blocks])


def _restricted(pred, truth, oracle):
    """Score an identical, fixed candidate subset at *every* state, even when a model fails."""
    valid = np.isfinite(pred).all(-1) & np.isfinite(truth).all(-1)
    ties = pred == pred.min(-1, keepdims=True)
    chosen = (truth*ties).sum(-1)/np.maximum(ties.sum(-1), 1)
    best, zero = truth.min(-1), truth[..., 0]
    denom = np.where(zero > 0., zero, np.nan)
    dm = (oracle-oracle[..., :1])-(truth-truth[..., :1])
    df = (pred-pred[..., :1])-(oracle-oracle[..., :1])
    top = ties & (truth == best[..., None])
    score = dict(regret_pct_zero=100.*(chosen-best)/denom,
                 selection_gain=100.*(zero-chosen)/denom,
                 top1=top.sum(-1)/np.maximum(ties.sum(-1), 1),
                 dm_mse=(dm**2).mean(-1), df_mse=(df**2).mean(-1),
                 twice_cross=2.*(dm*df).mean(-1),
                 excess_over_projection=(df**2 + 2.*df*dm).mean(-1),
                 relcost_mae=np.abs(dm+df).mean(-1))
    # Do not treat a missing predicted cost as an ineligible action.
    return {k: np.where(valid, v, np.nan) for k, v in score.items()}


def _sensitivity(blocks, seeds, deltas, tails):
    """Post hoc leave-one-proposer-out sensitivity. Never delete rows or selected invalid plans."""
    reference = blocks[0][0]["early"]["labels"]
    if any(b[p]["labels"] != reference for group in blocks for b in group for p in PHASES):
        raise ValueError("Candidate membership or order changed across groups")
    sources = np.array([_candidate_source(label) for label in reference])
    truth = _cost_array(blocks)
    predictions = {role: _cost_array(blocks, role) for role in blocks[0][0]["early"]["scores"]}
    bad = ~np.isfinite(truth)
    bad_pred = {key: ~np.isfinite(pred[..., 0]) for key, pred in predictions.items()}
    missing = {key: ((~np.isfinite(pred)) & ~bad).sum(-1) for key, pred in predictions.items()}
    episodes = []
    failures = bad.any(-1) | np.stack(list(bad_pred.values())).any(0) | np.stack(list(missing.values())).any(0)
    for s, t, p in np.argwhere(failures):
        failed = np.flatnonzero(bad[s, t, p])
        episodes.append(dict(bundle_seed=seeds[s], trajectory=int(t), phase=MAIN[p],
                             invalid_true_indices=failed.tolist(),
                             missing_predictions_on_finite_truth={k: int(v[s,t,p]) for k,v in missing.items()
                                                                  if v[s,t,p]},
                             invalid_pred_at_zero=[role for role, no in bad_pred.items() if no[s, t, p]]))
    counts = {key: int(bad[..., sources == key].any(-1).sum()) for key in ("random", *METHODS)}
    report = dict(labels=reference, state_rows=int(np.prod(truth.shape[:-1])),
                  invalid_true_rows=int(bad.any(-1).sum()), invalid_zero_rows=int(bad[..., 0].sum()),
                  invalid_true_by_origin=counts, failures=episodes,
                  invalid_pred_at_zero={role: int(no.sum()) for role, no in bad_pred.items()},
                  omit_proposals={})
    for removed in METHODS:
        mask = sources != removed
        actual = truth[..., mask]
        stats, arrays = {}, {}
        for role, pred in predictions.items():
            oracle = predictions[role.split("/")[0]+"/projection"]
            rows = _restricted(pred[..., mask], actual, oracle[..., mask])
            means = {k: v.mean(-1) for k, v in rows.items()}
            pooled = {k: _finite_mean(v) for k, v in means.items()}
            pooled.update(_tails(means["regret_pct_zero"]))
            pooled["n_undefined"] = int((~np.isfinite(means["regret_pct_zero"])).sum())
            stats[role] = pooled
            arrays[role] = means
        coverage = 100.*(actual[..., 0]-actual.min(-1))/np.where(actual[..., 0] > 0., actual[..., 0], np.nan)
        report["omit_proposals"][removed] = dict(candidates=int(mask.sum()),
                                                 coverage_gain=_finite_mean(coverage), methods=stats)
        prefix = f"omit {removed} proposals "
        for role in ("ph/fixed", "ph/adaptive"):
            for field in ("regret_pct_zero", "excess_over_projection"):
                deltas[prefix+role+" "+field] = arrays[role][field]
            tails[prefix+role+" regret"] = arrays[role]["regret_pct_zero"]
        for a, b in PAIRS:
            diff = arrays[a]["regret_pct_zero"]-arrays[b]["regret_pct_zero"]
            deltas[f"{prefix}{a} vs {b} regret_pct_zero"] = diff
        diff = arrays["ph/fixed"]["regret_pct_zero"]-arrays["ph/adaptive"]["regret_pct_zero"]
        for name, value in (("win_rate", diff < 0), ("tie_rate", diff == 0)):
            deltas[prefix+"ph/fixed vs ph/adaptive "+name] = np.where(np.isfinite(diff), value, np.nan)
    return report


def _panel(group_key, shards, subset, B):
    cfg = dict(zip(GROUP, group_key))
    if subset == "registered":
        subset = "dev" if cfg["span"] == 100 else "long"
    blocks, audit = _assemble(shards, subset)
    method_table, optimizer_table, deltas, tails = {}, {}, {}, {}
    values, seed_rows, raw_pairs = {}, [], {}
    seeds = audit["train_labels"]
    for role in sorted(blocks[0][0]["early"]["scores"]):
        scores = _scores(blocks, "scores", role, POINTS)
        values[role] = scores
        gain = scores["selection_gain"]
        scores["negative_selection"] = np.where(np.isfinite(gain), gain < 0., np.nan)
        scores["adverse_selection"] = (gain < 0.) | (~np.isfinite(gain))
        scores["nonfinite_selection"] = ~np.isfinite(gain)
        mean = {name: _phase_mean(arr) for name, arr in scores.items()}
        table = {phase: {k: _finite_mean(v[:, :, j]) for k, v in scores.items()}
                 for j, phase in enumerate(PHASES)}
        table["pooled"] = {name: _finite_mean(x) for name, x in mean.items()}
        table["pooled"].update(_tails(mean["regret_pct_zero"]))
        table["undefined"] = {name: int((~np.isfinite(x[:, :, :4])).sum()) for name, x in scores.items()
                              if not np.isfinite(x[:, :, :4]).all()}
        conditional = {}
        for key in ("regret_pct_zero", "cos_zero", "selection_gain", "own_gain"):
            valid = np.isfinite(mean[key])
            if valid.any() and not valid.all():
                conditional[key] = dict(n_finite=int(valid.sum()), n_total=valid.size,
                                        finite_only_mean=float(mean[key][valid].mean()))
        if conditional:
            table["conditional_on_complete_trajectories"] = conditional
        method_table[role] = table
        for i, seed in enumerate(seeds):
            row = dict(**cfg, bundle_seed=seed, role=role, shared_linear=role.startswith("linear/"),
                       n=audit["trajectories_per_seed"],
                       **{k: _finite_mean(x[i]) for k, x in mean.items()})
            row.update(_tails(mean["regret_pct_zero"][i]))
            seed_rows.append(row)
        if role in ("ph/adaptive", "ph/fixed", "linear/adaptive", "free/adaptive", "gru/adaptive"):
            raw_pairs[role] = {k: mean[k] for k in INFER}
            tails[role+" regret"] = mean["regret_pct_zero"]
            for field in ("excess_over_projection", "regret_pct_zero", "negative_selection",
                          "adverse_selection", "nonfinite_selection", "selection_gain", "own_gain"):
                deltas[role+" "+field] = mean[field]
            for field in ("regret_pct_zero", "rel_l2"):
                deltas[role+" blackout-clean "+field] = scores[field][:, :, 3]-scores[field][:, :, 4]
    for a, b in PAIRS:
        for field in INFER:
            if field == "own_gain" and not a.endswith(("/adaptive", "/fixed")):
                continue
            deltas[f"{a} vs {b} {field}"] = _phase_mean(values[a][field]-values[b][field])
        # A win is decided after averaging the matched phases within one trajectory.
        delta = deltas[f"{a} vs {b} regret_pct_zero"]
        for tag, indicator in (("win_rate", delta < 0.), ("tie_rate", delta == 0.)):
            deltas[f"{a} vs {b} {tag}"] = np.where(np.isfinite(delta), indicator, np.nan)
    # Direction of reconstruction regret reversals on identical state/action pools.
    lf = values["ph/fixed"]["rel_l2"]-values["ph/adaptive"]["rel_l2"]
    rf = values["ph/fixed"]["regret_pct_zero"]-values["ph/adaptive"]["regret_pct_zero"]
    ok = np.isfinite(lf) & np.isfinite(rf)
    deltas["ph fixed worse reconstruction and lower regret"] = _phase_mean(
        np.where(ok, (lf > 0.) & (rf < 0.), np.nan))
    for field in ("random_regret_pct_zero", "local_regret_pct_zero"):
        delta = values["ph/fixed"][field]-values["ph/adaptive"][field]
        ok = np.isfinite(lf) & np.isfinite(delta)
        deltas["ph fixed worse reconstruction and lower "+field] = _phase_mean(
            np.where(ok, (lf > 0.) & (delta < 0.), np.nan))
    deltas["ph fixed vs adaptive mask interaction regret_pct_zero"] = rf[:, :, 3]-rf[:, :, 4]
    for other in ("linear", "free", "gru"):
        diff = values[other+"/fixed"]["regret_pct_zero"]-values[other+"/adaptive"]["regret_pct_zero"]
        deltas[f"ph vs {other} fixed effect on regret_pct_zero"] = _phase_mean(rf-diff)
    for phase, j in zip(PHASES, range(len(PHASES))):
        deltas[f"ph/fixed vs ph/adaptive {phase} regret_pct_zero"] = rf[:, :, j]
        deltas[f"ph/fixed vs ph/adaptive {phase} rel_l2"] = lf[:, :, j]
    for method in METHODS:
        rec = {}
        path_scores = _scores(blocks, "path_scores", method, blocks[0][0]["early"]["path_scores"][method])
        runs = path_scores["longest_run"]
        for minimum in (1, 3, 5):
            path_scores[f"run_ge_{minimum}"] = np.where(np.isfinite(runs), runs >= minimum, np.nan)
        rec["path_scores"] = {k: _finite_mean(_phase_mean(v)) for k, v in path_scores.items()}
        n_declines = rec["path_scores"]["n_declines"]
        n_flips = rec["path_scores"]["n_flips"]
        rec["conditional_flip_rate"] = n_flips/n_declines if n_declines and n_flips is not None else None
        rec["by_phase"] = {phase: {k: _finite_mean(v[:, :, j]) for k, v in path_scores.items()}
                           for j, phase in enumerate(PHASES)}
        for name in ("flip_rate", "flip_from_1", "flip_from_20", "run_ge_3", "run_ge_5"):
            if name in path_scores:
                deltas[f"{method} {name}"] = _phase_mean(path_scores[name])
        for independent in (False, True):
            prefix = "independent" if independent else "path"
            series = {k: _array_path(blocks, method, k, independent)
                      for k in ("pred", "true", "gap", "action_norm", "first_action_norm",
                                "gradient_norm", "batch_ms", "saturation")}
            if not independent:
                series["optimism_relative"] = _array_path(blocks, method, "optimism_relative", False)
                rec["path_extrema"] = _path_extrema(series, seeds)
                # Plot the same trajectories and draw coupled pointwise intervals at every step.
                if cfg["span"] == 100 and cfg["reference"] == "zero":
                    for j in range(1, cfg["iterations"]+1):
                        for field in ("pred", "true"):
                            v = series[field]
                            deltas[f"{method} curve {j} {field}"] = (v[..., j]-v[..., 1]).mean(-1)
            time = series["batch_ms"]
            rec[prefix+"_batch_clock"] = dict(p50_ms=float(np.median(time[..., -1])),
                                               p95_ms=float(np.percentile(time[..., -1], 95)))
            steps = sorted(map(int, blocks[0][0]["early"]["path_data"][method]["independent"])) if independent \
                else list(range(cfg["iterations"]+1))
            rec[prefix] = {j: {k: _finite_mean(v[:, :, :, i]) for k, v in series.items()}
                           for i, j in enumerate(steps)}
            for start in (1, 5, 20):
                if start not in steps or steps[-1] <= start:
                    continue
                for field in ("pred", "true"):
                    end = series[field][:, :, :, -1]
                    initial = series[field][:, :, :, steps.index(start)]
                    label = f"{method} {prefix} {steps[-1]}-{start} {field}"
                    deltas[label] = (end-initial).mean(-1)
        optimizer_table[method] = rec
    for other in ("linear", "free", "gru"):
        deltas[f"ph vs {other} adjacent flip_rate"] = deltas["ph flip_rate"] - deltas[other+" flip_rate"]
    sensitivity = _sensitivity(blocks, seeds, deltas, tails)
    inference = _bootstrap(deltas, B, tails)
    summary = dict(configuration=cfg, audit=audit, methods=method_table, optimization=optimizer_table,
                   pool=sensitivity, contrasts=inference)
    return summary, seed_rows, dict(configuration=cfg, train_labels=seeds, means=raw_pairs,
                                    trajectory_ids=list(range(audit["trajectories_per_seed"])), contrasts=deltas,
                                    tails=tails)


def _crossed(summaries, raw, B):
    """Cross training seeds across data seeds, keeping matching trajectories nested within data seed."""
    grouped = defaultdict(list)
    for report, panel in zip(summaries, raw):
        c = panel["configuration"]
        if c != report["configuration"]:
            raise ValueError("Cross-dataset summary order mismatch")
        grouped[tuple(c[k] for k in GROUP if k != "ds")].append((report, panel))
    result = []
    for _, items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        first = items[0][1]
        datasets = [x["configuration"]["ds"] for _, x in items]
        if len(set(datasets)) != len(items):
            raise ValueError("A dataset was reused in a pooled summary")
        for key in ("input_id", "evaluation_seed"):
            if len({rep["audit"]["fixed_inputs"][key] for rep, _ in items}) != len(items):
                raise ValueError("Dataset banks appear to share "+key)
        for _, p in items:
            if p["train_labels"] != first["train_labels"] or p["trajectory_ids"] != first["trajectory_ids"]:
                raise ValueError("Cross-dataset panels require the same training labels and trajectory counts")
        def stacked(label):
            names = first[label]
            if any(p[label].keys() != names.keys() for _, p in items):
                raise ValueError("The cross-dataset estimands do not match")
            return {key: np.stack([p[label][key] for _, p in items], axis=0) for key in names}
        contrasts = _bootstrap(stacked("contrasts"), B, stacked("tails"))
        result.append(dict(configuration={**first["configuration"], "ds": datasets},
                           train_labels=first["train_labels"], contrasts=contrasts))
    return result


def _number(v):
    return "—" if v is None or not np.isfinite(v) else f"{v:.4g}"


def _interval(summary):
    point = _number(summary["estimate"])
    ci = summary["ci95"]
    return point if ci is None else f"{point} [{_number(ci[0])}, {_number(ci[1])}]"


def _markdown(summaries, B, crossed=(), figure=False):
    lines = [
        "# Common-state decision and optimizer results",
        "",
        "These are development diagnostics. Closed-loop gains are evaluated separately. The four equally "
        "weighted phases are early, middle, late and blackout. The paired clean state is an additional "
        "mask-only comparison. Regret is the selected candidate's excess true cost over the best candidate, "
        "as a percentage of the same state's zero-plan cost. CVaR10 is the exact upper 10% mean of "
        "trajectory-averaged regret within each bundle. All other rates are fractions.",
        "",
        f"The pointwise 95% intervals use {B:,} crossed draws of model bundles and paired initial trajectories. "
        "Each bundle contains one learned checkpoint per family and one shared Linear checkpoint. Linear "
        "scores may still change when another family contributes different plans. A single bundle conditions "
        "on its training run. Undefined full-panel numbers are marked —. No testing correction is applied.",
        "",
        "A gradient cosine compares the same sequence at the same state and future forcing. The projection "
        "oracle has privileged initialization only. The optimism gap is true minus predicted plan cost. "
        "Same-path prefix and independently optimized budgets have different learning-rate schedules. "
        "Timing is per instrumented batch, in milliseconds.",
        "",
        "See [protocol](../../../docs/WAVE10_DECISION.md) for candidate membership, filtering, clocks, "
        "rank ties, masks and limitations.",
    ]
    if figure:
        lines += ["", "![Projected Adam path costs](optimizer_paths.svg)", ""]
    lines += ["", "## Candidate validity", "",
              "The denominator counts training labels × initial trajectories × four main phases. "
              "One invalid true cost invalidates the full-pool selection metric for that state. "
              "Counts by proposal source can overlap. The solver also receives any nonfinite plans, "
              "so an invalid true cost alone does not identify the initial failure mechanism.",
              "", "| System | Data | Span | History | States | Any invalid truth | Invalid zero | "
              "Zero + random | Linear | Free | GRU | pH |",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in summaries:
        c, p = item["configuration"], item["pool"]
        severity = [p["invalid_true_by_origin"][key] for key in ("random", *METHODS)]
        lines.append(f"| {c['env']} | {c['ds']} | {c['span']} | {c['reference']} | {p['state_rows']} | "
                     f"{p['invalid_true_rows']} | {p['invalid_zero_rows']} | " +
                     " | ".join(map(str, severity)) + " |")
    lines += ["", "## Finite cost extremes", "",
              "Maximum finite predicted six-step cost on each adaptive optimizer path, including "
              "step zero. All finite extremes remain in the reported means. Missing entries are counted "
              "separately. Trajectory numbers are zero-based.",
              "", "| System | Data | History | Span | Model | Maximum prediction | Truth at same point | "
              "Training label | Trajectory | Phase | Update | Undefined predictions |",
              "|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|"]
    for item in summaries:
        c = item["configuration"]
        for model in METHODS:
            a = item["optimization"][model]["path_extrema"]["pred"]
            row = [c["env"], c["ds"], c["reference"], c["span"], model, _number(a.get("max_finite")),
                   _number(a.get("truth")), a.get("bundle_seed", "—"), a.get("trajectory", "—"),
                   a.get("phase", "—"), a.get("update", "—"), a["n_total"]-a["n_finite"]]
            lines.append("| "+" | ".join(map(str, row))+" |")
    if crossed:
        lines += ["", "## Cross-dataset comparisons", "",
                  "Within each environment, datasets are resampled, training labels are crossed over "
                  "datasets, and initial trajectories are resampled within each sampled dataset. "
                  "Two development datasets and three training labels limit generalization. A win is a "
                  "smaller phase-averaged regret on a paired trajectory. Ties are reported separately.",
                  "", "| System | Paired difference or rate | Estimate [95% interval] | Undefined pairs |",
                  "|---|---|---:|---:|"]
        for group in crossed:
            cfg = group["configuration"]
            label = f"{cfg['env']} H{cfg['span']} {cfg['reference']} ({','.join(map(str,cfg['ds']))})"
            focus = ["ph/fixed vs ph/adaptive "+x for x in
                     ("rel_l2", "control_error", "matched_random_error", "regret_pct_zero", "win_rate",
                      "tie_rate", "own_gain", "cos_zero", "random_regret_pct_zero")]
            focus += ["ph/fixed regret cvar10_pct", "ph/adaptive regret cvar10_pct",
                      "ph fixed worse reconstruction and lower regret",
                      "ph/fixed excess_over_projection", "ph/adaptive excess_over_projection"]
            focus += [f"ph/adaptive vs {method}/adaptive regret_pct_zero" for method in ("linear", "free", "gru")]
            focus += [f"{method} path {cfg['iterations']}-1 {kind}" for method in METHODS
                      for kind in ("pred", "true")]
            focus += [f"{method} {kind}" for method in METHODS for kind in ("flip_rate", "flip_from_1")]
            for key in focus:
                if key in group["contrasts"]:
                    r = group["contrasts"][key]
                    lines.append(f"| {label} | {key} | {_interval(r)} | {r['n_undefined']} |")
        lines += ["", "### Post hoc sensitivity to proposal source", "",
                  "Repeat the comparison for four fixed subsets, removing one family's proposals at every "
                  "state. All estimators and trajectories remain in the evaluation. Each subset has 54 plans. "
                  "The columns compare pH estimators to the adaptive pH estimator on that exact subset. "
                  "Estimates are regret differences in percentage points. The final column is the number "
                  "of undefined fixed versus adaptive pairs.",
                  "", "| System | Omitted proposals | Fixed | Fixed initially | Adaptive initially | "
                  "Half mix | True projection | Undefined pairs |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for group in crossed:
            c, t = group["configuration"], group["contrasts"]
            for removed in METHODS:
                values = [t[f"omit {removed} proposals ph/{mode} vs ph/adaptive regret_pct_zero"]
                          for mode in ("fixed", "fixed0", "adaptive0", "mix0.5", "projection")]
                lines.append(f"| {c['env']} H{c['span']} | {removed} | " +
                             " | ".join(_interval(k) for k in values) + f" | {values[0]['n_undefined']} |")
    for row in summaries:
        c = row["configuration"]
        a = row["audit"]
        lines += [
            "",
            f"## {c['env']} · data {c['ds']} · {c['schedule']} · {c['reference']} · H{c['span']}",
            "",
            f"Training bundles × initial trajectories = {len(a['train_labels'])} × {a['trajectories_per_seed']}. "
            f"The wall-clock batch size is {a['latency_batch']}.",
            "",
            "| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | "
            "Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for role, tab in row["methods"].items():
            m = tab["pooled"]
            keys = ("rel_l2", "control_error", "rollout_l2", "spearman", "kendall", "top1", "hit5",
                    "regret_pct_zero", "local_regret_pct_zero", "cvar10", "cos_zero", "saturation")
            lines.append(f"| {role} | " + " | ".join(_number(m[k]) for k in keys) + " |")
        lines += ["", "### pH estimates by phase", "",
                  "| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | "
                  "Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for phase in PHASES:
            for mode in ("adaptive", "fixed", "projection"):
                values = row["methods"]["ph/"+mode][phase]
                columns = ("rel_l2", "control_error", "relcost_mae", "dm_mse", "df_mse", "twice_cross",
                           "regret_pct_zero", "random_regret_pct_zero", "own_gain")
                lines.append(f"| {phase} | {mode} | " + " | ".join(_number(values[x]) for x in columns)+" |")
        lines += ["", "### Paired differences", "",
                  "Every contrast is the first named estimator minus the second. Lower regret is preferable. "
                  "A negative excess MSE means that estimation offsets some projection-based prediction error.",
                  "", "| Estimand | Estimate [95% interval] | Undefined pairs |", "|---|---:|---:|"]
        contrasts = row["contrasts"]
        focus = ["ph/fixed vs ph/adaptive "+x for x in ("rel_l2", "control_error", "regret_pct_zero",
                                                       "relcost_mae", "local_regret_pct_zero", "cos_zero",
                                                       "selection_gain", "own_gain", "win_rate", "tie_rate",
                                                       "random_regret_pct_zero")]
        focus += [f"{role} vs ph/adaptive regret_pct_zero" for role in
                  ("ph/fixed0", "ph/adaptive0", "ph/mix0.5", "ph/projection")]
        focus += ["ph fixed worse reconstruction and lower regret", "ph/adaptive excess_over_projection",
                  "ph/fixed excess_over_projection", "ph/adaptive blackout-clean regret_pct_zero",
                  "ph/fixed blackout-clean regret_pct_zero"]
        focus += [f"ph/adaptive vs {method}/adaptive regret_pct_zero" for method in ("linear", "free", "gru")]
        for key in focus:
            result = contrasts[key]
            lines.append(f"| {key} | {_interval(result)} | {result['n_undefined']} |")
        lines += ["", "### Post hoc source sensitivity", "",
                  "Every row uses the same reduced plan set for all estimators. The coverage gain measures "
                  "the best true plan's improvement over zero. Both pH regrets use that best plan as reference.",
                  "", "| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | "
                  "Fixed minus adaptive [95%] | Undefined pairs |", "|---|---:|---:|---:|---:|---:|---:|"]
        for source, result in row["pool"]["omit_proposals"].items():
            delta = contrasts[f"omit {source} proposals ph/fixed vs ph/adaptive regret_pct_zero"]
            vals = [_number(result["methods"]["ph/"+x]["regret_pct_zero"]) for x in ("adaptive", "fixed")]
            lines.append(f"| {source} | {result['candidates']} | {_number(result['coverage_gain'])} | "
                         f"{vals[0]} | {vals[1]} | {_interval(delta)} | {delta['n_undefined']} |")
        lines += ["", "### Optimizer path", "",
                  "Flip means a predicted decrease and a true increase on the same plan transition, with a "
                  "scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide "
                  "by predicted decreases. The last two columns compare the final iterate to iteration 1.",
                  "", "| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | "
                  "Δ predicted [95%] | Δ true [95%] |", "|---|---:|---:|---:|---:|---:|---:|"]
        for method, record in row["optimization"].items():
            key = f"{method} path {c['iterations']}-1 "
            vals = [_number(record["path_scores"]["flip_rate"]), _number(record["conditional_flip_rate"]),
                    _number(record["path_scores"]["longest_run"]), _number(record["path_scores"]["run_ge_3"])]
            vals.extend(_interval(contrasts[key+x]) if key+x in contrasts else "—" for x in ("pred", "true"))
            lines.append(f"| {method} | " + " | ".join(vals) + " |")
        lines += ["", "### Independent optimization budgets", "",
                  "| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | "
                  "Saturation | Batch ms |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method, record in row["optimization"].items():
            for k, values in record["independent"].items():
                cols = ("pred", "true", "gap", "action_norm", "gradient_norm", "saturation", "batch_ms")
                lines.append(f"| {method} | {k} | " + " | ".join(_number(values[x]) for x in cols) + " |")
    return "\n".join(lines)+"\n"


def _plot(crossed, output, B, *, preview=False):
    """Compare like-for-like changes since update one. Do not connect unavailable estimates."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    panels = {row["configuration"]["env"]: row for row in crossed
              if row["configuration"]["span"] == 100 and row["configuration"]["reference"] == "zero"}
    if not panels:
        raise ValueError("The optimizer figure requires crossed H100 panels")
    names = [name for name in ("ks", "jets", "turb") if name in panels]
    display = {"ks": "KS", "jets": "Jets", "turb": "Turb", "linear": "Linear", "free": "Free",
               "gru": "GRU", "ph": "pH"}
    colors = {"pred": "#AD4D07", "true": "#006D79"}
    styles = {"pred": (0, (3, 2)), "true": "solid"}
    dark, secondary = "#152F44", "#415A6E"
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": dark,
                                "axes.unicode_minus": True, "svg.hashsalt": "wm-pde-decision"}):
        fig, axes = plt.subplots(4, len(names), figsize=(12.1, 9.2), squeeze=False,
                                 facecolor="white")
        fig.subplots_adjust(top=.814, left=.13, right=.985, bottom=.135, wspace=.235, hspace=.24)
        fig.text(.025, .953, "Does more planning reduce true cost?", size=21, weight="bold")
        fig.text(.025, .915, "Change in six-step cost since the first projected Adam update   ·   "
                 "H100 zero-control histories   ·   Lower is better", fontsize=11.5, color=secondary)
        handles = [Line2D([0], [0], color=colors[k], linestyle=styles[k], lw=2.1,
                          label=label) for k, label in (("true", "PDE solver"), ("pred", "Model"))]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.992, .989), frameon=False,
                   fontsize=10.5, ncol=2, handlelength=2.6, columnspacing=1.35)
        for col, name in enumerate(names):
            panel = panels[name]
            cfg, contrasts = panel["configuration"], panel["contrasts"]
            iters = cfg["iterations"]
            steps = np.arange(1, iters+1)
            standard, extreme = [], []
            for row, method in enumerate(METHODS):
                ax = axes[row, col]
                if not row:
                    ax.set_title(display[name], pad=11, fontsize=14, color=dark, weight="bold")
                if not col:
                    box = ax.get_position()
                    fig.text(.025, (box.y0+box.y1)/2, display[method], va="center", ha="left",
                             size=12, weight="bold")
                ax.axhline(0., color="#A2B5C0", lw=.9)
                ax.set_axisbelow(True)
                ax.grid(axis="y", lw=.65, color="#E0E8ED")
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(axis="both", length=0, labelsize=9, colors=secondary, pad=4)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                ax.set_xlim(1, iters)
                ax.set_xticks([s for s in (1, 10, 20, 30, 40) if s <= iters])
                if row != len(METHODS)-1:
                    ax.tick_params(labelbottom=False)
                any_missing = False
                for field in ("pred", "true"):
                    draws = [contrasts[f"{method} curve {j} {field}"] for j in steps]
                    point = np.asarray([d["estimate"] for d in draws], dtype=float)
                    ci = np.asarray([d["ci95"] or [np.nan, np.nan] for d in draws], dtype=float)
                    if not np.isfinite(point).all():
                        any_missing = True
                    ax.fill_between(steps, ci[:, 0], ci[:, 1], color=colors[field], alpha=.145, lw=0)
                    ax.plot(steps, point, lw=1.9, color=colors[field], linestyle=styles[field])
                if any_missing:
                    ax.text(.5, .38, "Incomplete panel", ha="center", va="center", color=secondary,
                            transform=ax.transAxes, fontsize=10, bbox=dict(facecolor="white", edgecolor="none"))
                if np.abs(ax.get_ylim()).max() > 1.e3:
                    extreme.append(ax)
                else:
                    standard.append(ax)
            if standard:
                lo, hi = zip(*(ax.get_ylim() for ax in standard))
                for ax in standard:
                    ax.set_ylim(min(lo), max(hi))
            for ax in extreme:
                ax.set_yscale("symlog", linthresh=1., base=10)
                ax.autoscale(enable=True, axis="y")
                ymin, ymax = ax.get_ylim()
                ticks = [0]
                for sign in (-1, 1):
                    limit = max(0., -ymin if sign < 0 else ymax)
                    if limit > 1.:
                        exponents = np.linspace(0., int(np.log10(limit)), 3, dtype=int)
                        ticks.extend(sign*(10.**int(e)) for e in sorted(set(exponents)))
                ax.set_yticks(sorted(set(ticks)))
                ax.text(.98, .52, "Symmetric log axis", transform=ax.transAxes, va="center",
                        ha="right", color=secondary, fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none"))
        fig.text(.545, .077, "Optimizer update", ha="center", fontsize=11)
        fig.text(.025, .042, f"Shading shows pointwise 95% paired intervals from {B:,} crossed resamples. "
                 "Cost scales vary by environment.", color=secondary, fontsize=9.4)
        fig.text(.025, .018, "A nonfinite cost leaves the full estimate undefined. Short-horizon solver "
                 "costs do not measure closed-loop policy gains.", color=secondary, fontsize=9.4)
        path = output/"optimizer_paths.svg"
        fig.savefig(path, metadata={"Date": None})
        path.write_bytes(b"\n".join(x.rstrip() for x in path.read_bytes().splitlines()) + b"\n")
        if preview:
            fig.savefig(output/"optimizer_paths.png", dpi=105)
        plt.close(fig)


def _verify(directory):
    """Recompute every published interval from the paired archive alone."""
    status = json.loads((directory/"summary.json").read_text(encoding="utf-8"))
    path = directory/"paired.json.gz"
    if status["protocol"] != PROTOCOL or status["seed"] != DEFAULT_SEED:
        raise ValueError("Protocol or bootstrap seed does not match")
    if hashlib.sha256(path.read_bytes()).hexdigest() != status["paired_sha256"]:
        raise ValueError("Paired archive digest mismatch")
    raw = _read(path)
    summaries, B = status["groups"], status["resamples"]
    if len(raw) != len(summaries):
        raise ValueError("Missing paired panel")

    def compare(rebuilt, saved):
        if set(rebuilt) != set(saved):
            raise ValueError("Estimand names differ")
        for name, values in rebuilt.items():
            old = saved[name]
            if set(values) != set(old):
                raise ValueError("Missing statistic in "+name)
            for key, new in values.items():
                if new is None or old[key] is None:
                    if old[key] is not new:
                        raise ValueError("Inconsistent missingness in "+name)
                else:
                    np.testing.assert_allclose(new, old[key], atol=1e-10, rtol=2e-8, err_msg=name+" "+key)

    for saved, panel in zip(summaries, raw):
        for key in ("contrasts", "tails"):
            panel[key] = {k: np.asarray(v, dtype=float) for k, v in panel[key].items()}
        if saved["audit"]["train_labels"] != panel["train_labels"]:
            raise ValueError("Different training labels in paired archive")
        compare(_bootstrap(panel["contrasts"], B, panel["tails"]), saved["contrasts"])
    merged = _crossed(summaries, raw, B)
    if len(merged) != len(status["cross_dataset"]):
        raise ValueError("Pooled panels are incomplete")
    for current, saved in zip(merged, status["cross_dataset"]):
        if current["configuration"] != saved["configuration"]:
            raise ValueError("Pooled panel labels differ")
        compare(current["contrasts"], saved["contrasts"])
    print(f"Verified {len(summaries)} data panels and {len(merged)} crossed panels at B={B}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/wave10/jobs"))
    parser.add_argument("--out", type=Path, default=Path("results/wave10_archive/decision"))
    parser.add_argument("--subset", choices=["all", "pilot", "dev", "long", "registered"], default="all")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_B)
    parser.add_argument("--figure", action="store_true", help="Render crossed H100 optimizer paths as SVG")
    parser.add_argument("--verify", action="store_true", help="Recompute all intervals using --out alone")
    args = parser.parse_args()
    if args.verify:
        _verify(args.out)
        return
    headers = _headers(args.input, args.subset)
    summaries, rows, comparison = [], [], []
    for group, shards in sorted(headers.items()):
        print("Checking", group, len(shards), flush=True)
        report, seed_data, raw = _panel(group, shards, args.subset, args.bootstrap)
        summaries.append(report)
        rows.extend(seed_data)
        comparison.append(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    crossed = _crossed(summaries, comparison, args.bootstrap)
    compact = dict(protocol=PROTOCOL, resamples=args.bootstrap, seed=DEFAULT_SEED,
                   phase_order=PHASES, selected_subset=args.subset, groups=summaries, cross_dataset=crossed)
    if args.figure:
        _plot(crossed, args.out, args.bootstrap)
    (args.out/"results.md").write_text(_markdown(summaries, args.bootstrap, crossed, args.figure),
                                       encoding="utf-8")
    with (args.out/"per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(_rounded(rows))
    # Keep enough paired data to reconstruct every reported interval without the solver.
    raw = json.dumps(_rounded(comparison, full=True), separators=(",", ":"), allow_nan=False).encode()
    payload = gzip.compress(raw, compresslevel=9, mtime=0)
    (args.out/"paired.json.gz").write_bytes(payload)
    compact["paired_sha256"] = hashlib.sha256(payload).hexdigest()
    (args.out/"summary.json").write_text(json.dumps(_rounded(compact), separators=(",", ":"),
                                                   allow_nan=False)+"\n", encoding="utf-8")
    print(f"Saved {len(summaries)} panels and {len(rows)} seed-level records to {args.out}")


if __name__ == "__main__":
    main()
