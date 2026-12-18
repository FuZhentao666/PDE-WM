#!/usr/bin/env python3
"""Sealed ControlGym confirmation analysis. No partial panel or bootstrap overrides."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    if sys.platform == "win32":
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pde_wm.wave10 import external as cg, external_confirm as cf
from pde_wm.wave10.common import ENVS, METHODS, ROOT, ident, sha, tensor_id
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _replicates, group_summary, paired_summary
from scripts.summarize_wave10_external import check, _interval, _prefix_audit, _read, _reject

DEFAULT_OUT = Path("results/wave10_archive/external_confirmation")
PREREG = REPO / "docs/WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md"
SECONDARY = (
    ("half.direct", "half.contrast"), ("half.direct", "half.state"),
    ("half.direct", "linear"), ("half.direct", "dmdc16"), ("half.direct", "ph"),
    ("half.contrast", "half.adaptive_linear"), ("half.adaptive_linear", "linear"),
    ("ph", "linear"), ("ph", "ph.fixed"), ("ph", "dmdc16"), ("ph", "free"),
    ("ph", "lowrank"), ("ph", "gru"),
)


def _write(path, body):
    """Canonical UTF-8 bytes irrespective of the host newline convention."""
    text = body if isinstance(body, str) else json.dumps(body, indent=2, sort_keys=True, allow_nan=False)
    lf = text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(lf.encode("utf-8"))
    os.replace(temporary, path)


def _save_archive(path, records):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as output:
            for eid, record in sorted(records.items()):
                line = json.dumps(dict(id=eid, **record), sort_keys=True, separators=(",", ":"), allow_nan=False)
                output.write((line+"\n").encode("utf-8"))
    os.replace(tmp, path)


def _load_archive(path):
    records = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line, parse_constant=_reject)
            eid = row.pop("id")
            check(eid not in records, f"Repeated record {eid}")
            records[eid] = row
    return records


def _expected():
    tasks = [task for phase in cf.PHASES for task in cf.recipes(phase)]
    expected = {task["experiment_id"]: task for task in tasks}
    check(len(tasks) == len(expected), "Confirmation recipe hash collision")
    return expected


def collect(jobs, expected):
    # Do not inspect any outcome until all jobs have finished successfully.
    statuses = {}
    for eid, task in expected.items():
        path = jobs / eid / "status.json"
        check(path.is_file(), f"Missing status for {eid}")
        status = _read(path)
        check(status["status"] == "complete" and status["configuration"] == task, f"Incomplete {eid}")
        check(status["metrics"]["plan_id"] == task["plan_id"], f"Changed protocol {eid}")
        statuses[eid] = status
    records = {}
    for eid, status in statuses.items():
        attempt = status["artifact_path"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        check(attempt.startswith("attempt_") and attempt[8:].isdigit(), "Unknown attempt label")
        path = jobs / eid / attempt / "external_confirm.json"
        if not path.is_file():
            path = jobs / eid / "external_confirm.json"
        metrics = status["metrics"]
        check(cf.lf_digest(path) == metrics["sha256"], f"Damaged attempt {eid}")
        row = _read(path)
        check(ident(row["execution_sources"]) == metrics["execution_id"], "Unexpected execution files")
        provenance = {key: status.get(key) for key in
                      ("source_sha256", "git_commit", "node", "runtime", "started", "ended")}
        records[eid] = dict(data=row, sha256_lf=metrics["sha256"], canonical_sha256=metrics["canonical_sha256"],
                            attempt=attempt, provenance=provenance)
    return records


def _audit_bank(info, env, ds, previous):
    check(info["plan_id"] == ident(cf.plan()) and info["dataset_seed"] == ds and info["version"] == cg.VERSION,
          "Changed bank protocol")
    check(info["meta"]["env"] == ENVS[env] and info["meta"]["confirmation"] == cf.VERSION,
          "Wrong confirmation dataset")
    check(info["anchor_id"] == ident(info["anchor"]), "Damaged rank-32 anchor")
    check(info["meta"]["noise_std"] == info["audit"]["observation_std"] == cg.NOISE_STD
          and info["audit"]["process_cov"] == 0 and info["audit"]["controlgym"] == "1.0.0",
          "Native package or noise settings changed")
    sizes = [cg.TRAIN_SIZE, cg.VAL_SIZE, cf.N]
    total = sum(sizes)
    check(info["split_sizes"] == sizes and info["all_initial_unique"] == dict(f64=total, f32=total),
          "Incorrect split size or repeated native state")
    for name, split, n in zip(("train", "validation", "test"), ("train", "val", "test"), sizes):
        expected_ids, _, noise_seed = cg._seeds(env, ds, split, n)
        check(tensor_id(expected_ids) == info[name]["reset_seeds"], "Reset block mismatch")
        ids = info["initial_ids"][name]
        check(len(ids) == len(set(ids)) == n and not previous.intersection(ids), "Repeated reset across splits")
        previous.update(ids)
        if split == "test":
            check(noise_seed == info["evaluation_seed"] and info["test_unique"] == n, "Test seed mismatch")
    for key in ("initial", "reset_seeds", "zero", "zero_native", "C"):
        check(info["pairing"][key] == info["test"][key], "Unpaired test bank")


def _audit_fit(t, row, info):
    trained = row["training"]
    check(trained["anchor_id"] == info["anchor_id"] and trained["seed"] == t["seed"], "Wrong fit")
    if t["stage"] == "train":
        check(trained["method"] == METHODS[t["method"]] and trained["env"] == ENVS[t["env"]]
              and trained["dataset_seed"] == t["ds"] and trained["epochs"] == t["epochs"]
              and 0 <= trained["best_epoch"] <= trained["epochs"] and trained["best_epoch"] % 5 == 0
              and trained["split_id"] == ident(info["train"]), "Dynamics fit protocol mismatch")
    else:
        fields = ("env", "ds", "seed", "device", "objective", "sensors", "coverage", "updates")
        check(all(trained[k] == t[k] for k in fields) and row["map_id"] == info["map_id"]
              and trained["rows"] == cg.TRAIN_SIZE * (cg.TRAIN_LENGTH + 1)
              and trained["final"]["step"] == t["updates"] and trained["stream_id"] == ident(info["train"]),
              "Observer training protocol mismatch")
    return trained["state_id"]


def _audit_row(t, r, info, weights, measurements, zeros):
    arm, method, seed = t["arm"], t["method"], t["seed"]
    check(r["pairing"] == info["pairing"] and r["pair_id"] == ident(info["pairing"])
          and r["sensor"] == info["sensor"] and r["sensor_id"] == ident(info["sensor"]),
          "Noise, masks, initial conditions or zero controls differ")
    check(r["initial_ids"] == info["initial_ids"]["test"] and r["reset_seeds"] ==
          cg._seeds(t["env"], t["ds"], "test", cf.N)[0].tolist(), "Reordered or missing trajectory")
    check(r["dataset_sha256"] == info["dataset_sha256"] and r["evaluation_seed"] == info["evaluation_seed"]
          and r["noise_std"] == cg.NOISE_STD and r["sensors"] == info["audit"]["sensors"]
          and r["native_limit"] == info["audit"]["steps"] and r["audit"] == info["audit"],
          "Native metadata mismatch")
    classical = arm == "dmdc16"
    anchor_id = ident(info["classical"]) if classical else info["anchor_id"]
    check(r["anchor_id"] == anchor_id, "Wrong anchor")
    if arm.startswith("half."):
        learned = method == "observer"
        obs_id = weights[("observer", t["objective"], seed)] if learned else None
        model_id = None if learned else weights[("train", "linear", 42)]
        check(r["observer_id"] == obs_id and r["dynamics_id"] == model_id and r["map_id"] == info["map_id"]
              and r["stream_id"] == ident(info["train"])
              and r["output_space"] == ("p" if arm == "half.direct" else "z"), "Wrong observer")
    else:
        state_id = anchor_id if classical else weights[("train", method, seed)]
        dim = 16 if classical else 32
        check(r["state_id"] == state_id and r["latent_dim"] == dim, "Model mismatch")
        check(r["planner"] == ("affine_lqr_clipped" if classical else "projected_adam"),
              "Unexpected planner")
        check(measurements.setdefault(dim, r["measurement_id"]) == r["measurement_id"], "C, R or K changed")
    check(set(r["by_horizon"]) == {str(h) for h in cf.HORIZONS}, "Wrong horizons")
    for h in cf.HORIZONS:
        digest = _prefix_audit(r, h)
        check(zeros.setdefault(h, digest) == digest, "Zero costs differ across models")
        d = r["by_horizon"][str(h)]
        if arm.startswith("half."):
            check(all(v is None or 0 <= v <= .01*h*.600001**2 for v in d["effort_cost"]), "Unscaled action")
        if arm == "half.direct":
            check(all(v is None for v in d["relative_l2"]), "Invented latent error on a direct observer")
    short, long = (r["by_horizon"][str(h)] for h in cf.HORIZONS)
    for key in ("first_invalid", "first_physical", "first_latent"):
        check(short[key] == [v if v <= cf.HORIZONS[0] else -1 for v in long[key]], "Prefix event mismatch")
    for key in ("raw_cost", "zero_cost", "native_cost", "zero_native"):
        a, b = [np.asarray(d[key], dtype=np.float64) for d in (short, long)]
        check(np.all(~np.isfinite(b) | (b + 1.e-11 >= a)), "Impossible prefix cost")


def audit(records, expected):
    check(records.keys() == expected.keys(), "Confirmation matrix is incomplete")
    check(len(set(cf.DATA_SEEDS)) == len(cf.DATA_SEEDS) and cg.DATA_SEED not in cf.DATA_SEEDS,
          "Development dataset reuse")
    prepared, weights, rows, measurements, zeros = {}, {}, {}, {}, {}
    seen = {env: set() for env in cg.ENV_IDS}
    sources = {}
    for eid, task in expected.items():
        item = records[eid]
        r = item["data"]
        t = cf.task_config(task)
        check(ident(r) == item["canonical_sha256"] and t == r["task"], f"Archive entry differs for {eid}")
        if not sources:
            sources = r["execution_sources"]
        check(sources and r["execution_sources"] == sources, "Multiple execution source snapshots")
        env, ds, stage = t["env"], t["ds"], t["stage"]
        key = (env, ds)
        if stage == "prepare":
            info = r["protocol_info"]
            _audit_bank(info, env, ds, seen[env])
            prepared[key], weights[key], measurements[key], zeros[key] = info, {}, {}, {}
        elif stage in ("train", "observer"):
            fit = _audit_fit(t, r, prepared[key])
            weights[key][(stage, t["method"], t["seed"])] = fit
        else:
            _audit_row(t, r, prepared[key], weights[key], measurements[key], zeros[key])
            cell = (env, ds, t["arm"], t["seed"])
            check(cell not in rows, "Repeated method and training label")
            rows[cell] = r
    banks = {f"{e}/{d}": {k: v[k] for k in ("dataset_sha256", "anchor_id", "map_id", "split_sizes",
                                              "all_initial_unique", "evaluation_seed")}
             for (e, d), v in prepared.items()}
    return rows, dict(plan_id=ident(cf.plan()), execution_sources=sources, execution_id=ident(sources),
                      jobs=len(records), evaluations=len(rows), banks=banks,
                      manifest_id=ident({k: v["canonical_sha256"] for k, v in records.items()}))


def panels(rows, env, h):
    """Create [dataset, shared training label, paired episode] arrays without duplicating fixed controls."""
    groups = {}
    for arm in cf.ARMS:
        labels = (42,) if arm in cf.FIXED else cf.TRAIN_SEEDS

        def matrix(key):
            data = [[rows[env, ds, arm, seed]["by_horizon"][str(h)][key] for seed in labels]
                    for ds in cf.DATA_SEEDS]
            x = np.asarray(data, dtype=np.float64)
            check(x.shape == (len(cf.DATA_SEEDS), len(labels), cf.N), f"Wrong panel dimensions for {arm}")
            return x

        group = dict(cost=matrix("raw_cost"), native=matrix("native_cost"), physical=matrix("physical_failure"),
                     latent=matrix("latent_failure"), labels=list(labels))
        if arm == "half.direct":
            group["n_direct_output_flags"] = int(group["latent"].sum())
            group["latent"] = None
        if arm == "linear":
            groups["zero"] = dict(cost=matrix("zero_cost"), native=matrix("zero_native"),
                                  physical=matrix("zero_failure"), latent=None, labels=[])
        groups[arm] = group
    return groups


def family_interval(delta, pointwise, *, B=DEFAULT_B, seed=DEFAULT_SEED, family_size=9):
    """Bonferroni percentile interval on the same crossed draws as the unadjusted estimate."""
    alpha = .05 / family_size
    result = dict(family_size=family_size, confidence=1-alpha, interval=None, sign="undefined")
    if not np.isfinite(delta).all():
        return result
    values = _replicates(delta[..., None], [], B, seed)[:, 0]
    check(np.allclose(pointwise, np.quantile(values, [.025, .975]), rtol=1.e-10, atol=1.e-9),
          "Inconsistent resampling across confidence levels")
    low, high = np.quantile(values, [alpha/2., 1.-alpha/2.]).tolist()
    result.update(interval=[low, high], sign="positive" if low > 0 else "negative" if high < 0 else "unresolved")
    return result


def _estimate(groups, *, B=DEFAULT_B, seed=DEFAULT_SEED):
    zero = groups["zero"]
    estimates, effects = {}, []
    for name, arm in groups.items():
        entry = dict(training_labels=arm["labels"])
        if "n_direct_output_flags" in arm:
            entry["n_direct_output_flags"] = arm["n_direct_output_flags"]
        for cost, objective in (("cost", "project"), ("native", "native")):
            entry[objective] = group_summary(arm[cost], zero[cost], physical_failure=arm["physical"],
                                             latent_failure=arm["latent"], B=B, seed=seed)
        estimates[name] = entry
    pairs = dict.fromkeys((*cf.PRIMARY, *SECONDARY, *((arm, "zero") for arm in cf.ARMS)))
    for method, reference in pairs:
        left, right = groups[method], groups[reference]
        item = dict(method=method, reference=reference)
        for cost, objective in (("cost", "project"), ("native", "native")):
            item[objective] = paired_summary(
                left[cost], right[cost], zero[cost], physical_failure=left["physical"],
                reference_physical_failure=right["physical"], latent_failure=left["latent"],
                reference_latent_failure=right["latent"], B=B, seed=seed)
        if (method, reference) in cf.PRIMARY:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                z = zero["cost"]
                delta = np.where((z > 0) & np.isfinite(z), 100*(right["cost"]-left["cost"])/z, np.nan)
            ci = item["project"]["delta_gain_pp"]["ci95"]
            item["adjusted_project_gain_pp"] = family_interval(delta, ci, B=B, seed=seed)
        effects.append(item)
    return dict(groups=estimates, paired=effects)


def _seed_table(rows):
    stream = io.StringIO(newline="")
    writer = None
    for (env, ds, arm, seed), row in sorted(rows.items()):
        for h in cf.HORIZONS:
            d = row["by_horizon"][str(h)]
            scores = {k: np.asarray(d[k], dtype=float) for k in
                      ("gain_pct", "raw_cost", "zero_cost", "native_cost", "zero_native",
                       "effort_cost", "field_cost", "saturation", "relative_l2")}
            result = dict(env=env, dataset_seed=ds, model_seed=seed, arm=arm, horizon=h, n=cf.N,
                          evaluation_seed=row["evaluation_seed"], anchor_id=row["anchor_id"],
                          pair_id=row["pair_id"], sensor_id=row["sensor_id"], action_sha256=row["action_sha256"],
                          model_id=row.get("state_id") or row.get("dynamics_id"),
                          observer_id=row.get("observer_id"))
            with np.errstate(divide="ignore", invalid="ignore"):
                z = scores["zero_native"]
                scores["native_gain_pct"] = np.where(z > 0, 100*(z-scores["native_cost"])/z, np.nan)
            for name, values in scores.items():
                result[f"mean_{name}"] = float(values.mean()) if np.isfinite(values).all() else None
            invalid = ~np.isfinite(scores["gain_pct"])
            result.update(n_invalid=int(invalid.sum()), n_negative_or_invalid=int(
                (invalid | (scores["gain_pct"] < 0)).sum()), n_physical=sum(d["physical_failure"]),
                n_latent=None if arm == "half.direct" else sum(d["latent_failure"]),
                n_output_flags=sum(d["latent_failure"]))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(result), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
    return stream.getvalue()


def _markdown(results):
    lines = ["# Independent ControlGym confirmation",
             "", "Three independent datasets per task, five learned labels crossed across datasets and 256 "
             "native resets per dataset. Fixed controls enter once per dataset. The estimates use 20,000 "
             "crossed paired bootstrap replicates. Intervals are approximate with only three datasets.",
             "", "Gain is the mean trajectory-level saving against zero, in percent. "
             "Differences in percentage points and absolute savings favor the first arm when positive. "
             "A primary positive finding requires the adjusted H100 interval to exclude zero on the positive side."]
    for h, title in ((100, "Primary H100"), (20, "Secondary H20")):
        lines.extend(["", f"## {title} family", "",
                      "| Task | Method | Reference | Difference in pp [95% CI] | Adjusted interval | "
                      "Cost saved [95% CI] | Win fraction [95% CI] |",
                      "|---|---|---|---:|---:|---:|---:|"])
        for env in cg.ENV_IDS:
            selected = [r for r in results[env][str(h)]["paired"] if "adjusted_project_gain_pp" in r]
            for row in selected:
                interval = row["adjusted_project_gain_pp"]["interval"]
                adjusted = "NA" if interval is None else f"[{interval[0]:.6g}, {interval[1]:.6g}]"
                p = row["project"]
                lines.append(f"| {cg.ENV_IDS[env]} | {row['method']} | {row['reference']} | "
                             f"{_interval(p['delta_gain_pp'])} | {adjusted} | "
                             f"{_interval(p['absolute_cost_saving'])} | {_interval(p['win_rate'])} |")
    for env in cg.ENV_IDS:
        short = results[env]["20"]["groups"]
        long = results[env]["100"]["groups"]
        lines.extend(["", f"## {cg.ENV_IDS[env]}", "",
                      "| Arm | H20 gain % | H100 gain % | H100 raw cost | H100 CVaR10 % | "
                      "Negative or invalid fraction | Failure cells | Native gain % |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name in ("zero", *cf.ARMS):
            p, n = long[name]["project"], long[name]["native"]
            lines.append(f"| {name} | {_interval(short[name]['project']['mean_gain_pct'])} | "
                         f"{_interval(p['mean_gain_pct'])} | {_interval(p['mean_cost'])} | "
                         f"{_interval(p['cvar10_pct'])} | {_interval(p['negative_or_nonfinite_rate'])} | "
                         f"{p['n_observed_failure']}/{p['n']} | {_interval(n['mean_gain_pct'])} |")
    lines.extend(["", "The adjusted intervals use Bonferroni quantiles separately for each family of nine. "
                  "The remaining intervals are pointwise 95%. Native gains use the same controls scored by "
                  "negative official reward. Direct observers have no latent field. Their output flags are "
                  "reported separately. The complete estimates and secondary contrasts are in "
                  "[statistics.json](statistics.json)."])
    return "\n".join(lines)


def _seal(out, names, info):
    files = {}
    for name in names:
        path = out / name
        if name.endswith((".json", ".csv", ".md")):
            body = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            path.write_bytes(body)
        files[name] = sha(path)
    _write(out / "manifest.json", dict(protocol=cf.VERSION, plan_id=info["plan_id"],
                                      manifest_id=info["manifest_id"], execution_id=info["execution_id"],
                                      prereg_sha256=cf.PREREG_SHA256, files=files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, default=ROOT / "jobs")
    parser.add_argument("--archive", type=Path, help="Recompute only from a complete independent archive")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    check(cf.lf_digest(PREREG) == cf.PREREG_SHA256, "The preregistration has changed")
    check((DEFAULT_B, DEFAULT_SEED) == (20_000, 20261217), "Bootstrap protocol changed")
    expected = _expected()
    records = _load_archive(args.archive) if args.archive else collect(args.jobs, expected)
    rows, info = audit(records, expected)
    print("Verified all", info["jobs"], "jobs and", info["evaluations"], "evaluation rows", flush=True)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    archive = out / "records.jsonl.gz"
    if args.archive is None or args.archive.resolve() != archive.resolve():
        _save_archive(archive, records)
    _write(out / "audit.json", info)
    _write(out / "protocol.json", cf.plan())
    _write(out / "seed_metrics.csv", _seed_table(rows))
    _write(out / "preregistration.md", PREREG.read_text(encoding="utf-8"))
    results = {}
    for env in cg.ENV_IDS:
        results[env] = {}
        for h in cf.HORIZONS:
            print("Summarizing", env, h, flush=True)
            results[env][str(h)] = _estimate(panels(rows, env, h))
    _write(out / "statistics.json", dict(results=results, B=DEFAULT_B, bootstrap_seed=DEFAULT_SEED,
                                         manifest_id=info["manifest_id"], plan_id=info["plan_id"]))
    _write(out / "summary.md", _markdown(results))
    names = ["records.jsonl.gz", "protocol.json", "audit.json", "preregistration.md", "seed_metrics.csv",
             "statistics.json", "summary.md"]
    _seal(out, names, info)


if __name__ == "__main__":
    main()
