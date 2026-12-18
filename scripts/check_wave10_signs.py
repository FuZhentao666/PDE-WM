#!/usr/bin/env python3
"""Independently check the 53 registered Wave 10 tests after the ledger is released.

The only project reader used here is read_records, for decoding and checksumming
the 24 replica shards. The frozen job matrix, pairing, events, exact probabilities
and CSV comparisons are checked without the production analysis functions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import read_records


# SHA-256 of just the 3,520 frozen replica configurations sorted by experiment ID.
# The file-free test ties this digest to the complete preregistered job matrix.
CONFIG_SHA256 = "2d3669c9132f4113e10596222635487890466eaf65bbdb69e9195404db301e27"
ASSIGNMENTS = {511013 + 137*j: 601 + 2*j for j in range(32)}
TASKS = {
    # simulator, training, validation, sensors, noise, dt, substeps
    "ks": ("ks1d_burnin", 400, 32, 8, .02, .05, 4),
    "jets": ("ns2d_jets_switch", 256, 32, 36, .02, .01, 5),
    "turb": ("ns2d_turb_switch", 400, 64, 16, .03, .0025, 40),
}
N, BATCHES, FAMILY = 256, 32, 53
CUTS = (0, 10, 20, 50, 100, 200, 250, 500)
HORIZONS = (20, 50, 100, 200, 500)
RANDOM = ("random_span", "random2", "random3", "random4", "random5")
COMPARISONS = {
    "contrast": ("zero", "state", "direct", "fir"),
    "projected": ("zero", "contrast", "norm", "random_mean", "direct_projected", "fir_projected"),
    "task_half": ("zero", "direct_half"),
    "task_load": ("zero", "default_load", "task_half", "task_recurrent"),
    "cos_load": ("zero", "sin_load", "default_load", "task_load"),
}
SPECIAL = (("reversal", "majority"), ("withdrawal", "early"), ("withdrawal", "middle"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def matrix_digest(configs):
    h = hashlib.sha256()
    for key in sorted(configs):
        h.update(canonical(configs[key]) + b"\n")
    return h.hexdigest()


def endpoints(env):
    ordinary = [(a, b) for a, refs in COMPARISONS.items() if env != "ks" or a == "contrast"
                for b in refs]
    return ordinary + list(SPECIAL)


def arms(env):
    """Wire labels for each registered sensor array and controller."""
    s = .5 if env == "ks" else .25
    table = {("default", f"{name}_extended_{s}_history"): name
             for name in ("contrast", "state", "direct", "fir")}
    if env != "ks":
        for mode, name in [("forcing_span", "projected"), ("matched_norm", "norm"),
                           *((r, r) for r in RANDOM)]:
            table["default", f"contrast_extended_0.25_{mode}"] = name
        for name in ("direct", "fir"):
            table["default", f"{name}_extended_0.25_forcing_span"] = name + "_projected"
        table["default", "direct_extended_0.5_history"] = "direct_half"
        table["task_grid", "direct_extended_0.5_history"] = "task_half"
        table["task_grid", "direct_forcing_0.5_forcing_span"] = "task_recurrent"
        for grid, name in zip(("default", "task_grid", "sine_grid", "cosine_grid"),
                              ("default_load", "task_load", "sin_load", "cos_load")):
            table[grid, "load_filter_forcing_1.0_forcing_span"] = name
    return table


def coordinate_id(points):
    a = np.asarray(points)
    check(a.dtype.kind in "iu", "Noninteger sensor coordinate")
    a = a.astype("<i8")
    return hashlib.sha256(str((a.dtype, a.shape)).encode() + a.tobytes()).hexdigest()


def grid_ids(env, design):
    """Rebuild all public coordinate digests, including the two sidecar tables."""
    count = TASKS[env][3]
    if env == "ks":
        return {"default": coordinate_id([127*i//7 for i in range(8)])}, {}
    edge = math.isqrt(count)
    axis = [63*i//(edge-1) for i in range(edge)]
    coords = {"default": coordinate_id(list(itertools.product(axis, repeat=2)))}
    table = design["points"]
    check(set(table) == {"task_grid", "random_grid", "state_grid"}, "Design table changed")
    for points in table.values():
        a = np.asarray(points)
        check(a.shape == (count, 2) and len(set(map(tuple, points))) == count
              and a.min() >= 0 and a.max() < 64, "Invalid sensor positions")
    training = {name: coordinate_id(p) for name, p in table.items()}
    check(design["coord_id"] == digest(training), "Training coordinate digest changed")
    coords["task_grid"] = training["task_grid"]
    seeds = [(0, 0), (0, 8), (8, 32), (8, 24), (0, 16), (0, 56), (8, 16), (8, 40), (0, 48)]
    phase = {}
    for name in ("cosine_grid", "sine_grid", "sufficient_grid"):
        shift = 4 if name == "sine_grid" else 0
        points = []
        for y, x in seeds[:count//4]:
            if name == "sufficient_grid" and y:
                y = 4
            points.extend(((y+i+shift) % 64, (x-i+shift) % 64) for i in range(0, 64, 16))
        phase[name] = coordinate_id(points)
    coords.update({k: phase[k] for k in ("cosine_grid", "sine_grid")})
    check(len(set(coords.values())) == 4, "Repeated sensor coordinates")
    return coords, {"replica_stream": digest(training), "replica_quadrature": digest(phase)}


def pair_id(bank, gpu_zero, grid, coords):
    # The outer zero digest is for the accelerator. Its parent uses the CPU cache.
    cached = digest(dict(inputs=bank["input_id"], zero=bank["zero_id"], dt=bank["dt"],
                         param=None, idx=[0, N], H=500))
    local = digest(dict(parent=cached, zero=gpu_zero, backend="cuda", sensors=grid))
    return local if grid == "default" else digest(dict(parent=local, coordinates=coords[grid]))


def check_inputs(env, dataset, groups, seen):
    name, train, val, count, noise, dt, steps = TASKS[env]
    [(gen, sample)] = groups["generate"]
    [(_, anchor)] = groups["prepare"]
    [(_, bank)] = groups["bank"]
    sizes = dict(train_100=train, val_id=val, test_id=N, test_ood=N)
    if env != "ks":
        sizes["test_drift"] = N
    check(gen["ds"] == sample["ds"] == dataset and sample["dataset_env"] == name
          and sample["generator"][-4:] == ["--seed", str(dataset), "--device", "cpu"]
          and sample["protocol"]["num_sensors"] == count and sample["protocol"]["noise_std"] == noise
          and sample["sizes"] == sizes and set(sample["starts"]) == set(sizes)
          and sample["checked_development_starts"] > 0, "Wrong generator or split")
    for split, n in sizes.items():
        ids = sample["starts"][split]
        check(len(ids) == len(set(ids)) == n and all(ids) and seen.isdisjoint(ids), "Repeated or missing starts")
        seen.update(ids)
    check(anchor["dataset_sha256"] and anchor["dataset_sha256"] == sample["actual_sha256"]
          and anchor["anchor_id"] and anchor["split_id"] and anchor["split_id"] == sample["hashes"]["train_100"],
          "Changed training population")
    hashes = bank["hashes"]
    check(set(hashes) == {"initial", "noise", "forcing", "mask"}
          and hashes["initial"] and hashes["initial"] == sample["initial_id"]["test_id"]
          and hashes["noise"] and hashes["mask"] and (env == "ks" or hashes["forcing"])
          and digest(hashes) == bank["input_id"] and bank["zero_id"], "Wrong test inputs")
    check((bank["n"], bank["horizon"], bank["eval_seed"], bank["dt"], bank["substeps"], bank["period"])
          == (N, 500, 740000 + dataset, dt, steps, dt*steps), "Wrong test bank timing or seed")
    design = None
    if env != "ks":
        [(_, design)] = groups["design"]
        check((design["env"], design["ds"], design["m"], design["noise"],
               design["anchor_id"], design["split_id"])
              == (env, dataset, count, noise, anchor["anchor_id"], anchor["split_id"]), "Wrong design fit")
    coords, sidecars = grid_ids(env, design)
    teachers = {(c["preregistration"]["phase"], c["shard"]): m for c, m in groups["teach"]}
    check(len(teachers) == len(groups["teach"]) == 8*(1+len(sidecars)), "Teacher assignments changed")
    streams = []
    for j in range(8):
        m = teachers["replica_teach", j]
        check((m["env"], m["ds"], m["n"], m["horizon"], m["training_seed"], m["split"], m["anchor_id"])
              == (env, dataset, N, 192, 5000000+100*dataset+j, "train_100", anchor["anchor_id"]),
              "Wrong teacher stream")
        streams.append(m["stream_id"])
        for phase, coord in sidecars.items():
            extra = teachers[phase, j]
            check((extra["env"], extra["ds"], extra["shard"], extra["stream"], extra["coord_id"])
                  == (env, dataset, j, streams[-1], coord), "Wrong teacher remeasurement")
    check(len(set(streams)) == 8 and all(streams), "Repeated or missing teacher stream")
    fits, load_targets = {}, set()
    for kind in ("observer", "fir", "load_filter"):
        for c, m in groups[kind]:
            key = (c["sensors"], c["objective"], c["coverage"])
            seed = ASSIGNMENTS[dataset] if kind == "observer" else 42
            check(key not in fits and c["seed"] == seed and m["state_id"]
                  and all(m[k] == c[k] for k in ("env", "ds", "seed", "objective", "coverage",
                                                 "sensors", "device", "protocol"))
                  and (m["n"], m["horizon"], m["anchor_id"], m["stream_id"])
                  == (8*N, 192, anchor["anchor_id"], digest(streams)), "Wrong training assignment")
            if kind == "observer":
                check(m["updates"] == m["final"]["step"] == 800, "Wrong observer checkpoint")
            else:
                check(m["deterministic"] and m["noise_std"] == noise, "Wrong fixed fit")
            if kind == "load_filter":
                check(m["sensor_id"] == coords[c["sensors"]], "Wrong load-filter positions")
                load_targets.add(m["training_labels_id"])
            fits[key] = m
    check(env == "ks" or (len(load_targets) == 1 and all(load_targets)), "Mismatched load training labels")
    return bank, coords, fits


def vector(values):
    a = np.asarray(values, dtype=np.float64)
    check(a.shape == (N,), "Expected one value per start")
    return a


@dataclass
class Trajectory:
    cost: dict
    first_alarm: np.ndarray


def trajectory(row, bank, pair, latent, zero):
    check(row["pair_id"] == pair and row["input_id"] == bank["input_id"]
          and row["evaluation_seed"] == bank["eval_seed"], "Trajectory pairing mismatch")
    check((row["n"], row["offset"], row["horizon"], row["pde_dt"], row["pde_substeps"], row["period"])
          == (N, 0, 500, bank["dt"], bank["substeps"], bank["period"]), "Changed trajectory slice")
    check((row["first_latent"] is not None) == latent, "Missing or spurious latent monitor")
    alarm = np.full(N, 501)
    for key in ("first_physical", "first_nonfinite", "first_latent"):
        if key == "first_latent" and not latent:
            continue
        t = np.asarray(row[key])
        check(t.shape == (N,) and t.dtype.kind in "iu"
              and np.all((t == -1) | ((t >= 1) & (t <= 500))), f"Invalid {key}")
        alarm = np.minimum(alarm, np.where(t == -1, 501, t))
    by_h = row["by_horizon"]
    check(set(by_h) == set(map(str, HORIZONS)), "Missing checkpoint")
    costs = {}
    for h in HORIZONS:
        at = by_h[str(h)]
        check(at["n"] == N, "Wrong checkpoint length")
        costs[h] = vector(at["raw_cost"])
        expected = costs[h] if zero is None else zero.cost[h]
        check(np.array_equal(vector(at["zero_cost"]), expected, equal_nan=True),
              f"Unpaired untreated denominator at H{h}")
    return Trajectory(costs, alarm)


def check_batch(env, dataset, records, seen):
    groups = defaultdict(list)
    for r in records:
        c, m = r["configuration"], r["metrics"]
        check((r["environment"], r["dataset_seed"], r["training_seed"], r["device"])
              == (env, dataset, c.get("seed"), c.get("device", "cpu")) and c["env"] == env
              and c["ds"] == dataset and r["status"] == "complete" and r["exit_code"] == 0,
              "Wrong job metadata or incomplete execution")
        if c["kind"] in ("bank", "panel", "switch"):
            check(r["evaluation_seed"] == 740000+dataset, "Wrong evaluation seed")
        groups[c["kind"]].append((c, m))
    bank, coords, fits = check_inputs(env, dataset, groups, seen)
    lookup = arms(env)
    paths, used = {}, set()
    [(source, master)] = [(c, m) for c, m in groups["panel"] if c.get("work_audit")]
    [(switch, replay)] = groups["switch"]
    gpu_zero = master["zero_id"]
    ref = master["rows"]["zero"]
    paths["zero"] = trajectory(ref, bank, pair_id(bank, gpu_zero, "default", coords), False, None)
    for c, m in [*groups["panel"], (switch, replay)]:
        check(gpu_zero and m["zero_id"] == gpu_zero and m["input_id"] == bank["input_id"]
              and m["evaluation_seed"] == bank["eval_seed"], "Wrong shared input or zero path")
    for c, m in groups["panel"]:
        grid = c.get("sensors", "default")
        check(m["coordinate_id"] == coords[grid], "Wrong deployment coordinates")
        pair = pair_id(bank, gpu_zero, grid, coords)
        untreated = m["rows"]["zero"]
        trajectory(untreated, bank, pair, False, paths["zero"])
        check(all(untreated[k] == ref[k] for k in ("first_physical", "first_nonfinite",
                                                   "by_horizon", "action_sha256")), "Changed untreated path")
        labels = {"_".join(map(str, a)): a for a in c["arms"]}
        check(set(m["rows"]) == {*labels, "zero"} and set(m["observer"]) == set(labels),
              "Missing or extra panel arm")
        if c["preregistration"]["phase"] == "replica_geometry":
            geometry = m["geometry"]
            check(geometry["random_seed"] == 960010 and geometry["nulls"] == list(RANDOM),
                  "Incorrect null projections")
        for label, (obj, cov, _, _) in labels.items():
            name = lookup[grid, label]
            key = grid, obj, cov
            check(name not in paths and m["observer"][label] == fits[key]
                  and c["seed"] == fits[key]["seed"], "Mismatched, repeated or swapped fit")
            used.add(key)
            paths[name] = trajectory(m["rows"][label], bank, pair, True, paths["zero"])
    check(used == set(fits) and set(paths) == {"zero", *lookup.values()}, "Incomplete treatment matrix")
    target = switch["target"]
    origin = master["rows"][target]
    check(switch["source"] == source["experiment_id"] and switch["seed"] == source["seed"]
          and lookup["default", target] == "contrast" and tuple(switch["cuts"]) == CUTS
          and replay["source_id"] == master["observer"][target]["state_id"]
          and replay["source_actions"] == origin["action_sha256"]
          and replay["validated_steps"] == N*sum(CUTS), "Wrong withdrawal source")
    expected = set(map(str, CUTS))
    check(set(replay["rows"]) == expected == set(replay["immediate"]), "Missing withdrawal cut")
    intervals = {}
    for cut in CUTS:
        row = replay["rows"][str(cut)]
        path = trajectory(row, bank, ref["pair_id"], False, paths["zero"])
        prefix = origin if cut else ref
        for h in HORIZONS:
            if cut == 0 or h <= cut:
                a, b = row["by_horizon"][str(h)], prefix["by_horizon"][str(h)]
                check(all(a[k] == b[k] for k in ("raw_cost", "state_cost", "action_cost", "physical_failures")),
                      f"Withdrawal prefix mismatch at cut {cut}, H{h}")
        paths[cut] = path
        intervals[cut] = vector(replay["immediate"][str(cut)])
    saving = vector(origin["audit"]["saving"])
    check(np.all(intervals[0] == 0) and np.allclose(sum(intervals.values())/500, saving,
                                                   rtol=1e-11, atol=1e-13, equal_nan=True),
          "Immediate savings disagree with the source work audit")
    return paths, saving, intervals


def relative(delta, denominator):
    valid = (denominator > 0) & np.isfinite(denominator) & np.isfinite(delta)
    return np.divide(delta, denominator, out=np.full(N, np.nan), where=valid) * 100


def average(x):
    return math.fsum(x)/N if np.isfinite(x).all() else None


def batch_events(env, dataset, paths, saving, intervals):
    """One binary decision per batch, with a union of affected start indices."""
    z = paths["zero"].cost
    gain, bad = {}, {}
    for name, path in paths.items():
        gain[name] = relative(z[500] - path.cost[500], z[500])
        bad[name] = (path.first_alarm <= 500) | ~np.isfinite(gain[name])
    for stop in (50, 250):
        bad[stop] |= paths["contrast"].first_alarm <= stop
    if env != "ks":
        gain["random_mean"] = sum(gain[r] for r in RANDOM) / len(RANDOM)
        bad["random_mean"] = np.logical_or.reduce([bad[r] for r in RANDOM])

    rows = []

    def add(left, right, failures, first, second=None):
        failed = np.count_nonzero(failures | bad["zero"])
        if left == "withdrawal":
            positive = first is not None and second is not None and first > 0 > second
        else:
            positive = first is not None and first > (.5 if left == "reversal" else 0.)
        rows.append(dict(environment=env, dataset=dataset, training_label=ASSIGNMENTS[dataset],
                         left=left, right=right, failed_starts=failed, first=first, second=second,
                         win=int(positive and failed == 0)))

    for a, b in endpoints(env):
        if (a, b) not in SPECIAL:
            delta = gain[a] - gain[b]
            add(a, b, bad[a] | bad[b] | ~np.isfinite(delta), average(delta))
    observed = np.isfinite(saving) & np.isfinite(gain["contrast"])
    reversals = np.count_nonzero((saving > 0) & (gain["contrast"] < 0))
    add("reversal", "majority", bad["contrast"] | ~observed, reversals/N if observed.all() else None)

    short = relative(z[50] - paths[50].cost[50], z[50])
    add("withdrawal", "early", bad[50] | ~np.isfinite(short), average(short), average(gain[50]))
    # The interval labels are right endpoints. This includes decisions 50 through 249.
    block = relative(sum(intervals[b] for b in CUTS if 50 < b <= 250), z[500])
    longer = gain[250] - gain[50]
    add("withdrawal", "middle", bad[50] | bad[250] | ~np.isfinite(block) | ~np.isfinite(longer),
        average(block), average(longer))
    return rows


@lru_cache(maxsize=None)
def exact(wins):
    """Exact fair-coin counts and an independent inverse beta calculation.

    The event of at least w successes in n trials is the disjoint union of
    reaching the w-th success after f failures, for f=0,...,n-w. Evaluate
    this negative-binomial CDF on a dyadic grid using only integer arithmetic
    until the final conversion to float. The level .05/53 is exactly 1/1060.
    """
    check(0 <= wins <= BATCHES, "Invalid number of wins")
    total = 1 << BATCHES
    count = total - sum(math.comb(BATCHES, k) for k in range(wins))
    lower = 0.
    if wins:
        denom = 1 << 80
        deg = BATCHES - wins
        coeff = [math.comb(wins+f-1, f) * denom**(deg-f) for f in range(deg+1)]
        lo, hi = 0, denom
        while hi-lo > 1:
            q = (lo+hi)//2
            mass = q**wins * sum(c*(denom-q)**f for f, c in enumerate(coeff))
            if 20*FAMILY*mass <= denom**BATCHES:
                lo = q
            else:
                hi = q
        lower = lo/denom
    passed = 20*FAMILY*count <= total
    check(passed == (wins >= 26), "Unexpected Bonferroni threshold")
    return dict(exact_p=count/total, bonferroni_p=min(total, FAMILY*count)/total,
                lower_simultaneous=lower, passes=int(passed))


def sign_tests(events):
    groups = defaultdict(dict)
    for r in events:
        block = groups[r["environment"], r["left"], r["right"]]
        ds = r["dataset"]
        check(ds in ASSIGNMENTS and ASSIGNMENTS[ds] == r["training_label"] and ds not in block,
              "Duplicate or mismatched independent batch")
        block[ds] = r
    rows = []
    for env in TASKS:
        for a, b in endpoints(env):
            block = groups[env, a, b]
            check(block.keys() == ASSIGNMENTS.keys(), f"Incomplete independent blocks for {env}/{a}/{b}")
            wins = sum(e["win"] for e in block.values())
            rows.append(dict(environment=env, left=a, right=b, n=BATCHES, wins=wins, win_rate=wins/BATCHES,
                             with_failed_starts=sum(e["failed_starts"] > 0 for e in block.values()),
                             **exact(wins)))
    check(len(rows) == len(groups) == FAMILY, "Unexpected test family")
    return rows


def collect(results):
    """Keep at most one shard of four independent datasets in memory."""
    configs, events, sources = {}, [], set()
    for env in TASKS:
        seen = set()
        for index in range(8):
            stem = f"replica_{env}_{index}"
            blocks = {ds: [] for ds in list(ASSIGNMENTS)[4*index:4*index+4]}
            for row in read_records(results, [stem]):
                c, eid = row["configuration"], row["experiment_id"]
                check(c["env"] == env and c["ds"] in blocks, f"Wrong batch in {stem}")
                check(eid == c["experiment_id"] and eid not in configs, "Repeated or changed experiment ID")
                configs[eid] = c
                sources.add((row["git_commit"], row["source_sha256"]))
                blocks[c["ds"]].append(row)
            for ds, block in blocks.items():
                check(len(block) == (18 if env == "ks" else 46), f"Incomplete {env}/{ds} jobs")
                try:
                    traces = check_batch(env, ds, block, seen)
                    events.extend(batch_events(env, ds, *traces))
                except (KeyError, ValueError, TypeError, IndexError) as exc:
                    raise ValueError(f"{env}/{ds} invalid evidence: {exc}") from exc
    check(len(configs) == 3520 and matrix_digest(configs) == CONFIG_SHA256, "Registered job matrix changed")
    check(len(sources) == 1 and all(next(iter(sources))), "Missing or mixed production versions")
    return events, sources.pop()


def compare(path, expected, keys):
    """Check every field by identity, preserving blanks as unavailable values."""
    def identity(row):
        return tuple(str(row[k]) for k in keys)

    wanted = {identity(r): r for r in expected}
    check(len(wanted) == len(expected), f"Duplicate reconstructed row for {path.name}")
    max_error = defaultdict(float)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        check(sorted(reader.fieldnames or []) == sorted(expected[0]), f"{path.name} columns changed")
        for r in reader:
            key = identity(r)
            check(key in wanted and None not in r and None not in r.values(),
                  f"{path.name} unexpected, duplicate or truncated row {key}")
            reference = wanted.pop(key)
            for field, val in reference.items():
                cell = r[field]
                if isinstance(val, float):
                    x = float(cell)
                    error = abs(x-val)
                    max_error[field] = max(max_error[field], error)
                    # Only floating reductions and independent beta inversion can round differently.
                    tol = 2e-15 if field == "lower_simultaneous" else 0.
                    if field in ("first", "second") and reference["left"] != "reversal" and x*val > 0:
                        tol = 2e-13*max(1., abs(val))
                    ok = math.isfinite(x) and error <= tol
                else:
                    ok = cell == ("" if val is None else str(val))
                check(ok, f"{path.name} {key} {field}: expected {val!r}, found {cell!r}")
    check(not wanted, f"{path.name} missing {len(wanted)} rows")
    return dict(rows=len(expected), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                max_absolute_error=dict(max_error))


def verify(results):
    events, (commit, source) = collect(results)
    tests = sign_tests(events)
    directory = results/"wave10_archive"/"replication"
    key = ("environment", "left", "right")
    event_check = compare(directory/"batch_events.csv", events, (*key, "dataset", "training_label"))
    test_check = compare(directory/"sign_tests.csv", tests, key)
    return dict(status="verified", git_commit=commit, source_sha256=source, replica_jobs=3520,
                replica_config_sha256=CONFIG_SHA256, shards=24, independent_batches_per_task=BATCHES,
                starts_per_batch=N, family=FAMILY, alpha=.05, lower_tail_alpha=.05/FAMILY,
                minimum_wins=26, batch_events=event_check, sign_tests=test_check, tests=tests)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--out", type=Path, help="JSON receipt, by default beside sign_tests.csv")
    args = parser.parse_args(argv)
    out = args.out or args.results/"wave10_archive"/"replication"/"independent_checks.json"
    report = verify(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {report['batch_events']['rows']} batch events and {FAMILY} tests. Receipt at {out}")


if __name__ == "__main__":
    main()
