"""Independently verify ControlGym directional tests using only the Python standard library."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/"results/wave10_archive/cg_blocks"
REV = "38026b554d2a25ddaf2b73759d5a387a5077b7d5"
SOURCE = "f15aed2bcb6ceebd66a57000950f2a18fd895c14945c217b4cd08c683925d009"
ASSIGNMENT = "a205a26bd0bbf69fafcde6d2fad0316fab7c24e4432bce708e7cb717968e76e9"
ENVS = ("cg_burgers", "cg_ac", "cg_ks")
LABELS = {416701+257*i:1201+2*i for i in range(32)}
FROZEN = {"linear", "half.adaptive_linear", "half.fir", "dmdc16"}
ACTIVE = FROZEN | {"ph", "ph.fixed", "gru", "free", "lowrank", "half.direct", "half.state", "half.contrast"}
PAIRS = tuple((a, b) for a, refs in (
    ("half.direct", ("half.adaptive_linear", "zero", "half.contrast", "half.fir")),
    ("half.contrast", ("half.state", "half.fir")),
    ("ph", ("linear", "free", "ph.fixed"))) for b in refs)


def insist(cond, msg):
    if not cond:
        raise ValueError(msg)


def canonical(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_evaluations(folder, env, doc):
    """Read jobs in file order. Keep only H100 arrays and small digests for this PDE."""
    h = hashlib.sha256()
    tasks = {}
    runs, anchors = defaultdict(dict), {}
    for line in gzip.open(folder/(env+".jsonl.gz"), "rb"):
        h.update(line)
        row = json.loads(line)
        t, v = row["configuration"], row["data"]
        name = t["experiment_id"]
        insist(name == row["experiment_id"] and name not in tasks and row["status"] == "complete" and
               row["exit_code"] == 0 and not row["failure_reason"] and row["git_commit"] == REV and
               row["source_sha256"] == SOURCE and t == v["task"] and t["env"] == env and
               canonical(v) == row["metrics"]["canonical_sha256"], "Invalid job record")
        tasks[name] = t
        d = t["ds"]
        insist(d in LABELS, "Unregistered dataset")
        if t["stage"] == "prepare":
            info = v["protocol_info"]
            anchors[d] = info["initial_ids"]["test"], info["pairing"], info["sensor"]
        if t["stage"] != "eval":
            continue
        arm = t["arm"]
        seed = d*10000+3000*ENVS.index(env)+2000
        insist(arm in ACTIVE and arm not in runs[d] and t["seed"] == (42 if arm in FROZEN else LABELS[d])
               and t["horizon"] == 100 and t["n"] == 256 and v["evaluation_seed"] == seed+211 and
               v["reset_seeds"] == list(range(seed, seed+256)), "Misassigned episode group")
        insist((v["initial_ids"], v["pairing"], v["sensor"]) == anchors[d], "Unmatched inputs")
        r = v["by_horizon"]["100"]
        insist(all(len(c) == 256 for c in r.values()), "Lost path in H100 data")
        runs[d][arm] = r
    insist(doc == {"jobs": 704, "sha256": h.hexdigest()} and len(tasks) == 704, "Bad record checksum")
    insist(set(runs) == set(LABELS) and all(group.keys() == ACTIVE for group in runs.values()),
           "Incomplete external comparison")
    return runs, tasks


def observation(r, i, zero=False):
    u = r["zero_cost"][i]
    cost = u if zero else r["raw_cost"][i]
    ok = u is not None and math.isfinite(u) and u > 0 and cost is not None and math.isfinite(cost)
    gain = ((u-cost)/u)*100. if ok else None
    flag = not ok or r["zero_failure"][i] or r["zero_truncated"][i]
    extra = False
    if not zero:
        flag = (flag or r["first_invalid"][i] != -1 or r["first_module"][i] != "ok" or
                r["first_physical"][i] != -1 or r["truncated"][i])
        extra = r["first_latent"][i] != -1
        recorded = r["gain_pct"][i]
        insist((recorded is None and gain is None) or
               (gain is not None and recorded is not None and
                math.isclose(gain, recorded, abs_tol=1.e-9, rel_tol=1.e-12)), "Wrong raw gain")
    return gain, bool(flag), bool(flag or extra)


def score(x, y):
    insist(y is None or x["zero_cost"] == y["zero_cost"], "Zero mismatch")
    n = len(x["zero_cost"])
    diff = []
    bad = all_bad = 0
    for i in range(n):
        a, u, v = observation(x, i)
        b, p, q = observation(y if y is not None else x, i, y is None)
        bad += int(u or p)
        all_bad += int(v or q)
        if a is not None and b is not None:
            diff.append(a-b)
    gain = math.fsum(diff)/n if len(diff) == n else None
    return gain, bad, all_bad


def event_table(env, groups):
    events = {}
    for d, values in groups.items():
        for x, y in PAIRS:
            g, bad, full = score(values[x], None if y == "zero" else values[y])
            for a, b, v in ((x, y, g), (y, x, None if g is None else -g)):
                events[env, d, a, b] = (v, bad, full, int(not bad and v is not None and v > 0),
                                          int(not full and v is not None and v > 0))
    return events


def verify_tables(folder, events):
    wins, extra = Counter(), Counter()
    remaining = events.copy()
    with (folder/"events.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            e, d, a, b = r["env"], int(r["dataset"]), r["first"], r["second"]
            key = e, d, a, b
            insist(key in remaining and LABELS[d] == int(r["label"]), "Missing or repeated event")
            gain, n, all_n, event, expanded = remaining.pop(key)
            insist((gain is None and not r["gain_pp"]) or (gain is not None and
                   math.isclose(float(r["gain_pp"]), gain, rel_tol=1.e-13, abs_tol=1.e-12)), "Batch margin differs")
            insist(tuple(int(r[k]) for k in ("alarms", "expanded_alarms", "win", "expanded_win")) ==
                   (n, all_n, event, expanded), "Invalid event")
            wins[e, a, b] += event
            extra[e, a, b] += expanded
    insist(not remaining and len(events) == 1728 and len(wins) == 54, "Incomplete batch test")
    passed = 0
    with (folder/"sign_tests.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = r["env"], r["first"], r["second"]
            insist(k in wins, "Unregistered direction")
            w = wins.pop(k)
            mass = sum(math.comb(32, j) for j in range(33-w))
            p = mass/4294967296
            accepted = int(mass*20*54 <= 4294967296)
            passed += accepted
            insist((w, 32, extra[k], p, min(1., p*54), min(1., p*155), accepted) ==
                   (int(r["wins"]), int(r["blocks"]), int(r["expanded_wins"]), float(r["raw_p"]),
                    float(r["adjusted"]), float(r["pooled"]), int(r["passes"])), "Reported decision differs")
            lo = float(r["simultaneous_lower"])
            insist(0 <= lo <= 1 and (lo > .5) == bool(accepted), "Invalid simultaneous limit")
            tail = math.fsum(math.comb(32, j)*lo**j*(1-lo)**(32-j) for j in range(w, 33))
            insist((w == 0 and lo == 0) or (w > 0 and abs(tail-.05/54) < 1.e-14), "Limit inversion failed")
    insist(not wins, "Unreported comparison")
    return dict(blocks_per_task=32, starts_per_task=8192, events=len(events), tests=54, passed=passed)


def main(folder):
    m = json.loads((folder/"manifest.json").read_bytes())
    insist(m["jobs"] == 2112 and m["lock"]["config_sha256"] == ASSIGNMENT
           and set(m["shards"]) == set(ENVS), "Archive assignment differs")
    all_specs, checks = {}, {}
    for e in ENVS:
        groups, specs = read_evaluations(folder, e, m["shards"][e])
        all_specs[e] = list(specs.values())
        checks.update(event_table(e, groups))
    expected = []
    for stage in ("prepare", "train", "fir", "observer", "eval"):
        for d in LABELS:
            for e in ENVS:
                expected.extend(t for t in all_specs[e] if t["ds"] == d and t["stage"] == stage)
    insist(len(expected) == 2112 and canonical(expected) == ASSIGNMENT, "Changed jobs")
    report = verify_tables(folder, checks)
    print(json.dumps(report, sort_keys=True))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    main(p.parse_args().out)
