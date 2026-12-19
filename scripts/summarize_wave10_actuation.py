"""Join private replay receipts to the public roster and retain all mismatches."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.replay_wave10_actuation import (ARMS, PANEL_FIELDS, ROSTER_SHA, TASKS,
                                             assignments, digest, require)

PILOT = "host_plant"
MAIN = "accelerator_plant"
KEYS = ("decisions", "jointly_finite", "finite_equal", "finite_different",
        "nonfinite_equal", "nonfinite_different", "class_changed", "nan_pairs", "inf_pairs",
        "finite_entries", "over_1e6", "over_1e5", "over_1e4", "over_1e3")


def check_counter(x, n):
    require(set(x) == set(KEYS) | {"max_abs", "abs_sum"} and
            all(type(x[k]) is int and x[k] >= 0 for k in KEYS), "Invalid count or schema")
    require(n == x["decisions"] == x["jointly_finite"] + x["nonfinite_equal"] + x["nonfinite_different"]
            and x["jointly_finite"] == x["finite_equal"] + x["finite_different"]
            and 0 <= x["class_changed"] <= x["nonfinite_different"], "Incomplete decision counts")
    other = 8*n-x["finite_entries"]-x["nan_pairs"]-x["inf_pairs"]
    require(8*x["jointly_finite"] <= x["finite_entries"] <= 7*n + x["jointly_finite"] and
            x["class_changed"] <= other <= 8*x["class_changed"] and
            x["finite_different"]+x["nonfinite_different"] >= x["over_1e6"] >= x["over_1e5"] >=
            x["over_1e4"] >= x["over_1e3"], "Invalid coordinate or threshold count")
    require(math.isfinite(x["abs_sum"]) and x["abs_sum"] >= 0, "Invalid total error")
    if x["finite_entries"]:
        peak = x["max_abs"]
        require(math.isfinite(peak) and 0 <= peak <= x["abs_sum"] <= peak * x["finite_entries"]*(1+1e-12)
                and all((peak > 10.**(-p)) == (x[f"over_1e{p}"] > 0) for p in range(3, 7)),
                "Error counts disagree with maximum")
    else:
        require(x["max_abs"] is None and x["abs_sum"] == 0, "Missing observations treated as finite")


def check_plant(x, n, flag):
    require(0 <= x["different"] <= x["values"] == n, "Plant coverage mismatch")
    if flag:
        require(set(x) == {"different", "values"}, "Unrecognized alarm fields")
    else:
        require(set(x) == {"different", "values", "nonfinite", "class_changed", "max_abs", "nan_pairs", "inf_pairs"}
                and x["nan_pairs"]+x["inf_pairs"]+x["class_changed"] == x["nonfinite"] <= n
                and 0 <= x["class_changed"] <= x["different"] and min(x["nan_pairs"], x["inf_pairs"]) >= 0,
                "Altered nonfinite plant counts")
        require((x["max_abs"] is None and x["nonfinite"] == n) or
                (x["nonfinite"] < n and math.isfinite(x["max_abs"]) and x["max_abs"] >= 0 and
                 (x["max_abs"] > 0) == (x["different"] > x["class_changed"])), "Invalid plant maximum")


def validate(spec, row, variant):
    require(row["job_id"] == digest(spec) and row["stage"] == "replay" and row["task"] == spec["task"] and
            row["platform"] == ("cpu" if variant == PILOT else "BW1000_H") and
            row["torch"].split("+")[0] == "2.7.1" and math.isfinite(row["runtime_s"]) and row["runtime_s"] > 0
            and set(row["controls"]) == set(spec["active"]) and set(row["plant"]) == set(PANEL_FIELDS),
            "Wrong assignment, runtime, hardware or controller set")
    counts = 256 * 500
    for field, data in row["plant"].items():
        check_plant(data, len(spec["names"])*counts, field == "physical_flag")
    modes = ("native", "wide") if variant == PILOT else ("native", "host", "wide")
    for arm, x in row["controls"].items():
        require(set(x) == set(modes) | {"action_id", "state_id", "sparse_id"} and
                x["state_id"] == spec["active"][arm]["state_id"] and
                all(re.fullmatch("[0-9a-f]{64}", x[k]) for k in ("sparse_id", "action_id")),
                "Wrong fitted model or observation/command digest")
        for mode in modes:
            check_counter(x[mode], counts)
        same_hash = x["action_id"] == spec["actions"][spec["active"][arm]["index"]]
        require(not same_hash or not (x["native"]["finite_different"] or x["native"]["nonfinite_different"]),
                "Value mismatch despite matching command digests")
    return modes


def collect(specs, root, variant):
    folder = root/"replay"
    require({p.stem for p in folder.glob("*.json")} == {s["task"] for s in specs}, "Incomplete replay directory")
    found = []
    for s in specs:
        prev = json.loads((root/"inspection"/(s["task"]+".json")).read_bytes())
        require(prev["stage"] == "inspection" and prev["job_id"] == digest(s) and prev["task"] == s["task"],
                "Missing initial file inspection")
        item = json.loads((folder/(s["task"]+".json")).read_bytes())
        validate(s, item, variant)
        found.append(item)
    return found


def summarize(roster, inputs):
    require(digest(roster) == ROSTER_SHA and set(inputs) == {PILOT, MAIN}, "Unexpected scope")
    controls, charges = defaultdict(list), defaultdict(list)
    meta = dict(roster=ROSTER_SHA, observations={})
    for variant, jobs in ((MAIN, roster), (PILOT, roster[:6])):
        records = inputs[variant]
        require(len(records) == len(jobs), "Wrong number of replayed panels")
        fits = 0
        for job, data in zip(jobs, records, strict=True):
            modes = validate(job, data, variant)
            e = job["env"]
            for k, v in data["plant"].items():
                charges[variant, e, k].append(v)
            for arm, x in data["controls"].items():
                fits += 1
                exact = int(x["action_id"] == job["actions"][job["active"][arm]["index"]])
                for mode in modes:
                    controls[variant, e, arm, mode].append((x[mode], exact if mode == "native" else None))
        n = sum(len(j["names"]) for j in jobs)*256*500
        require((fits, n) == ((759, 159232000) if variant == MAIN else (12, 3072000)), "Wrong panel widths")
        meta["observations"][variant] = dict(jobs=len(jobs), policies=fits, charges=n, decisions=fits*256*500,
            process_seconds=math.fsum(r["runtime_s"] for r in records), digest=digest(records))
    commands, plant = [], []
    for (variant, e, arm, mode), group in sorted(controls.items()):
        expected = 1 if variant == PILOT else (37 if arm == "fir" else 72)
        require(len(group) == expected, "Wrong number of fixed models")
        total = {k: sum(x[k] for x, _ in group) for k in KEYS}
        total["max_abs"] = max((x["max_abs"] for x, _ in group if x["max_abs"] is not None), default=None)
        total["abs_sum"] = math.fsum(x["abs_sum"] for x, _ in group)
        check_counter(total, expected*256*500)
        commands.append(dict(plant=variant, env=e, arm=arm, precision=mode, fits=expected,
            equal_digests=sum(h for _, h in group) if mode == "native" else None, **total))
    for (variant, e, k), group in sorted(charges.items()):
        sums = {key: sum(x.get(key, 0) for x in group) if key in group[0] else None
                for key in ("values", "different", "nonfinite", "class_changed", "nan_pairs", "inf_pairs")}
        peak = max((x["max_abs"] for x in group if x.get("max_abs") is not None), default=None)
        plant.append(dict(plant=variant, env=e, quantity=k, panels=len(group), **sums, max_abs=peak))
    require(len(commands) == 60 and len(plant) == 30 and {r["env"] for r in commands} == set(TASKS) and
            {r["arm"] for r in commands} == set(ARMS), "Wrong summary coverage")
    return commands, plant, meta


def tables(results, out, host=None, accelerator=None):
    jobs = assignments(results)
    require((host is None) == (accelerator is None), "Supply both raw runs together")
    record = "replay.json.gz"
    if host is not None:
        rows = {PILOT: collect(jobs[:6], host, PILOT), MAIN: collect(jobs, accelerator, MAIN)}
    else:
        with gzip.open(results/"wave10_archive/actuation"/record, "rt", encoding="utf8") as f:
            rows = json.load(f)
    commands, plant, meta = summarize(jobs, rows)
    out.mkdir(parents=True, exist_ok=True)
    if host is not None:
        with (out/record).open("xb") as f:
            f.write(gzip.compress(json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":")).encode(),
                                  mtime=0))
    for name, data in (("commands", commands), ("plant", plant)):
        with (out/(name+".csv")).open("w", newline="", encoding="ascii") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(data)
    (out/"audit.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT/"results")
    ap.add_argument("--host", type=Path)
    ap.add_argument("--accelerator", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    tables(args.results, args.out or args.results/"wave10_archive/actuation", args.host, args.accelerator)
