"""Export independent ControlGym evidence only after global job closure.

One JSON record per task with all prefix arrays, even for failed trajectories.
The launcher stores no scores, so the initial completion gate is outcome-free.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm import wave10_cg_blocks as ex
from pde_wm.wave10.common import ident
from pde_wm.wave10.study import read_gz, write_gz
from scripts import run_wave10_cg_blocks as stage
from scripts.export_wave10_phase import require, read, raw, open_gzip
from scripts.export_wave10_poles import record, validate

ORIGIN = ("38026b554d2a25ddaf2b73759d5a387a5077b7d5",
          "f15aed2bcb6ceebd66a57000950f2a18fd895c14945c217b4cd08c683925d009")
PLAN = "a205a26bd0bbf69fafcde6d2fad0316fab7c24e4432bce708e7cb717968e76e9"
DEST = ROOT/"results/wave10_archive/cg_blocks"


def registry():
    proof = read(stage.PINS)
    jobs = [c for st in ex.STAGES for c in ex.recipes(st)]
    require((proof["git_commit"], proof["source_sha256"]) == ORIGIN, "Changed source receipt")
    require(proof["config_sha256"] == ident(jobs) == PLAN and proof["plan_id"] == ident(ex.design())
            and proof["protocol_sha256"] == ex.previous.lf_digest(ex.DOCUMENT), "Changed registration")
    require(len(jobs) == proof["jobs"] == len({c["experiment_id"] for c in jobs}) == 2112, "Wrong job count")
    table = defaultdict(list)
    for c in jobs:
        table[c["env"]].append(c)
    return table, proof


def checkpoint(c, data):
    if c["stage"] == "prepare":
        return None
    if c["stage"] != "eval":
        return data["training"]["state_id"]
    return data.get("observer_id") or data.get("dynamics_id") or data.get("state_id")


def check(c, entry):
    validate(c, entry, ORIGIN)
    require(entry["status"] == "complete" and not entry["failure_reason"] and entry["exit_code"] == 0,
            "Unfinished job")
    for old in entry["earlier_attempts"]:
        validate(c, old, ORIGIN)
        require(old["status"] == "failed" and old["failure_reason"], "Missing reason for retry")
    data = entry["data"]
    require(data["task"] == c and entry["metrics"]["plan_id"] == c["plan_id"]
            and entry["metrics"]["canonical_sha256"] == ident(data), "Damaged dataset, fit or rollout")
    require(entry["environment"] == c["env"] and entry["dataset_seed"] == c["ds"]
            and entry["hypothesis"] == c["hypothesis"] and
            entry["training_seed"] == (None if c["stage"] == "prepare" else c["seed"]) and
            entry["evaluation_seed"] == data.get("evaluation_seed", data.get("protocol_info", {}).get("evaluation_seed"))
            and entry["checkpoint"] == checkpoint(c, data), "Incorrect top-level provenance")
    if c["stage"] != "prepare":
        require(entry["checkpoint"] and len(entry["checkpoint"]) == 64, "Missing model digest")


def collect(root, c):
    row, attempt = record(root/"jobs"/c["experiment_id"], c, ORIGIN)
    p = attempt/"batch.json"
    require(ex.previous.lf_digest(p) == row["metrics"]["file_sha256"], "Original file has changed")
    data = read(p)
    row.update(data=data, hypothesis=c["hypothesis"], environment=c["env"], dataset_seed=c["ds"],
               training_seed=None if c["stage"] == "prepare" else c["seed"],
               evaluation_seed=data.get("evaluation_seed", data.get("protocol_info", {}).get("evaluation_seed")),
               checkpoint=checkpoint(c, data))
    check(c, row)
    return raw(row)


def closure(root, groups, workers):
    """Read only input assignments and launcher status up to this point."""
    all_jobs = {c["experiment_id"]: c for rows in groups.values() for c in rows}
    observed = {p.name for p in (root/"jobs").iterdir() if p.is_dir()}
    require(set(all_jobs) == observed and len(observed) == 2112, "Missing or unregistered jobs")

    def one(key):
        d = root/"jobs"/key
        r = read(d/"status.json")
        validate(all_jobs[key], r, ORIGIN)
        require(r["status"] == "complete" and r["exit_code"] == 0 and not r["failure_reason"]
                and not (d/"active").exists(), f"Open reservation {key}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(one, sorted(all_jobs)):
            pass


def export(root, out, workers):
    groups, proof = registry()
    closure(root, groups, workers)
    inputs = read(root/"preflight.json")
    require(inputs["lock"] == proof, "Input protocol differs")
    out.mkdir(exist_ok=True, parents=True)
    write_gz(out/"preflight.json.gz", inputs)
    shards = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for env, rows in groups.items():
            h = hashlib.sha256()
            with open_gzip(out/(env+".jsonl.gz")) as f:
                for line in pool.map(lambda c: collect(root, c), rows):
                    h.update(line)
                    f.write(line)
            shards[env] = dict(jobs=len(rows), sha256=h.hexdigest())
            print(env, len(rows), flush=True)
    doc = dict(lock=proof, jobs=2112, preflight_sha256=ident(inputs), shards=shards)
    (out/"manifest.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")


def records(out):
    groups, proof = registry()
    manifest = read(out/"manifest.json")
    inputs = read_gz(out/"preflight.json.gz")
    require(manifest["lock"] == inputs["lock"] == proof and manifest["preflight_sha256"] == ident(inputs)
            and manifest["jobs"] == 2112 and set(manifest["shards"]) == set(groups), "Manifest differs")
    banks = {}
    for env, rows in groups.items():
        h = hashlib.sha256()
        with gzip.open(out/(env+".jsonl.gz"), "rb") as f:
            for c, line in zip(rows, f, strict=True):
                h.update(line)
                entry = json.loads(line)
                check(c, entry)
                if c["stage"] == "prepare":
                    banks[f"{env}_{c['ds']}"] = entry["data"]["protocol_info"]
                yield entry
        require(manifest["shards"][env] == dict(jobs=len(rows), sha256=h.hexdigest()), "Changed public records")
    require(inputs["check"] == ex.eligible(inputs["history"], banks), "Invalid eligibility claim")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=stage.STUDY)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        export(args.root, args.out, args.workers)
    print("Verified", sum(1 for _ in records(args.out)), "ControlGym jobs")
