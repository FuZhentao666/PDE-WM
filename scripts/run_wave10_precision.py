"""Run the preassigned Jets precision blocks as a separate two-stage study."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    home = Path(os.getenv("WAVE10_PRECISION", "outputs/wave10_precision"))
    os.environ.update(WAVE10_OUTPUT=str(home), WAVE10_DATA=str(home/"data"))

from pde_wm import wave10_precision as s
from scripts import run_wave10_orchestrator as runner

DOC = ROOT/"docs/WAVE10_JETS_PRECISION.md"
LOCK = ROOT/"results/wave10_archive/planning/jets_precision_lock.json"
HERE = Path(__file__).resolve()
BASE, ORIGINAL = runner.HERE, runner.source
JOBS = s.FOLDER/"jobs"
CLEAR = s.FOLDER/"clearance.json"
need = s.need


def ident(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source():
    old = runner.HERE
    try:
        runner.HERE = HERE
        meta = ORIGINAL()
    finally:
        runner.HERE = old
    extra = {p.relative_to(ROOT).as_posix(): digest(p) for p in
             (BASE, DOC, ROOT/"pde_wm/wave10_precision.py", ROOT/"pde_wm/utils/runtime.py")}
    return dict(git_commit=meta["git_commit"], source_sha256=ident([meta["source_sha256"], extra]))


def roster(stage):
    return list(s.tasks(stage, digest(DOC)))


def pins():
    tasks = [job for stage in s.ROLES for job in roster(stage)]
    need(len({job["experiment_id"] for job in tasks}) == len(tasks) == 640 and s.streams() == 262400,
         "Assignment collision")
    return dict(**source(), jobs=len(tasks), blocks=320, protocol_sha256=digest(DOC),
                config_sha256=ident(tasks), earlier=s.SOURCES)


def validate():
    lock = runner.read(LOCK)
    need(pins() == lock, "Use the pinned Jets study revision and recipe")
    return lock


def previous(path=None):
    seen = set()
    for name, parent in s.SOURCES.items():
        if path is None:
            raw = runner.read(Path("outputs")/("wave10_"+name)/"preflight.json")
        else:
            with gzip.open(path/name/"preflight.json.gz", "rb") as f:
                raw = json.load(f)
        need(raw.pop("sha256") == parent == ident(raw), "Previous start ledger changed")
        seen.update(raw.get("earlier", {}).get(s.ENV, []))
        for key, entry in raw["banks"].items():
            if key.startswith(s.ENV+"_"):
                seen.update(entry["starts"])
    need(len(seen) >= 73928, "Earlier inputs missing")
    return seen


def completed(config, lock, root=JOBS):
    folder = root/config["experiment_id"]
    r = runner.read(folder/"status.json")
    need(not (folder/"active").exists() and r["configuration"] == runner.read(folder/"config.json") == config
         and r["status"] == "complete" and r["exit_code"] == 0 and r["failure_reason"] is None
         and r["device"] == config["device"] and all(r[k] == lock[k] for k in ("git_commit", "source_sha256")),
         "Incomplete or altered assignment")
    home = folder/Path(r["artifact_path"]).name
    need(home.parent == folder and home.name.startswith("attempt_") and runner.read(home/"run.json") == r
         and r["metrics"] == runner.read(home/"metrics.json"), "Unverified attempt")
    return r


def clear(path):
    lock = validate()
    seen = previous(path)
    earlier = len(seen)
    entries = []
    for c in roster("prepare"):
        m = completed(c, lock)["metrics"]
        s.unique(m["starts"], seen)
        entries.append(ident(m))
    need(len(set(entries)) == len(s.BLOCKS) and len(seen)-earlier == 337920, "Preparation incomplete")
    doc = dict(publication=lock, prepare=entries, earlier=earlier, unique=len(seen)-earlier, streams=s.streams())
    data = dict(**doc, sha256=ident(doc))
    if CLEAR.exists():
        need(runner.read(CLEAR) == data, "Changed preparation ledger")
    else:
        runner.dump(CLEAR, data)
    print("Verified earlier, fresh, streams, ledger", earlier, doc["unique"], doc["streams"], data["sha256"])


def clearance(lock):
    data = runner.read(CLEAR)
    need(data.pop("sha256") == ident(data) and data["publication"] == lock and data["unique"] == 337920
         and len(set(data["prepare"])) == len(data["prepare"]) == 320, "Invalid clearance")
    return data["prepare"]


def worker(c, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lock = validate()
    stage = c["stage"]
    need(c in roster(stage), "Unassigned block")
    if stage == "prepare":
        metrics = s.prepare(out, c)
    else:
        idx = c["block"]
        ledger = clearance(lock)
        earlier = completed(roster("prepare")[idx], lock)["metrics"]
        need(ident(earlier) == ledger[idx], "Preparation changed")
        metrics = s.evaluate(out, c, earlier)
    runner.dump(out/"metrics.json", metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--pins", action="store_true")
    p.add_argument("--clear", action="store_true")
    p.add_argument("--history", type=Path, help="Earlier public archive for a fresh reproduction")
    p.add_argument("--stage", choices=s.ROLES, default="prepare")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--worker", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--cards", type=int, nargs="+")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--stall", type=int, default=7200)
    p.add_argument("--retries", type=int, default=1)
    a = p.parse_args()
    if a.worker:
        return worker(runner.read(a.worker), a.out)
    if a.pins:
        return print(json.dumps(pins(), indent=2))
    if a.plan:
        return print(json.dumps({k: roster(k) for k in s.ROLES}, indent=2))
    if a.clear:
        return clear(a.history)
    lock = validate()
    if a.stage == "evaluate":
        clearance(lock)
        need(a.cards and min(a.cards) >= 0 and len(set(a.cards)) == len(a.cards), "Need dedicated cards")
        a.slots = len(a.cards)
    need(a.slots > 0 and a.retries >= 0 and a.stall > 0, "Invalid resource setting")
    tasks = roster(a.stage)
    if a.pilot:
        tasks = tasks[:2]
    else:
        for c in tasks[:2]:
            completed(c, lock)
    runner.JOBS = JOBS
    runner.source = source
    runner.HERE = HERE
    print(runner.timestamp(), runner.NODE, a.stage, len(tasks), flush=True)
    if runner.dispatch(tasks, a):
        raise SystemExit(1)
    for c in tasks:
        completed(c, lock)
    print("Verified", a.stage, len(tasks))


if __name__ == "__main__":
    main()
