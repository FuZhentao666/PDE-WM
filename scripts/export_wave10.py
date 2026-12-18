#!/usr/bin/env python3
"""Export replayable, lightweight public logs without raw fields or trained weights."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pde_wm.wave10.internal_study import RESERVED
from pde_wm.wave10.replication import REPLICA_DATA
PROTECTED_IDS = frozenset(map(str,RESERVED))
ROOT = Path(os.getenv("WAVE10_OUTPUT", "outputs/wave10"))
BASE = "27ae684fb0f7dcd098eb767501f75c7b51cc9fff"


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return x


def jsonline(record):
    return json.dumps(record, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode() + b"\n"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ts(x):
    return dt.datetime.fromisoformat(x)


def stamp(seconds):
    return dt.datetime.fromtimestamp(seconds, tz=dt.timezone.utc).isoformat(timespec="seconds")


def original(path):
    eid = path.stem
    if eid.startswith("retry_"):
        return None
    retry = path.with_name("retry_"+path.name)
    now = retry if retry.exists() else path
    begun, node, _, command = now.read_text().strip().split(" ", 3)
    args = shlex.split(command)
    arg = dict(zip(args[1::2], args[2::2]))
    seed = int(arg["--seed"])
    if "generate_datasets" in command:
        kind = "generation"
        env = arg["--env"]
        data_seed = seed
        train_seed = None
        out = Path(arg["--out-dir"])/(env+"_dataset.pt")
    elif "run_experiment" in command:
        kind = "legacy"
        src = Path(arg["--dataset"])
        env = src.stem.removesuffix("_dataset")
        data_seed = int(src.parent.name[1:])
        train_seed = seed
        out = Path(arg["--out-dir"])/(env+"__"+arg["--method"]+f"__seed{seed}")/"checkpoint.pt"
    else:
        kind = "e4_original"
        env = arg["--env"]
        data_seed = int(Path(arg["--dataset"]).parent.name[1:])
        train_seed = seed
        out = Path(arg["--out-dir"])/"e4_long_summary.json"
    pid = int(now.with_suffix(".pid").read_text().strip())
    code = end = None
    ex = now.with_suffix(".exit")
    if ex.exists():
        code, end = ex.read_text().strip().split()
        code = int(code)
    observed = out.is_file() and out.stat().st_size > 0
    if end is None and observed:
        end = stamp(out.stat().st_mtime)
    ok = observed and code in (None, 0)
    status = "complete" if ok else ("failed" if code is not None else "running")
    metrics = {}
    if kind == "e4_original" and ok:
        r = load(out)["records"][0]
        metrics = clean({k: r[k] for k in ("gains_by_step", "phys_blowup_rate", "latent_blowup_rate",
                                           "first_failure_step_min", "mean_action_sq")})
    if kind == "legacy" and ok and out.with_name("summary.json").is_file():
        r = load(out.with_name("summary.json"))
        metrics = {k: r.get(k) for k in ("best_epoch", "best_val_loss")}
    cfg = dict(kind=kind, env=env, ds=data_seed, seed=train_seed, method=arg.get("--method", arg.get("--methods")),
               schedule=arg.get("--schedules"), command=command)
    attempt = []
    if now != path:
        attempt = [dict(started=path.read_text().split()[0], pid=int(path.with_suffix(".pid").read_text()),
                        status="interrupted", failure_reason="node_replaced_or_waiting_for_dependency")]
    return dict(experiment_id=eid, git_commit=BASE, configuration=cfg, device="cpu", node=node,
                hypothesis="Recreate the historical CPU protocol on regenerated data.",
                dataset_seed=data_seed, training_seed=train_seed, evaluation_seed=9600 if kind=="e4_original" else None,
                environment=env, pid=pid, checkpoint=str(out) if kind=="legacy" else None, metrics=metrics,
                status=status, started=begun, ended=end, exit_code=code, previous_attempts=attempt,
                evidence="exit_and_artifact" if code is not None else "artifact_mtime_or_pending",
                failure_reason="exit_or_missing_output" if status=="failed" else None,
                runtime=round((ts(end)-ts(begun)).total_seconds(), 2) if end else None,
                artifact_path=out.as_posix(), log=now.with_suffix(".log").as_posix())


def read_job(path):
    r = load(path)
    c = r["configuration"]
    m = r.setdefault("metrics", {})
    prior = []
    for d in sorted(path.parent.glob("attempt_*")):
        if d.name == Path(r["artifact_path"]).name:
            continue
        failed = d/"interrupted.json"
        if not failed.is_file():
            failed = d/"run.json"
        v = load(failed) if failed.is_file() else {}
        prior.append({k: v.get(k) for k in ("status", "started", "ended", "pid", "node",
                                             "exit_code", "failure_reason", "runtime", "artifact_path")})
    r.update(previous_attempts=prior, environment=c.get("env"), dataset_seed=c.get("ds"),
             training_seed=c.get("seed"), evaluation_seed=m.get("evaluation_seed", m.get("eval_seed")),
             hypothesis=c.get("hypothesis"), checkpoint=m.get("checkpoint", m.get("path") if c["kind"] in
                                                            ("observer","fir","load_filter","continuation","train") else None),
             log=r["artifact_path"] + "/run.log")
    if c["kind"]=="train" and m.get("env") and m.get("method"):
        r["checkpoint"]=str(ROOT/"matched"/f"{c['env']}_d{c['ds']}"/
                            f"{m['env']}__{m['method']}__seed{m['seed']}"/"checkpoint.pt")
    if c["kind"]=="panel":
        r["checkpoint"]={k:ref["path"] for k,ref in m.get("observer",{}).items() if "path" in ref}
    # Keep only relative paths. Task arguments and the concrete device are recorded separately.
    r.pop("launch", None)
    return r


def compress(path, rows):
    h = hashlib.sha256()
    n = 0
    with path.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=6) as z:
        for row in rows:
            c = row.get("configuration",{})
            if c.get("kind") in ("panel","eval") and "preregistration" in c:
                from pde_wm.wave10.public_arrays import pack
                row=pack(row)
            b = jsonline(row)
            h.update(b)
            z.write(b)
            n += 1
    return dict(records=n, bytes=path.stat().st_size, uncompressed_sha256=h.hexdigest())


def partition(row):
    c = row["configuration"]
    env = c.get("env", "unknown")
    if c.get("ds") in REPLICA_DATA:
        block = REPLICA_DATA.index(c["ds"])//4
        return f"replica_{env}_{block}"
    if c.get("ds") in RESERVED:
        phase = c["preregistration"]["phase"].removeprefix("internal_")
        label = phase if c["kind"] in ("eval","panel") else "inputs"
        return f"confirm_{env}_{c['ds']}_{label}"
    if c["kind"] in ("eval","replay","panel","physical","feedback_eval","switch","transport","withdrawal_refine"):
        if c.get("cohort") == "e4":
            return "e4"
        return "dev_" + env
    return "procedures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT/"public")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--development",action="store_true",help="Exclude both protected series before opening results")
    args = ap.parse_args()
    if args.final and args.development:
        raise ValueError("A development-only ledger cannot be final")
    def admissible(d):
        return not args.development or (not d.parent.name.startswith("external_confirm_")
                 and not set(d.parent.name.split("_")).intersection(PROTECTED_IDS))
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    directory = out/"wave10_archive"/"records"
    directory.mkdir(exist_ok=True, parents=True)
    current = stamp(dt.datetime.now().timestamp())
    entries = collections.defaultdict(list)
    counts = collections.Counter()
    failures, earlier, active = [], [], []
    ids = set()
    def collect(r):
        if not r:
            return
        if r["experiment_id"] in ids:
            raise ValueError("Duplicate experiment identifier")
        ids.add(r["experiment_id"])
        counts[r["configuration"]["kind"], r["status"]] += 1
        if r["status"] == "running":
            active.append(r["experiment_id"])
        if r["status"] == "failed":
            failures.append(r["experiment_id"])
        if r["previous_attempts"]:
            earlier.append(r["experiment_id"])
        entries[partition(r)].append(r)
    with ThreadPoolExecutor(6) as pool:
        for r in pool.map(original, sorted((ROOT/"initial").glob("*.args"))):
            collect(r)
        for r in pool.map(read_job, sorted(filter(admissible,(ROOT/"jobs").glob("*/status.json")))):
            collect(r)
    if args.final and active:
        raise ValueError(f"Still running {len(active)} jobs")
    files = {}
    for key, values in sorted(entries.items()):
        path = directory/(key+".jsonl.gz")
        files[path.relative_to(out).as_posix()] = compress(path, values)
    protocols = [load(p) for p in sorted((ROOT/"matched").glob("*/protocol.json"))
                 if not args.development or p.parent.name.endswith(("_d42","_d202709","_d361027"))]
    path = directory/"protocols.jsonl.gz"
    files[path.relative_to(out).as_posix()] = compress(path, protocols)
    summary = dict(status="final" if args.final else "in_progress", snapshot_utc=current,
                   base=BASE, jobs=len(ids),
                   counts={f"{k}.{s}":v for (k,s),v in sorted(counts.items())},
                   prior_attempts=earlier, failed=failures, running_count=len(active),
                   interpretation="One JSON object per job in compressed shards, with original configuration, "
                                  "source revision, device, runtime, hashes, attempt evidence, and metrics. "
                                  "Counts include shared inputs and deterministic checks. They are not sample sizes.",
                   reader="pde_wm.wave10.records.read_records restores losslessly packed arrays in confirmation jobs.",
                   paths="Paths within shards are relative to the production checkout. "
                         "Raw traces, logs, weights and serialized datasets stay outside Git.",
                   files=files)
    (out/"wave10_manifest.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(summary["counts"], len(earlier), "with earlier attempts", flush=True)


if __name__ == "__main__":
    main()
