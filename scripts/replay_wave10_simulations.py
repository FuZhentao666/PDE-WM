#!/usr/bin/env python3
"""Plan or replay the published Wave 10 jobs from an ordinary full Git clone."""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import re
import socket
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pde_wm.wave10.internal_study import ALL_PHASES

BASE = "27ae684fb0f7dcd098eb767501f75c7b51cc9fff"
CG = "1892ad511298608b8e77d25543420577556f91c0"
STUDY = "075900e8ea3c4344addde153d12f7dbb782c9d19"
OUTPUT = Path("outputs/wave10")
ORCHESTRATOR = "scripts/run_wave10_orchestrator.py"
CLI = ("generation", "legacy", "e4_original")
FROZEN = ("external_confirm_prepare", "external_confirm_train", "external_confirm_observer",
          "external_confirm_eval", *ALL_PHASES)
PHASES = (*CLI, "prepare", "bank", "train", "design", "teach", "remeasure", "observer",
          "fir", "load_filter", "continuation", "feedback", "eval", "decision", "physical",
          "panel", "replay", "switch", "withdrawal_refine", "transport",
          "external_prepare", "external_train", "external_pilot", "external_eval",
          "external_candidate_train", "external_candidate_eval", *FROZEN)

# Independent of outcome values, attempt numbers, timings and machine names. Each digest
# authenticates ALL (reported commit, source digest, id, configuration) tuples in a series.
PINS = {
    "cli": (76, "7351d63abaa312452a0abe633a7fb296a8b9c57f27816fcbeb0a3ff4d4870cc4"),
    "development": (5677, "9c69b0e951839aa67af7c928ff3684448f8da741ce343b775344963c364671c5"),
    "external": (462, "54e2529e2a65fb18ee90439afdb22371817c051b9afdd25c0a30801953108200"),
    "external-confirm": (720, "b729547d5b60905e8913ff657391c23714aa9208a0aa385030384e91ce5b6a1f"),
    "internal": (22187, "414e07e06dead632f3b1801ec84aaf52a7bcd7e26a932db8a39e05530a7d1207"),
    "replica": (3520, "ce5d7699ab029e786e98c7bbad87f055ebf9da0853c8aed9d4870e9238a9e436"),
}
BATCHES = {
    "all": tuple(PINS), "generation": ("cli",), "legacy": ("cli",),
    "development": ("cli", "development"), "external": ("external",),
    "external-confirm": ("external-confirm",), "internal": ("cli", "internal"),
    "replica": ("cli", "internal", "replica"),
}

# Hot deployments sometimes retained a previous Git label. These are lookup keys only.
# Verify the entire SHA-256 from the actual archive before starting any job.
DEPLOYED = {
    "2a7150a5bc87": "f622e14935edac136432e5675920a822d40db2b0",
    "9fb0adb96ec5": "cf912a62ba173f7e5bb2d61b987edf3fbb3061be",
    "89439435cab2": "37e34d6048729a9212c0967f46f690ed3f6dbcf3",
    "e428e9aba4e8": "992c9009b9d035a0325e70b898317ad96adeef00",
    "880e9469f8b0": "31e0ac64965762a0da834f3df9cb7b2ce654d874",
    "b20704b3fe97": "5e93b2132e1da7feb1ea4bb882285896dc0b0a98",
    "72ed5cabea7f": "68f2835a5b79586126ff500a5367785c23c88d56",
    "e4edf43ce527": "37a72ee88ab79c54b653ae9c568fc484b4401238",
}


class Job(NamedTuple):
    git_commit: str
    source_sha256: str | None
    experiment_id: str
    configuration: dict

    @property
    def revision(self):
        return DEPLOYED.get((self.source_sha256 or "")[:12], self.git_commit)

    @property
    def phase(self):
        c = self.configuration
        k = c["kind"]
        if "preregistration" in c:
            return c["preregistration"]["phase"]
        if k.startswith("external"):
            return k + "_" + c["stage"]
        if k == "teach" and (c.get("collect_grid") or c.get("collect_harmonics")):
            return "remeasure"
        return k

    @property
    def series(self):
        if self.phase in CLI:
            return "cli"
        if self.phase in FROZEN:
            return "external-confirm" if self.phase.startswith("external_") else self.phase.split("_")[0]
        return "external" if self.phase.startswith("external_") else "development"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def fingerprint(jobs):
    h = hashlib.sha256()
    for j in sorted(jobs, key=lambda x: x.experiment_id):
        h.update(canonical(j))
    return len(jobs), h.hexdigest()


def read_jobs(results, batch):
    manifest = json.loads((results / "wave10_manifest.json").read_bytes())
    if manifest["base"] != BASE or batch == "all" and manifest["status"] != "final":
        raise ValueError("Expected the published Wave 10 manifest")
    allowed = {"development": ("dev_", "e4"), "internal": ("confirm_",),
               "replica": ("confirm_", "replica_")}.get(batch, ())
    total = 0
    for name, spec in manifest["files"].items():
        if not re.fullmatch(r"wave10_archive/records/[a-zA-Z0-9_]+\.jsonl\.gz", name):
            raise ValueError("Unexpected manifest path")
        stem = Path(name).name.split(".")[0]
        if stem == "protocols" or (batch != "all" and stem != "procedures" and not stem.startswith(allowed)):
            continue
        path = (results / name).resolve()
        if not path.is_relative_to(results.resolve()):
            raise ValueError("Shard outside the archive")
        h, n = hashlib.sha256(), 0
        with gzip.open(path, "rb") as f:
            for line in f:
                h.update(line)
                n += 1
                row = json.loads(line)
                yield Job(row["git_commit"], row.get("source_sha256"), row["experiment_id"], row["configuration"])
        if n != spec["records"] or h.hexdigest() != spec["uncompressed_sha256"]:
            raise ValueError(f"Corrupted shard {name}")
        total += n
    if batch == "all" and total != manifest["jobs"]:
        raise ValueError("Incomplete archive")


def initial_args(job):
    """Rebuild the three historical CLIs with fixed options and relative paths."""
    c = job.configuration
    env, ds, seed, m, schedule = (c[k] for k in ("env", "ds", "seed", "method", "schedule"))
    specs = {"ks1d_burnin": (400, 20, 8, .02, 32), "ns2d_jets_switch": (256, 16, 36, .02, 32),
             "ns2d_turb_switch": (400, 16, 16, .03, 64), "ns2d_jets": (1000, 16, 36, .02, 32)}
    if (job.git_commit != BASE or env not in specs or ds not in (42, 202709) or
            not re.fullmatch("[a-zA-Z0-9_]+", job.experiment_id)):
        raise ValueError("Invalid historical task")
    data = f"data/wave10/d{ds}"
    src = f"{data}/{env}_dataset.pt"
    weights = "outputs/wave10/legacy"
    if job.phase == "generation":
        count, horizon, sensors, noise, val = specs[env]
        cmd = (f"scripts/generate_datasets.py --env {env} --out-dir {data} --total-trajs {count} "
               f"--horizon {horizon} --num-sensors {sensors} --noise-std {noise} --val-trajs {val} "
               f"--test-trajs 64 --seed {ds} --device cpu")
        artifact = src
    else:
        methods = ("res_ph_cayley", "res_gru_rssm", "res_linear_exact")
        if ds != 42 or seed not in (42, 43, 44) or m not in (*methods, "DMDc_KF_LQR"):
            raise ValueError("Invalid historical intervention")
        if job.phase == "legacy" and m in methods:
            epochs = 0 if m == "res_linear_exact" else 60
            warmup = " --warmup-epochs 5" if epochs or env == "ns2d_turb_switch" else ""
            cmd = (f"scripts/run_experiment.py --dataset {src} --method {m} --out-dir {weights} "
                   f"--epochs {epochs}{warmup} --batch-size 32 --planner-cost decode --mpc-mode grad "
                   f"--plan-horizon 6 --grad-steps 20 --seed {seed} --device cpu")
            artifact = f"{weights}/{env}__{m}__seed{seed}/checkpoint.pt"
        elif job.phase == "e4_original" and schedule in ("drift", "multi_jump", "stationary"):
            out = f"outputs/wave10/e4/{job.experiment_id}"
            cmd = (f"scripts/run_wave9_long_closed_loop.py --env {env} --dataset {src} --ckpt-dir {weights} "
                   f"--out-dir {out} --seed {seed} --horizons 500 --schedules {schedule} --methods {m} "
                   "--n-h500 32 --device cpu")
            artifact = out + "/e4_long_summary.json"
        else:
            raise ValueError("Unknown historical command")
    if cmd != c["command"]:
        raise ValueError(f"Unexpected historical arguments for {job.experiment_id}")
    return cmd.split(), artifact


def plan(rows, batch):
    parts, seen = defaultdict(list), set()
    for j in rows:
        if j.experiment_id in seen:
            raise ValueError("Duplicate experiment ID")
        seen.add(j.experiment_id)
        if j.series in BATCHES[batch]:
            parts[j.series].append(j)
    groups = defaultdict(list)
    for series in BATCHES[batch]:
        if fingerprint(parts[series]) != PINS[series]:
            raise ValueError(f"Missing or altered assignments or source labels in {series}")
        for j in parts[series]:
            if batch == "generation" and j.phase != "generation":
                continue
            if batch in ("internal", "replica") and series == "cli":
                if j.phase != "generation" or j.configuration["env"] == "ns2d_jets":
                    continue
            if batch == "replica" and series == "internal" and j.phase != "internal_generate":
                continue
            if series == "cli":
                initial_args(j)
            groups[j.phase, j.revision, j.configuration.get("device", "cpu")].append(j)
    ordered = {}
    done = set()
    for key in sorted(groups, key=lambda k: (PHASES.index(k[0]), *k[1:])):
        jobs = sorted(groups[key], key=lambda j: j.experiment_id)
        if any("source" in j.configuration and j.configuration["source"] not in done for j in jobs):
            raise ValueError(f"Missing prior trajectory for {key}")
        done.update(j.experiment_id for j in jobs)
        ordered[key] = jobs
    return ordered


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=REPO,
                                   env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})


def archive(rev):
    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("Invalid source revision")
    data = git("archive", "--format=tar", rev, "pde_wm", "scripts", "docs")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for item in tar:
            p = item.name
            if item.isdir():
                continue
            if not item.isfile() or not re.fullmatch(r"(?:[\w.-]+/)*[\w.-]+", p) or ".." in p.split("/"):
                raise ValueError("Unsafe source archive")
            if (p.startswith("pde_wm/") and p.endswith(".py") or p in (
                    ORCHESTRATOR, "scripts/run_experiment.py", "scripts/generate_datasets.py",
                    "scripts/run_wave9_long_closed_loop.py", "scripts/run_pdebench_eval.py",
                    "docs/WAVE10_INTERNAL_PREREGISTRATION.md", "docs/WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md")):
                files[p] = tar.extractfile(item).read()
    return files


def source_digest(files):
    """Reconstruct orchestrator.source() without importing or executing historical code."""
    paths = [ORCHESTRATOR, *sorted(p for p in files if re.fullmatch("pde_wm/wave10/[^/]+[.]py", p)),
             "scripts/run_experiment.py", "scripts/run_wave9_long_closed_loop.py",
             "pde_wm/models/route_b_ph_wm.py", "pde_wm/envs/spectral_control_envs.py"]
    lock = "docs/WAVE10_INTERNAL_PREREGISTRATION.md"
    if lock in files:
        paths.extend([lock, "scripts/generate_datasets.py"])
    h = hashlib.sha256()
    for p in paths:
        h.update(p.encode() + b"\0" + files[p].replace(b"\r\n", b"\n"))
    return h.hexdigest()


def verify_sources(groups):
    history = set(git("rev-list", "HEAD").decode().splitlines())
    required = defaultdict(set)
    for jobs in groups.values():
        for j in jobs:
            if j.git_commit not in history or j.revision not in history:
                raise ValueError(f"Missing ancestor for {j.experiment_id}. Use a full clone")
            required[j.revision].add(j.source_sha256)
    sources = {}
    for rev, expected in required.items():
        files = archive(rev)
        if expected != {None if rev == BASE else source_digest(files)}:
            raise ValueError(f"Source content mismatch at {rev}")
        sources[rev] = files
    return sources


def environment(root, revision):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "WAVE10_", "PYTHON"))}
    env.update(GIT_CEILING_DIRECTORIES=str(root), WAVE10_COMMIT=revision,
               WAVE10_OUTPUT=OUTPUT.as_posix(), WAVE10_DATA="data/wave10", PYTHONSAFEPATH="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    return env


def prepare_root(root, groups, sources, resume):
    if root.is_relative_to(REPO):
        raise ValueError("Choose a new --run-root outside this checkout")
    manifest = root / "replay.jsonl"
    for p in (manifest, root / "groups.jsonl", root / "data/wave10", root / OUTPUT, root / "sources"):
        if p.resolve() != p:
            raise ValueError(f"Unexpected redirection in private replay path {p}")
    expected = b"".join(canonical(dict(**j._asdict(), phase=phase, replay_commit=rev))
                        for (phase, rev, _), jobs in groups.items() for j in jobs)
    if resume:
        if not manifest.is_file() or manifest.read_bytes() != expected:
            raise ValueError("Resume requires the same private replay directory and plan")
    else:
        root.mkdir(parents=True, exist_ok=False)
        manifest.write_bytes(expected)
    for rev, files in sources.items():
        dest = root / "sources" / rev
        if dest.resolve() != dest:
            raise ValueError(f"Unexpected source redirection {dest}")
        if dest.exists():
            for p in dest.rglob("*"):
                if p.is_symlink() or (p.is_file() and p.relative_to(dest).as_posix() not in files):
                    raise ValueError(f"Unexpected file in {dest}")
        for name, data in files.items():
            p = dest / name
            if p.exists():
                if p.read_bytes() != data:
                    raise ValueError(f"Changed replay source {p}")
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(data)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def initial_job(root, job, lock=()):
    argv, artifact = initial_args(job)
    folder = root / OUTPUT / "initial"
    prefix = folder / job.experiment_id
    receipt = prefix.with_suffix(".sha256")
    result = root / artifact
    if not receipt.exists():
        # Keep all logs, including failures. Mirror the latest .args/.exit files
        # at the conventional location for scripts/export_wave10.py.
        attempt = folder / "attempts" / job.experiment_id / str(time.time_ns())
        attempt.mkdir(parents=True)
        env = environment(root, BASE)
        env.update(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="")
        started = now()
        with (attempt / "run.log").open("xb") as stream:
            cmd = [sys.executable, "-I", "-B", "-u", str(root / "sources" / BASE / argv[0]), *argv[1:]]
            with subprocess.Popen(cmd, cwd=root, env=env, pass_fds=lock,
                                  stdout=stream, stderr=subprocess.STDOUT) as child:
                (attempt / "run.args").write_text(f"{started} {socket.gethostname()} {child.pid} {' '.join(argv)}\n")
                (attempt / "run.pid").write_text(str(child.pid))
                rc = child.wait()
        (attempt / "run.exit").write_text(f"{rc} {now()}\n")
        for p in attempt.iterdir():
            prefix.with_suffix(p.suffix).write_bytes(p.read_bytes())
        if rc or not result.is_file() or not result.stat().st_size:
            raise RuntimeError(f"Check {attempt / 'run.log'}")
        if job.phase == "e4_original" and len(json.loads(result.read_bytes())["records"]) != 1:
            raise ValueError(f"Missing historical E4 evaluation {job.experiment_id}")
    with result.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if receipt.exists() and receipt.read_text() != digest:
        raise ValueError(f"Changed historical artifact {artifact}")
    if not receipt.exists():
        receipt.write_text(digest)


# A fresh interpreter isolates module globals and paths for each historical version.
# The frozen phases use their original main(), including all registration/preflight gates.
DRIVER = """
import json, os, runpy, sys, types
o = runpy.run_path(sys.argv[1])
p = json.load(sys.stdin)
if o["source"]() != p["source"]:
    raise ValueError("Wrong worker source")
if p["frozen"]:
    expected = list(o["recipe"](p["phase"]))
    if sorted(expected, key=lambda x: x["experiment_id"]) != p["tasks"]:
        raise ValueError("Frozen phase differs from the published configurations")
    sys.argv = [sys.argv[1], "--phase", p["phase"], "--slots", str(p["slots"])]
    if p["cards"]:
        sys.argv.extend(["--cards", *map(str, p["cards"])])
    raise SystemExit(o["main"]())
if hasattr(os, "nice") and os.nice(0) < 15:
    os.nice(15 - os.nice(0))
options = types.SimpleNamespace(slots=p["slots"], cards=p["cards"], retries=1, stall=3600)
raise SystemExit(int(bool(o["dispatch"](p["tasks"], options))))
"""


def dispatch(root, key, jobs, slots, cards, lock=()):
    phase, rev, device = key
    if phase in CLI:
        with ThreadPoolExecutor(max_workers=slots) as pool:
            list(pool.map(lambda j: initial_job(root, j, lock), jobs))
        return
    cards = cards if device == "cuda" else []
    source = dict(git_commit=rev, source_sha256=jobs[0].source_sha256)
    payload = dict(source=source, phase=phase, frozen=phase in FROZEN, tasks=[j.configuration for j in jobs],
                   cards=cards, slots=min(slots, len(cards)) if cards else slots)
    script = root / "sources" / rev / ORCHESTRATOR
    subprocess.run([sys.executable, "-I", "-B", "-u", "-c", DRIVER, str(script)], input=canonical(payload),
                   cwd=root, env=environment(root, rev), pass_fds=lock, check=True)
    for j in jobs:
        directory = root / OUTPUT / "jobs" / j.experiment_id
        status = json.loads((directory / "status.json").read_bytes())
        if (status["status"] != "complete" or status["configuration"] != j.configuration or
                any(status.get(k) != v for k, v in source.items()) or (directory / "active").exists()):
            raise ValueError(f"Incomplete or mismatched prior job {j.experiment_id}")


def recover_interrupted(root, groups):
    """Called under the single-host run lock. Only reclaim a demonstrably dead local worker."""
    expected = {j.experiment_id: j for jobs in groups.values() for j in jobs}
    for marker in (root / OUTPUT / "jobs").glob("*/active"):
        folder = marker.parent
        job = expected[folder.name]
        status = json.loads((folder / "status.json").read_bytes())
        pid = status["pid"]
        if (os.name == "posix" and status["node"] == socket.gethostname() and type(pid) is int and pid > 0
                and status["configuration"] == job.configuration and status["git_commit"] == job.revision
                and status["source_sha256"] == job.source_sha256):
            try:
                os.kill(pid, 0)  # POSIX existence check only. Never signal a worker.
            except ProcessLookupError:
                name = Path(status["artifact_path"]).name
                if re.fullmatch(r"attempt_[0-9]+", name) and (folder / name).is_dir():
                    if status["status"] == "running":
                        status.update(status="interrupted", failure_reason="worker_missing_at_resume")
                        with (folder / name / "interrupted.json").open("xb") as f:
                            f.write(canonical(status))
                    marker.rename(folder / f"recovered_{time.time_ns()}")
                    print("Recovered inactive reservation", folder.name, flush=True)
                    continue
        raise RuntimeError(f"Verify the previous worker before resuming {folder}")


def execute(root, groups, sources, slots, cards, resume):
    if any(k[2] == "cuda" for k in groups):
        if not cards:
            raise ValueError("Accelerated phases require --cards with allocated ROCm device indices")
        # Probe both hidden and selected devices. A backend ignoring HIP_VISIBLE_DEVICES
        # could otherwise assign all workers to the same single visible device.
        for card in (-1, *cards):
            env = environment(root, BASE)
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env.pop("ROCR_VISIBLE_DEVICES", None)
            env["HIP_VISIBLE_DEVICES"] = str(card)
            probe = ("import os, torch\nselected = os.environ['HIP_VISIBLE_DEVICES'] != '-1'\n"
                     "if torch.cuda.device_count() != int(selected):\n"
                     "    raise RuntimeError('Check the HIP device allocation')\n"
                     "if selected: print(torch.cuda.get_device_name(0))")
            subprocess.run([sys.executable, "-I", "-B", "-c", probe], env=env, check=True)
    if any(k[0].startswith("external_") for k in groups):
        try:
            version = importlib.metadata.version("controlgym")
        except importlib.metadata.PackageNotFoundError:
            version = None
        if version != "1.0.0":
            raise ValueError("Install controlgym==1.0.0 for the external batches")
    prepare_root(root, groups, sources, resume)
    with (root / "groups.jsonl").open("ab") as log:
        lock = ()
        if os.name == "posix":
            import fcntl
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock = (log.fileno(),)  # Keep the lock in a surviving CLI job or dispatcher.
        if resume:
            recover_interrupted(root, groups)
        for i, (key, jobs) in enumerate(groups.items(), 1):
            info = dict(group=i, phase=key[0], revision=key[1], device=key[2], jobs=len(jobs))
            print(f"[{i}/{len(groups)}] {key[0]} {key[1][:7]} {key[2]} {len(jobs)}", flush=True)
            log.write(canonical(dict(**info, status="started", utc=now())))
            log.flush()
            dispatch(root, key, jobs, slots, cards, lock)
            log.write(canonical(dict(**info, status="complete", utc=now())))
            log.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--batch", choices=BATCHES, default="all")
    ap.add_argument("--execute", action="store_true", help="Launch simulations. Default only validates a plan")
    ap.add_argument("--run-root", type=Path, help="New private directory outside the repository")
    ap.add_argument("--resume", action="store_true", help="Continue exactly the same replay in --run-root")
    ap.add_argument("--cards", type=int, nargs="+", default=[], help="Dedicated local ROCm device indices")
    ap.add_argument("--slots", type=int, default=4, help="Concurrent workers on this host")
    args = ap.parse_args(argv)
    if args.execute and not args.run_root or args.resume and not args.execute:
        ap.error("Use --execute --run-root PATH for a run or a resume")
    if args.slots < 1 or len(set(args.cards)) != len(args.cards) or any(i < 0 for i in args.cards):
        ap.error("Use positive slots and distinct nonnegative card indices")
    groups = plan(read_jobs(args.results, args.batch), args.batch)
    sources = verify_sources(groups)
    jobs = [j for items in groups.values() for j in items]
    print(json.dumps(dict(batch=args.batch, execute=args.execute, jobs=len(jobs), groups=len(groups),
                          series=Counter(j.series for j in jobs), revisions=len(sources),
                          source_overrides=sum(j.git_commit != j.revision for j in jobs),
                          devices=Counter(j.configuration.get("device", "cpu") for j in jobs),
                          phases=Counter(j.phase for j in jobs)), indent=2), flush=True)
    if args.execute:
        execute(args.run_root.resolve(), groups, sources, args.slots, args.cards, args.resume)


if __name__ == "__main__":
    main()
