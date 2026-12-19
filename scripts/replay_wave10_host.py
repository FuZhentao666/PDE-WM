"""Execute the original independent panels on the CPU with feedback re-enabled."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.replay_wave10_actuation import ROSTER_SHA, check_files, digest, require, write_new

RECIPE_SHA = "cf02b6c44d7138e4087d70df2afca89892070c584468e66a0e9ce5ceb9f4bdb6"
TOTAL = 192
STUDY = "feedback-host-1"
N, H = 256, 500


def schedule():
    from pde_wm.wave10.replication import recipes
    tasks = list(recipes("replica_main"))
    require(len(tasks) == len({r["experiment_id"] for r in tasks}) == TOTAL and
            digest(tasks) == RECIPE_SHA, "Independent study changed")
    return tasks


def select_specs(tasks, roster):
    rows = json.loads(roster.read_bytes())
    require(digest(rows) == ROSTER_SHA, "Unrecognized roster")
    subset = {r["task"]:r for r in rows if r["phase"] == "replica_main"}
    require(len(subset) == TOTAL and set(subset) == {r["experiment_id"] for r in tasks},
            "Mismatch of block IDs")
    return [subset[r["experiment_id"]] for r in tasks]


def arguments(recipe):
    """Keep the full panel including the otherwise unused controls."""
    reserved = {"kind", "experiment_id", "hypothesis", "preregistration"}
    require(recipe["device"] == "cuda" and recipe["kind"] == "panel" and
            recipe["preregistration"]["phase"] == "replica_main" and
            (recipe["n"], recipe["horizon"], recipe["refine"]) == (N, H, 1), "Wrong panel")
    cfg = {k:v for k,v in recipe.items() if k not in reserved}
    cfg["device"] = "cpu"
    return cfg


def selected(r, spec):
    """Canonical per-start records. The saving is the mean of 500 one-period savings."""
    require(r["coordinate_id"] == spec["coordinates"] and r["input_id"] == spec["input_id"] and
            r["evaluation_seed"] == 740000 + spec["dataset"] and
            set(r["rows"]) == set(spec["names"]), "Changed physical setting")
    keep = {}
    pairs = set()
    for arm in ["zero", *sorted(spec["active"])]:
        idx = 0 if arm == "zero" else spec["active"][arm]["index"]
        key = spec["names"][idx]
        row = r["rows"][key]
        pairs.add(row["pair_id"])
        require((row["input_id"], row["n"], row["offset"], row["horizon"]) ==
                (spec["input_id"], N, 0, H), "Partial simulation")
        state = None
        if idx:
            state = r["observer"][key]["state_id"]
            require(state == spec["active"][arm]["state_id"], "Changed weights")
        flags = {k:row[k] for k in ("first_physical","first_nonfinite","first_latent")}
        for k,v in flags.items():
            if not idx and k == "first_latent":
                require(v is None, "Unexpected latent alarm on zero")
            else:
                require(v is not None and len(v) == N and all(t == -1 or 1 <= t <= H for t in v), "Bad event times")
        values = row["by_horizon"][str(H)]
        costs = values["raw_cost"]
        require(len(costs) == N and values["zero_cost"] == r["rows"]["zero"]["by_horizon"][str(H)]["raw_cost"],
                "Reference mismatch")
        saving = row["audit"]["saving"] if arm == "contrast" else None
        require(arm != "contrast" or (saving is not None and len(saving) == N), "Missing local comparisons")
        keep[arm] = dict(**flags, state_id=state, action=row["action_sha256"], cost=costs, saving=saving)
    require(len(pairs) == 1, "Incompatible pair IDs")
    return dict(input_id=r["input_id"], coordinate_id=r["coordinate_id"], zero_id=r["zero_id"],
                pair_id=pairs.pop(), rows=keep)


def validate(receipt, job, spec, code):
    ident = receipt["receipt"]
    require((ident["version"], ident["commit"], ident["task"], ident["parameters"], ident["roster"]) ==
            (STUDY, code, spec["task"], digest(arguments(job)), ROSTER_SHA), "Wrong assignment")
    data = receipt["summary"]
    require(digest(data) == ident["result"] and data["input_id"] == spec["input_id"]
            and data["coordinate_id"] == spec["coordinates"] and
            set(data["rows"]) == {"zero", *spec["active"]}, "Result integrity failure")
    for arm,info in spec["active"].items():
        require(info["state_id"] == data["rows"][arm]["state_id"], "Unverified model")
    require(ident["seconds"] > 0 and ident["threads"] == 1 and ident["device"] == "cpu",
            "Execution settings changed")


def run_one(cfg, spec, dest, code):
    import torch
    from pde_wm.wave10.panel import run
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args = arguments(cfg)
    print(json.dumps(dict(configuration=args, commit=code, pid=os.getpid()), sort_keys=True), flush=True)
    check_files(spec, Path.cwd())
    start = time.monotonic()
    result = run(dest, **args)
    require(result["device_name"] == "cpu", "Unexpected backend")
    stats = selected(result, spec)
    receipt = dict(receipt=dict(version=STUDY, commit=code, task=spec["task"], parameters=digest(args),
                                roster=ROSTER_SHA, device="cpu", threads=torch.get_num_threads(), pid=os.getpid(),
                                torch=str(torch.__version__), machine=platform.machine(),
                                seconds=time.monotonic()-start, result=digest(stats)),
                   summary=stats)
    validate(receipt, cfg, spec, code)
    write_new(dest / "checked.json", receipt)


def revision():
    def git(*args):
        return subprocess.check_output(["git","-C",str(ROOT),*args], text=True).strip()
    require(not git("status","--porcelain","--untracked-files=no"), "Run in a clean source checkout")
    return git("rev-parse","HEAD")


def worker(job, spec, roster, out, code, index, *, driver=__file__, verify=validate, options=()):
    dest = out / spec["task"]
    dest.mkdir(exist_ok=True)
    result = dest / "result.json"
    if result.exists():
        verify(json.loads(result.read_bytes()), job, spec, code)
        print(index, "reused", spec["task"], flush=True)
        return True
    attempt = dest / ("attempt_" + str(time.time_ns()))
    attempt.mkdir()
    cmd = [sys.executable, "-u", str(Path(driver).resolve()), "--roster", str(roster),
           "--out", str(attempt), "--index", str(index), "--revision", code, *options]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="-1",
               ROCR_VISIBLE_DEVICES="-1", PYTHONUTF8="1")
    log = attempt / "run.log"
    with log.open("xb") as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        print(index, "started", spec["task"], child.pid, flush=True)
        write_new(attempt / "pid.json", dict(argv=cmd, pid=child.pid, started=time.time()))
        warned = False
        while True:
            try:
                status = child.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                if not warned and time.time()-log.stat().st_mtime > 4500:
                    print(index, "no progress for 75 minutes", spec["task"], child.pid, flush=True)
                    warned = True
    write_new(attempt / "exit.json", dict(status=status, stopped=time.time()))
    if status != 0:
        print(index, "failed", spec["task"], status, flush=True)
        return False
    rec = json.loads((attempt / "checked.json").read_bytes())
    verify(rec, job, spec, code)
    write_new(result, rec)
    print(index, "complete", spec["task"], round(rec["receipt"]["seconds"], 3), flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--revision", help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(1 <= args.workers <= 96, "Choose a positive worker count up to 96")
    tasks = schedule()
    specs = select_specs(tasks, args.roster)
    code = revision()
    if args.index is not None:
        require(0 <= args.index < TOTAL and args.revision == code, "Wrong child assignment")
        run_one(tasks[args.index], specs[args.index], args.out, code)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / "active"
    lock.mkdir()
    try:
        if args.pilot:
            indices = list(range(6))
        else:
            indices = list(range(TOTAL))
            # Start longer jobs first, with the three recurrent arms before FIR.
            priority = {"turb":0,"jets":1,"ks":2}
            indices.sort(key=lambda i:(priority[specs[i]["env"]], specs[i]["seed"]==42))
        def launch(i):
            return worker(tasks[i], specs[i], args.roster, args.out, code, i)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            ok = list(pool.map(launch, indices))
        require(all(ok), "Inspect unsuccessful attempts before retesting")
        print("Verified", len(ok), "full panels", flush=True)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
