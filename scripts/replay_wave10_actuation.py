"""Technical replay from the primary panel traces. No optimization or efficacy summaries."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import read_records
from scripts.wave10_report_tables import BLOCKS, DATASETS, TRAIN, require

TASKS = ("ks", "jets", "turb")
SHAPES = dict(ks=(128, 8, 1), jets=(64, 36, 2), turb=(64, 16, 2))
HORIZONS = (20, 50, 100, 200, 500)
ARMS = ("contrast", "state", "direct", "fir")
SOURCE = "075900e8ea3c4344addde153d12f7dbb782c9d19"
ROSTER_SHA = "6243da95e61f64eb21b268632f91b681a8470519a26f48c9abbbd5b03afa9955"
PANEL_FIELDS = ("field", "effort", "cost", "cumulative", "physical_flag")


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export_job(v, known, inputs):
    cfg, m = v["configuration"], v["metrics"]
    e, ds, seed = cfg["env"], cfg["ds"], cfg["seed"]
    task = v["experiment_id"]
    names = ["zero", *["_".join(map(str, arm)) for arm in cfg["arms"]]]
    require(re.fullmatch(r"panel_[a-z]+_\d+_\d+_[0-9a-f]{16}", task) and
            v["status"] == "complete" and cfg["experiment_id"] == task and v["git_commit"] == SOURCE and
            (cfg["n"], cfg["horizon"], cfg["cohort"], cfg["refine"], cfg["intensity"], cfg["device"]) ==
            (256, 500, "confirm", 1, 1., "cuda") and
            cfg["schedule"] == ("stationary" if e == "ks" else "multi_jump") and
            m["input_id"] == inputs[e, ds] and m["evaluation_seed"] == ds + 740000 and
            set(names) == set(m["rows"]) and len(names) == len(set(names)), "Wrong primary panel")
    require(re.fullmatch("outputs/wave10/jobs/" + task + r"/attempt_\d+", v["artifact_path"]),
            "Unexpected artifact location")
    scale = .5 if e == "ks" else .25
    active = {}
    for arm in (("fir",) if seed == 42 else ARMS[:3]):
        key = f"{arm}_extended_{scale}_history"
        state = m["observer"][key]
        ckpt = f"outputs/wave10/matched/{e}_d{ds}/observer_v1/{arm}_extended_default_{seed}.pt"
        require(v["checkpoint"][key] == state["path"] == ckpt and
                known[e, ds, seed, arm] == state["state_id"] and
                (state["env"], state["ds"], state["seed"], state["objective"], state["coverage"], state["sensors"])
                == (e, ds, seed, arm, "extended", "default"), "Controller identity changed")
        active[arm] = dict(index=names.index(key), model=ckpt, state_id=state["state_id"])
    actions, costs = [], []
    for key in names:
        row = m["rows"][key]
        require(row["input_id"] == m["input_id"] and row["pair_id"] == m["rows"]["zero"]["pair_id"]
                and row["n"] == 256 and row["offset"] == 0 and row["horizon"] == 500,
                "Mismatched panel arm")
        horizons = row["by_horizon"]
        require(all(horizons[str(h)]["zero_cost"] == m["rows"]["zero"]["by_horizon"][str(h)]["raw_cost"]
                    for h in HORIZONS), "Mismatched reference")
        actions.append(row["action_sha256"])
        costs.append(digest([horizons[str(h)]["raw_cost"] for h in HORIZONS]))
    return dict(env=e, dataset=ds, seed=seed, source=SOURCE, task=task, phase=cfg["preregistration"]["phase"],
                stored=v["artifact_path"] + "/panel.pt", scale=scale,
                bank=f"outputs/wave10/banks/{e}_{ds}_{cfg['schedule']}_confirm_r1_x1.pt",
                input_id=m["input_id"], pair_id=m["rows"]["zero"]["pair_id"], coordinates=m["coordinate_id"],
                zero_id=m["zero_id"], names=names, active=active, actions=actions, costs=costs)


def assignments(results):
    evidence = results / "wave10_archive/evidence"
    known = {(r["env"], int(r["dataset"]), int(r["seed"]), r["arm"]): r["state_id"]
             for r in csv_rows(evidence / "primary_fits.csv")}
    inputs = {(r["env"], int(r["dataset"])): r["input_id"]
              for r in csv_rows(evidence / "input_digests.csv")}
    require(len(set(known.values())) == len(known) == 759 and len(set(inputs.values())) == 111,
            "Incomplete reference tables")
    groups = [f"confirm_{e}_{d}_gpu_main" for e in TASKS for d in DATASETS]
    groups.extend(f"replica_{e}_{i}" for e in TASKS for i in range(8))
    specs = []
    for v in read_records(results, groups):
        cfg = v["configuration"]
        if cfg["kind"] == "panel" and cfg["preregistration"]["phase"] in ("internal_gpu_main", "replica_main"):
            specs.append(export_job(v, known, inputs))
    seen = {(s["env"], s["dataset"], s["seed"], arm) for s in specs for arm in s["active"]}
    order = [(e, d, seed) for e in TASKS for d in DATASETS for seed in (*TRAIN, 42)]
    order.extend((e, d, seed) for e in TASKS for d, j in BLOCKS for seed in (j, 42))
    require(len(specs) == len({s["task"] for s in specs}) == 327 and seen == set(known) and
            {(s["env"], s["dataset"], s["seed"]) for s in specs} == set(order), "Wrong assignments")
    return sorted(specs, key=lambda v: (v["dataset"], v["seed"], v["env"]))


def write_new(dest, obj):
    tmp = dest.with_suffix(".tmp-" + str(os.getpid()))
    with tmp.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True)
        f.write("\n")
    if dest.exists():
        raise FileExistsError(dest)
    tmp.rename(dest)


def prepare(results, dest):
    jobs = assignments(results)
    require(digest(jobs) == ROSTER_SHA, "Assignment changed")
    dest.mkdir(parents=True, exist_ok=False)
    write_new(dest / "roster.json", jobs)
    print("tasks", len(jobs), "rules", sum(len(s["active"]) for s in jobs), "roster", digest(jobs))


def incoming_noise(noise, n, h, sensors):
    # The bank retains terminal sensor noise at t=H. Only t=0,...,H-1 can drive a command.
    require(noise.shape == (n, h+1, sensors), "Expected noise through the terminal state")
    return noise[:, :-1]


def check_files(spec, root):
    import torch
    from pde_wm.wave10.common import load, tensor_id, ident, hashes
    from pde_wm.wave10_policy_audit import coordinates

    def read(path):
        item = (root / path).resolve()
        require(item.is_relative_to(root.resolve()) and item.suffix == ".pt", "Unsafe artifact path")
        return load(item)

    bank, panel = read(spec["bank"]), read(spec["stored"])
    idx = coordinates(*SHAPES[spec["env"]])
    require(tensor_id(idx) == spec["coordinates"], "Coordinate mismatch")
    require(spec["input_id"] == bank["input_id"] ==
            ident(hashes({k: bank[k] for k in ("forcing", "noise", "initial", "mask")})) and
            bank["param"] is None and bank["eval_seed"] == 740000 + spec["dataset"] and
            (bank["mask"] == 1).all() and bank["mask"].shape == bank["noise"].shape, "Input mismatch")
    incoming_noise(bank["noise"], 256, 500, len(idx))
    require(panel["labels"] == spec["names"] and panel["pair_id"] == spec["pair_id"], "Wrong panel")
    t = panel["trace"]
    require(t["action"].shape == (len(panel["labels"])*256, 500, 8) and
            t["action"].dtype == torch.float32 and not t["action"][:256].count_nonzero() and
            all(t[key].shape == t["action"].shape[:2] for key in PANEL_FIELDS) and
            tensor_id(t["field"][:256]) == spec["zero_id"], "Damaged zero or trace")
    for j, _ in enumerate(spec["names"]):
        block = slice(j * 256, (j+1)*256)
        require(tensor_id(t["action"][block]) == spec["actions"][j], "Action checksum mismatch")
        values = t["cumulative"][block]
        costs = [[x if math.isfinite(x) else None for x in values[:, h-1].tolist()] for h in HORIZONS]
        require(digest(costs) == spec["costs"][j], "Archived costs differ from private trace")
    params = {}
    for arm, info in spec["active"].items():
        blob = read(info["model"])
        require(blob["summary"]["state_id"] == ident(hashes(blob["model"])) == info["state_id"],
                "Model digest differs")
        params[arm] = blob["model"]
    return t, bank, idx, params


def comparison(x, y):
    from pde_wm.wave10_policy_audit import identical_class
    require(x.shape == y.shape and x.dtype == y.dtype, "Charge array mismatch")
    if not x.is_floating_point():
        return dict(values=x.numel(), different=int((x != y).sum()))
    finite = x.isfinite() & y.isfinite()
    same = identical_class(x, y)
    return dict(values=x.numel(), different=int((~same).sum()), nonfinite=int((~finite).sum()),
                class_changed=int((~finite & ~same).sum()), nan_pairs=int((x.isnan() & y.isnan()).sum()),
                inf_pairs=int((x.isinf() & same).sum()), max_abs=float(
                    (x.double()-y.double()).abs().masked_fill_(~finite, 0.).max()) if finite.any() else None)


def play(pde, start, actions, forcing, noise, positions, requested):
    """Return time-major incoming readings and path-major cost components."""
    import torch
    from pde_wm.wave10_policy_audit import sample
    n = len(start)
    copies = len(actions) // n
    horizon = actions.shape[1]
    require(len(actions) == copies * n and noise.shape == (n, horizon, len(positions)) and
            all(0 < k < copies for k in requested) and len(set(requested)) == len(requested) > 0,
            "Invalid panel dimensions")
    def state_charge(x):
        return x.square().flatten(1).mean(1) * (.5 if x.ndim == 4 else 1.)
    current = start.repeat((copies,) + (1,) * (start.ndim-1))
    threshold = 100. * state_charge(current).clamp_min(1.)
    cumulative = actions.new_zeros(len(actions))
    traces = {key: [] for key in PANEL_FIELDS}
    sensors = {i: [] for i in requested}
    for t in range(horizon):
        for i in requested:
            sensors[i].append(sample(current[n*i:n*(i+1)], positions, noise[:, t]))
        f = None if forcing is None else (forcing[:, t] if forcing.ndim == 3 else forcing).repeat(copies, 1)
        u = actions[:, t].contiguous()
        current = pde.step(current, u, param_override=None, forcing_params=f)
        field = state_charge(current)
        effort = .01 * u.square().mean(-1)
        charge = field + effort
        cumulative = cumulative + charge
        alarm = ((field > threshold) | ~cumulative.isfinite() | ~current.flatten(1).isfinite().all(1))
        for key, value in zip(PANEL_FIELDS, (field, effort, charge, cumulative, alarm), strict=True):
            traces[key].append(value)
    return ({i: torch.stack(trace) for i, trace in sensors.items()},
            {key: torch.stack(values, dim=1) for key, values in traces.items()})


def reconstruct(spec, raw, device):
    import torch
    from pde_wm.wave10.common import environment, tensor_id
    from pde_wm.wave10_policy_audit import commands, delayed, differences
    t, bank, idx, params = raw
    pde = environment(bank["meta"]).to(device)
    require((pde.dt, pde.substeps) == (bank["dt"], bank["substeps"]), "Integrator changed")
    actions = t["action"].to(device)
    fp = None if bank["forcing"] is None else bank["forcing"].to(device)
    noise = incoming_noise(bank["noise"], 256, 500, len(idx))
    readings, traces = play(pde, bank["initial"].to(device), actions, fp, noise.to(device),
                            idx.to(device), [v["index"] for v in spec["active"].values()])
    charges = {key: comparison(values.cpu(), t[key]) for key, values in traces.items()}
    audit = {}
    for arm, info in spec["active"].items():
        i = info["index"]
        logged = actions[256*i:256*(i+1)].transpose(0, 1)
        previous = delayed(logged)
        samples = readings[i]
        by_precision = {"sparse_id": tensor_id(samples), "state_id": info["state_id"]}
        # Keep the observed and past command tensors fixed while moving the arithmetic.
        # CPU pilots use their own replayed observations and require no duplicate native pass.
        if device == "cuda":
            host_samples, host_previous, host_logged = samples.cpu(), previous.cpu(), logged.cpu()
            host_cmd = commands(params[arm], arm, host_samples, host_previous, spec["scale"], wide=False)
            by_precision["host"] = differences(host_cmd, host_logged)
        for name, wide in (("native", False), ("wide", True)):
            predicted = commands(params[arm], arm, samples, previous, spec["scale"], wide=wide)
            by_precision[name] = differences(predicted, logged)
            if not wide:
                by_precision["action_id"] = tensor_id(predicted.transpose(0, 1))
        audit[arm] = by_precision
    return dict(controls=audit, plant=charges)


def run_one(spec, private, device):
    import torch
    with torch.no_grad():
        raw = check_files(spec, private)
        return {} if device is None else reconstruct(spec, raw, device)


def runner(root, private, device, shard, shards, tasks):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs = json.loads((root / "roster.json").read_bytes())
    require(len(jobs) == 327 and digest(jobs) == ROSTER_SHA and 0 <= shard < shards <= len(jobs),
            "Wrong roster or shard")
    if device == "cuda":
        require(torch.cuda.device_count() == 1, "Expose only the assigned card")
        torch.cuda.set_device(0)
    platform = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    if tasks:
        require(0 <= min(tasks) <= max(tasks) < len(jobs) and len(set(tasks)) == len(tasks) and shards == 1,
                "Invalid job subset")
    chosen = tasks or list(range(shard, len(jobs), shards))
    stage = "inspection" if device is None else "replay"
    out = root / stage
    out.mkdir(parents=True, exist_ok=True)
    if device is not None:
        require(all((root/"inspection"/(s["task"]+".json")).is_file() for s in jobs),
                "Finish inspection first")
    errors = []
    for k in chosen:
        spec = jobs[k]
        task = spec["task"]
        fname = out / (task + ".json")
        if fname.is_file():
            old = json.loads(fname.read_bytes())
            require(old["job_id"] == digest(spec) and old["stage"] == stage and old["platform"] == platform,
                    "Refusing to mix runs")
            continue
        start = time.monotonic()
        print("start", task, "pid", os.getpid(), "index", k, flush=True)
        try:
            result = run_one(spec, private, device)
            elapsed = time.monotonic() - start
            write_new(fname, dict(task=task, job_id=digest(spec), stage=stage, platform=platform,
                                  runtime_s=elapsed, torch=str(torch.__version__), **result))
        except Exception as err:
            import traceback
            traceback.print_exc()
            print("failed", task, repr(err), flush=True)
            errors.append(task)
        else:
            print("complete", task, round(elapsed, 2), flush=True)
    require(not errors, f"{len(errors)} failed jobs in shard {shard}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "inspect", "replay"))
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--private", type=Path, help="Study working directory containing outputs/wave10")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--tasks", type=int, nargs="+", help="Zero-based indices for a small technical check")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.results, args.work)
    else:
        if args.private is None:
            p.error("--private is required to read the stored actions and weights")
        runner(args.work, args.private, args.device if args.action == "replay" else None,
               args.shard, args.shards, args.tasks)


if __name__ == "__main__":
    main()
