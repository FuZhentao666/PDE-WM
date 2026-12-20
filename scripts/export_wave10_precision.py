"""Export only the complete Jets precision cohort, auditing the full private traces first."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_precision as job
from scripts.check_wave10_phase_signs import parse, sha as checksum
from scripts.wave10_review_storage import write_arrays
from pde_wm import wave10_precision as s

need, ident = s.need, job.ident
DEST = ROOT/"results/wave10_archive/jets_precision"
VERSION = ("23c9c782a27f1851a48bc0fb576a59e3d268b043",
           "9107ff9a6c0d18831f7ad698d68bd68d9b892d163dccb106f3cf65285310e767")
TICKS = ("physical", "latent", "nonfinite", "unavailable")
KEYS = ("paid", "field", "effort", "gain")
SPLITS = tuple(s.SIZES)
PLAN = dict(costs=((5, 5, 256, 4), "<f4"), first=((5, 256, 4), "<i2"), code=((5, 256), "|u1"),
            aborted=((), "|u1"))
FROZEN = job.runner.read(job.LOCK)
SHARD = 32


def roster(lock=FROZEN):
    cpu, gpu = (job.roster(t) for t in s.ROLES)
    need((lock["git_commit"], lock["source_sha256"]) == VERSION and
         lock["protocol_sha256"] == job.digest(job.DOC) and lock["jobs"] == len(cpu)+len(gpu) == 640
         and lock["blocks"] == 320 and lock["earlier"] == s.SOURCES and
         ident(cpu+gpu) == lock["config_sha256"] and s.streams() == 262400, "Changed registration")
    return list(zip(cpu, gpu, strict=True))


def blank(aborted):
    arrays = {k: np.zeros(shape, dtype=t) for k, (shape, t) in PLAN.items()}
    arrays["costs"].fill(np.nan)
    arrays["first"].fill(-1)
    arrays["aborted"][...] = int(aborted)
    if aborted:
        arrays["first"][..., 3] = 1
    return arrays


def tick(mask):
    return np.where(mask.any(-1), mask.argmax(-1)+1, -1)


def paid_arrays(trace, metrics, initial, n=s.N, ends=s.ENDS, *, policies=None):
    """Recompute first alarms and every prefix from ordered FP32 observations."""
    import torch
    from pde_wm.wave10.common import tensor_id
    from pde_wm.wave10 import panel
    # The registered five-arm export always uses the default. The separate
    # packing check needs the identical arithmetic on two four-arm panels.
    configured = s.POLICIES if policies is None else policies
    a, h = 1+len(configured), max(ends)
    expect = (a*n, h)
    labels = ["zero", *map(panel.arm_id, configured)]
    need(trace["pair_id"] == metrics["rows"]["zero"]["pair_id"] and trace["labels"] == labels
         and list(metrics["rows"]) == labels, "Panel changed")
    t = trace["trace"]
    for key in ("cost", "field", "effort", "cumulative", "latent_flag", "physical_flag", "module"):
        need(t[key].shape == expect, "Short trace")
    need(t["action"].shape == (*expect, 8) and initial.shape == (n,) and not t["action"][:n].any()
         and not t["latent_flag"][:n].any() and tensor_id(t["field"][:n]) == metrics["zero_id"],
         "Wrong reference or initial state")
    fee = .01*t["action"].square().mean(-1)
    need(torch.allclose(fee, t["effort"], rtol=1.e-6, atol=1.e-10, equal_nan=True),
         "Changed action fee")
    for k in ("action", "field", "effort", "cost", "cumulative"):
        need(t[k].dtype == torch.float32, "Unexpected precision")
    need(torch.allclose(t["field"]+t["effort"], t["cost"], rtol=0., atol=0., equal_nan=True),
         "Inconsistent charges")
    # The original loop adds one step at a time. Use the same FP32 order for the check.
    cost = t["cost"].numpy().reshape(a, n, h)
    cum = cost.cumsum(-1, dtype=np.float32)
    need(np.array_equal(cum, t["cumulative"].numpy().reshape(a, n, h), equal_nan=True),
         "Changed cumulative cost")
    raw = t["field"].numpy().reshape(a, n, h)
    cap = 100*np.maximum(1., initial[None, :, None])
    physical = t["physical_flag"].numpy().reshape(a, n, h)
    latent = t["latent_flag"].numpy().reshape(a, n, h)
    module = t["module"].numpy().reshape(a, n, h)
    need(np.array_equal(physical, (raw > cap) | ~np.isfinite(cum) | ~np.isfinite(raw)),
         "Different physical flag")
    need(np.isin(module, (0, 3, 6, 7, 8)).all() and
         not ((module == 0) & (~np.isfinite(cum) |
              ~np.isfinite(t["action"].numpy().reshape(a, n, h, 8)).all(-1))).any(),
         "Missing nonfinite code")
    valid = (cum[:1] > 0) & np.isfinite(cum[:1]) & np.isfinite(cum)
    gain = np.where(valid, (cum[:1]-cum)/np.maximum(cum[:1], 1.e-6)*100., np.nan)
    first = np.stack([tick(mask) for mask in (physical, latent, module != 0, ~np.isfinite(gain))],
                     axis=-1).astype("<i2")
    position = np.maximum(first[..., 2]-1, 0).astype(int)
    code = np.take_along_axis(module, position[..., None], axis=-1)[..., 0].astype("u1")
    costs = np.empty((a, len(ends), n, 4), dtype="<f4")
    for i, name in enumerate(labels):
        rec = metrics["rows"][name]
        need(rec["pair_id"] == trace["pair_id"] and rec["input_id"] == metrics["input_id"] and
             rec["first_nonfinite"] == first[i, :, 2].tolist() and rec["first_module"] == code[i].tolist() and
             rec["first_physical"] == first[i, :, 0].tolist() and
             rec["first_latent"] == (first[i, :, 1].tolist() if i else None) and
             rec["action_sha256"] == tensor_id(t["action"][i*n:(i+1)*n]), "Unverified alarms or actions")
        for j, end in enumerate(ends):
            r = rec["by_horizon"][str(end)]
            for k, (key, value) in enumerate((("raw_cost", cum[i, :, end-1]),
                                            ("state_cost", t["field"][i*n:(i+1)*n, :end].sum(1).numpy()),
                                            ("action_cost", t["effort"][i*n:(i+1)*n, :end].sum(1).numpy()),
                                            ("gain", gain[i, :, end-1]))):
                x = np.where(np.isfinite(value), value, np.nan)
                saved = np.asarray(r[key], dtype="<f4")
                need(np.array_equal(x, saved, equal_nan=True), "Changed prefix "+key)
                costs[i, j, :, k] = saved
            need(np.array_equal(np.asarray(r["zero_cost"], dtype="<f4"), costs[0, j, :, 0], equal_nan=True),
                 "Mismatched zero cost")
    return dict(costs=costs, first=first, code=code, aborted=np.array(0, dtype="u1"))


def record(c):
    r = job.completed(c, FROZEN)
    folder = job.JOBS/c["experiment_id"]
    home = folder/Path(r["artifact_path"]).name
    prior = []
    for p in sorted(folder.glob("attempt_*")):
        if p != home:
            previous = parse((p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json")).read_bytes())
            previous.pop("launch", None)
            prior.append(previous)
    r.pop("launch", None)
    checkpoint = {k: v["path"] for k, v in r["metrics"].get("fits", {}).items()} or None
    r.update(earlier_attempts=prior, dataset_seed=c["ds"], training_seed=c["seed"],
             evaluation_seed=c["evaluation"], hypothesis=c["hypothesis"], environment=c["env"],
             checkpoint=checkpoint)
    return r, home


def validate_pair(records, cfg, number, proof):
    cpu, gpu = records
    for r, c in zip(records, cfg, strict=True):
        need(r["configuration"] == c and r["dataset_seed"] == c["ds"] and r["training_seed"] == c["seed"]
             and r["evaluation_seed"] == c["evaluation"] and r["environment"] == "jets"
             and r["hypothesis"] == c["hypothesis"] and r["exit_code"] == 0 and r["failure_reason"] is None
             and r["status"] == "complete" and r["runtime"] > 0 and r["node"] and r["pid"] > 0
             and (r["card"] is None if c["device"] == "cpu" else type(r["card"]) is int and r["card"] >= 0),
             "Failed or mislabelled precision study job")
        for prev in [*r["earlier_attempts"], r]:
            need(prev["configuration"] == c and prev["experiment_id"] == c["experiment_id"] and
                 prev["device"] == c["device"] and (prev["git_commit"], prev["source_sha256"]) == VERSION,
                 "Changed retry")
        for prev in r["earlier_attempts"]:
            need(prev["status"] in ("interrupted", "failed") and prev["failure_reason"]
                 and prev["failure_reason"] != "numerical" and not prev.get("metrics"), "Unaccounted retry")
    p, m = cpu["metrics"], gpu["metrics"]
    need(ident(p) == proof[number] == m["prepare_id"] and set(p["initial_id"]) == set(p["split_hashes"]) ==
         set(p["starts"]) == set(SPLITS) and checksum(p["dataset_sha256"]) and checksum(p["input_fingerprint"])
         and (not p["numerical_abort"] or p["numerical_abort"] == m["numerical_abort"]),
         "Broken preparation link")
    if m["numerical_abort"]:
        need(m["numerical_abort"]["phase"] in ("prepare", *s.ARMS[1:], *(f"teacher_{i}" for i in range(8)))
             and m["numerical_abort"]["error"] in ("FloatingPointError", "_LinAlgError", "LinAlgError"),
             "Unexpected numerical stop")
        return
    ds, label = s.BLOCKS[number]
    inputs = p["bank"]
    need(p["anchor"]["dataset_sha256"] == p["dataset_sha256"] and
         (inputs["horizon"], inputs["substeps"], inputs["dt"], inputs["n"], inputs["eval_seed"]) ==
         (500, 5, .01, 256, 740000+ds) and
         inputs["hashes"]["initial"] == p["initial_id"]["test_id"] and
         m["input_id"] == inputs["input_id"] == ident(inputs["hashes"]) and m["periods"] == 640000 and
         all(checksum(m[k]) for k in ("zero_id", "coordinate_id", "trace_sha256", "scores_sha256")) and
         len(m["continuations"]) == 8 and set(m["fits"]) == set(s.ARMS[1:]), "Wrong experimental panel")
    anchor = p["anchor"]["anchor_id"]
    for j, shard in enumerate(m["continuations"]):
        need((shard["training_seed"], shard["n"], shard["horizon"], shard["anchor_id"], shard["split"],
              shard["env"], shard["ds"]) == (5000000+100*ds+j, 256, 192, anchor, "train_100", "jets", ds)
             and checksum(shard["stream_id"]) and checksum(shard["input_id"]), "Teacher mismatch")
    stream = ident([x["stream_id"] for x in m["continuations"]])
    for name, v in m["fits"].items():
        need((v["env"], v["ds"], v["seed"], v["coverage"], v["sensors"], v["objective"],
              v["stream_id"], v["anchor_id"], v["n"], v["horizon"]) ==
             ("jets", ds, 42 if name == "fir" else label, "extended", "default", name, stream, anchor, 2048, 192)
             and checksum(v["state_id"]) and v["path"] == gpu["checkpoint"][name]
             and (v["deterministic"] if name == "fir" else v["updates"] == 800), "Training mismatch")


def extract(arg):
    import torch
    from pde_wm.wave10.common import load, sha
    torch.set_num_threads(1)
    index, pair, roster_hash = arg
    cpu, _ = record(pair[0])
    gpu, path = record(pair[1])
    records = [cpu, gpu]
    validate_pair(records, pair, index, roster_hash)
    m = gpu["metrics"]
    if m["numerical_abort"]:
        arrays = blank(True)
    else:
        need(sha(path/"panel.pt") == m["trace_sha256"] and sha(path/"panel.json") == m["scores_sha256"],
             "Different local panel")
        report = parse((path/"panel.json").read_bytes())
        need(report["zero_id"] == m["zero_id"] and report["input_id"] == m["input_id"] and
             report["coordinate_id"] == m["coordinate_id"] and report["evaluation_seed"] == s.BLOCKS[index][0]+740000
             and all(report["observer"][name+"_extended_0.25_history"] == v for name, v in m["fits"].items()),
             "Unmatched fit identities")
        scenario = load(s.FOLDER/"banks"/f"jets_{s.BLOCKS[index][0]}_multi_jump_confirm_r1_x1.pt")
        from pde_wm.wave10.common import tensor_id
        need(tensor_id(scenario["initial"]) == cpu["metrics"]["initial_id"]["test_id"], "Wrong initial states")
        # Same expression and FP32 threshold as the panel. Independent interval code checks the stored flags.
        initial = scenario["initial"].square().flatten(1).mean(-1).mul(.5).numpy()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            arrays = paid_arrays(load(path/"panel.pt"), report, initial)
    return records, arrays


def content(arrays, idx):
    return {k: np.asarray(v[idx]) for k, v in arrays.items()}


def validate_arrays(arrays, aborted, *, arms=5):
    need(set(arrays) == set(PLAN) and arms in (4,5), "Missing result arrays")
    for k, (shape, dtype) in PLAN.items():
        expected = (arms, *shape[1:]) if shape else shape
        need(arrays[k].shape == expected and arrays[k].dtype.str == dtype, "Bad array "+k)
    first, code, cost = (arrays[k] for k in ("first", "code", "costs"))
    need(arrays["aborted"] == int(aborted) and np.all((first == -1) | ((first > 0) & (first <= 500)))
         and np.all(np.isin(code, (0, 3, 6, 7, 8))) and not np.isinf(cost).any() and
         np.array_equal(code > 0, first[..., 2] > 0) and (first[0, :, 1] == -1).all(),
         "Impossible alarm")
    if aborted:
        need(np.isnan(cost).all() and (first[..., 3] == 1).all(), "Unavailable fit treated as successful")
        return
    paid, field, effort, gain = np.moveaxis(cost, -1, 0)
    need(not (paid < 0).any() and not (effort < 0).any() and not (field < 0).any()
         and not (np.diff(paid, axis=1) < 0).any() and not (effort[0] != 0).any(), "Invalid charge")
    zero = paid[:1]
    limits = np.array(s.ENDS)[None, :, None]
    missing = first[:, None, :, 3]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        expected = np.where((zero > 0) & np.isfinite(zero), (zero-paid)/np.maximum(1.e-6, zero)*100., np.nan)
    expected[~np.isfinite(expected)] = np.nan
    need(np.array_equal(gain, expected, equal_nan=True) and
         np.all(np.isfinite(gain) | ((missing > 0) & (missing <= limits))) and
         np.all(np.isfinite(paid) | ((first[:, None, :, 0] > 0) & (first[:, None, :, 0] <= limits))),
         "Invalid gain or alarm timing")
    ok = np.isfinite(paid)
    need(np.allclose(paid[ok], (field+effort)[ok], atol=1.e-7, rtol=5.e-5), "Field/fee mismatch")


def emit(out, workers, history=None):
    groups = roster()
    proof = job.clearance(FROZEN)
    seen = job.previous(history)
    original = len(seen)
    # Check every completion receipt before loading any scores.
    for i, pair in enumerate(groups):
        cpu, gpu = (job.completed(c, FROZEN) for c in pair)
        s.unique(cpu["metrics"]["starts"], seen)
        need(ident(cpu["metrics"]) == proof[i] == gpu["metrics"]["prepare_id"], "Unlinked inputs")
    need(len(seen) == original+337920, "Incomplete input check")
    out.mkdir(parents=True, exist_ok=False)
    doc = dict(lock=FROZEN, clearance=parse(job.CLEAR.read_bytes()), files={}, prior=original)
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, len(groups), SHARD):
            tag = f"blocks_{start:03d}"
            jobs = [(j, groups[j], proof) for j in range(start, start+SHARD)]
            arrays = {k: [] for k in PLAN}
            digest = sha256()
            with gzip.GzipFile(str(out/(tag+".jsonl.gz")), mode="wb", compresslevel=6, mtime=0) as f:
                for records, data in pool.map(extract, jobs):
                    validate_arrays(data, records[1]["metrics"]["numerical_abort"] is not None)
                    for rec in records:
                        raw = (json.dumps(rec, allow_nan=False, separators=(",", ":"))+"\n").encode()
                        f.write(raw)
                        digest.update(raw)
                    for k, value in data.items():
                        arrays[k].append(value)
            payload = {k: np.stack(v) for k, v in arrays.items()}
            file = out/(tag+".npz")
            write_arrays(file, payload)
            doc["files"][tag] = dict(ledger=digest.hexdigest(), observations=sha256(file.read_bytes()).hexdigest())
            print("Verified paired blocks", start+SHARD, flush=True)
    (out/"manifest.json").write_bytes((json.dumps(doc, indent=2)+"\n").encode())


def records(folder=DEST, *, history=None):
    doc = parse((folder/"manifest.json").read_bytes())
    groups = roster(doc["lock"])
    earlier = job.previous(folder.parent if history is None else history)
    original = len(earlier)
    clearance = doc["clearance"]
    need(clearance.pop("sha256") == ident(clearance) and clearance["publication"] == doc["lock"] == FROZEN
         and clearance["earlier"] == doc["prior"] == original and clearance["unique"] == 337920 and
         clearance["streams"] == 262400 and len(set(clearance["prepare"])) == len(clearance["prepare"]) == 320,
         "Clearance mismatch")
    tags = [f"blocks_{j:03d}" for j in range(0, len(groups), SHARD)]
    need(set(doc["files"]) == set(tags), "Missing ledger")
    used, datasets, fits = set(), set(), set()
    for b, tag in enumerate(tags):
        file = folder/(tag+".npz")
        need(sha256(file.read_bytes()).hexdigest() == doc["files"][tag]["observations"], "Changed records")
        with np.load(file, allow_pickle=False) as z:
            need(len(z.files) == len(PLAN) and set(z.files) == set(PLAN), "Unexpected array names")
            arrays = {k: z[k] for k in z.files}
        need(all(len(v) == SHARD for v in arrays.values()), "Lost panel")
        digest = sha256()
        with gzip.open(folder/(tag+".jsonl.gz"), "rb") as f:
            for j in range(SHARD):
                i = b*SHARD+j
                lines = [next(f), next(f)]
                digest.update(b"".join(lines))
                items = [parse(line) for line in lines]
                validate_pair(items, groups[i], i, clearance["prepare"])
                cpu, gpu = (r["metrics"] for r in items)
                s.unique(cpu["starts"], earlier)
                need(cpu["dataset_sha256"] not in datasets, "Repeated dataset")
                datasets.add(cpu["dataset_sha256"])
                if not gpu["numerical_abort"]:
                    need(gpu["input_id"] not in used, "Repeated test input")
                    used.add(gpu["input_id"])
                    for state in gpu["fits"].values():
                        need(state["state_id"] not in fits, "Repeated learned parameters")
                        fits.add(state["state_id"])
                values = content(arrays, j)
                validate_arrays(values, gpu["numerical_abort"] is not None)
                yield items, values
            need(not f.read(1) and digest.hexdigest() == doc["files"][tag]["ledger"], "Ledger mismatch")
    need(len(earlier) == original+337920 and len(datasets) == 320, "Missing starts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--history", type=Path)
    a = p.parse_args()
    if a.verify:
        print("Verified", sum(1 for _ in records(a.out, history=a.history)), "fresh blocks")
    else:
        emit(a.out, a.workers, a.history)
