"""Reconstruct incoming states of the closed veto study and intervene for one period.

The same 192 assignments are reused. A public export of the parent jobs must
exist first. No processing of an open cohort is supported.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm import wave10_crossing as cr, wave10_veto as veto
from pde_wm.wave10.common import atomic, ident, load, sha
from pde_wm.wave10_galerkin import FourierFlow, require
from scripts import export_wave10_veto as parent, run_wave10_veto as reg
from scripts import summarize_wave10_veto as frozen

PROTOCOL = "69e2d6c778470fbda160c28f63e9d41511d46ac3d8a06d4ac0bf66df0869dc6a"
DOC = ROOT/"docs/WAVE10_CROSSING_PROTOCOL.md"
PUBLIC = ROOT/"results/wave10_archive/crossing"
READOUT = ["reference", "proposal", "fee", "accepted", "period", "index", "ok", "incoming",
           "costs", "prefix", "field_sha256"]


def version():
    require(reg.digest(DOC) == PROTOCOL, "Changed intervention protocol")
    files = (Path(__file__), ROOT/"pde_wm/wave10_crossing.py", ROOT/"pde_wm/wave10_veto.py",
             ROOT/"pde_wm/wave10_galerkin.py", ROOT/"scripts/export_wave10_veto.py")
    return ident({p.name: reg.digest(p) for p in files})


def assignments(folder):
    """Check all six final export shards in isolation, including the original ordering."""
    lock = parent.read(reg.PIN)
    batches = parent.plan(lock)
    manifest = parent.read(folder/"manifest.json")
    inputs = parent.certificate(folder)
    require(manifest["lock"] == inputs["publication"] == lock and manifest["jobs"] == 192 and
            set(manifest["shards"]) == set(batches), "Incomplete parent export")
    reg.validate(inputs)
    tasks, traces = {}, set()
    for group, configs in batches.items():
        h = hashlib.sha256()
        with gzip.open(folder/(group+".jsonl.gz"), "rb") as f:
            for line, c in zip(f, configs, strict=True):
                h.update(line)
                r = parent.check.parse(line)
                proof = inputs["banks"][parent.bkey(c)]
                parent.metadata(r, c, lock, proof)
                require(c == r["configuration"] and c["experiment_id"] not in tasks and
                        r["trace_sha256"] not in traces, "Parent trace or configuration mismatch")
                tasks[c["experiment_id"]] = r
                traces.add(r["trace_sha256"])
        require(manifest["shards"][group] == dict(jobs=32, sha256=h.hexdigest()), "Parent digest")
    require(len(tasks) == 192, "Missing assignments")
    return [tasks[c["experiment_id"]] for c in reg.tasks()]


def assigned(index, shard, shards):
    """Balance both environments on every card, preserving idempotent task order."""
    block, env = divmod(index, 2)
    return (block+env*(shards//2)) % shards == shard


def raw_files(root, job):
    c = job["configuration"]
    folder = root/"jobs"/c["experiment_id"]
    require(not (folder/"active").exists() and parent.read(folder/"config.json") == c,
            "Open or changed parent")
    path = folder/Path(job["artifact_path"]).name/"trace.pt"
    require(sha(path) == job["trace_sha256"], "Changed raw commands")
    bank, proof = veto.inputs(c["env"], c["ds"], c["evaluation"])
    require(proof["input_id"] == job["metrics"]["input_id"], "Changed initial state or forcing")
    trace = load(path)
    require(set(trace) == parent.TRACE and parent.verify_local(trace) == job["checks"],
            "Recomputed first excess differs")
    audit = veto.audit(trace)
    require(audit == {k: job["metrics"][k] for k in audit}, "Recorded field or policy changed")
    return bank, trace


def status(job):
    """Use the identical complete-path definitions as the parent summary."""
    rows = job["metrics"]["rows"]
    def path(key):
        row = rows[key]
        return frozen.vectors(row, veto.H,
                              frozen.validate(row, key, job["checks"].get(key)), key)
    z = path("zero")["cost"]
    events = {}
    for policy in cr.POLICIES:
        v = path(policy)
        a = frozen.score(v, z)
        frozen.local(a, v, veto.H)
        order = job["checks"][policy]["order"]
        events[policy] = dict(intact=order["valid"], first=order["first"],
                              valid=a["valid"].tolist(), strict=a["strict"].tolist())
    return events


def payload_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype="<c16").tobytes()).hexdigest()


def binding(job, source, device):
    c = job["configuration"]
    return dict(protocol=PROTOCOL, source=source, device=device, task=c["experiment_id"],
                parent=job["trace_sha256"], trace=job["metrics"]["trace"],
                inputs=job["metrics"]["input_id"], configuration=ident(c),
                physics=c["physics"], status=status(job))


def save_npz(path, **data):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    os.replace(tmp, path)


def calculate(job, bank, trace, device):
    c = job["configuration"]
    s = c["physics"]
    op = FourierFlow(s["grid"], s["cutoff"], s["reynolds"], s["dt"], device)
    record, box, count = cr.evaluate(op, bank, trace, job["checks"], s["substeps"])
    record["field_sha256"] = np.array([payload_hash(v) for v in box], dtype="S64")
    return record, box, count


def check_receipt(folder, bind):
    m = parent.read(folder/"receipt.json")
    require(m["binding"] == bind and m["raw"] == sha(folder/"snapshots.npz")
            and m["result"] == sha(folder/"costs.npz"), "Invalid or stale crossing replay")
    return m


def one(job, study, work, device, source):
    hardware = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    bind = binding(job, source, hardware)
    dest = work/bind["task"]
    if (dest/"receipt.json").exists():
        check_receipt(dest, bind)
        return
    dest.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    bank, trace = raw_files(study, job)
    record, box, count = calculate(job, bank, trace, device)
    save_npz(dest/"snapshots.npz", box=box)
    save_npz(dest/"costs.npz", **record)
    atomic(dest/"receipt.json", dict(binding=bind, result=sha(dest/"costs.npz"),
                                      raw=sha(dest/"snapshots.npz"), batch_retry=count,
                                      elapsed=time.monotonic()-t,
                                      commit=os.environ.get("WAVE10_COMMIT", "")))


def validate_record(data, job, fixed=cr.FIXED):
    dates = cr.targets(job["checks"], fixed)
    ix = np.argwhere(dates > 0)
    n = len(ix)
    shapes = dict(index=(n, 3), period=(n,), fee=(n,), proposal=(n, 8), reference=(n, 5),
                  accepted=(n,), incoming=(n, 2), costs=(n, len(cr.CASES), 3),
                  prefix=(n, 3), ok=(n,), field_sha256=(n,))
    require(set(data) == set(shapes) == set(READOUT), "Missing columns")
    for key, shape in shapes.items():
        a = data[key]
        dtype = ("S64" if key == "field_sha256" else "i8" if key in ("index", "period")
                 else "?" if key in ("accepted", "ok") else "f8")
        require(a.shape == shape and a.dtype == np.dtype(dtype), "Unexpected column "+key)
    require(np.array_equal(ix, data["index"]) and
            np.array_equal(dates[tuple(ix.T)], data["period"]), "Changed snapshot times")
    fee = .01*np.square(data["proposal"]).mean(axis=1)
    require(np.all(np.abs(data["proposal"]) <= .300001)
            and np.allclose(fee, data["fee"], rtol=2.e-15, atol=1.e-18)
            and np.all(data["prefix"] >= 0.) and np.all(data["prefix"][:, 2] <= 2*(data["period"]-1)),
            "Unbound actuator or prefix")
    require(all(parent.check.sha(x.decode()) for x in data["field_sha256"]), "Invalid field hashes")
    ref = data["reference"]
    require(np.isfinite(ref).all() and (ref >= 0).all()
            and np.array_equal(cr.gate(ref[:, 2:]), data["accepted"])
            and np.array_equal(cr.validate(data), data["ok"]), "Unverified reference or replay mask")
    # Check first-excess charges directly against the public veto export.
    for i, (arm, timing, start) in enumerate(ix):
        if timing:
            continue
        order = job["checks"][cr.POLICIES[arm]]["order"]
        u, x, p = ref[i, 2:]
        c = p if data["accepted"][i] else x
        expect = [order[k][start] for k in ("incoming", "untreated", "free", "paid")]
        require(np.array_equal([ref[i, 0]-ref[i, 1], u, x, c], expect), "Changed first higher stage")
    # The two selection rules occasionally point to the same period.
    lookup = {tuple(k): i for i, k in enumerate(ix)}
    for i, (arm, timing, start) in enumerate(ix):
        if timing or data["period"][i] != fixed:
            continue
        j = lookup[(arm, 1, start)]
        for col in ("proposal", "accepted", "reference", "field_sha256", "ok"):
            require(np.array_equal(data[col][i], data[col][j]), "Repeated time changed")
        require(np.allclose(data["costs"][i], data["costs"][j], rtol=cr.TOL, atol=cr.TOL,
                            equal_nan=True), "Repeated interventions differ")


def put(z, name, payload):
    item = zipfile.ZipInfo(name, date_time=(2026, 12, 19, 0, 0, 0))
    item.create_system = 3
    item.external_attr = 0o100644 << 16
    z.writestr(item, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def array_bytes(data):
    out = io.BytesIO()
    np.save(out, data, allow_pickle=False)
    return out.getvalue()


def collect(jobs, work, out, source):
    """Export all costs and the first eligible snapshots in original assignment order."""
    require(len(jobs) == 192, "Wait for complete assignment")
    for r in jobs:
        require((work/r["configuration"]["experiment_id"]/"receipt.json").is_file(), "Open intervention")
    out.mkdir(parents=True, exist_ok=True)
    path = out/"trials.zip"
    require(not path.exists(), "Refusing to replace a completed export")
    temp = out/f"trials-{os.getpid()}.tmp"
    rows, examples = [], {}
    with zipfile.ZipFile(temp, "w") as z:
        for j, r in enumerate(jobs):
            c = r["configuration"]
            folder = work/c["experiment_id"]
            platform = parent.read(folder/"receipt.json")["binding"]["device"]
            receipt = check_receipt(folder, binding(r, source, platform))
            payload = (folder/"costs.npz").read_bytes()
            with np.load(io.BytesIO(payload), allow_pickle=False) as a:
                data = dict(a)
            validate_record(data, r)
            with np.load(folder/"snapshots.npz", allow_pickle=False) as a:
                box = a["box"]
            require(len(box) == len(data["index"]) and
                    all(payload_hash(v) == h.decode() for v, h in zip(box, data["field_sha256"])),
                    "Snapshots differ from records")
            put(z, f"jobs/{j:03d}.npz", payload)
            for i, (arm, time_ix, start) in enumerate(data["index"]):
                name = "_".join([c["env"], c["scheme"], cr.POLICIES[arm], cr.TIMES[time_ix]])
                if name in examples or not data["ok"][i]:
                    continue
                examples[name] = dict(job=j, row=i, start=int(start))
                put(z, f"fields/{name}.npy", array_bytes(box[i]))
            rows.append(receipt)
    os.replace(temp, path)
    atomic(out/"manifest.json", dict(protocol=PROTOCOL, source=source, cases=list(cr.CASES),
                                      policies=list(cr.POLICIES), times=list(cr.TIMES),
                                      sha256=sha(path), records=rows, examples=examples))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents", type=Path, default=parent.DEST, help="Final public veto export")
    p.add_argument("--study", type=Path, default=veto.STUDY, help="Private veto directory with jobs/")
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--tasks", type=int, nargs="+")
    p.add_argument("--export", type=Path, help="Collect only, into this directory")
    a = p.parse_args()
    torch.set_num_threads(1)
    source = version()
    index, total = a.shard
    require(0 <= index < total, "Invalid shard")
    jobs = assignments(a.parents)
    if a.export:
        require(a.tasks is None and total == 1, "Export requires all assignments")
        return collect(jobs, a.work, a.export, source)
    if a.tasks is not None:
        require(total == 1 and len(set(a.tasks)) == len(a.tasks)
                and min(a.tasks) >= 0 and max(a.tasks) < len(jobs), "Invalid subset")
    for i, job in enumerate(jobs):
        selected = i in a.tasks if a.tasks is not None else assigned(i, index, total)
        if not selected:
            continue
        t = time.monotonic()
        print("start", i, job["configuration"]["experiment_id"], flush=True)
        one(job, a.study, a.work, a.device, source)
        print("complete", i, round(time.monotonic()-t, 2), flush=True)


if __name__ == "__main__":
    main()
