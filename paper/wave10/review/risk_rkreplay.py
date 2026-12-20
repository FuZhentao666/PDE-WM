"""CPU replay for the released first-switch development panel.

Prepare checks all receipts, sources and input identities before reconstruction.
Replay takes no future force or post-event outcome. The archived phase changes
and validation targets are held in separate files for subsequent testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy

if __package__:
    from . import risk_impulse as cpu
else:
    import risk_impulse as cpu

PIN = "f1727f33ff54df8ffa02b8fcd25ad2ad4dc76b20"
GROUPS = ("jump", "jumpfine")
ATOL = 3.e-10
need = cpu.need


def sha(file):
    with Path(file).open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save(folder, stem, arrays, details):
    """Immutable completion marker written last. Refuse to replace any attempt."""
    dst = folder/(stem+".npz")
    with dst.open("xb") as f:
        np.savez_compressed(f, **arrays)
    with (folder/(stem+".json")).open("x", encoding="utf-8") as f:
        json.dump(dict(details, sha256=sha(dst)), f, sort_keys=True, indent=2, allow_nan=False)


def load(folder, stem):
    path = folder/(stem+".npz")
    details = json.loads((folder/(stem+".json")).read_bytes())
    need(sha(path) == details["sha256"], "Changed file "+stem)
    with np.load(path, allow_pickle=False) as f:
        return dict(f), details


def ledger(folder):
    return json.loads((folder/"ledger.json").read_bytes())


def prepare(source, out, revision=PIN):
    """Only call on already released data. Use the pinned project via PYTHONPATH."""
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pde_wm import wave10_risk_io as io, wave10_veto as v
    from pde_wm.wave10.common import hashes
    need(__debug__ and len(revision) == 40, "Need Python assertions and a source pin")
    # Check both supplied job manifests in full before opening any payload.
    jobs = {group: io.entries(source/group, revision) for group in GROUPS}
    need(len(jobs["jump"]) == len(jobs["jumpfine"]), "Unpaired schedules")
    out.mkdir(parents=True, exist_ok=False)
    catalog, pairs = [], {}
    for group in GROUPS:
        for c, p, chain in jobs[group]:
            scheme = "low" if group == "jump" else "fine"
            need(c["scheme"] == scheme and c["stage"] == "jump" and
                 c["variant"] == "base" and c["proposal"] == "contrast",
                 "Unexpected jump protocol")
            q, meta = io.records(p), io.read(p/"summary.json")
            spec = v.settings(c["env"], scheme)
            need(hashes(q) == meta["hashes_result"] and spec == meta["solver"],
                 "Payload or solver mismatch")
            bank, proof = v.inputs(c["env"], c["initial"], c["noise"], c["n"], c["horizon"])
            need(proof == meta["source"], "Changed input streams")
            theta = bank["drive"]
            n = c["n"]
            change = (theta[:, 1:]-theta[:, :1]).abs().amax(-1) > .0001
            s = change.long().argmax(1)+1
            need(((s >= 7) & (s <= 12)).all() and torch.equal(s, q["switch"])
                 and torch.equal(theta[:, 0], q["initial"]), "Event mismatch")
            t = torch.arange(c["horizon"])[None, :]
            need(torch.equal(theta[t < s[:, None]], theta[:, :1].expand_as(theta)[t < s[:, None]])
                 and torch.equal(theta[torch.arange(n), s], q["post_force"])
                 and torch.equal(theta[torch.arange(n), s+1], q["post_force"]), "Drive mismatch")
            need(q["action"].shape == (n, 8) and q["action"].abs().max() < .300001,
                 "Unexpected first action")
            key = (c["env"], c["fit"], c["initial"], c["noise"])
            if group == "jump":
                need(key not in pairs, "Duplicate input key")
                pairs[key] = proof["input_id"]
            else:
                need(pairs.pop(key) == proof["input_id"], "Unpaired input streams")
            label = p.parent.name
            before = {k: q[k].numpy() for k in ("initial", "switch", "action", "pre_energy",
                      "component", "prior_delta", "pre_invalid", "fee", "pre_cost", "local")}
            before.update(seed_field=bank["initial"].numpy(), jets=bank["jets"].numpy())
            after = {k: q[k].numpy() for k in ("post_force", "actual", "rate", "alarm", "invalid",
                     "sign", "component", "initial", "switch", "action")}
            after.update(end_energy=q["energy"][0].numpy())
            details = dict(name=label, config=c, spec=spec, original=chain[-1]["records"],
                           original_summary=chain[-1]["summary"], attempts=len(chain),
                           fit=meta["fit"], weights=meta["weights"], inputs=proof["input_id"])
            save(out, label+"_source", before, details)
            save(out, label+"_outcome", after, details)
            catalog.append(details)
            print(label, "verified", proof["input_id"], flush=True)
    need(not pairs, "Unmatched fits")
    manifest = dict(revision=revision, jobs=catalog, numpy=np.__version__, torch=torch.__version__,
                    scipy=scipy.__version__, python=sys.version, replay=sha(__file__),
                    cpu=sha(cpu.__file__))
    with (out/"ledger.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, sort_keys=True, indent=2, allow_nan=False)


def operator(spec):
    return cpu.Flux(spec["grid"], spec["cutoff"], spec["reynolds"], spec["dt"])


def replay(op, steps, x, jets, initial, action, switch):
    """Independent flux form. Returns two fields immediately before the event."""
    need(0 < switch <= 12 and steps > 0, "Bad pulse duration")
    steady = cpu.forcing(initial, op.n)
    force = np.stack([steady, steady+(jets*action[:, None, None]).sum(0)])
    pair = np.stack([x, x])
    energies = []
    for period in range(switch):
        f = steady if period else force
        for _ in range(steps):
            pair = op.step(pair, f)
        energies.append(.5*op.inner(pair, pair))
    basis = np.stack([cpu.forcing(v, op.n) for v in np.eye(4)])
    delta = pair[1]-pair[0]
    fee = .01*np.mean(action**2)
    changes = np.diff(energies, axis=1).ravel()
    fields = dict(component=op.inner(delta, basis), prior_delta=.5*op.inner(delta, delta),
                  pre_energy=np.asarray(energies), fee=fee, pre_cost=changes.sum()+fee,
                  local=changes[0]+fee)
    return pair, fields


def compare(actual, expected, key):
    need(np.shape(actual) == np.shape(expected) and np.all(np.isfinite(actual))
         and np.all(np.isfinite(expected)), "Bad reference "+key)
    error = float(np.max(np.abs(np.asarray(actual)-expected)))
    need(error <= ATOL, f"Reference mismatch {key} error={error}")
    return error


def part(label, lo, hi):
    return f"{label}_{lo:04d}_{hi:04d}"


def reconstruct(folder, index, lo, hi):
    tic = time.perf_counter()
    log = ledger(folder)
    need(sha(__file__) == log["replay"] and sha(cpu.__file__) == log["cpu"], "Source drift")
    job = log["jobs"][index]
    label, spec = job["name"], job["spec"]
    need(0 <= lo < hi <= job["config"]["n"], "Start range outside job")
    q, meta = load(folder, label+"_source")
    need({k: meta[k] for k in job} == job, "Mismatched source record")
    op = operator(spec)
    x, jets = (cpu.unpack(q[k], op.n, spec["cutoff"]) for k in ("seed_field", "jets"))
    pairs, errors = [], []
    for i in range(lo, hi):
        count = int(q["switch"][i])
        need(not q["pre_invalid"][i], f"Failed pre-event start {label}:{i}")
        pair, check = replay(op, spec["substeps"], x[i], jets, q["initial"][i], q["action"][i], count)
        err = [compare(val, q[k][:count, :, i] if k == "pre_energy" else q[k][i], k)
               for k, val in check.items()]
        errors.append(err)
        pairs.append(pair)
        print(label, i, "worst discrepancy", max(err), "elapsed", time.perf_counter()-tic, flush=True)
    details = dict(index=index, lo=lo, hi=hi, name=label, spec=spec, checks=list(check),
                   seconds=time.perf_counter()-tic, input_sha256=meta["sha256"], pid=os.getpid())
    save(folder, part(label, lo, hi),
         dict(pair=np.stack(pairs), initial=q["initial"][lo:hi], errors=np.array(errors)), details)


def chunks(folder, size):
    need(size > 0, "Bad chunk width")
    rows = []
    for i, j in enumerate(ledger(folder)["jobs"]):
        n = j["config"]["n"]
        spec = j["spec"]
        cost = spec["grid"]**2*spec["substeps"]
        for lo in range(0, n, size):
            rows.append((-cost, i, lo, min(n, lo+size)))
    for _, i, lo, hi in sorted(rows):
        yield i, lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--prepare", type=Path, help="Released jump and jumpfine parent directory")
    command.add_argument("--chunks", type=int)
    command.add_argument("--part", nargs=3, type=int, metavar=("JOB", "LO", "HI"))
    parser.add_argument("--revision", default=PIN)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.folder, args.revision)
    elif args.chunks:
        for line in chunks(args.folder, args.chunks):
            print(*line)
    else:
        reconstruct(args.folder, *args.part)


if __name__ == "__main__":
    main()
