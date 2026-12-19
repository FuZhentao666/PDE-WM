"""Validate fresh charge comparisons and rederive all decisions outside the simulator."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm import wave10_charge as s
from pde_wm.wave10.common import ident, load, sha
from pde_wm.wave10_galerkin import require
from scripts import run_wave10_charge as reg, export_wave10_veto as veto
from scripts import check_wave10_phase_signs as check, export_wave10_return as feedback
from scripts.export_wave10_phase import open_gzip, raw

DEST = ROOT/"results/wave10_archive/charge"
VERSION = ("5a8c42b7be7c08396069a514027314dcfbfdf4f2",
           "098a13de0cb6e66bedfebbfa4f3ced9c90204a132a02504b571c5558abc8c537")
BANK = "f50945c12d97e6974ca2490df273e7a2a6109b9bc5d38a42ab9af0b8af19edfb"
TRACE = {"initial", "zero", "field", "distance", "trial", "choice", "executed", "latent", "invalid"}
FIELDS = {"cost", "instant", "preview", "individual_min", "prefix_min", "individual_bad",
          "prefix_bad", "slack", "fee", "nonzero", "changed", "trial_gap"}
read = veto.read


def plan(lock):
    jobs = list(reg.tasks())
    require((lock["git_commit"], lock["source_sha256"]) == VERSION and len(jobs) == lock["jobs"] == 192
            and reg.parent.digest(reg.parent.PIN) == lock["veto_sha256"]
            and reg.parent.digest(reg.feedback.PIN_FILE) == lock["return_sha256"]
            and reg.parent.digest(reg.DOC) == lock["protocol_sha256"] and ident(jobs) == lock["config_sha256"],
            "Changed charge assignment")
    return {f"{e}_{k}": [c for c in jobs if (c["env"], c["scheme"]) == (e, k)]
            for e in s.source.TASKS for k in s.source.SCHEMES}


def eligible(folder):
    proof = veto.certificate(folder)
    require(ident(proof) == BANK, "Unexpected new starts")
    ancestor = veto.eligible(folder.parent/"veto")
    with gzip.open(folder.parent/"return/preflight.json.gz", "rb") as f:
        other = check.parse(f.read())
    feedback.certify(other, read(reg.feedback.PIN_FILE))
    reg.validate(proof, {"veto": dict(**ancestor, sha256=ident(ancestor)), "return": other})
    return proof["banks"]


def metadata(r, c, lock, proof):
    check.check_attempts(r, c, lock)
    m = r["metrics"]
    require(m["input_id"] == proof["input_id"] and m["sources"] == {"contrast": proof["sources"]["contrast"]}
            and m["physics"] == c["physics"] and m["periods"] == 72000 and m["solver_branches"] == 965760
            and len(m["initial"]) == 16 and check.sha(m["trace"]) and set(m["rows"]) == set(s.LABELS),
            "Invalid inputs or solver counts")
    require(r["dataset_seed"] == c["train_ds"] and r["training_seed"] == c["seed"]
            and r["test_seed"] == c["ds"] and r["evaluation_seed"] == c["evaluation"]
            and r["environment"] == c["env"] and r["hypothesis"] == c["hypothesis"]
            and r["checkpoint"] == proof["sources"]["contrast"]["path"]
            and r["starts"] == proof["starts"] and r["projected"] == proof["projected"]
            and check.sha(r["trace_sha256"]), "Broken match")
    require(r["verified"] == dict(commands=64000, fractions=320000, continuations=637760),
            "Incomplete decision replay")
    for i, name in enumerate(s.LABELS):
        d = m["rows"][name]
        require(set(d["by_horizon"]) == set(map(str, s.ENDS)), "Missing prefix")
        for flag in ("physical", "numerical", "latent"):
            require(len(d[flag]) == 16 and all(type(q) is int and (q == -1 or 1 <= q <= 500) for q in d[flag]),
                    "Invalid first alarm")
        alarm = np.asarray(d["numerical"])
        for h in s.ENDS:
            row = d["by_horizon"][str(h)]
            require(set(row) == (FIELDS if i else {"cost"}) and all(len(v) == 16 for v in row.values()),
                    "Missing summary or start")
            clean = (alarm < 0) | (alarm > h)
            w = {k: np.asarray(v, float)[clean] for k, v in row.items()}
            require(all(np.isfinite(v).all() for v in w.values()) and (w["cost"] >= 0).all(),
                    "Unmarked invalid summary")
            if not i:
                continue
            cap = sum(min(s.LENGTHS[i-1], j) for j in range(1, h+1))
            for k in ("nonzero", "changed", "prefix_bad", "individual_bad"):
                limit = cap if k.endswith("bad") else h
                require(((w[k] >= 0) & (w[k] <= limit) & (w[k] == np.floor(w[k]))).all(), "Invalid count")
            require(all((w[k] >= 0).all() for k in ("preview", "instant", "slack", "fee", "prefix_min", "trial_gap"))
                    and (w["prefix_bad"] == 0).all() and (w["instant"] >= w["slack"]).all()
                    and (w["cost"] >= w["fee"]).all(), "Impossible cumulative selector")
            require(((w["individual_min"] < 0) == (w["individual_bad"] > 0)).all()
                    and (i % 2 == 1 or (w["individual_bad"] == 0).all()), "Impossible separate selector")
            require(((w["changed"] > 0) | (w["trial_gap"] == 0)).all(), "Identical choice with nonzero gap")


def independent(trace, report, ends=s.ENDS):
    """Use explicit NumPy candidates with the effort computed from each commanded vector."""
    x = {k: t.numpy() for k, t in trace.items()}
    require(set(x) == TRACE, "Unexpected trace columns")
    a, n, h, l, m = x["field"].shape
    require((a, l, m) == (8, 5, 4) and h == max(ends), "Incorrect number of alternatives")
    ref = x["zero"]
    rows = report["rows"]
    advances = 0

    def first(mask):
        return np.where(mask.any(1), mask.argmax(1)+1, -1).tolist()

    def agree(row, key, want):
        actual = np.array(row[key], dtype=float)
        require(actual.shape == (n,) and np.allclose(actual, np.where(np.isfinite(want), want, np.nan),
                rtol=1.e-11, atol=1.e-10, equal_nan=True), "Changed accounting in "+key)

    def alerts(row, charged, state, invalid, latent):
        bad_cost = ~np.isfinite(charged.cumsum(1))
        high = state > 100*np.maximum(1., x["initial"][:, None])
        require(first(bad_cost | invalid) == row["numerical"] and first(bad_cost | high) == row["physical"]
                and first(latent) == row["latent"], "Changed alarm classification")

    alerts(rows["zero"], ref, ref, np.zeros_like(ref, bool), np.zeros_like(ref, bool))
    for end in ends:
        agree(rows["zero"]["by_horizon"][str(end)], "cost", ref[:, :end].sum(-1))
    for i, name in enumerate(s.ARMS):
        row = rows[name]
        depth = 2 if i % 4 < 2 else 4
        length = np.minimum(np.arange(h, 0, -1), depth)
        valid = np.arange(m)[None, :] < length[:, None]
        advances += int(length.sum())*l*n
        field = x["field"][i]
        require(np.all((field == 0) | valid[None, :, None, :]), "Extraneous lookahead")
        bad = x["invalid"][i]
        proposal = np.where(bad[..., None], 0., x["trial"][i].astype(float))
        commands = proposal[:, :, None, :]*np.arange(5)[None, None, :, None]/4
        fee = .01*np.mean(commands**2, -1)
        costs = field.copy()
        costs[..., 0] += fee
        movement = x["distance"][i]+fee
        running = costs.cumsum(axis=-1)
        clean = (~bad & np.isfinite(running).all((2, 3)) & np.isfinite(movement).all(2))
        instant = costs[:, :, :1, 0]-costs[..., 0]
        tol = 1.e-9*np.maximum(1., np.maximum(costs[:, :, :1, 0], costs[..., 0]))
        mask = instant-movement > tol
        mask[..., 0] = True
        best = []
        for table in (running, costs):
            z, trial = table[:, :, :1, 1:], table[..., 1:]
            passed = z-trial > 1.e-9*np.maximum(1., np.maximum(z, trial))
            mask[..., 1:] &= (passed | ~valid[None, :, None, 1:]).all(-1)[..., 1:]
            chosen = np.where(mask, running[..., -1], np.inf).argmin(-1)
            best.append(np.where(clean, chosen, 0))
        idx = best[i % 2]
        require(np.array_equal(x["choice"][i], idx), "Different decision")
        loc = (np.arange(n)[:, None], np.arange(h)[None, :])
        at = (*loc, idx)
        require(np.array_equal(x["executed"][i], commands[at]), "Changed command")
        paid = costs[at]
        alerts(row, paid[..., 0], field[at][..., 0], ~clean, x["latent"][i])
        diff = running[(*loc, best[1])][..., -1]-running[(*loc, best[0])][..., -1]
        for end in ends:
            now = row["by_horizon"][str(end)]
            use = np.arange(m)[None, :] < np.minimum(depth, np.arange(end, 0, -1))[:, None]
            used = np.where(use, paid[:, :end], 0.)
            zero = np.where(use, costs[:, :end, 0], 0.)
            d = zero-used
            prefix = zero.cumsum(-1)-used.cumsum(-1)
            for key, v in (("cost", paid[..., 0]), ("fee", fee[at]), ("nonzero", (commands[at] != 0.).any(-1)),
                           ("slack", instant[at]-movement[at]), ("changed", best[0] != best[1]),
                           ("trial_gap", diff), ("instant", instant[at])):
                agree(now, key, v[:, :end].sum(-1))
            agree(now, "preview", prefix[..., -1].sum(1))
            for key, v in (("individual", d), ("prefix", prefix)):
                agree(now, key+"_bad", (v < 0.).sum((1, 2)))
                agree(now, key+"_min", np.where(use, v, np.inf).min((1, 2)))
    return dict(commands=a*n*h, fractions=a*n*h*l, continuations=advances-a*n*h*l)

def extract(item):
    torch.set_num_threads(1)
    c, lock, proof = item
    folder = s.STUDY/"jobs"/c["experiment_id"]
    r = read(folder/"status.json")
    attempt = folder/Path(r["artifact_path"]).name
    require(not (folder/"active").exists() and read(folder/"config.json") == c
            and read(attempt/"run.json") == r and read(attempt/"metrics.json") == r["metrics"],
            "Inconsistent attempt")
    previous = []
    for p in sorted(folder.glob("attempt_*")):
        if p != attempt:
            old = read(p/("interrupted.json" if (p/"interrupted.json").exists() else "run.json"))
            old.pop("launch", None)
            previous.append(old)
    _, inputs = s.source.inputs(c["env"], c["ds"], c["evaluation"], n=s.N)
    _, sources = s.source.controllers(c["env"], c["train_ds"], c["seed"], "cpu")
    require(dict(**inputs, sources=sources) == proof, "Input or fit discrepancy")
    file = attempt/"trace.pt"
    trace = load(file)
    audit = s.audit(trace)
    require(audit == {k: r["metrics"][k] for k in audit}, "Changed trace")
    with np.errstate(invalid="ignore", over="ignore"):
        verification = independent(trace, audit)
    r.pop("launch", None)
    r.update(earlier_attempts=previous, hypothesis=c["hypothesis"], environment=c["env"],
             dataset_seed=c["train_ds"], training_seed=c["seed"], test_seed=c["ds"],
             evaluation_seed=c["evaluation"], checkpoint=sources["contrast"]["path"], trace_sha256=sha(file),
             starts=proof["starts"], projected=proof["projected"], verified=verification)
    metadata(r, c, lock, proof)
    return raw(r)


def records(folder=DEST):
    doc = read(folder/"manifest.json")
    lock = read(reg.PIN)
    groups = plan(lock)
    require(doc["lock"] == lock and doc["jobs"] == 192 and set(doc["shards"]) == set(groups), "Incomplete panel")
    banks = eligible(folder)
    traces, files = set(), set()
    inputs = {}
    for tag, jobs in groups.items():
        digest = hashlib.sha256()
        with gzip.open(folder/(tag+".jsonl.gz"), "rb") as f:
            for c, line in zip(jobs, f, strict=True):
                digest.update(line)
                r = check.parse(line)
                key = veto.bkey(c)
                metadata(r, c, lock, banks[key])
                inputs.setdefault(key, r["metrics"]["input_id"])
                require(inputs[key] == r["metrics"]["input_id"] and r["trace_sha256"] not in files
                        and r["metrics"]["trace"] not in traces, "Repeated trace or unmatched panel")
                traces.add(r["metrics"]["trace"])
                files.add(r["trace_sha256"])
                yield r
        require(doc["shards"][tag] == dict(jobs=len(jobs), sha256=digest.hexdigest()), "Changed charge ledger")
    require(len(inputs) == len(set(inputs.values())) == 64, "Wrong number of distinct panels")


def export(out, workers):
    lock = read(reg.PIN)
    groups = plan(lock)
    for jobs in groups.values():
        for c in jobs:
            folder = s.STUDY/"jobs"/c["experiment_id"]
            require((folder/"status.json").is_file() and not (folder/"active").exists(), "Open assignment")
            with (folder/"status.json").open(encoding="utf-8") as f:
                status = next((line.split('"')[3] for line in f if line.startswith('  "status":')), None)
            require(status == "complete", "Incomplete cohort")
    proof = read(reg.PREFLIGHT)
    banks = reg.banks()
    require(proof["sha256"] == BANK and banks == proof["banks"], "Unexpected input ledger")
    out.mkdir(exist_ok=False, parents=True)
    with open_gzip(out/"preflight.json.gz") as f:
        f.write(raw(proof))
    shards = {}
    with ProcessPoolExecutor(workers) as pool:
        for tag, jobs in groups.items():
            digest = hashlib.sha256()
            with open_gzip(out/(tag+".jsonl.gz")) as f:
                for line in pool.map(extract, [(c, lock, banks[veto.bkey(c)]) for c in jobs]):
                    f.write(line)
                    digest.update(line)
            shards[tag] = dict(jobs=len(jobs), sha256=digest.hexdigest())
            print("Verified", tag, len(jobs), flush=True)
    doc = dict(jobs=192, lock=lock, input_certificate=BANK, shards=shards)
    (out/"manifest.json").write_bytes(raw(doc))
    print("Verified all paired pulse selectors")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEST)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--verify", action="store_true")
    opts = cli.parse_args()
    torch.set_num_threads(1)
    if opts.verify:
        print("Verified jobs", sum(1 for _ in records(opts.out)))
    else:
        export(opts.out, opts.workers)
