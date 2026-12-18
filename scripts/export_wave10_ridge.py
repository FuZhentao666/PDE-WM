#!/usr/bin/env python3
"""Reconstruct planner and observer identities for the KS regularization sweep."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_ridge as plan
from scripts.export_wave10_phase import raw, read, require, open_gzip
from scripts.export_wave10_kernel import status
from pde_wm.wave10.public_arrays import pack, unpack

REV = "42cffed64ee9a60a8f0a040f0e147d139140eeeb"
SHA = "c8ef03ef28fe78272d872bb79c356c93ad140421a08a1509d6d3d92b86c5290b"
DEST = ROOT/"results/wave10_archive/ridge"


def tasks():
    return [c for p in plan.PHASES for c in plan.tasks(p)]


def check(r, c):
    require(r["configuration"] == c and r["experiment_id"] == c["experiment_id"], "Wrong configuration")
    require(r["git_commit"] == REV and r["source_sha256"] == SHA, "Mismatched calculation code")
    require(r["status"] == "complete" and not r["failure_reason"] and r["exit_code"] == 0, "Incomplete result")
    require(r["device"] == "cpu" and r["pid"] > 0 and r["runtime"] > 0, "Missing processor evidence")
    require(all(v["configuration"] == c and v["status"] == "failed" and v["failure_reason"]
                for v in r["earlier_attempts"]), "Inconsistent earlier attempt")
    if c["kind"] == "ridgefit":
        require(set(r["response"]) == set(r["metrics"]["fits"]) == set(map(str, plan.POWERS)), "Missing fit")
    else:
        require(c["source"] == r["metrics"]["baseline"] == c["baseline"]["experiment_id"], "Wrong parent")
        require(r["validation"]["steps"] == 32000 and r["validation"]["plans"] == 320, "Short trace")


def fit_audit(r, folder):
    import torch
    from pde_wm import wave10_ridge as assay
    from pde_wm.wave10.common import load, base, dataset, environment, hashes, ident
    from pde_wm.wave10.filters import projections
    from pde_wm.wave10.physical import maps
    c, m = r["configuration"], r["metrics"]
    ds = c["ds"]
    fits = load(folder/"fits.pt")
    data = load(dataset("ks", ds))
    fits[-4] = load(base("ks", ds)/"anchor.pt")["anchor"]
    basis = fits[-4]["pod_basis"]
    require(hashes(data["train_100"]) == m["train"] and hashes(data["val_id"]) == m["validation"],
            "Changed training or validation set")
    x, y = train = assay.design(data["train_100"], basis.double())
    val = assay.design(data["val_id"], basis.double())
    w = (basis.T @ maps(environment(data["meta"]))[0]).double()
    r["response"] = {}
    for power in plan.POWERS:
        anchor = fits[power]
        assay.common(fits[-4], anchor)
        row = m["fits"][str(power)]
        require(ident(hashes(anchor)) == row["anchor_id"], "Changed linear coefficients")
        measure = assay.sensitivity(anchor, train, val, w)
        require(all(row[k] == v for k, v in measure.items() if v is not None), "Sensitivity not reproduced")
        a, b = anchor["a_lin"].double(), anchor["b_lin"].double()
        r["response"][str(power)] = (projections(dict(a_lin=a, b_lin=b))/3.).tolist()
        # Independent, relative first-order optimality check using public solver precision.
        u = torch.cat((a, b, anchor["f_lin"].double()[:, None]), 1).T
        residual = x.T @ (x @ u-y)+10.**power*u
        score = float(residual.norm()/(x.T @ y).norm())
        require(score < 1.e-5, "Nonstationary ridge fit")
        r.setdefault("normal_equation", {})[str(power)] = score


def audit(r, folder):
    import torch
    from pde_wm import wave10_ridge as assay
    from pde_wm.wave10.common import environment, hashes, ident, load, sha, tensor_id
    from pde_wm.wave10.bank import case, effort, energy, step
    from pde_wm.wave10.experiment import observation
    from pde_wm.wave10.filters import FrozenFilter
    from pde_wm.wave10.planning import optimize, shifted, latent_cost
    from pde_wm.wave10.telemetry import summarize
    from pde_wm.wave10_kernel import same
    c, m = r["configuration"], r["metrics"]
    bank = case("ks", c["ds"], "stationary", n=64, horizon=500)
    model, obs, ids = assay.controller(c, bank)
    require(all(m[k] == v for k, v in ids.items()), "Different planning or assimilation fit")
    f = folder/"trace.pt"
    record = load(f)
    tr = record["trace"]
    require(all(record[k] == bank[k] == m[k] for k in ("pair_id", "input_id", "offset")), "Changed path")
    require(tr["plan"].shape == (64, 500, 6, 8) and ident(hashes(tr)) == m["trace_sha256"] and
            tensor_id(tr["action"]) == m["action_sha256"], "Changed plan or state")
    require(all(m[k] == v for k, v in summarize(tr, bank).items()), "Changed endpoint")
    pde = environment(bank["meta"])
    filt = FrozenFilter(model, c["baseline"]["mode"], observer=obs)
    u = bank["initial"]
    last = u.new_zeros(64, 8)
    acc = u.new_zeros(64)
    chosen = (0, 49, 99, 249, 499)
    with torch.no_grad():
        for j in range(500):
            y, mask = observation(pde, u, bank, j)
            same(y, tr["y"][:, j])
            post, aux = filt.update(j, y, mask, last)
            same(post, tr["posterior"][:, j])
            same(aux["prior"], tr["prior"][:, j])
            a = tr["action"][:, j].contiguous()
            plan0 = tr["plan"][:, j].contiguous()
            same(a, plan0[:, 0])
            # Compare every objective with a direct call to the refitted planning model.
            network = model.planner if c["phase"] == "planning" else model
            same(latent_cost(network, post, plan0)[0], tr["predicted"][:, j])
            if j in chosen:
                warm = None if j == 0 else shifted(tr["plan"][:, j-1].contiguous())
                same(optimize(network, post, last, warm=warm, steps=6, length=6)[0], plan0)
            u = step(pde, u, a, None, bank["param"])
            charge = energy(u)+effort(a)
            same(energy(u), tr["field"][:, j])
            same(effort(a), tr["effort"][:, j])
            same(charge, tr["cost"][:, j])
            acc += charge
            same(acc, tr["cumulative"][:, j])
            last = a
    r["validation"] = dict(steps=64*500, plans=len(chosen)*64, trace_sha256=sha(f),
                           first_post=tensor_id(tr["posterior"][:, 0]), first_y=tensor_id(tr["y"][:, 0]))


def extract(c):
    import torch
    from pde_wm import wave10_ridge as assay
    torch.set_num_threads(1)
    root = assay.STUDY/"jobs"/c["experiment_id"]
    r, d = status(root, c, original=True)
    r["earlier_attempts"] = [read(p/"run.json") for p in sorted(root.glob("attempt_*")) if p != d]
    if c["kind"] == "ridgefit":
        fit_audit(r, d)
    else:
        audit(r, d)
    r.update(dataset_seed=c["ds"], environment="ks", training_seed=c.get("baseline", {}).get("observer_seed", 42),
             evaluation_seed=r["metrics"].get("evaluation_seed"), hypothesis=c["hypothesis"],
             checkpoint=r["metrics"].get("checkpoint", str(d/"fits.pt")))
    check(r, c)
    return raw(pack(r))


def records(folder):
    doc = read(folder/"manifest.json")
    require(doc["jobs"] == 198, "Incomplete sweep")
    digest = hashlib.sha256()
    with gzip.open(folder/"records.jsonl.gz", "rb") as src:
        for c, line in zip(tasks(), src, strict=True):
            r = unpack(json.loads(line))
            check(r, c)
            digest.update(line)
            yield r
    require(digest.hexdigest() == doc["sha256"], "Ledger changed")


def export(folder, workers):
    from pde_wm import wave10_ridge as assay
    jobs = tasks()
    for c in jobs:
        d = assay.STUDY/"jobs"/c["experiment_id"]
        require((d/"status.json").is_file() and not (d/"active").exists(), "Pending job")
    folder.mkdir(exist_ok=False, parents=True)
    digest = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool, open_gzip(folder/"records.jsonl.gz") as out:
        for i, line in enumerate(pool.map(extract, jobs), 1):
            out.write(line)
            digest.update(line)
            if i % 8 == 0:
                print("Validated", i, flush=True)
    (folder/"manifest.json").write_bytes(raw(dict(jobs=len(jobs), sha256=digest.hexdigest())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not a.verify:
        export(a.out, a.workers)
    print("Verified", sum(1 for _ in records(a.out)))
