#!/usr/bin/env python3
"""Audit every KS state intervention with the original clock and emitted action."""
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
from scripts import run_wave10_kernel as assignment
from scripts.export_wave10_phase import require, raw, read, open_gzip
from pde_wm.wave10.public_arrays import pack, unpack

REV = "a7719f85263b0206ab97a09812881391d39228ea"
SHA = "f8f0c8e601d0bc7cbde5564584a5ddfa01af0beda3d6d4effe6372a669ed7f64"
DEST = ROOT/"results/wave10_archive/kernel"


def tasks():
    return [c for phase in assignment.PHASES for c in assignment.tasks(phase)]


def status(folder, c, original=False):
    require(not (folder/"active").exists(), "Running job")
    r = read(folder/"status.json")
    require(read(folder/"config.json") == c == r["configuration"], "Different assignment")
    require(r["status"] == "complete" and not r["failure_reason"] and r["exit_code"] == 0, "Incomplete job")
    attempt = folder/Path(r["artifact_path"]).name
    require(read(attempt/"run.json") == r and read(attempt/"metrics.json") == r["metrics"], "Wrong attempt")
    if not original:
        require(r["git_commit"] == REV and r["source_sha256"] == SHA, "Mixed code")
        r["earlier_attempts"] = [read(p/"run.json") for p in sorted(folder.glob("attempt_*")) if p != attempt]
    return r, attempt


def check(r, c):
    require(r["configuration"] == c and r["experiment_id"] == c["experiment_id"], "Wrong job")
    require(r["git_commit"] == REV and r["source_sha256"] == SHA, "Changed version")
    require(r["device"] == "cpu" and r["exit_code"] == 0 and r["status"] == "complete", "Unfinished")
    require(all(a["configuration"] == c and a["status"] == "failed" and a["failure_reason"]
                for a in r["earlier_attempts"]), "Unexplained earlier attempt")
    if c["kind"] == "mixed":
        require(set(r["response"]) == {"projection", "linear1", "linear6", "physical1", "physical6",
                                       "checks1", "checks6"}, "Missing response")
        return
    require(("endpoints" in r) == (c["phase"] == "zero"), "Mismatched references")
    if "endpoints" in r:
        require([p["configuration"] for p in r["endpoints"]] == c["parents"], "Wrong endpoints")
    for v in (r, *r.get("endpoints", [])):
        require(v["validation"]["decisions"] == 32000 and v["validation"]["plan_checks"] == 320,
                "Missing step validations")
        require(v["metrics"]["pair_id"] == r["metrics"]["pair_id"], "Unpaired control")
        require(v["metrics"]["observer"]["state_id"] == r["metrics"]["observer"]["state_id"],
                "Different recurrent model")
        require(v["metrics"]["checkpoint_state"] == r["metrics"]["checkpoint_state"], "Different dynamics")
        require(all(len(x) == 64 for x in v["paths"].values()), "Missing path")


def response(r, path, bank):
    import torch
    from pde_wm.wave10.common import ident, hashes, load, sha
    f = path/"response.pt"
    a = load(f)
    require(ident(hashes(a)) == r["metrics"]["response_sha256"], "Damaged derivative data")
    require(bank["pair_id"] == r["metrics"]["pair_id"], "Wrong test inputs")
    w = a["w"]
    projector = w @ torch.linalg.pinv(w)
    public = dict(projection=projector.tolist())
    # Explicit stacked operators avoid the incremental recursion in the worker.
    for h in (1, 6):
        A, B = a["a"], a["b"]
        F = torch.cat([torch.linalg.matrix_power(A, j) for j in range(1, h+1)])
        G = torch.cat([torch.cat([(torch.linalg.matrix_power(A, i-j) @ B if j <= i else B*0.)
                                 for j in range(h)], 1) for i in range(h)])
        torch.testing.assert_close(2./h*G.T @ F, a[f"linear{h}"], atol=1.e-10, rtol=1.e-10)
        for k in ("linear", "physical", "checks"):
            key = f"{k}{h}"
            public[key] = a[key].tolist()
    r.update(response=public, response_file_sha256=sha(f))


def diagnostic(raw_z, readout, actual, target, w, matrix, tr):
    """Use the same pre-action time and project the actual estimation error."""
    import torch
    from pde_wm.wave10.telemetry import list_finite
    p = w @ torch.linalg.pinv(w)
    u, v = actual.double(), raw_z.double()
    err = u-target.double()
    parallel = err @ p
    orthogonal = err-parallel
    first, second = parallel @ matrix.T, orthogonal @ matrix.T
    cross = 2*(first*second).sum(-1)
    norm = lambda x: x.norm(dim=-1)
    q_u = u-u @ p
    delta = norm(u @ w-readout.double())/(1.+norm(u)*torch.linalg.matrix_norm(w, ord=2))
    relative = (norm(v)-norm(u)).abs()/(1.+norm(v))
    good = torch.isfinite(delta)
    require(not (good & (delta > 5.e-6)).any(), "Readout changed outside roundoff")
    d = dict(field_error=tr["rel_l2"], action_norm=tr["action_norm"], saturation=tr["saturation"],
             sensitivity_error=tr["control_error"], q_norm=norm(q_u), parallel_error=norm(parallel),
             orthogonal_error=norm(orthogonal), projected_power=norm(first).square(),
             complementary_power=norm(second).square(), twice_cross=cross, power=norm(first+second).square())
    paths = {k: list_finite(x.double().mean(1)) for k, x in d.items()}
    paths.update(readout_residual=list_finite(delta.amax(1)), norm_residual=list_finite(relative.amax(1)),
                 estimate_alarm=(~torch.isfinite(raw_z) | (raw_z.abs() > 100.)).any(-1).any(1).int().tolist())
    return paths


def initial_gradient(bank, model, target, post, w, matrix, scenario):
    """Compare response operators on the actual initial errors, then differentiate each model."""
    import torch
    from pde_wm import wave10_kernel as k
    from pde_wm.wave10.telemetry import list_finite
    from pde_wm.wave10.planning import latent_cost
    err = (post.double()-target.double())
    p = w @ torch.linalg.pinv(w)
    first, second = err @ p, err @ (torch.eye(len(p))-p)
    def sq(x):
        return x.square().sum(-1)
    measures = dict(estimate_first=sq(first), estimate_second=sq(second))
    for label, op in (("plant", scenario["physical6"]), ("anchor", matrix)):
        def apply(M, e):
            return e @ M.T if M.ndim == 2 else torch.einsum("bij,bj->bi", M, e)
        a, b = apply(op, first), apply(op, second)
        for suffix, x in (("first", a), ("second", b), ("total", a+b)):
            measures[f"{label}_{suffix}"] = sq(x)
    with torch.enable_grad():
        def predicted(z):
            u = z.new_zeros((len(z), 6, 8), requires_grad=True)
            value = latent_cost(model, z, u)[0]
            return torch.autograd.grad(value.sum(), u)[0].flatten(1).double()
        u = post.double().new_zeros((len(post), 6, 8), requires_grad=True)
        physical = k.plan_cost(k.environment(bank["meta"]).double(), bank["initial"].double(),
                               model.pod_basis.double(), target.double()*0., u, bank["param"])
        g = torch.autograd.grad(physical.sum(), u)[0].flatten(1)
        base, fitted = predicted(target), predicted(post)
    a, b = base-g, fitted-base
    measures.update(plant_gradient=sq(g), model_component=sq(a), filter_component=sq(b),
                    gradient_cross=2.*(a*b).sum(-1), gradient_total=sq(a+b),
                    model_alignment=(fitted*g).sum(-1)/(sq(g)*sq(fitted)).sqrt(),
                    anchor_approximation_error=sq(b-err @ matrix.T))
    return {"initial_"+k0: list_finite(v) for k0, v in measures.items()}


def audit(r, attempt, name, bank, model, net, scenario):
    """Replay physical states and both estimators. Also verify the optimized plan at five times per path."""
    import torch
    from pde_wm import wave10_kernel as k
    from pde_wm.wave10.common import environment, hashes, ident, load, sha, tensor_id
    from pde_wm.wave10.telemetry import summarize
    from pde_wm.wave10.bank import effort, energy, step
    from pde_wm.wave10.planning import optimize, shifted
    from pde_wm.wave10.filters import FrozenFilter, projections
    from pde_wm.wave10.observer import Causal
    same = k.same
    m = r["metrics"]
    f = attempt/"trace.pt"
    obj = load(f)
    tr = obj["trace"]
    require(all(bank[v] == obj[v] == m[v] for v in ("pair_id", "input_id", "offset")), "Unexpected inputs")
    require(tr["action"].shape == (64, 500, 8) and m["action_sha256"] == tensor_id(tr["action"]), "Bad actions")
    if "history" in obj:
        require(ident(hashes(obj["history"])) == m["history_sha256"] and
                ident(hashes(tr)) == m["trace_sha256"], "Changed intervention record")
    require(all(m[k0] == x for k0, x in summarize(tr, bank).items()), "Inconsistent telemetry")
    f0 = model.belief_filter
    mat = projections(dict(a_lin=f0.a_lin.double(), b_lin=f0.b_lin.double()))*(2./6)
    w = net.direction
    inv = k.readout_inverse(w).float()
    pde = environment(bank["meta"], bank["refine"])
    filter0 = FrozenFilter(model)
    ctrl = Causal(net)
    initial = bank["initial"]
    u = initial.clone()
    prev = torch.zeros((64, 8), dtype=u.dtype)
    charge = torch.zeros(64, dtype=u.dtype)
    target, raw_z, readout = [], [], []
    budgets = (0, 49, 99, 249, 499)
    for j in range(500):
        y, mask = k.observation(pde, u, bank, j)
        same(y, tr["y"][:, j])
        z, p = ctrl.update(j, y, mask, prev)
        true = model.encode_privileged(u)
        target.append(true)
        raw_z.append(z)
        readout.append(p)
        if name in ("carry", "shadow"):
            # Use a standalone adaptive filter and write back explicitly for carry only.
            b, _ = filter0.update(j, y, mask, prev)
            post = b + (p-b @ w) @ inv
            if name == "carry":
                filter0.z = post
        elif name == "oracle":
            post = true + (p-true @ w) @ inv
            b = true
        elif name == "whole":
            post = z
        elif name == "zero":
            post = p @ inv
        elif name == "reflect":
            post = 2.*(p @ inv)-z
        else:
            raise ValueError(name)
        same(post, tr["posterior"][:, j])
        if "history" in obj:
            hist = obj["history"]
            same(hist["raw"][:, j], z)
            same(hist["readout"][:, j], p)
            if name in ("oracle", "shadow"):
                same(hist["complement"][:, j], b)
        if j in budgets:
            warm = None if j == 0 else shifted(tr["plan"][:, j-1].contiguous())
            plan = optimize(model, post, prev, warm=warm, steps=6, length=6)[0]
            same(plan, tr["plan"][:, j])
        a = tr["action"][:, j].contiguous()
        same(tr["plan"][:, j, 0], a)
        u = step(pde, u, a, None, bank["param"])
        field, fee = energy(u), effort(a)
        same(field, tr["field"][:, j])
        same(fee, tr["effort"][:, j])
        same(field+fee, tr["cost"][:, j])
        charge += field+fee
        same(charge, tr["cumulative"][:, j])
        prev = a
    paths = diagnostic(torch.stack(raw_z, 1), torch.stack(readout, 1), tr["posterior"],
                       torch.stack(target, 1), w.double(), mat, tr)
    paths.update(initial_gradient(bank, model, target[0], tr["posterior"][:, 0], w.double(), mat, scenario))
    if name == "reflect":
        require(all(v is None or v < 5.e-6 for v in paths["norm_residual"]), "Reflection lost norm")
    r.update(treatment=name, paths=paths, validation=dict(decisions=64*500, plan_checks=len(budgets)*64,
             trace_sha256=sha(f), first_y=tensor_id(tr["y"][:, 0]), first_readout=tensor_id(readout[0])))


def extract(c):
    import torch
    from pde_wm import wave10_kernel as k
    torch.set_num_threads(1)
    r, attempt = status(k.STUDY/"jobs"/c["experiment_id"], c)
    bank = k.case("ks", c["ds"], "stationary", n=64, horizon=500)
    if c["kind"] == "mixed":
        response(r, attempt, bank)
    else:
        model, net, identity = k.restore_pair(c, bank)
        for key in ("pair_id", "input_id", "filter_id", "checkpoint_state", "anchor_id"):
            require(identity[key] == r["metrics"][key], "Wrong trajectory or anchor")
        mixed = next(x for x in assignment.tasks("sensitivity") if x["ds"] == c["ds"])
        sr, path = status(k.STUDY/"jobs"/mixed["experiment_id"], mixed)
        scenario = k.load(path/"response.pt")
        require(sr["metrics"]["response_sha256"] == k.ident(k.hashes(scenario)) and
                sr["metrics"]["pair_id"] == bank["pair_id"] and identity["anchor_id"] == sr["metrics"]["anchor_id"],
                "Changed derivative or evaluation inputs")
        k.same(scenario["w"].float(), net.direction)
        with torch.no_grad():
            audit(r, attempt, c["phase"], bank, model, net, scenario)
            if c["phase"] == "zero":
                r["endpoints"] = []
                for name, ref in zip(("whole", "carry"), c["parents"], strict=True):
                    endpoint, d = status(k.ROOT/"jobs"/ref["experiment_id"], ref, original=True)
                    audit(endpoint, d, name, bank, model, net, scenario)
                    r["endpoints"].append(endpoint)
    r.update(dataset_seed=c["ds"], training_seed=c.get("observer_seed", 42), environment="ks",
             evaluation_seed=bank["eval_seed"], checkpoint=r["metrics"]["checkpoint"],
             hypothesis=c["hypothesis"])
    check(r, c)
    if "endpoints" in r:
        r["endpoints"] = [pack(x) for x in r["endpoints"]]
    return raw(pack(r))


def records(dest):
    manifest = read(dest/"manifest.json")
    require(manifest["jobs"] == 194 and manifest["references"] == 96, "Incomplete sample")
    h = hashlib.sha256()
    with gzip.open(dest/"records.jsonl.gz", "rb") as src:
        for c, line in zip(tasks(), src, strict=True):
            h.update(line)
            r = unpack(json.loads(line))
            if "endpoints" in r:
                r["endpoints"] = [unpack(v) for v in r["endpoints"]]
            check(r, c)
            yield r
    require(h.hexdigest() == manifest["sha256"], "Archive digest differs")


def export(dest, workers):
    from pde_wm import wave10_kernel as k
    plan = tasks()
    for c in plan:
        root = k.STUDY/"jobs"/c["experiment_id"]
        require((root/"status.json").exists() and not (root/"active").exists(), "Unfinished intervention")
    dest.mkdir(exist_ok=False, parents=True)
    h = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool, open_gzip(dest/"records.jsonl.gz") as out:
        for i, line in enumerate(pool.map(extract, plan), 1):
            out.write(line)
            h.update(line)
            if i % 8 == 0:
                print("Validated", i, flush=True)
    (dest/"manifest.json").write_bytes(raw(dict(jobs=len(plan), references=96, sha256=h.hexdigest())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEST)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if not args.verify:
        export(args.out, args.workers)
    print("Verified", sum(1 for _ in records(args.out)))
