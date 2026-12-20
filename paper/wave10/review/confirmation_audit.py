"""Reconstruct the eight decisions from paired endpoints, forecast outputs and bills."""
from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if __package__:
    from . import risk_block_audit as independent, risk_inference as registered, risk_tables as rt
else:
    sys.path.insert(0, str(HERE))
    import independent
    import registered
    import risk_tables as rt

N = 32
ARMS = (("contrast", "joint_zero_4"), ("state", "joint_zero_4"),
        ("contrast", "field_zero_4"), ("contrast", "fieldjoint_zero_4"))
PREFIX = (*registered.SIMPLE, "increments", "projected", "true_gap")
SCALAR = (*registered.SIMPLE, "temporal")
PN = (2, N, 7, 2, 256)
BILL = (N, 7, 256)
PLAN = (N, 4, 64)
SHAPES = dict(cost=PN, zero=PN, bad=PN, favorable=(2, N, 7, 256),
              probability=(*PN[:-1], len(PREFIX), 256), value=(*BILL[:-1], len(SCALAR), 256),
              spent=BILL, saved=BILL, outcome=BILL, priced=BILL,
              plan_cost=PLAN, plan_zero=PLAN, plan_bad=PLAN)


def verify_files(folder):
    expected = {"README.md", "read.py", "registered.py", "independent.py", "risk_tables.py", "values.npz"}
    found = set()
    for row in (folder/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = row.split("  ")
        rt.require(name in expected-found, "unexpected or duplicate file")
        p = folder/name
        rt.require(p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest() == checksum,
                   "input mismatch "+name)
        found.add(name)
    rt.require(expected == found == {p.name for p in folder.iterdir() if p.name != "SHA256SUMS"
                                     and p.name != "__pycache__"}, "package roster")


def check(x):
    rt.require(set(x) == set(SHAPES), "missing or unexpected arrays")
    for k, shape in SHAPES.items():
        dtype = "b" if k in ("bad", "plan_bad", "favorable", "priced") else "f"
        rt.require(x[k].shape == shape and x[k].dtype.kind == dtype, "input schema "+k)
    p = x["probability"]
    rt.require(np.all((p >= 0) & (p <= 1) | ~np.isfinite(p)), "probability out of bounds")
    mask = x["priced"]
    rt.require(np.array_equal(np.isfinite(x["outcome"]), mask), "missing pulse price")
    np.testing.assert_allclose(x["outcome"][mask], (x["spent"]-x["saved"])[mask], rtol=2e-10, atol=2e-8)


def charge(cost, zero, bad):
    valid = np.isfinite(zero) & (zero > 0) & ~bad
    rt.require(np.all(np.isfinite(cost) | bad), "nonfinite controller cost missing failure marker")
    gains = np.full(cost.shape, np.nan)
    gains[valid] = 100.*(zero[valid]-cost[valid])/zero[valid]
    loss = valid & (cost > zero)
    return valid, loss, dict(gain=float(gains.mean()), n=int(valid.size), invalid=int((~valid).sum()),
                             losses=int(loss.sum()), adverse=int((~valid | loss).sum()),
                             tail=float(rt.lower_tenth(gains)))


def score(methods, field, values):
    return {method: {field: float(v.mean()) if np.isfinite(v).all() else np.nan}
            for method, v in zip(methods, values, strict=True)}


def rebuild(x):
    check(x)
    db = {}
    report = []
    for i, env in enumerate(registered.TASKS):
        for b in range(N):
            for j, variant in enumerate(registered.CONDITIONS):
                for k, (kind, target) in enumerate((("checked", "reversal50"), ("raw", "loss50"))):
                    pos = (i, b, j, k)
                    valid, loss, summary = charge(*(x[u][pos] for u in ("cost", "zero", "bad")))
                    report.append(dict(env=env, block=b, condition=variant, method=kind, **summary))
                    event = loss & x["favorable"][i,b,j] if k == 0 else loss
                    error = x["probability"][pos]-np.where(valid, event, np.nan)
                    row = dict(env=env, block=b, kind=kind, condition=variant, arms={kind: {"500": summary}},
                               prefix={target: score(PREFIX, "brier", error**2)})
                    if i == k == 0:
                        diff = np.abs(x["value"][b,j]-x["outcome"][b,j])
                        row["pulse"] = {"d50": score(SCALAR, "mae", diff)}
                    db[env,b,kind,variant] = row
            if env == "turb":
                for a, (kind, name) in enumerate(ARMS):
                    pos = b, a
                    _, _, summary = charge(*(x[u][pos] for u in ("plan_cost", "plan_zero", "plan_bad")))
                    report.append(dict(env=env, block=b, condition="base", method=kind+"_"+name, **summary))
                    row = db.setdefault((env,b,kind,"base"), dict(env=env, block=b, kind=kind, condition="base", arms={}))
                    row["arms"][name] = {"500": summary}
    return list(db.values()), report


def run(folder, out):
    verify_files(folder)
    with np.load(folder/"values.npz", allow_pickle=False) as source:
        rt.require(len(source.files) == len(SHAPES), "array roster")
        rows, report = rebuild(dict(source))
    primary = registered.test_family(independent.blocks(rows))
    weights = {e: registered.sample_weights(seed=registered.SEED+i) for i, e in enumerate(registered.TASKS)}
    results = dict(threshold=registered.critical(), family_alpha=registered.ALPHA, draws=registered.DRAWS,
                   primary={k: registered.primary(d, weights[k.split("_")[0]]) for k, d in primary.items()})
    decisions, values = independent.verify(rows, results)
    out.mkdir(parents=True, exist_ok=False)
    rt.write_table(out/"decisions.csv", decisions)
    rt.write_table(out/"margins.csv", (dict(test=t, block=i, component=u, value=x)
                   for i, rec in enumerate(values) for t, q in rec.items() for u, x in q.items()))
    rt.write_table(out/"gains.csv", report)
    with (out/"tests.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(results, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    for q in decisions:
        print(q["test"], q["k"], "/", q["n"], "adjusted", format(q["adjusted"], ".7g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(HERE, p.parse_args().out)
