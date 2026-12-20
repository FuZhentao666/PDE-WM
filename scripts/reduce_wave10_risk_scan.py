"""Compress clocked sensing diagnostics with moments for independent, start-wise checks."""
from pathlib import Path
import argparse
import gzip
import json

import torch
from pde_wm.wave10.common import sha
from pde_wm.wave10_risk_io import ROOT, entries, digest, read, records
from pde_wm.wave10_risk_scan import SCHEDULE, roster, audit, fetch, stale
from pde_wm.wave10_risk_summary import outcomes, combine, seal, ENDS
from scripts.audit_wave10_risk_work import export_attempt

REVISION = "78bb08eb3b45a5449c08dc49074d84700c917f18"


def group(name):
    base = ROOT / "scan17" / name
    exits = {f.name: f.read_text().strip() for f in (ROOT/"logs").glob("scan17_"+name+"*.exit")}
    assert any(v.split()[0] == "0" for v in exits.values())
    files = entries(base, REVISION)
    assert [c for c, _, _ in files] == roster(name, None if name=="scfit" else REVISION)
    jobs = []
    for c, f, chain in files:
        a = chain[-1]
        assert a["parent_exit"]["code"]==0 and a["pid"]==a["parent_exit"]["pid"]
        info = read(f/"summary.json")
        assert c == info["config"]
        jobs.append(dict(job=f.parent.name, info=info, attempts=[export_attempt(k) for k in chain]))
    return dict(revision=REVISION, jobs=jobs, plan=sha(base/"plan.json"), exits=exits), files


def stats(x, W):
    z, label = x["union"], x["common"]
    assert z.dtype == label.dtype == W.dtype == torch.float64
    v = stale(z, label, W)
    for k, item in v.items():
        torch.testing.assert_close(item, x[k], rtol=1.e-10, atol=3.e-12, equal_nan=True)
    # Use a single raw second-moment matrix per start. No independence across times is assumed.
    diff = (z[1:]-z[:-1]).transpose(0, 1)
    gram = diff.transpose(1, 2) @ diff / len(diff[0])
    ii, jj = torch.tril_indices(gram.shape[1], gram.shape[2])
    a, b = x["penalty"]
    order = x["order_mse"]
    mask = a.isfinite() & b.isfinite()
    return dict(diff_moment=gram[:, ii, jj], center=x["center"].mean(0), penalty=x["penalty"].mean(1),
                ordered=order.mean(2), increase=((b>a) & mask).sum(0), decrease=((a>b) & mask).sum(0),
                undefined=(~mask).sum(0), same=((a==b) & mask).sum(0),
                initial_sites=z[0], initial_label=label[0], final_sites=z[-1], final_label=label[-1])


def compact(c, x, model):
    W = model["geometry"]["weights"]
    probe = x["probe"].double()
    diff = probe - x["common"][:, None]
    out = dict(pred0=x["direction"][0], target0=x["target"][0], selection_ms=x["selection_ms"],
               executed0=x["executed"][0], probe_mse=diff.square().mean((0,3)),
               feedback_mse=(x["direction"].double()-x["target"].double()).square().mean((0,3)),
               cap=(x["executed"].abs()>=.3-1.e-7).sum((0,3)),
               jitter=(x["executed"][1:]-x["executed"][:-1]).square().mean((0,3)),
               probe_bad=(~probe.isfinite()).any(-1).sum(0))
    q = {k: v.numpy() for k, v in {**out, **stats(x, W)}.items()}
    return dict(outcomes(x), **q)


def release(out):
    ledger = {}
    for name in ("scfit", "scpilot", "sceval"):
        ledger[name], files = group(name)
    periods = 0
    groups = {s: [] for s in ("turb", "jets")}
    geometry = {}
    for c, f, chain in files:
        x = records(f)
        model, _ = fetch(c)
        check = audit(c, x)
        assert check == read(f/"summary.json")["check"]
        periods += check["periods"]
        env = c["env"]
        g = {k: v.tolist() for k, v in model["geometry"].items()}
        g["sites"] = {k: v.tolist() for k, v in model["sites"].items() if k!="task"}
        assert geometry.setdefault(env, g) == g
        groups[env].append(compact(c, x, model))
    assert periods == 1920000 and all(len(v)==12 for v in groups.values())
    packed = {e+"_"+k:y for e, vals in groups.items() for k, y in combine(vals).items()}
    seal(out, packed, dict(label="scan", ends=list(ENDS), periods=periods, revision=REVISION,
                           schedules={k:list(v) for k,v in SCHEDULE.items()},
                           geometry=geometry, ledger_sha=digest(ledger)))
    with (out/"ledger.json.gz").open("xb") as file:
        raw = json.dumps(ledger, allow_nan=False, sort_keys=True, separators=(",",":")).encode()
        file.write(gzip.compress(raw, mtime=0))
    print("checked", periods, "periods", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    release(p.parse_args().out)
