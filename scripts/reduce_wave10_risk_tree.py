"""Reduce the two released v1 development trees and the independent pulse replays."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper.wave10.review import risk_impulse as cpu
from paper.wave10.review import risk_check as check
from paper.wave10.review.risk_check import close, need
from pde_wm.wave10.common import sha, tensor_id
from pde_wm.wave10_risk_io import ROOT, entries, records, read, digest
from scripts.run_wave10_risk import tree_jobs


REVISION = "cb2d199201c73b746f7089419114105e074a834d"
GROUPS = ("exact", "smoke")
TABLES = ("starts", "intervals", "derivatives", "work")
SHARED = ("horizons", "windows", "t")
CPU_FILES = ("windows.csv", "periods.csv", "response.npz")


def _csv(path):
    integers = {"start", "period", "m", "supplied_horizon", "zero_direction_probe"}
    with path.open(encoding="ascii", newline="") as f:
        table = csv.DictReader(f)
        names = table.fieldnames
        need(names and len(names) == len(set(names)) and all(k.isidentifier() for k in names),
             "Invalid CPU columns")
        rows = []
        for row in table:
            need(None not in row and None not in row.values(), "Malformed CPU row")
            item = {k: (int(x) if k in integers else float(x)) if x else None for k, x in row.items()}
            need(all(x is None or np.isfinite(x) for x in item.values()), "Invalid CPU diagnostic")
            rows.append(item)
    return rows


def _cpu_receipt(case, c, raw, meta):
    report = read(case/"summary.json")
    bank = case.with_suffix(".npz")
    need(report["complete"] is True and report["starts"] == c["n"] and report["supplied_horizon"] == 16
         and report["windows"] == list(check.WINDOWS) and report["reference_columns"] == 7
         and tuple(report["pair_columns"]) == check.PAIR
         and tuple(report["work_columns"]) == cpu.WORK and tuple(report["channels"]) == cpu.CHANNELS
         and report["derivative_columns"] == ["tangent", "fd", "fd_half"]
         and report["epsilon"] == 1.e-4, "CPU assignment mismatch")
    need(report["input_sha256"] == sha(bank), "Changed impulse input")
    need(report["source_sha256"] == sha(Path(cpu.__file__)), "Changed CPU replay source")
    need(report["sha256"] == {k: sha(case/k) for k in CPU_FILES}, "Changed CPU output")
    spec = meta["solver"]
    expected = {k: spec[k] for k in ("grid", "cutoff", "substeps", "dt", "reynolds")}
    expected["transport"] = .75 if c["variant"] == "weak_transport" else 1.
    if c["variant"] == "damping":
        expected["reynolds"] /= 2
    need(report["settings"] == expected, "Wrong CPU solver or intervention")
    with np.load(bank, allow_pickle=False) as f:
        need(set(f.files) == cpu.REQUIRED | {"reference"} and len(f.files) == len(set(f.files)),
             "Wrong CPU fields")
        for k, value in expected.items():
            need(f[k].shape == () and f[k].item() == value, "Wrong CPU input "+k)
        for k in ("initial", "jets"):
            need(tensor_id(torch.from_numpy(f[k])) == meta["source"]["inputs"][k], "Changed CPU "+k)
        reference = f["reference"]
        need(np.array_equal(reference, np.asarray(raw["paired"])[:16, 0].transpose(1, 0, 2)),
             "CPU reference does not start at decision one")
        need(np.array_equal(f["controls"], np.asarray(raw["executed"])[0]), "Wrong CPU pulse")
        drive = f["drive"]
        need(drive.shape == (c["n"], 16, 4) and np.isfinite(drive).all(), "Wrong CPU forcing")
    with np.load(case/"response.npz", allow_pickle=False) as f:
        arrays = dict(f)
    shapes = dict(pair=(16, 7), derivatives=(16, 3), gradients=(5, 8), direction=(8,), work=(16, 3, 5))
    need(set(arrays) == set(shapes) and all(arrays[k].shape == (c["n"], *shape)
         and arrays[k].dtype == np.float64 and np.isfinite(arrays[k]).all() for k, shape in shapes.items()),
         "Malformed CPU response")
    periods, windows = _csv(case/"periods.csv"), _csv(case/"windows.csv")
    for key, table, dates in (("period", periods, range(1, 17)), ("m", windows, check.WINDOWS)):
        need([(q["start"], q[key]) for q in table] == [(i, m) for i in range(c["n"]) for m in dates],
             "Wrong CPU row order or deadline")
    actual = cpu.checks(periods, windows, arrays, reference)
    need(actual == report["checks"] and all(v["passed"] for v in actual.values()),
         "CPU summary does not reproduce")
    return periods, windows, arrays, reference, drive, report


def audit_cpu(case, c, raw, meta, pack):
    """Bind the 16-charge CPU check to the first edge. Never extend its supplied tail."""
    periods, windows, arrays, reference, drive, report = _cpu_receipt(case, c, raw, meta)
    paired, work = arrays["pair"], arrays["work"]
    commands = np.asarray(raw["executed"])[0]
    for item in periods:
        i, j = item["start"], item["period"]-1
        close([item[k] for k in cpu.PAIR], paired[i, j], "Changed CPU pair")
        close([item[k] for k in report["derivative_columns"]], arrays["derivatives"][i, j],
              "Changed CPU directional response")
        close([[item[ch+"_"+k] for k in cpu.WORK] for ch in cpu.CHANNELS], work[i, j],
              "Changed integrated work")
        previous = (paired[i, j-1, [0, 2, 3]] if j else
                    np.array([float(raw["initial"][i]), 0., 0.]))
        missing = paired[i, j, [0, 2, 3]]-previous-work[i, j].sum(1)
        close([item[ch+"_closure"] for ch in cpu.CHANNELS], missing, "CPU stage work mismatch",
              atol=2.e-9, rtol=0.)
        close(item["fee"], pack["fee"][i, 0] if not j else 0., "CPU fee charged twice")
        item["tree_pair_error"] = float(abs(paired[i, j]-reference[i, j]).max())
    for item in windows:
        i, m = item["start"], item["m"]
        k = check.WINDOWS.index(m)
        need(item["supplied_horizon"] == 16, "CPU continuation length changed")
        size = np.linalg.norm(commands[i])
        direction = commands[i]/size if size else np.eye(8)[0]
        g = arrays["gradients"][i, k]
        close(arrays["direction"][i], direction, "Wrong derivative direction")
        close([item[f"gradient_{j}"] for j in range(8)], g, "Wrong adjoint coordinates")
        tangent, fd, half = arrays["derivatives"][i, :m].sum(0)
        close([item["tangent"], item["fd"], item["fd_half"], item["richardson"], item["adjoint"],
               item["linear_term"]], [tangent, fd, half, (4*half-fd)/3, g@direction, g@commands[i]],
              "CPU directional identity failed")
        weights = np.arange(m, 0, -1)
        pieces = weights @ work[i, :m, 1:].sum(axis=1)
        close([item["weighted_"+name] for name in cpu.WORK], pieces, "CPU weighted work mismatch")
        fee = pack["fee"][i, 0]
        excess = paired[i, :m, 2:4].sum()+fee
        tail = paired[i, m:, 2:4].sum()
        close([item["fee"], item["excess"], item["savings"], item["supplied_tail"],
               item["supplied_net"], item["nonlinear_remainder"], item["work_error"]],
              [fee, excess, -excess, tail, excess+tail, excess-fee-g@commands[i], pieces.sum()+fee-excess],
              "Wrong CPU pulse charges")
        # The independent solver has 16 charges. Only the main tree knows the
        # remaining 484 charges and only when its full history is valid.
        tree = (reference[i, :m, 1]-reference[i, :m, 0]).sum()+fee
        if pack["tree_valid"][i, 0]:
            close(tree, -pack["S"][i, 0, k, 0], "First pulse clock mismatch", atol=2.e-8)
        item.update(tree_excess=float(tree), tree_minus_cpu=float(tree-excess),
                    tree_cpu_sign_change=int((tree > 0.) != (excess > 0.)),
                    tree_net_H=float(pack["D"][i, -1, k, 0]), tree_tail_H=float(pack["T"][i, -1, k, 0]))
    receipt = {k: report[k] for k in ("input_sha256", "source_sha256", "sha256", "checks", "settings")}
    receipt["summary_sha256"] = sha(case/"summary.json")
    receipt["sign_changes"] = sum(item["tree_cpu_sign_change"] for item in windows)
    return windows, periods, drive, receipt


def _summary(c, raw, meta, pack):
    n, h = c["n"], c["horizon"]
    need(tuple(meta["metrics"]) == check.PAIR and meta["starts"] == n and meta["horizon"] == h
         and meta["period_steps"] == n*h*(h+3)//2, "Wrong tree summary axes or period count")
    solver = meta["solver"]
    close(solver["dt"]*solver["substeps"], solver["period"], "Wrong physical period", atol=1.e-14)
    need(solver["period"] == {"turb": .1, "jets": .05}[c["env"]], "Wrong environment clock")
    need(meta["source"]["input_id"] == digest(meta["source"]["inputs"]), "Invalid source digest")
    need(meta["source"]["seed"] == c["noise"] and len(meta["source"]["starts"]) == n
         and len(meta["source"]["projected"]) == n, "Wrong source records")
    gain = pack["gain"][:, -1]
    need(meta["invalid_gain"] == int((~pack["gain_valid"][:, -1]).sum())
         and meta["invalid_tree"] == int((~pack["tree_valid"][:, -1]).sum())
         and meta["alerts"] == int(pack["alarm"].any(1).sum())
         and meta["accepted"] == int((pack["command_norm"] > 0.).sum()),
         "Tree summary counts disagree")
    # Match the original Torch reduction for the sign at a machine-zero tie.
    zero = torch.as_tensor(raw["zero"]).sum(0)
    paid = (torch.as_tensor(raw["energy"])+torch.as_tensor(raw["fee"])).sum(0)
    original = 100*(zero-paid)/zero
    valid = torch.isfinite(original) & (zero > 0.) & ~torch.as_tensor(raw["bad"]).any(0)
    need(int(((original < 0.) & valid).sum()) == meta["losses"], "Original loss count disagrees")
    if meta["invalid_gain"]:
        need(meta["gain"] is None, "Invalid starts hidden in original mean")
    else:
        close(gain.mean(), meta["gain"], "Original mean disagrees")
    errors = meta["errors"]
    if meta["invalid_tree"] < n:
        need(set(errors) == set(map(str, pack["windows"][-1])), "Missing window checks")
        scale = np.nanmax(abs(pack["signed"][pack["tree_valid"][:, -1], -1]))
        need(all(0 <= v <= check.IDENTITY_ATOL+check.IDENTITY_RTOL*scale for v in errors.values()),
             "Original contraction check failed")
    else:
        need(not errors, "Unavailable tree marked as checked")
    return int(np.count_nonzero(((gain < 0.) != (original.numpy() < 0.)) & valid.numpy()))


def _pack(pieces):
    first = pieces[0]
    for p in pieces:
        need(p.keys() == first.keys() and all(np.array_equal(p[k], first[k]) for k in SHARED),
             "Incompatible tree grids")
    return {k: first[k] if k in SHARED else np.concatenate([p[k] for p in pieces]) for k in first}


def _prefix(group, job, c, row):
    keys = ("start", "horizon", "window") if "window" in row else ("start",)
    return dict(group=group, job=job, env=c["env"], variant=c["variant"], proposal=c["proposal"],
                policy=c["policy"], **{k: row[k] for k in keys}) | row


def _write_table(path, rows):
    names = list(rows[0])
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            need(list(row) == names, "Inconsistent result columns")
            writer.writerow({k: None if isinstance(v, float) and not np.isfinite(v) else v
                             for k, v in row.items()})
    return dict(count=len(rows), fields=names, sha256=sha(path))


def _attempts(chain):
    keep = ("state", "attempt", "git", "configuration", "pid", "card", "start", "end", "seconds",
            "peak_bytes", "peak_reserved", "type", "records", "summary", "executor")
    return [{k: v for k, v in trial.items() if k in keep} or {"state": "missing"} for trial in chain]


def _forcing(drives):
    for (env, variant), a in drives.items():
        base = drives[env, "base"]
        expected = (.5*base if variant == "weaker" else
                    np.broadcast_to(base[:, :1], base.shape) if variant == "hold" else base)
        need(np.array_equal(a, expected), "Changed forcing intervention")


def _reduce(group, jobs, tables):
    bundles, receipts, drives, sources = [], [], {}, {}
    for c, path, chain in jobs:
        job = path.parent.name
        raw = records(path)
        meta = read(path/"summary.json")
        first, intervals, p = check.reduce_tree(c, raw)
        ties = _summary(c, raw, meta, p)
        p["job"] = np.array([job]*c["n"])
        bundles.append(p)
        source = meta["source"]["input_id"]
        need(sources.setdefault(c["env"], source) == source, "Unpaired input source")
        errors = [abs(x["identity_error"]) for x in first if x["tree_valid"]]
        summary = dict(job=job, config=digest(c), attempts=_attempts(chain), source=source,
                       input_hash=meta["input_hash"], weights_hash=digest(meta["weights"]),
                       period_steps=meta["period_steps"], invalid_gain=meta["invalid_gain"],
                       invalid_tree=meta["invalid_tree"], alerts=meta["alerts"],
                       gain_sign_changes=ties, max_identity_error=max(errors, default=None))
        sets = dict(starts=first, intervals=intervals)
        if group == "exact":
            case = ROOT/"checks/imp125"/job
            d, w, drive, summary["cpu"] = audit_cpu(case, c, raw, meta, p)
            key = c["env"], c["variant"]
            need(np.array_equal(drives.setdefault(key, drive), drive), "Unpaired CPU forcing")
            sets.update(derivatives=d, work=w)
        receipts.append(summary)
        for name, rows in sets.items():
            tables[name].extend(_prefix(group, job, c, row) for row in rows)
        del raw
    _forcing(drives)
    return _pack(bundles), receipts


def main(out):
    """Only the two closed development ledgers can be read by this command."""
    out = Path(out)
    need(__debug__, "Receipt validation requires enabled assertions")
    if out.exists():
        raise FileExistsError(out)
    plans = {g: entries(ROOT/"v1"/g, REVISION if g == "exact" else None) for g in GROUPS}
    for group in GROUPS:
        need([c for c, _, _ in plans[group]] == tree_jobs(group), "Original tree roster changed")
    tables = {name: [] for name in TABLES}
    outputs = {}
    ledger = dict(format=1, development=True, clock="post", groups={}, tables={},
                  axes=dict(pulse=["row", "endpoint", "window", "decision"],
                            endpoint=["row", "endpoint"], decision=["row", "decision"]),
                  source=dict(reducer=sha(Path(__file__)), accounting=sha(Path(check.__file__)),
                              bounds=sha(Path(check.__file__).with_name("risk_bounds.py"))))
    for group in GROUPS:
        arrays, jobs = _reduce(group, plans[group], tables)
        outputs[group] = arrays
        ledger["groups"][group] = dict(plan=sha(ROOT/"v1"/group/"plan.json"), jobs=jobs,
            fields={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()})
    # Delay creation until both rosters, all CPU receipts and every charge pass.
    out.mkdir(parents=True, exist_ok=False)
    for group, arrays in outputs.items():
        dest = out/(group+".npz")
        np.savez_compressed(dest, **arrays)
        ledger["groups"][group]["sha256"] = sha(dest)
    for k in TABLES:
        ledger["tables"][k] = _write_table(out/(k+".csv"), tables[k])
    with (out/"ledger.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(ledger, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    result = main(parser.parse_args().out)
    print({k: v["count"] for k, v in result["tables"].items()})
