"""Reconcile all crossed accelerator, fixed-command CPU and feedback CPU paths.

The six technical panels motivated this comparison. They are also included
in the full comparison. Never add the two sample sizes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.statistics import _estimates, DEFAULT_B, DEFAULT_SEED
from pde_wm.wave10.study import write_csv
from scripts import replay_wave10_feedback_pair as f
from scripts.replay_wave10_actuation import ARMS, DATASETS, HORIZONS, TASKS, TRAIN, digest, require

PIN = "15564ddc813f5fe3f5db05279fb37e9cf50da8a6"
MODES = ("accelerator", *f.MODES)
MEASURES = ("cost", "gain_pct", "adverse", "physical", "invalid_cost")
POLICIES = ("zero", *ARMS)
CHECKS = ("physical", "invalid_cost")
RANGE = np.asarray(HORIZONS)[:, None]
PILOT_SIZE = 6


def subjects(results):
    cfg, source = f.read_parent(results)
    full = f.base.assignments(results)
    require(digest(full) == f.ROSTER_SHA, "Invalid parent roster")
    specs = full[:f.TOTAL]
    parent = []
    for c, s in zip(cfg, specs, strict=True):
        task = s["task"]
        require(task == c["experiment_id"], "Reordered assignment")
        v = source[task]["metrics"]
        metric = f.jobs.selected(v, s)
        rows = {}
        for arm, record in metric["rows"].items():
            index = 0 if arm == "zero" else s["active"][arm]["index"]
            old = v["rows"][s["names"][index]]["by_horizon"]
            cost = [old[str(h)]["raw_cost"] for h in HORIZONS]
            require(digest(cost) == s["costs"][index] and cost[-1] == record["cost"] and
                    record["action"] == s["actions"][index], "Endpoint drift")
            # first_nonfinite is a module event. It does not time the first
            # invalid integral. Evaluate the actual integral at each prefix.
            rows[arm] = dict(first_physical=record["first_physical"], action=record["action"], cost=cost)
        parent.append((c, s, rows))
    return parent


def receipt_set(parent, private, path, masks):
    """Verify every job before allowing any outcome to reach a table."""
    if private is None:
        with gzip.open(path, "rt", encoding="ascii") as fh:
            archive = json.load(fh)
    else:
        archive = {mode: {} for mode in f.MODES}
        for _, spec, _ in parent:
            task = spec["task"]
            for mode in f.MODES:
                rec = json.loads((private/mode/task/"result.json").read_bytes())
                del rec["receipt"]["pid"]
                archive[mode][task] = rec
    tasks = {s["task"] for _, s, _ in parent}
    require(len(tasks) == f.TOTAL and set(archive) == set(f.MODES) and
            all(set(entries) == tasks for entries in archive.values()), "Incomplete paired replay")
    for i, (c, s, _) in enumerate(parent):
        for mode in f.MODES:
            record = archive[mode][s["task"]]
            f.validate(record, c, s, PIN, mode)
            if i < PILOT_SIZE and mode == "fixed":
                f.check_mask(record, i, masks)
    return archive


def bank(parent, archive):
    """Bind histories within each platform before reducing repeated untreated rows."""
    cells = {}
    inputs = {}
    for _, s, old in parent:
        task, env, d, label = s["task"], s["env"], s["dataset"], s["seed"]
        identity = (s["input_id"], s["pair_id"], s["zero_id"])
        require(inputs.setdefault((env, d), identity) == identity, "Inconsistent parent bank")
        panel = {mode: archive[mode][task]["data"] for mode in f.MODES}
        panel["accelerator"] = old
        require(panel["online"]["zero"] == panel["fixed"]["zero"], "Different untreated host paths")
        for mode in MODES:
            rows = panel[mode]
            expected = {"zero", "fir"} if label == 42 else {"zero", *ARMS[:3]}
            require(set(rows) == expected, "Mismatched arms")
            for arm, row in rows.items():
                key = (env, d, 0 if arm == "zero" else label, arm, mode)
                if key in cells:
                    require(arm == "zero" and cells[key] == row, "Repeated arm or changed untreated path")
                else:
                    cells[key] = row
    require(len(inputs) == len(TASKS)*len(DATASETS) and
            len(cells) == len(inputs)*len(MODES)*(2+3*len(TRAIN)), "Incomplete design")
    return cells


def labels(arm):
    require(arm in POLICIES, "Invalid analysis group")
    return {"zero": (0,), "fir": (42,)}.get(arm, TRAIN)


def paths(row, untreated):
    """Stack raw charges and event masks at all observed horizons, retaining missing suffixes."""
    x = np.asarray(row["cost"], dtype=float)
    z = np.asarray(untreated["cost"], dtype=float)
    t = np.asarray(row["first_physical"])
    require(x.shape == z.shape == (len(HORIZONS), f.N) and t.shape == (f.N,) and
            np.all((t == -1) | ((t >= 1) & (t <= f.H) & (t == np.floor(t)))) and
            all((np.isnan(v) | (np.isfinite(v) & (v >= 0))).all() for v in (x, z)),
            "Corrupt panel values")
    flags = (t > 0) & (t <= RANGE)
    invalid = np.isnan(x)
    require(not np.any(invalid & ~flags) and not np.any(invalid[:-1] & ~invalid[1:]),
            "Invalid cumulative costs inconsistent with the plant flags")
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where((z > 0) & np.isfinite(z) & ~invalid, 100.*(z-x)/z, np.nan)
    require(not np.isinf(g).any(), "Gain overflow")
    return dict(cost=x, gain_pct=g, adverse=(g < 0) | np.isnan(g), physical=flags, invalid_cost=invalid)


def panel(cells, env, arm, mode):
    groups = []
    for d in DATASETS:
        zero = cells[env, d, 0, "zero", mode]
        groups.append([paths(cells[env, d, s, arm, mode], zero) for s in labels(arm)])
    return {key: np.asarray([[r[key] for r in group] for group in groups]) for key in MEASURES}


def mean(x):
    return float(x.mean()) if np.isfinite(x).all() else None


def endpoints(tag, measures):
    out = []
    for j, h in enumerate(HORIZONS):
        x = {k: v[..., j, :] for k, v in measures.items()}
        n = x["cost"].size
        out.append(dict(**tag, horizon=h, paths=n, **{k: mean(v) for k, v in x.items()},
                        **{k+"_count": int(x[k].sum()) for k in ("adverse", *CHECKS)},
                        undefined_gain=int(np.isnan(x["gain_pct"]).sum())))
    return out


def split(a, b):
    """Return paired binary events. First array is the offline or original reference."""
    require(a.shape == b.shape and a.dtype == b.dtype == bool, "Non-paired events")
    return dict(both=int((a & b).sum()), reference_only=int((a & ~b).sum()),
                online_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))


def events(tag, x, y):
    out = []
    for k in CHECKS:
        for j, h in enumerate(HORIZONS):
            a, b = (v[k][..., j, :] for v in (x, y))
            out.append(dict(**tag, horizon=h, event=k, paths=a.size, **split(a, b)))
    return out


def differences(tag, x, y, repeats=DEFAULT_B):
    """One common crossed draw per contrast. Missing integrals invalidate the entire mean."""
    metrics = {}
    shape = x["cost"].shape
    require(len(shape) == 4 and shape[-2] == len(HORIZONS), "Expected D x S x H x N")
    for k in MEASURES:
        require(x[k].shape == y[k].shape == shape, "Unpaired histories")
        delta = y[k].astype(float)-x[k].astype(float)
        for j, h in enumerate(HORIZONS):
            metrics[k, h] = delta[:, :, j]
    design = (*shape[:2], shape[-1])
    stats = _estimates(metrics, design, repeats, DEFAULT_SEED)
    out = []
    for (k, h), a in metrics.items():
        value = stats[k, h]
        low, high = value["ci95"] or (None, None)
        out.append(dict(**tag, horizon=h, metric=k, paths=a.size, undefined=int(np.isnan(a).sum()),
                        delta=value["estimate"], low=low, high=high))
    return out

def subset(x, pilot):
    # The roster order puts dataset 310017 and labels 42 and 211 first.
    return {k: v[:1, :1] for k, v in x.items()} if pilot else x


def union(arms):
    """Collapse across policies and their training labels on a common start."""
    require(set(arms) == set(ARMS), "Incomplete control set")
    return {k: np.logical_or.reduce([x[k].any(axis=1) for x in arms.values()]) for k in CHECKS}


def transitions(job, study, i, j):
    """Post hoc H500 flow, stratified by the physical alarms in both host histories."""
    def classes(mode):
        gain = study[mode]["gain_pct"][i, j, -1]
        return {"ok": gain >= 0., "loss": gain < 0., "undefined": np.isnan(gain)}

    left, right = classes("fixed"), classes("online")
    flags = [study[m]["physical"][i, j, -1] for m in ("fixed", "online")]
    require(all(z.shape == (f.N,) for z in (*left.values(), *right.values(), *flags)), "Unmatched starts")
    for fixed in (0, 1):
        for online in (0, 1):
            use = (flags[0] == fixed) & (flags[1] == online)
            counts = {f"{a}_to_{b}": int((use & l & r).sum())
                      for a, l in left.items() for b, r in right.items()}
            require(sum(counts.values()) == use.sum(), "Missing or unclassified gains")
            yield dict(**job, fixed_alarm=fixed, online_alarm=online, paths=int(use.sum()), **counts)


def tables(cells, repeats=DEFAULT_B):
    flows = []
    by_seed, point, discordance, paired, actions = [], [], [], [], []
    for e in TASKS:
        panels = {arm: {m: panel(cells, e, arm, m) for m in MODES} for arm in POLICIES}
        for arm, study in panels.items():
            tag = dict(environment=e, arm=arm)
            for i, d in enumerate(DATASETS):
                for j, label in enumerate(labels(arm)):
                    job = dict(**tag, dataset=d, training_label=label)
                    flows.extend(transitions(job, study, i, j))
                    hashes = {m: cells[e, d, label, arm, m]["action"] for m in MODES}
                    require(hashes["accelerator"] == hashes["fixed"] and
                            (arm != "zero" or len(set(hashes.values())) == 1), "Actions incompatible with assignment")
                    actions.append(dict(**job, original=hashes["accelerator"], online=hashes["online"],
                                        match=int(hashes["online"] == hashes["fixed"])))
                    for m in MODES:
                        by_seed.extend(endpoints(dict(**job, mode=m), {k: v[i, j] for k, v in study[m].items()}))
            for m in MODES:
                for part in ("all", "pilot"):
                    point.extend(endpoints(dict(**tag, scope=part, mode=m), subset(study[m], part == "pilot")))
            for ref in ("fixed", "accelerator"):
                comp = dict(**tag, reference=ref)
                for part in ("all", "pilot"):
                    a, b = [subset(study[m], part == "pilot") for m in (ref, "online")]
                    discordance.extend(events(dict(**comp, scope=part), a, b))
                    paired.extend(differences(dict(**comp, scope=part), a, b, repeats))
        for part in ("all", "pilot"):
            bundled = {m: union({k: subset(panels[k][m], part == "pilot") for k in ARMS}) for m in MODES}
            for ref in ("fixed", "accelerator"):
                tag = dict(environment=e, arm="any_control", reference=ref, scope=part)
                discordance.extend(events(tag, bundled[ref], bundled["online"]))
    require([len(v) for v in (by_seed, point, discordance, paired, actions)] == [5850, 450, 720, 1500, 390],
            "Incomplete summary")
    require(len(flows) == 1560 and sum(r["paths"] for r in flows) == 99840, "Incomplete H500 transitions")
    return dict(by_seed=by_seed, endpoints=point, discordance=discordance, differences=paired, actions=actions,
                transitions=flows)


def check_motivating(rows):
    """The trigger came from the six repeatable masks. Check the link to the two prefix flags."""
    check = [r for r in rows if r["environment"] == "turb" and r["horizon"] == f.H
             and r["scope"] == "pilot" and r["reference"] == "fixed"]
    expected = {"zero": (0, 0), "contrast": (28, 28), "state": (55, 53), "direct": (22, 22),
                "fir": (33, 31), "any_control": (117, 113)}
    require(len(check) == len(CHECKS)*len(expected) and
            all(v["paths"] == f.N and v["reference_only"]+v["both"] == expected[v["arm"]][CHECKS.index(v["event"])]
                for v in check), "Original fixed-command host event counts changed")


def report(results, out, private=None, masks=None):
    parent = subjects(results)
    path = out/"pairs.json.gz"
    records = receipt_set(parent, private, path, masks or results/"wave10_archive/actuation/masks")
    cells = bank(parent, records)
    results_by_file = tables(cells)
    check_motivating(results_by_file["discordance"])
    receipts = [r["receipt"] for d in records.values() for r in d.values()]
    meta = dict(commit=PIN, parent_commit=f.base.SOURCE, recipe=digest([c for c, _, _ in parent]),
                roster=f.ROSTER_SHA, panels=len(parent), recomputations=len(receipts),
                records=digest(records), software=sorted(set(x["torch"] for x in receipts)),
                architectures=sorted(set(x["machine"] for x in receipts)),
                worker_seconds={m: math.fsum(rec["receipt"]["seconds"] for rec in records[m].values())
                                for m in f.MODES},
                distinct_starts_per_task=len(DATASETS)*f.N, training_labels=list(TRAIN),
                fixed_labels=dict(fir=42, zero=0), dataset_seeds=list(DATASETS),
                pilot_dataset=DATASETS[0], pilot_training=TRAIN[0], pilot_included_in_all=True,
                bootstrap=DEFAULT_B, seed=DEFAULT_SEED,
                counts={k: len(v) for k, v in results_by_file.items()})
    require(len(meta["software"]) == len(meta["architectures"]) == 1, "Changed replay software or architecture")
    out.mkdir(parents=True, exist_ok=True)
    if private is not None:
        with path.open("xb") as fh, gzip.GzipFile(fileobj=fh, filename="", mode="wb", mtime=0) as stream:
            stream.write(json.dumps(records, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
    for name, rows in results_by_file.items():
        write_csv(out/(name+".csv"), rows)
    (out/"audit.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="ascii", newline="\n")
    print(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path)
    p.add_argument("--private", type=Path, help="Only for the initial export of 270 host receipts.")
    p.add_argument("--masks", type=Path, help="Original six mask archives. Defaults to the public study folder.")
    opts = p.parse_args()
    report(opts.results, opts.out or opts.results/"wave10_archive/feedback_pair", opts.private, opts.masks)
