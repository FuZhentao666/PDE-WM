"""Paired estimates and common starts for the two charge tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm import wave10_charge as s
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate, complete_mean, paired_metrics, DEFAULT_SEED, BOOTSTRAP
from scripts import export_wave10_charge as export
from scripts.summarize_wave10_margin import outcome

require = export.require
DATA = tuple(d for _, _, d, _ in s.BLOCKS)
PAIRS = [(k, "zero") for k in s.ARMS]
for sensor in s.ray.SOURCES:
    PAIRS.extend((f"{sensor}_{p}", f"{sensor}_{q}") for p, q in
                 (("each2", "sum2"), ("each4", "sum4"), ("sum4", "sum2"), ("each4", "each2")))
PAIRS.extend((f"contrast_{rule}{m}", f"oracle_{rule}{m}") for m in (2, 4) for rule in ("sum", "each"))
BASE = ("env", "scheme", "horizon")
GROUPS = dict(policy=BASE+("arm",), preview=BASE+("arm",), paired=BASE+("left", "right"),
              agreement=("env", "horizon", "arm"))


def preview(path, data, h):
    valid, gain, zero = path["valid"], path["gain"], path["zero"]

    def take(key):
        return np.where(valid, np.asarray(data[key], float), np.nan)

    immediate, total = take("instant"), take("preview")
    joint = valid & (gain < 0) & (immediate > 0) & (total > 0) & (take("prefix_bad") == 0)
    separate = joint & (take("individual_bad") == 0)
    path.update(joint=joint, separate=separate)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(valid, 100./zero, np.nan)
    stats = dict(missing=int((~valid).sum()), reversal=float(joint.mean()), separate=float(separate.mean()),
                 count=int(joint.sum()), each_count=int(separate.sum()), nonzero=complete_mean(take("nonzero")/h),
                 disagreement=complete_mean(take("changed")/h), remaining_pp=complete_mean(gain-scale*total),
                 remaining=complete_mean(zero-path["cost"]-total))
    for k in ("instant", "preview", "slack", "trial_gap"):
        stats[k] = complete_mean(take(k))
        stats[k+"_pp"] = complete_mean(take(k)*scale)
    for k in ("individual_min", "prefix_min", "individual_bad", "prefix_bad"):
        stats[k] = complete_mean(take(k))
    return stats


def process(record, products, cross, ends=s.ENDS):
    c = record["configuration"]
    e, d, scheme = c["env"], c["ds"], c["scheme"]
    rows = record["metrics"]["rows"]
    for h in ends:
        group = dict(env=e, scheme=scheme, dataset=d, horizon=h)
        paths = {}
        for name in s.LABELS:
            row = rows[name]
            x = paths[name] = outcome(row, rows["zero"], h)
            key = dict(**group, arm=name)
            products["policy"].append(dict(**key, **x["metrics"]))
            if name != "zero":
                stats = preview(x, row["by_horizon"][str(h)], h)
                products["preview"].append(dict(**key, **stats))
                part = cross.setdefault((e, d, h, name), {})
                require(scheme not in part, "Repeated scheme")
                part[scheme] = {k: x[k] for k in ("valid", "joint", "separate")}
        for p, q in PAIRS:
            products["paired"].append(dict(**group, left=p, right=q, **paired_metrics(paths[p], paths[q])))


def agreement(parts):
    require(set(parts) == set(s.source.SCHEMES), "Incomplete solver panel")
    valid = np.logical_and.reduce([x["valid"] for x in parts.values()])
    joint = valid & np.logical_and.reduce([x["joint"] for x in parts.values()])
    separate = joint & np.logical_and.reduce([x["separate"] for x in parts.values()])
    return dict(valid_all=int(valid.sum()), missing=int((~valid).sum()), count=int(joint.sum()),
                each_count=int(separate.sum()), reversal=float(joint.mean()), separate=float(separate.mean()),
                majority=int(valid.all() and joint.mean() > .5),
                each_majority=int(valid.all() and separate.mean() > .5))


def matching(cross):
    """Post hoc H500 joint events on the original starts. No additional tests."""
    output = []
    for env in ("jets", "turb"):
        for d in DATA:
            for proposal in ("contrast", "oracle"):
                records = [dict(env=env, dataset=d, proposal=proposal, start=i) for i in range(s.N)]
                for rule in ("sum2", "each2", "sum4", "each4"):
                    panels = cross[env, d, 500, proposal+"_"+rule]
                    require(set(panels) == set(s.source.SCHEMES), "Incomplete matched panel")
                    for key in ("valid", "joint", "separate"):
                        common = np.logical_and.reduce([v[key] for v in panels.values()])
                        for rec, flag in zip(records, common, strict=True):
                            rec[rule+"_"+key] = int(flag)
                output.extend(records)
    require(len(output) == 2048, "Expected all starts and both proposals")
    return output


def summarize(folder):
    products, cross = {k: [] for k in GROUPS}, {}
    jobs = attempts = periods = advances = 0
    checks = dict(commands=0, fractions=0, continuations=0)
    for r in export.records(folder):
        process(r, products, cross)
        jobs += 1
        attempts += len(r["earlier_attempts"])
        periods += r["metrics"]["periods"]
        advances += r["metrics"]["solver_branches"]
        for name in checks:
            checks[name] += r["verified"][name]
    require(jobs == 192 and len(cross) == 2*len(DATA)*len(s.ENDS)*len(s.ARMS), "Incomplete study")
    for (env, ds, h, arm), parts in cross.items():
        products["agreement"].append(dict(env=env, dataset=ds, horizon=h, arm=arm, **agreement(parts)))
    size = jobs*len(s.ENDS)
    expected = dict(policy=size*len(s.LABELS), preview=size*len(s.ARMS),
                    paired=size*len(PAIRS), agreement=len(cross))
    for key, labels in GROUPS.items():
        data = products[key]
        require(len(data) == expected[key], "Incomplete "+key)
        fields = [name for name in data[0] if name not in {*labels, "dataset"}]
        estimates = aggregate(data, labels, DATA, fields)
        write_csv(folder/(key+"_blocks.csv"), data)
        write_csv(folder/(key+".csv"), estimates)
        print(key, len(data), len(estimates), flush=True)
    write_csv(folder/"matching.csv", matching(cross))
    note = dict(jobs=jobs, blocks_per_task=len(DATA), fresh_starts=len(DATA)*2*s.N, periods=periods,
                solver_advances=advances, verified=checks, new_tests=0, earlier_attempts=attempts,
                bootstrap_seed=DEFAULT_SEED, bootstrap_draws=BOOTSTRAP)
    (folder/"validation.json").write_bytes((json.dumps(note, indent=2)+"\n").encode())
    print(note)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=export.DEST)
    summarize(cli.parse_args().out)
