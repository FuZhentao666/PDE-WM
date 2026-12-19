"""First platform discrepancies by time and by dependent start, without new policy scores."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import diagnose_wave10_platform as diag, summarize_wave10_actuation as audit
from scripts.wave10_report_tables import require


def read_panel(path, spec, parent):
    audit.validate(spec, parent, audit.PILOT)
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == {"job", "pilot", "fields", "commands"} and
                f["job"].item().decode() == audit.digest(spec) and
                f["pilot"].item().decode() == audit.digest(parent), "Mismatched CPU replay")
        row = {}
        for k in ("fields", "commands"):
            v = f[k]
            require(v.dtype == np.uint8 and v.shape[-1] == 63 and (v[..., -1] <= 15).all(),
                    "Invalid or nonzero mask padding")
            row[k] = np.unpackbits(v, axis=-1, count=diag.H, bitorder="little").astype(bool)
    diag.validate_bits(row, spec, parent)
    return row


def events(mask):
    """Report both discordant time slots and affected starts, including first incidence."""
    require(mask.ndim == 2 and mask.shape[1] == diag.H and mask.dtype == bool, "Incorrect mask")
    hit = mask.any(axis=1)
    first = np.argmax(mask[hit], axis=1)+1
    return dict(slots=int(mask.sum()), starts=int(hit.sum()),
                first=int(first.min()) if first.size else None,
                median_first=float(np.median(first)) if first.size else None,
                last_first=int(first.max()) if first.size else None,
                **{f"affected_{h}": int((first <= h).sum()) for h in diag.initial.HORIZONS})


def predicates(x):
    old, cpu, old_bad, cpu_bad = x[:4]
    masks = dict(zip(diag.MASKS, x, strict=True))
    masks.update(alarm_changed=old ^ cpu, alarm_more=~old & cpu, alarm_less=old & ~cpu,
                 invalid_changed=old_bad ^ cpu_bad,
                 alarm_only_host=cpu & ~old.any(-1, keepdims=True),
                 alarm_only_original=old & ~cpu.any(-1, keepdims=True),
                 invalid_only_host=cpu_bad & ~old_bad.any(-1, keepdims=True),
                 invalid_only_original=old_bad & ~cpu_bad.any(-1, keepdims=True))
    return masks


def report(specs, pilots, maskdir):
    require(len(specs) == len(pilots) == 6, "Incomplete pilot")
    stats, detail, by_env = [], [], {}
    for index, (s, p) in enumerate(zip(specs, pilots, strict=True)):
        bits = read_panel(maskdir/f"pilot{index}.npz", s, p)
        tag = dict(index=index, task=s["task"], env=s["env"], dataset=s["dataset"], seed=s["seed"])
        x = bits["fields"]
        by_env.setdefault(s["env"], []).append((s["dataset"], s["bank"], x))
        arms = predicates(x)
        sources = {s["active"][name]["index"]: j for j, name in enumerate(sorted(s["active"]))}
        for arm, name in enumerate(s["names"]):
            labels = dict(**tag, arm=name)
            for key, mask in arms.items():
                stats.append(dict(**labels, event=key, **events(mask[arm])))
            if arm in sources:
                for key, mask in zip(diag.ACTIONS, bits["commands"][:, sources[arm]], strict=True):
                    stats.append(dict(**labels, event=key, **events(mask)))
            mismatch = arms["alarm_changed"][arm] | arms["invalid_changed"][arm]
            for start in np.flatnonzero(mismatch.any(axis=1)):
                q = {k: events(arms[k][arm, start:start+1]) for k in
                     ("original_alarm", "host_alarm", "alarm_changed", "field_changed",
                      "field_1e3", "original_invalid", "host_invalid", "invalid_changed")}
                detail.append(dict(**labels, start=int(start),
                                   **{k+"_first": v["first"] for k, v in q.items()},
                                   **{k+"_slots": v["slots"] for k, v in q.items()}))
        for key, mask in arms.items():
            stats.append(dict(**tag, arm="any_in_panel", event=key, **events(mask.any(axis=0))))
    # The two pilots per task repeat the untreated path and every initial condition.
    union = {}
    require(set(by_env) == set(diag.initial.TASKS), "Wrong tasks")
    for env, pairs in by_env.items():
        require(len(pairs) == 2 and pairs[0][:2] == pairs[1][:2], "Unmatched inputs")
        x, y = pairs[0][2], pairs[1][2]
        require(np.array_equal(x[:, 0], y[:, 0]), "Shared untreated masks differ")
        masks = predicates(np.concatenate((x, y[:, 1:]), axis=1))
        union[env] = {k: events(m.any(axis=0)) for k, m in masks.items()}
    return stats, detail, union


def summarize(results, out):
    src = results/"wave10_archive/actuation"
    with gzip.open(src/"replay.json.gz", "rt", encoding="utf8") as f:
        pilots = json.load(f)[audit.PILOT]
    rows, detail, union = report(audit.assignments(results)[:6], pilots, src/"masks")
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (("platform", rows), ("differences", detail)):
        with (out/(name+".csv")).open("w", encoding="utf8", newline="") as f:
            fields = list(records[0]) if records else ["task", "arm", "start"]
            wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            wr.writeheader()
            wr.writerows(records)
    (out/"platform.json").write_text(json.dumps(union, allow_nan=False, indent=2)+"\n",
                                    encoding="utf8", newline="\n")
    print("Dependent arm by start rows with alarm or nonfinite disagreement", len(detail))
    for env, values in union.items():
        print(env, "alarm", values["alarm_changed"], "invalid", values["invalid_changed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT/"results")
    cli.add_argument("--out", type=Path, default=diag.ARCHIVE)
    args = cli.parse_args()
    summarize(args.results, args.out)
