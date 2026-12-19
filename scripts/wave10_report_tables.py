"""Audit the twelve locked comparisons before typesetting them.

This file deliberately has no experiment or ML imports. It rejoins estimates,
constant fits, individual fits and the separate experiment with 32 replications.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLOWS = {"ks": "KS", "jets": "Jets", "turb": "Turb"}
ARMS = {"contrast": "C", "zero": "Zero", "state": "S", "direct": "D", "fir": "FIR"}
REFS = tuple(k for k in ARMS if k != "contrast")
FIXED = {"zero", "fir"}
DATASETS = (310017, 310019, 310031, 310043, 310049)
TRAIN = (211, 223, 227, 229, 233, 239, 241, 251)
BLOCKS = tuple((511013 + 137*i, 601 + 2*i) for i in range(32))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(folder, table):
    with (folder / (table + ".csv")).open(encoding="utf-8", newline="") as src:
        rd = csv.DictReader(src)
        require(rd.fieldnames and len(rd.fieldnames) == len(set(rd.fieldnames)),
                f"Duplicate or missing columns in {table}")
        for r in rd:
            require(None not in r and None not in r.values(), f"Malformed row in {table}")
            yield r


def unique(rows, cols):
    answer = {}
    for r in rows:
        key = tuple(r[k] for k in cols.split())
        key = key[0] if len(key) == 1 else key
        require(key not in answer, f"Repeated {cols} = {key}")
        answer[key] = r
    return answer


def num(x):
    if x is None or x == "":
        return None
    z = float(x)
    require(math.isfinite(z), f"Unexpected nonfinite scalar {x}")
    return z


def avg(vals):
    v = list(map(num, vals))
    require(len(v) > 0, "Empty series")
    return None if None in v else math.fsum(v) / len(v)


def diff(a, b):
    x, y = num(a), num(b)
    return None if x is None or y is None else x - y


def close(a, b, label, abs_tol=1e-8):
    x, y = num(a), num(b)
    if x is None or y is None:
        require(x is y, f"{label} is undefined in only one ledger")
    else:
        require(math.isclose(x, y, rel_tol=1e-9, abs_tol=abs_tol), f"{label} disagrees ({x}, {y})")


def panel(e, arm, horizon=500):
    case = "stationary" if e == "ks" else "multi_jump"
    scale = "0.5" if e == "ks" else "0.25"
    name = "zero" if arm == "zero" else f"{arm}_extended_{scale}"
    return f"{e}/{case}/r1_x1/bw/default/{name}/h{horizon}"


def tail(w):
    require(0 <= w <= 32, "Wrong trial count")
    return sum(math.comb(32, j) for j in range(w, 33)) / 2**32


def votes(rows, test, magnitudes, e, b):
    """Recount ties and alarms and check the exact test and block magnitudes."""
    ep = (e, "contrast", b)
    require(set(rows) == set(BLOCKS) == set(magnitudes), f"{ep} is missing a draw")
    win = failed = 0
    gain = []
    for d in BLOCKS:
        r, m = rows[d], magnitudes[d]
        n = int(r["failed_starts"])
        require(0 <= n <= 256, "Wrong number of failed starts")
        close(n / 256, m["failure_incl_zero"], "Failure union")
        close(r["first"], m["gain_pp"], "Batch effect")
        val = num(m["gain_pp"])
        hit = not n and val is not None and val > 0
        require(int(r["win"]) == int(hit), f"Vote mismatch in {ep} block {d}")
        win += int(hit)
        failed += int(bool(n))
        gain.append(val)
    require((int(test["n"]), int(test["wins"]), int(test["with_failed_starts"])) ==
            (32, win, failed), f"Inconsistent vote totals for {ep}")
    p = tail(win)
    close(test["exact_p"], p, "Binomial p", 1e-15)
    close(test["bonferroni_p"], min(1., 53*p), "Adjusted binomial p", 1e-15)
    require(int(test["passes"]) == int(win >= 26), "Wrong internal threshold")
    return win, avg(gain)


@dataclass
class Study:
    crossed: dict
    effects: dict
    groups: dict
    tests: dict
    blocks: dict
    per_seed: dict

    @classmethod
    def load(cls, root):
        src = root / "wave10_archive"
        c, b = src / "internal", src / "replication"
        table = unique(records(c, "primary"), "env reference")
        expected = {(e, r) for e in FLOWS for r in REFS}
        require(set(table) == expected, "Missing or unexpected primary contrast")
        tests = unique(records(b, "sign_tests"), "environment left right")
        require(len(tests) == 53, "Incomplete internal test family")
        arms = {panel(e, arm) for e in FLOWS for arm in ARMS}
        groups = unique((r for r in records(c, "groups") if r["key"] in arms), "key")
        require(set(groups) == arms, "Missing H500 arm")
        wanted = {panel(e,"contrast")+" vs "+panel(e,r) for e,r in expected}
        effects = unique((r for r in records(c, "effects") if r["key"] in wanted), "key")
        require(set(effects) == wanted, "Missing paired effects")
        per_seed = unique((r for r in records(c, "by_seed") if r["key"] in arms),
                          "key dataset training")
        check_fits(groups, per_seed)
        events, diffs = (block_rows(b, key) for key in ("batch_events", "comparison_blocks"))
        blocks = {}
        for (e, r), row in table.items():
            ep = e, "contrast", r
            a, ref = panel(e,"contrast"), panel(e,r)
            check_primary(row, groups[a], groups[ref], effects[a+" vs "+ref])
            blocks[e,r] = votes(events[ep], tests[ep], diffs[ep], e, r)
        reps = unique(records(b, "comparison_effects"), "environment left right metric")
        for (e, r), (w, z) in blocks.items():
            k = e, "contrast", r, "gain_pp"
            close(z, reps[k]["mean"], f"Replication gain for {k}")
            require(int(reps[k]["blocks"]) == 32, "Incorrect number of replications")
            blocks[e,r] = w, z, num(reps[k]["ci_low"]), num(reps[k]["ci_high"])
        return cls(table, effects, groups, tests, blocks, per_seed)


def block_rows(folder, name):
    out = {(e, "contrast", r): {} for e in FLOWS for r in REFS}
    for row in records(folder, name):
        key = row["environment"], row["left"], row["right"]
        if key in out:
            block = int(row["dataset"]), int(row["training_label"])
            require(block not in out[key], f"Repeated {key} in {block}")
            out[key][block] = row
    return out


def check_fits(groups, per_seed):
    expected = set()
    for e in FLOWS:
        for arm in ARMS:
            k = panel(e, arm)
            seeds = (42,) if arm in FIXED else TRAIN
            rows = []
            for d in DATASETS:
                ref = per_seed[panel(e, "zero"),str(d),"42"]
                for t in seeds:
                    tag = (k,str(d),str(t))
                    expected.add(tag)
                    r = per_seed[tag]
                    rows.append(r)
                    require(int(r["n"]) == 256, "A primary start is missing")
                    close(r["zero_cost"], ref["zero_cost"], "Untreated cost")
            g = groups[k]
            require(int(g["n"]) == len(rows)*256, f"Wrong count for {k}")
            for item, term in (("mean_cost","mean_cost"), ("mean_gain_pct","mean_gain_pct"),
                               ("adverse","negative_or_nonfinite_rate"), ("cvar10_pct","cvar10_pct"),
                               ("worst10_pct","worst10_pct"), ("zero_cost","mean_zero_cost")):
                close(avg(r[item] for r in rows), g[term], f"{k} {term}")
            require(sum(int(r["physical"]) for r in rows) == int(g["physical_count"]),
                    f"Physical alarm count mismatch for {k}")
    require(expected == set(per_seed) and len(expected) == 390, "Unexpected fit pairing")


def check_primary(row, a, b, effect):
    """A fixed reference has one fit per dataset, even when paired with eight labels."""
    e, r = row["env"], row["reference"]
    require((row["arm"], row["comparator"]) == (panel(e, "contrast"), panel(e, r)),
            f"Arm mismatch in {e} vs {r}")
    require((int(row["start_count"]), int(row["training_count"]), int(row["reference_trainings"]),
             int(row["trajectories_per_label"]), int(effect["family_size"])) ==
            (1280, 8, 1 if r in FIXED else 8, 256, 12), f"Changed primary design on {e} vs {r}")
    for key, alias in (("control_cost", "mean_cost"), ("gain", "mean_gain_pct"), ("cvar10", "cvar10_pct"),
                       ("adverse", "negative_or_nonfinite_rate"), ("zero_cost", "mean_zero_cost")):
        close(row[key], a[alias], key)
    close(a["mean_zero_cost"], b["mean_zero_cost"], "Zero path")
    close(diff(a["mean_gain_pct"], b["mean_gain_pct"]), row["delta_gain_pp"], "Paired gain")
    close(diff(b["mean_cost"], a["mean_cost"]), row["absolute_cost_saving"], "Savings")
    close(diff(a["negative_or_nonfinite_rate"],b["negative_or_nonfinite_rate"]),
          row["delta_negative_or_nonfinite_rate"], "Adverse rate difference")
    for field in ("delta_gain_pp", "absolute_cost_saving", "win_rate", "tie_rate",
                  "delta_negative_or_nonfinite_rate"):
        for suffix in ("", "_lo", "_hi"):
            key = field + suffix
            close(row[key], effect[key], f"Effect ledger for {key}")
    for suffix in ("lo", "hi"):
        close(row["adjusted_"+suffix], effect["gain_adj_"+suffix], "Adjusted interval")
    require(int(row["invalid_pairs"]) == int(effect["invalid_pairs"]), "Invalid pair count")
    if int(row["invalid_pairs"]):
        require(num(row["delta_gain_pp"]) is None, "A gain is shown despite invalid paths")


def overview(study):
    for e in FLOWS:
        for r in REFS:
            q = study.crossed[e, r]
            w, z, lo, hi = study.blocks[e, r]
            test = study.tests[e, "contrast", r]
            yield dict(env=e, reference=r, **{k: q[k] for k in (
                "delta_gain_pp","delta_gain_pp_lo","delta_gain_pp_hi","adjusted_lo","adjusted_hi",
                "loo_lo","loo_hi","t4_lo","t4_hi","absolute_cost_saving","absolute_cost_saving_lo",
                "absolute_cost_saving_hi","win_rate","tie_rate","delta_negative_or_nonfinite_rate",
                "start_count","failed_starts","invalid_pairs")},
                independent_gain_pp=z, independent_lo=lo, independent_hi=hi,
                wins=w, blocks=32, failed_blocks=test["with_failed_starts"],
                exact_p=test["exact_p"], p53=test["bonferroni_p"], lower53=test["lower_simultaneous"],
                p191=min(1., 191*tail(w)))


def export_overview(study, dest):
    """Emit a joined table and a flat extract with singleton fixed fits kept once."""
    dest.mkdir(exist_ok=True, parents=True)
    for name, values in (("primary", list(overview(study))),
                         ("by_seed", [study.per_seed[k] for k in sorted(study.per_seed)])):
        with (dest / (name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
