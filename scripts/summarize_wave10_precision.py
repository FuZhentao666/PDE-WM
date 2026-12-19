"""Fixed precision limit for the matched Jets policies and descriptive paired block effects."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import export_wave10_precision as extract
from pde_wm import wave10_precision as s
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import path_metrics, paired_metrics, aggregate, DEFAULT_SEED, BOOTSTRAP

need = s.need
PAIRS = tuple(combinations((*s.ARMS[1:], "zero"), 2))
MASKS = (*extract.TICKS, "failure")
DESIGN = tuple(d for d, _ in s.BLOCKS)


def precision(counts):
    """Compare to one percent exactly. No log zero and no rounded threshold decisions."""
    n, k = 320, 256
    need(len(counts) == n and all(type(t) is int and 0 <= t <= k for t in counts),
         "Need all 320 failure counts")
    successes = math.prod(k-x for x in counts)
    passes = successes*100**n > 20*(k*99)**n
    with localcontext() as context:
        context.prec = 56
        survival = Decimal(successes)/Decimal(20*k**n)
        upper = 1-context.power(survival, Decimal(1)/n)
        need((upper < Decimal(".01")) == passes, "Inexact limit comparison")
        return dict(starts=n*k, blocks=n, failures=sum(counts), affected=sum(t > 0 for t in counts),
                    observed=sum(counts)/(n*k), alpha=.05, upper95=float(upper),
                    rounded_20=format(upper, ".20f"), below_one_percent=passes,
                    ordered_survivor_product=str(successes))


def normalize(arrays):
    """First union time is the minimum positive time over all arms and all alarm types."""
    first = arrays["first"]
    time = np.where(first == -1, s.H+1, first)
    both = np.concatenate((time, time.min(0, keepdims=True)), axis=0)
    result = np.concatenate((both, both.min(-1, keepdims=True)), axis=-1)
    return np.where(result == s.H+1, -1, result)


def analyze(i, values, policy, pairs, risk, times):
    d, t = s.BLOCKS[i]
    events = normalize(values)
    for j, arm in enumerate((*s.ARMS, "union")):
        for f, key in enumerate(MASKS):
            times[arm, key].update(map(int, events[j, :, f]))
    for pos, h in enumerate(s.ENDS):
        base = dict(block=i, dataset=d, training=t, horizon=h)
        mark = (events > 0) & (events <= h)
        members = {}
        for j, arm in enumerate((*s.ARMS, "union")):
            flags = {k: mark[j, :, f] for f, k in enumerate(MASKS)}
            risk.append(dict(**base, arm=arm, **{k: int(v.sum()) for k, v in flags.items()}))
            if arm == "union":
                continue
            costs = np.array(values["costs"][j, pos], dtype=np.float64)
            paid, field, fee, registered_gain = costs.T
            zero = np.array(values["costs"][0, pos, :, 0], dtype=np.float64)
            valid = np.isfinite(registered_gain)
            # Use the exact FP32 prefix costs promoted to double for descriptive differences.
            # A missing registered gain cannot be reinstated by the promotion.
            row = path_metrics(paid, zero, state=field, effort=fee, physical=flags["physical"],
                               latent=flags["latent"], numerical=flags["nonfinite"], other=flags["unavailable"])
            need(np.array_equal(row["failure"], flags["failure"]), "Alarm union mismatch")
            if not valid.all():
                row["gain"][~valid] = np.nan
                row["adverse"][~valid] = True
                row["metrics"].update(gain=None, worst10=None, cvar10=None,
                                      invalid=float((~valid).mean()), adverse=float(row["adverse"].mean()))
            members[arm] = row
            metrics = row["metrics"].copy()
            metrics["unavailable"] = metrics.pop("other")
            metrics["nonfinite"] = metrics.pop("numerical")
            policy.append(dict(**base, arm=arm, **metrics))
        for a, b in PAIRS:
            pairs.append(dict(**base, left=a, right=b, **paired_metrics(members[a], members[b])))


def pool(rows, labels):
    fields = [k for k in rows[0] if k not in {*labels, "block", "dataset", "training"}]
    return aggregate(rows, labels, DESIGN, fields)


def tabulate(rows):
    final, summary = None, []
    for h in s.ENDS:
        for name in (*s.ARMS, "union"):
            group = [r for r in rows if r["arm"] == name and r["horizon"] == h]
            need(tuple(r["dataset"] for r in group) == DESIGN, "Wrong order or missing risk blocks")
            total = dict(arm=name, horizon=h, starts=len(group)*s.N, blocks=len(group))
            for key in MASKS:
                counts = [v[key] for v in group]
                need(all(0 <= k <= s.N for k in counts), "Count outside a block")
                total[key] = sum(counts)
                total[key+"_blocks"] = sum(k > 0 for k in counts)
            if name == "union" and h == 500:
                final = precision([r["failure"] for r in group])
            summary.append(total)
    return summary, final


def summarize(folder, history=None):
    times = {(a, k): Counter() for a in (*s.ARMS, "union") for k in MASKS}
    policy, pairs, risk = [], [], []
    n = aborted = retries = periods = 0
    for i, (jobs, arrays) in enumerate(extract.records(folder, history=history)):
        n += 1
        aborted += int(arrays["aborted"])
        retries += sum(len(job["earlier_attempts"]) for job in jobs)
        periods += jobs[1]["metrics"].get("periods", 0)
        analyze(i, arrays, policy, pairs, risk, times)
    need(n == 320 and len(policy) == 8000 and len(pairs) == 16000 and len(risk) == 9600
         and periods == (n-aborted)*640000 and all(sum(counts.values()) == 81920 for counts in times.values()),
         "Incomplete experiment")
    counts, bound = tabulate(risk)
    first = [dict(arm=a, alarm=k, first_tick=t, starts=counts[t])
             for (a, k), counts in times.items() for t in sorted(counts)]
    write_csv(folder/"first.csv", first)
    write_csv(folder/"counts.csv", counts)
    write_csv(folder/"risk_blocks.csv", risk)
    for key, group, fields in (("policy", policy, ("horizon", "arm")), ("paired", pairs, ("horizon", "left", "right"))):
        write_csv(folder/(key+"_blocks.csv"), group)
        data = pool(group, fields)
        write_csv(folder/(key+".csv"), data)
        print(key, len(data), flush=True)
    validation = dict(assignments=640, blocks=n, numerical_aborts=aborted, previous_attempts=retries,
                      starts=81920, periods=periods, bootstrap_seed=DEFAULT_SEED,
                      bootstrap_draws=BOOTSTRAP, new_pairwise_tests=0, precision=bound)
    (folder/"validation.json").write_bytes((json.dumps(validation, indent=2)+"\n").encode())
    print({k: v for k, v in bound.items() if k != "ordered_survivor_product"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=extract.DEST)
    cli.add_argument("--history", type=Path, help="Earlier public archive for an isolated reproduction")
    args = cli.parse_args()
    summarize(args.out, args.history)
