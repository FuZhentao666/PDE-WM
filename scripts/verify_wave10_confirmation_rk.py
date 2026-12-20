"""Match the numerical audit of 2,048 pairs to the one-time release.

No dynamics or controller is executed. With --starts, also show when
directions identified over one period stop predicting future cost.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from paper.wave10.review import risk_block_audit as blocks
from paper.wave10.review import risk_rkreport as rk
from paper.wave10.review import risk_start_audit as audit

need, rr = rk.need, rk.rr
ROOT = Path(__file__).resolve().parents[1] / "results" / "wave10_risk"


def check_amplitude(data, y):
    full, half = y[..., 0], y[..., 1]
    deviation = abs(half - .5 * full)
    np.testing.assert_array_equal(data["error"], deviation)
    need(np.all(deviation <= data["deviation"]), "excess deviation")
    s = rk.check_interval(data["difference"], full - half)
    exact = (full * half > 0) & (abs(half) < abs(full))
    np.testing.assert_array_equal(exact, data["observed"])
    strict = data["strict"]
    need(np.all((strict == 0) | (exact & (strict == s))), "wrong scale direction")


def compare_table(path, rows):
    with path.open(encoding="utf8", newline="") as src:
        for actual, expected in zip(csv.DictReader(src), rows, strict=True):
            need(set(actual) == set(expected), "changed fields")
            for k, v in expected.items():
                if isinstance(v, float):
                    need(math.isclose(float(actual[k]), v, rel_tol=1.e-12, abs_tol=1.e-13), "summary "+k)
                else:
                    need(str(v) == actual[k], "summary "+k)


def read_audit(root):
    rows, _ = blocks.load(root)
    plan = json.loads((root/"registration"/"examine.json").read_bytes())["jobs"]
    sources = {r["job"]: (r, p) for r, p in zip(rows, plan, strict=True) if p["stage"] == "jump"}
    target = root/"confirmation"/"rk"
    x, log = rr.load(target, "starts")
    y, scale = rr.load(target, "scale")
    need(scale["parent"] == log["sha256"] and scale["counts_sha256"] == rr.sha(target/"scale.csv")
         and log["counts_sha256"] == rr.sha(target/"counts.csv")
         and log["paired_sha256"] == rr.sha(target/"paired.csv"), "numerical receipt")
    expected = {(e, b, g, 16) for e in ("turb","jets") for b in range(32) for g in ("low","fine")}
    observed = {tuple(j["config"][k] for k in ("env","fit","scheme","n")) for j in log["jobs"]}
    need(len(sources) == len(log["jobs"]) == 128 and log["starts"] == 2048
         and log["entries"] == 512 and observed == expected, "incomplete roster")
    roster = []
    comparisons = 0
    for i, job in enumerate(log["jobs"]):
        row, p = sources.pop(job["name"])
        a = row["attempts"][-1]
        need(p == job["parent_config"] and dict(p, n=16) == job["config"]
             and job["inputs"] == row["inputs"] and job["original"] == a["records"]
             and job["original_summary"] == a["summary"] and job["spec"] == row["solver"]
             and log["revision"] == a["git"] and blocks.reg.digest(job["weights"]) == row["fit_id"],
             "inconsistent identity "+job["name"])
        steps = job["spec"]["substeps"]
        comparisons += steps*16*2
        np.testing.assert_array_equal(x["steps"][i], rk.selection(steps)+1)
        labels = rk.check_interval(x["multi"][i], x["observed"][i])
        np.testing.assert_array_equal(labels, x["curve"][i][:, x["steps"][i]-1])
        signed = np.sign(x["observed"][i])
        np.testing.assert_array_equal(signed, x["observed_sign"][i][:, x["steps"][i]-1])
        curve, obs = x["curve"][i][:, :steps], x["observed_sign"][i][:, :steps]
        need(np.all(np.isin(curve, (-1, 0, 1))) and np.all(np.isin(obs, (-1, 0, 1)))
             and np.all((curve == 0) | (curve == obs)), "interior sign mismatch")
        roster.append(row)
    need(not sources and log["comparisons"] == comparisons == 2*scale["comparisons"], "missing periods")
    need(float(x["replay_error"].max()) <= rr.ATOL and float(x["forward_error"].max()) <= rr.ATOL,
         "replay beyond tolerance")
    check_amplitude(y, x["observed"])
    counts, paired = rk.panels(log, x)
    compare_table(target/"counts.csv", counts)
    compare_table(target/"paired.csv", paired)
    print(len(roster), "jobs,", log["starts"], "pairs,", comparisons, "substep signs checked")
    return roster, x


def transfer(roster, x, source):
    pooled = defaultdict(list)
    errors = []
    for i, row in enumerate(roster):
        q = audit.archive(source, row)
        for key, target in (("switch","switch"), ("direction","instantaneous"), ("alarm","alert")):
            np.testing.assert_array_equal(q[key][:16], x[target][i])
        errors.append(rr.compare(x["observed"][i, :, -1], q["delta"][0, :, :16].T, "period"))
        prior = x["instantaneous"][i]
        for amp, scale in enumerate((1., .5)):
            work = rk.check_interval(x["multi"][i, :, -1, amp], x["observed"][i, :, -1, amp])
            for name, sign in (("instant",prior), ("period",work)):
                for j, h in enumerate((1, 2, 4, 8)):
                    valid = q["future_valid"][j, amp, :16]
                    delta = q["next_excess"][j, amp, :16]
                    decided = sign != 0
                    k = (row["env"], row["kind"][5:], scale, name, h)
                    pooled[k].append((len(sign), int(decided.sum()), int((decided & ~valid).sum()),
                                      int((decided & valid & (sign*delta > 0)).sum()),
                                      int((decided & valid & (sign*delta <= 0)).sum())))
    print("maximum paired error", max(errors))
    need(len(pooled) == 64, "missing transfer cell")
    for (env, grid, amp, name, h), values in sorted(pooled.items()):
        n, d, m, a, b = map(int, np.sum(values, axis=0))
        need(n == 512 and d == m+a+b and len(values) == 32, "denominator")
        yield dict(env=env, grid=grid, scale=amp, rule=name, horizon=h,
                   n=n, decided=d, missing=m, retained=a, wrong_or_zero=b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--starts", type=Path)
    p.add_argument("--out", type=Path, help="export a new transfer CSV instead of comparing to the published file")
    args = p.parse_args()
    if args.out and not args.starts:
        p.error("--out requires --starts")
    roster, x = read_audit(args.root)
    if args.starts:
        if args.starts.is_dir():
            t = list(transfer(roster, x, args.starts))
        else:
            with ZipFile(args.starts) as src:
                t = list(transfer(roster, x, src))
        if args.out:
            rk.write_csv(args.out, t)
        else:
            compare_table(args.root/"confirmation"/"rk"/"transfer.csv", t)
        print("compared", len(t), "matched cells")


if __name__ == "__main__":
    main()
