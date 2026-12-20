"""Verify and reduce completed CPU RK4 audits without reading new simulator states."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_rkverify as verify
else:
    import risk_rkverify as verify

rr, need = verify.rr, verify.need
INITIAL_HASH = "a5eba5e75ad7a601fbb73a5924de009233e6c92471b2d28a3bf353a97e1dcb1e"
LABELS = ("first", "second", "fourth", "eighth", "half", "end")
METHODS = ("one_step", "work", "diagnostic")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_interval(interval, observed):
    low, high = interval[..., 0], interval[..., 1]
    need(low.shape == observed.shape and np.isfinite(observed).all()
         and np.all((low <= observed) & (observed <= high)), "Interval miss or invalid validation")
    need(np.all(np.isfinite(low) == np.isfinite(high)), "Single-sided unbounded result")
    sign = (low > 0).astype(np.int8)-(high < 0).astype(np.int8)
    need(np.all((sign == 0) | (sign*observed > 0)), "Incorrect decided sign")
    return sign


def selection(steps):
    need(steps in (10, 20, 40, 80), "Unsupported step count")
    return np.array([1, 2, 4, 8, steps//2, steps])-1


def collect(folder, paths, size):
    log = rr.ledger(folder)
    required = set()
    rows, times, chains, retries = {}, {}, [], []
    diagnostic = set()
    for i, lo, hi in rr.chunks(folder, size):
        j = log["jobs"][i]
        label = j["name"]
        name = rr.part(label, lo, hi)
        required.add(name)
        source = json.loads((folder/(name+".json")).read_bytes())
        need(source["index"] == i and source["lo"] == lo and source["hi"] == hi,
             "Wrong reconstruction receipt")
        flux = paths["flux"]
        if "retry" in paths and (paths["retry"]/(name+".json")).exists():
            need(not (flux/(name+".json")).exists(), "Duplicate successful chunk")
            retries.append(name)
            flux = paths["retry"]
        valid = [(folder, source)]
        data = []
        for directory in (paths["first"], paths["multi"], flux):
            outcome, meta = rr.load(directory, name)
            need(meta["index"] == i and meta["lo"] == lo and meta["hi"] == hi and meta["job"] == j
                 and meta["source"] == source["sha256"], "Wrong pair lineage")
            valid.append((directory, meta))
            data.append(outcome)
        first, multi, fp = (m for _, m in valid[1:])
        need(first["guard_sha256"] == multi["guard_sha256"] == rr.sha(verify.guard.__file__)
             and multi["cert_sha256"] == rr.sha(verify.cert.__file__), "Guard revision drift")
        if fp["bound_sha256"] == INITIAL_HASH:
            need(log["revision"] == rr.PIN and not np.any(data[2]["path"][:, :-1, :, 6:9] > 4096.),
                 "Missing mandatory overflow replay")
        else:
            need(fp["bound_sha256"] == rr.sha(verify.bound.__file__), "Diagnostic revision drift")
        diagnostic.add(fp["bound_sha256"])
        for key, (_, meta) in zip(("replay", "first", "multi", "flux"), valid, strict=True):
            times[key] = times.get(key, 0.)+meta["seconds"]
        chains.append((name, [m["sha256"] for _, m in valid]))
        rows.setdefault(i, []).append((lo, hi, data))
    for key in ("first", "multi", "flux"):
        names = {p.stem for p in paths[key].glob("*.json")}
        if key == "flux":
            names.update(retries)
        need(names == required, "Missing or extraneous completed parts in "+key)
    details = dict(jobs=log["jobs"], revision=log["revision"], entries=len(required),
                   cpu_seconds=times, diagnostic_versions=sorted(diagnostic),
                   replay_sha256=log["replay"], cpu_sha256=log["cpu"],
                   guard_sha256=first["guard_sha256"], cert_sha256=multi["cert_sha256"],
                   software={k: log[k] for k in ("numpy", "torch", "scipy", "python")},
                   chunks_sha256=hashlib.sha256(json.dumps(sorted(chains)).encode()).hexdigest(),
                   report_sha256=rr.sha(__file__), recovered_chunks=sorted(retries))
    merged = []
    for i, j in enumerate(log["jobs"]):
        parts = sorted(rows[i], key=lambda x: x[0])
        need([t for a, b, _ in parts for t in range(a, b)] == list(range(j["config"]["n"])),
             "Missing start or duplicate")
        start = [{k: np.concatenate([d[a][k] for _, _, d in parts])
                  for k in parts[0][-1][a]} for a in range(3)]
        merged.append(start)
    return merged, details


def one(job, arrays):
    g, c, b = arrays
    f, m, fast, y = g["path"], c["path"], b["path"], b["observed"]
    n, steps = job["config"]["n"], job["spec"]["substeps"]
    need(y.shape == (n, steps, 2) and m.shape == (n, steps, 2, len(verify.cert.NAMES))
         and f.shape == (n, 2, len(verify.guard.NAMES))
         and fast.shape == (n, steps, 2, len(verify.bound.COUNTS)), "Unexpected panel shapes")
    check_interval(f, y[:, 0])
    signs = check_interval(m, y)
    check_interval(fast, y)
    need(np.all(np.isfinite(f)) and np.all(np.isfinite(b["errors"])) and
         np.max(b["errors"]) <= rr.ATOL and np.max(b["replay_errors"]) <= rr.ATOL,
         "Corrupt validation errors")
    index = selection(steps)
    # Pad signs only. An explicit sentinel separates unused slots from abstentions.
    curve = np.full((n, 80, 2), -2, dtype=np.int8)
    curve[:, :steps] = signs
    observed = np.zeros_like(curve)
    observed[:, :steps] = np.sign(y).astype(np.int8)
    observed[:, steps:] = -2
    return dict(steps=index+1, observed=y[:, index], first=f[..., :2], multi=m[:, index, :, :2],
                diagnostic=fast[:, index, :, :2], curve=curve, observed_sign=observed,
                max_canonical_change=f[:, 0, -1], alert=b["alarm"], switch=b["switch"],
                instantaneous=b["instantaneous"], forward_error=b["errors"], replay_error=b["replay_errors"])


def counts(bounds, y):
    signs = check_interval(bounds, y)
    widths = bounds[..., 1]-bounds[..., 0]
    return dict(n=int(y.size), positive=int((signs > 0).sum()), negative=int((signs < 0).sum()),
                decided=int((signs != 0).sum()), wrong=int(((signs != 0) & (signs*y <= 0)).sum()),
                unbounded=int((~np.isfinite(widths)).sum()), median_width=float(np.median(widths)),
                p90_width=float(np.quantile(widths, .9, method="higher")))


def panels(log, packed):
    rows, paired = [], []
    jobs = log["jobs"]
    for env in ("turb", "jets"):
        def subset(sc):
            ids = [i for i, j in enumerate(jobs) if j["config"]["env"] == env
                   and j["config"]["scheme"] == sc]
            return sorted(ids, key=lambda i: jobs[i]["config"]["fit"])
        groups = [subset("low"), subset("fine")]
        for i, j in zip(*groups, strict=True):
            need(jobs[i]["inputs"] == jobs[j]["inputs"] and jobs[i]["fit"] == jobs[j]["fit"] and
                 jobs[i]["weights"] == jobs[j]["weights"], "Unmatched grids")
            np.testing.assert_array_equal(packed["switch"][i], packed["switch"][j])
        for ids in groups:
            first = jobs[ids[0]]
            steps = packed["steps"][ids[0]]
            for method, key in zip(METHODS, ("first", "multi", "diagnostic"), strict=True):
                for it in range(1 if key == "first" else len(steps)):
                    for a, scale in enumerate((1., .5)):
                        bounds = packed[key][ids, :, a] if key == "first" else packed[key][ids, :, it, a]
                        ys = packed["observed"][ids, :, it, a]
                        cert = check_interval(bounds, ys)
                        desc = counts(bounds, ys)
                        rows.append(dict(env=env, grid=first["spec"]["grid"], method=method,
                                         endpoint=LABELS[it], substep=int(steps[it]),
                                         seconds=float(steps[it]*first["spec"]["dt"]), scale=scale,
                                         **desc, by_fit="|".join(str(s) for s in (cert != 0).sum(1)),
                                         alerts=int(packed["alert"][ids].sum())))
        for a, scale in enumerate((1., .5)):
            # The same physical times, including step 1 low against step 2 fine.
            for label, l, h in (("low_step", 0, 1), ("half", 4, 4), ("end", 5, 5)):
                ys, signs = [], []
                for ids, it in zip(groups, (l, h), strict=True):
                    ys.append(packed["observed"][ids, :, it, a])
                    signs.append(check_interval(packed["multi"][ids, :, it, a], ys[-1]))
                dual = (signs[0] != 0) & (signs[1] != 0)
                paired.append(dict(env=env, endpoint=label, scale=scale, n=int(dual.size),
                                   observed_crossings=int((ys[0]*ys[1] < 0).sum()),
                                   observed_ties=int(((ys[0] == 0) | (ys[1] == 0)).sum()),
                                   both_decided=int(dual.sum()), disagreed=int((signs[0]*signs[1] < 0).sum()),
                                   low_only=int(((signs[0] != 0) & ~dual).sum()),
                                   fine_only=int(((signs[1] != 0) & ~dual).sum())))
    return rows, paired


def export(folder, paths, size, out):
    merged, details = collect(folder, paths, size)
    records = [one(job, x) for job, x in zip(details["jobs"], merged, strict=True)]
    data = {k: np.stack([x[k] for x in records]) for k in records[0]}
    rows, paired = panels(details, data)
    full = [x[1]["path"] for x in merged]
    all_steps = int(sum(x[..., 0].size for x in full))
    failure = []
    for i, x in enumerate(full):
        for j, t, a in np.argwhere(~np.isfinite(x[..., 0])):
            failure.append(dict(job=details["jobs"][i]["name"], index=int(j), step=int(t+1), scale=(1., .5)[a]))
    details.update(amplitudes=[1., .5], labels=LABELS, starts=int(data["alert"].size),
                   comparisons=all_steps, interval_misses=0, undecidable_overflow=failure,
                   max_replay_error=float(data["replay_error"].max()),
                   max_forward_error=float(data["forward_error"].max()),
                   max_canonical_change=float(data["max_canonical_change"].max()))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"counts.csv", rows)
    write_csv(out/"paired.csv", paired)
    details["counts_sha256"] = rr.sha(out/"counts.csv")
    details["paired_sha256"] = rr.sha(out/"paired.csv")
    rr.save(out, "starts", data, details)
    for row in rows:
        if row["method"] != "diagnostic" and row["endpoint"] in ("first", "end"):
            print(row["env"], row["grid"], row["method"], row["endpoint"], row["scale"],
                  row["decided"], row["by_fit"], row["wrong"], row["unbounded"])


def public(folder, released, transfer=None):
    x, log = rr.load(folder, "starts")
    need(rr.sha(folder/"counts.csv") == log["counts_sha256"] and
         rr.sha(folder/"paired.csv") == log["paired_sha256"], "Changed summary")
    expected = json.loads((released/"manifest.json").read_bytes())
    need(rr.sha(released/"starts.npz") == expected["data_sha256"], "Changed released data")
    ref = {j["job"]: (k, j) for k, j in enumerate(expected["jobs"])}
    need(len(ref) == len(log["jobs"]), "Roster mismatch")
    errors, future = [], []
    with np.load(released/"starts.npz", allow_pickle=False) as original:
        for i, row in enumerate(log["jobs"]):
            k, j = ref.pop(row["name"])
            need(j["config"] == row.get("parent_config", row["config"]) and j["inputs"] == row["inputs"]
                 and j["attempts"][-1]["records"] == row["original"]
                 and j["attempts"][-1]["summary"] == row["original_summary"], "Source drift")
            n = row["config"]["n"]
            need(np.all(original["valid"][k, :n]), "Failed start present, audit needs review")
            np.testing.assert_array_equal(original["switch"][k, :n], x["switch"][i])
            np.testing.assert_array_equal(original["direction"][k, :n], x["instantaneous"][i])
            np.testing.assert_array_equal(original["alarm"][k, :n], x["alert"][i])
            errors.append(rr.compare(x["observed"][i, :, -1], original["delta"][k, 0, :, :n].T, "period"))
            future.append(original["next_excess"][k, :, :, :n])
            expected_curve = check_interval(x["multi"][i], x["observed"][i])
            np.testing.assert_array_equal(x["curve"][i][:, x["steps"][i]-1], expected_curve)
    panels(log, x)
    if transfer:
        increments = np.stack(future)
        rows = []
        for env in ("turb", "jets"):
            for scheme in ("low", "fine"):
                idx = [i for i, j in enumerate(log["jobs"]) if j["config"]["env"] == env
                       and j["config"]["scheme"] == scheme]
                for a, scale in enumerate(log["amplitudes"]):
                    prior = x["instantaneous"][idx]
                    signed = check_interval(x["multi"][idx, :, -1, a], x["observed"][idx, :, -1, a])
                    for name, signs in (("slope", prior), ("one_period", signed)):
                        determined = signs != 0
                        bad = (signs[:, None]*increments[idx, :, a] <= 0) & determined[:, None]
                        rows.append(dict(env=env, scheme=scheme, scale=scale, rule=name, n=signs.size,
                                         decided=int(determined.sum()),
                                         common=int(((prior != 0) & (signed != 0)).sum()),
                                         **{f"mistakes_{h}": int(bad[:, t].sum())
                                            for t, h in enumerate(expected["steps"])}))
        write_csv(transfer, rows)
    print("matched", log["starts"], "pair-periods,", log["comparisons"],
          "substep comparisons, worst original contrast error", max(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--public", type=Path)
    p.add_argument("--size", type=int, default=4)
    p.add_argument("--transfer", type=Path, help="Optional check on released future increments only")
    for k in ("first", "multi", "flux", "retry"):
        p.add_argument("--"+k, type=Path)
    args = p.parse_args()
    if args.public:
        public(args.folder, args.public, args.transfer)
    else:
        paths = {k: getattr(args, k) or args.folder/k for k in ("first", "multi", "flux")}
        if args.retry:
            paths["retry"] = args.retry
        export(args.folder, paths, args.size, args.out)


if __name__ == "__main__":
    main()
