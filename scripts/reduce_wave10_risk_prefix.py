"""Paired development checks of the frozen mixed-condition prefix models.

Run from the repository root. Neither the archive root nor the approved rosters
are command-line options. No results are read before the exit checks pass.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import re
import shlex

import numpy as np
import torch

from pde_wm import wave10_risk_phase as phase
from pde_wm import wave10_risk_prefix as prefix
from pde_wm import wave10_risk_summary as summary
from pde_wm.wave10.common import sha
from pde_wm.wave10_risk_io import ROOT, digest, entries, read, records


SOURCE = {"lofo": ("v2b", "factors"), "phase": ("v5", "phase"),
          "transportfit": ("v5", "transportfit")}
INPUTS = ("y", "executed", "cost", "zero", "initial_free", "proposed",
          "bad", "accepted", "physical", "latent", "reference")
ENDPOINTS = (("reversal20", "brier"), ("reversal50", "brier"),
             ("loss20", "mae"), ("loss50", "mae"))
RESAMPLES = 20000
SEED = 991371
PRIMARY = prefix.METHODS.index(prefix.PRIMARY)
UNPROJECTED = prefix.METHODS.index("increments")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _released(group):
    """Read only exit receipts until every requested group has finished."""
    chosen = ("lofo",) if group == "lofo" else ("lofo", group)
    status = {}
    for key in chosen:
        version, name = SOURCE[key]
        path = ROOT/"logs"/f"{version}_{name}.exit"
        need(path.is_file(), f"Pending development roster {name}")
        fields = path.read_text(encoding="utf8").split()
        need(fields and fields[0] == "0", f"Unsuccessful development roster {name}")
        status[key] = path
    release = {}
    for key, marker in status.items():
        version, name = SOURCE[key]
        args = shlex.split(marker.with_suffix(".args").read_text(encoding="utf8"))
        need(args and re.fullmatch("[0-9a-f]{40}", args[0]), "Missing source revision")
        for flag, value in (("--version", version), ("--group", name)):
            need(args.count(flag) == 1 and args[args.index(flag)+1:][:1] == [value],
                 "Wrong launch receipt "+name)
        if key == "lofo":
            need(args[0] == summary.TRAIN_REVISION, "Wrong factors revision")
        release[key] = dict(version=version, group=name, revision=args[0],
                            exit_sha256=sha(marker), plan_sha256=sha(ROOT/version/name/"plan.json"))
    return release


def _jobs(source):
    name = source["group"]
    jobs = entries(ROOT/source["version"]/name, source["revision"])
    expected = prefix.config(name) if name == "factors" else phase.config(name)
    need(digest([c for c, _, _ in jobs]) == digest(expected), "Incomplete or reordered "+name)
    return jobs


def _read_jobs(jobs):
    data, proof, inputs = [], [], []
    for job in jobs:
        c, path, _ = job
        y = records(path)
        meta = read(path/"summary.json")
        src = meta["source"]
        identity = summary.fingerprint(job)
        checked = summary.panel.audit(y, c)
        need(all(meta[key] == value for key, value in checked.items()), "Changed panel summary")
        need(src["input_id"] == digest(src["inputs"]) and src["seed"] == c["noise"],
             "Source draw mismatch")
        need(tuple(meta["fit"]) == prefix._observer(c), "Unexpected observer")
        for key in ("starts", "projected"):
            need(len(src[key]) == len(set(src[key])) == c["n"], "Repeated start within a panel")
        identity.update(metrics=checked, starts=digest(src["starts"]), projected=digest(src["projected"]))
        proof.append(identity)
        inputs.append(dict(starts=frozenset(src["starts"]), projected=frozenset(src["projected"]),
                           noise=src["inputs"]["noise"]))
        data.append((c, {key: y[key] for key in INPUTS}))
        del y
    return data, proof, inputs


def _identity(p):
    return (p["inputs"], p["starts"], p["projected"], tuple(p["fit"]), p["weights"]["contrast"],
            p["hashes"]["noise"])


def _blocks(proof):
    by_fit = {}
    for i, item in enumerate(proof):
        c = item["config"]
        key = c["env"], c["fit"]
        block = by_fit.setdefault(key, [])
        if block:
            need(_identity(item) == _identity(proof[block[0]]), "Unmatched conditions within observer")
        block.append(i)
    return by_fit


def _split(train, held, group):
    """For phase the old starts and observer travel together into the held fold."""
    _, training, tx = train
    _, scoring, sx = held
    fits = _blocks(training)
    splits = []
    for (env, j), ids in _blocks(scoring).items():
        full = group == "transportfit"
        if not full:
            need(_identity(training[fits[env, j][0]]) == _identity(scoring[ids[0]]),
                 "Held observer does not match the original paired starts")
        used = [i for i, item in enumerate(training)
                if item["config"]["env"] == env and (full or item["config"]["fit"] != j)]
        need(len(used) == (3 if full else 2)*len(prefix.PANELS), "Incomplete training split")
        test = sx[ids[0]]
        for i in used:
            need(all(not tx[i][k].intersection(test[k]) for k in ("starts", "projected"))
                 and tx[i]["noise"] != test["noise"]
                 and training[i]["weights"]["contrast"] != scoring[ids[0]]["weights"]["contrast"],
                 "Overlapping training and evaluation draws or fitted weights")
        splits.append(dict(env=env, fit=scoring[ids[0]]["fit"], training=used, testing=ids))
    return splits


def _weight_id(group):
    """Fingerprint the fitted heads in order. No training arrays or weights are exported."""
    h = hashlib.sha256()
    for (i, j), head in sorted(group.heads.items()):
        for k, value in sorted(head.state_dict().items()):
            a = np.asarray(value)
            h.update(str((i, j, k, a.shape, a.dtype.str)).encode("ascii"))
            h.update(a.tobytes())
    return h.hexdigest()


def _evaluate(training, held, splits):
    output = [None]*len(held)
    for fold in splits:
        model = prefix.fit([training[i] for i in fold["training"]])
        fold["weight_sha256"] = _weight_id(model[fold["env"]])
        for i in fold["testing"]:
            need(output[i] is None, "Duplicate evaluation")
            output[i] = prefix.evaluate(model, *held[i])
        print(fold["env"], fold["fit"], len(fold["testing"]), "panels", flush=True)
    need(all(v is not None for v in output), "Missing evaluation")
    return summary.combine(output)


def _losses(arrays):
    """Axes are job, endpoint, method, assigned start. Scores are lower-is-better."""
    rows = []
    for target, score in ENDPOINTS:
        k = prefix.TASKS.index(target)
        if score == "brier":
            loss = (arrays["prob"][:, k]-arrays["event"][:, k, None])**2
        else:
            loss = abs(arrays["pred"][:, k]-arrays["loss"][:, k, None])
        np.testing.assert_allclose(loss.mean(-1), arrays["metrics"][:, k, :, prefix.METRICS.index(score)],
                                   atol=1.e-12, rtol=1.e-12, equal_nan=True)
        rows.append(loss)
    return np.stack(rows, axis=1)


def _delta(score, method=PRIMARY):
    return score-score[..., method:method+1]


def _relative(score, method=PRIMARY):
    return np.divide(100*_delta(score, method), score, out=np.full_like(score, np.nan), where=score > 0.)


def _interval(values):
    return np.quantile(values, (.025, .975), axis=0, method="linear").transpose(1, 2, 0)


def _summarize(paired, seed, repeats):
    """paired[fit,start,endpoint,method] has already averaged the matched conditions.

    Draw identical indices across methods and both deadlines. Resample starts
    within each fixed held observer. The whole-observer bootstrap is a separate
    sensitivity summary because the fitted training sets overlap.
    """
    blocks, n, tasks, methods = paired.shape
    rng = np.random.default_rng(seed)
    by_block = paired.mean(1)
    mean = by_block.mean(0)
    draws = np.empty((repeats, tasks, methods))
    # A multinomial draw is equivalent to resampling n paired start indices.
    # Multiplication keeps NaN in every resample of an incomplete score.
    for start in range(0, repeats, 512):
        stop = min(start+512, repeats)
        weight = rng.multinomial(n, np.full(n, 1./n), size=(stop-start, blocks))
        draws[start:stop] = (weight.reshape(stop-start, -1) @ paired.reshape(blocks*n, -1)
                             ).reshape(-1, tasks, methods)/(blocks*n)
    report = dict(score=mean, delta=_delta(mean), improvement_pct=_relative(mean),
                  fold_score=by_block, fold_delta=_delta(by_block),
                  conditional_delta95=_interval(_delta(draws)), whole_fold_delta95=None,
                  increments_delta=_delta(mean, UNPROJECTED),
                  increments_improvement_pct=_relative(mean, UNPROJECTED),
                  increments_delta95=_interval(_delta(draws, UNPROJECTED)))
    if blocks > 1:
        idx = rng.integers(blocks, size=(repeats, blocks))
        report["whole_fold_delta95"] = _interval(_delta(by_block[idx].mean(1)))
    return report


def _json(x):
    if isinstance(x, dict):
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_json(q) for q in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def _diagnostics(arrays, ix):
    """Post-score decomposition within each held observer and condition.

    Total Brier equals squared mean residual plus centered residual variance.
    The observed group frequency is used here only for a diagnostic.
    """
    tasks = [prefix.TASKS.index("reversal"+str(t)) for t in prefix.DATES]
    p = arrays["prob"][ix][:, :, tasks]  # fit, variant, date, method, start
    y = arrays["event"][ix][:, :, tasks, None, :]
    resid = p-y
    shift = resid.mean(-1, keepdims=True)
    between = np.square(shift).mean((0, 1, 4))
    within = np.square(resid-shift).mean((0, 1, 4))
    np.testing.assert_allclose(between+within, (resid**2).mean((0, 1, 4)), atol=1.e-12, equal_nan=True)
    return dict(rate_error_squared=between, centered_brier=within,
                event_variance=y.var(-1).mean((0, 1))[:, 0],
                variant_rate=y.mean((0, 4))[..., 0], variant_forecast=p.mean((0, 4)),
                variant_features=arrays["features"][ix].mean((0, 3)))


def analyze(arrays, jobs, *, repeats=RESAMPLES):
    scores = _losses(arrays)
    result = {}
    for k, env in enumerate(("turb", "jets")):
        rows = {}
        for i, item in enumerate(jobs):
            c = item["config"]
            if c["env"] == env:
                variants = rows.setdefault(tuple(item["fit"]), {})
                need(c["variant"] not in variants, "Repeated condition")
                variants[c["variant"]] = i
        names = list(next(iter(rows.values())))
        need(all(set(v) == set(names) for v in rows.values()), "Unequal condition support")
        ix = np.array([[v[name] for name in names] for v in rows.values()])
        data = scores[ix]  # fit, condition, endpoint, method, start
        paired = data.mean(1).transpose(0, 3, 1, 2)
        result[env] = dict(fits=list(rows), variants=names, seed=SEED+k,
                           variant_score=data.mean((0, 4)), diagnostics=_diagnostics(arrays, ix),
                           **_summarize(paired, SEED+k, repeats))
    return _json(result)


def main(group, out):
    need(__debug__, "Receipt verification requires assertions")
    need(group in SOURCE, "Unknown development group")
    if Path(out).exists():
        raise FileExistsError(out)
    release = _released(group)
    # Verify entire rosters, attempt chains and content digests before scoring.
    jobs = {key: _jobs(source) for key, source in release.items()}
    train = _read_jobs(jobs["lofo"])
    held = train if group == "lofo" else _read_jobs(jobs[group])
    splits = _split(train, held, group)
    scores = _evaluate(train[0], held[0], splits)
    analysis = analyze(scores, held[1])
    schema = dict(tasks=prefix.TASKS, methods=prefix.METHODS, primary=prefix.PRIMARY,
                  privileged=prefix.PRIVILEGED, features=prefix.FEATURES, heads=prefix.HEADS,
                  metrics=prefix.METRICS, calibration=prefix.CALIBRATION, penalty=prefix.ALPHA)
    manifest = dict(label=group, development=True, release=release, splits=splits, jobs=held[1],
                    training="jobs" if held is train else train[1], prefix=schema, dates=prefix.DATES,
                    code=dict(reducer=sha(Path(__file__)), prefix=sha(Path(prefix.__file__))),
                    endpoints=ENDPOINTS, resamples=RESAMPLES, analysis=analysis,
                    direction="baseline minus projected, positive favors projected",
                    interval="conditional paired starts within fixed folds, whole-fold sensitivity separate")
    summary.seal(out, scores, manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = main(args.group, args.out)
    for task, values in result["analysis"].items():
        print(task, "H50 Brier", values["score"][1], "H50 MAE", values["score"][3], flush=True)
