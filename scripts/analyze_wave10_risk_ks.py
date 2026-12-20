"""Development-only cross-fit KS forecasts. Read only complete, released panels."""
from __future__ import annotations
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pde_wm import wave10_risk_io as io, wave10_risk_ks as ks, wave10_risk_predict as risk
from pde_wm.wave10 import common as cm


def _trace(batch, arm):
    return {k.split(".", 1)[1]: v for k, v in batch.items()
            if k.startswith(arm+".") and not k.endswith(".sample")}


def _cat(blocks):
    ks.require(len(blocks) > 0 and all(b.keys() == blocks[0].keys() for b in blocks),
               "Incompatible shards")
    return {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}


def collect(root, phase):
    """Check both complete rosters and receipt chains before opening any outcomes."""
    ks.require(__debug__, "Run with receipt checks enabled")
    receipts = io.entries(root/("ks"+phase)) + io.entries(root/("cg"+phase))
    expected = ks.config("ks"+phase)
    ks.require(sorted(cm.ident(c) for c, _, _ in receipts) == sorted(cm.ident(c) for c in expected),
               "Incomplete or modified KS assignment")
    shards = defaultdict(list)
    archives, weights, streams, seen, collisions = [], {}, {}, {}, []
    for c, dest, attempts in receipts:
        env, fit, role = c["env"], c["fit"], c["role"]
        key = (env, fit, role)
        meta = io.read(dest/"summary.json")
        saved = io.records(dest)
        ks.require(meta["config_id"] == cm.ident(c) and
                   meta["output"] == cm.ident(cm.hashes(saved)), "Record digest mismatch")
        ks.require(all(torch.is_tensor(x) and x.device.type == "cpu" for x in saved.values()),
                   "Expected CPU tensors")
        idx = list(range(c["offset"], c["offset"]+c["n"]))
        ks.require(saved["start_index"].tolist() == idx and
                   all(meta["inputs"][k] == cm.tensor_id(saved[k]) for k in ("initial", "noise")),
                   "Input assignment changed")
        for arm in ks.ARMS:
            row = _trace(saved, arm)
            ks.check(row, c["periods"] if arm != "zero" else [], env == "cg_ks",
                     arm.endswith("_checked"))
            ks.require(row["cost"].shape == (c["n"], c["horizon"]), "Incomplete trajectory")
            ks.require(torch.equal(row["sensor"][:, 0], saved["zero.sensor"][:, 0]),
                       "Unpaired first measurement")
        hashes = ks.fingerprints(saved["initial"])
        ks.require(meta["history"]["fields"] == hashes and
                   weights.setdefault((env, fit), meta["weights"]) == meta["weights"],
                   "Inconsistent initial hashes or controller weights")
        hashes["noise"] = [cm.tensor_id(row) for row in saved["noise"]]
        if env == "cg_ks":
            ids = saved["reset_seeds"]
            ks.require(torch.equal(ids, c["initial"]*10000+8000+saved["start_index"])
                       and meta["inputs"]["reset_seeds"] == cm.tensor_id(ids),
                       "Native reset stream changed")
            hashes["reset"] = ids.tolist()
        for kind, entries in hashes.items():
            for start, value in zip(idx, entries, strict=True):
                who = [env, fit, role, start]
                old = seen.setdefault((env, kind, value), who)
                if old != who:
                    collisions.append(dict(kind=kind, env=env, first=old, other=who))
        for name, value in meta["history"]["overlaps"].items():
            collisions.append(dict(kind="parent", env=env, fit=fit, role=role,
                                   offset=c["offset"], split=name, rows=value))
        for name in ("initial", "noise"):
            ks.require(streams.setdefault((env, name, c[name]), key) == key,
                       "Reused random stream in distinct folds")
        archives.append(dict(job=dest.parent.name, attempts=len(attempts), role=role,
                             env=env, fit=fit, offset=c["offset"], record=meta["output"],
                             source=meta["code"], weights=meta["weights"], solver=meta["solver"],
                             seconds={arm: meta["arms"][arm]["seconds"] for arm in ks.ARMS}))
        shards[key].append((c, saved))
    out = {}
    for key, pieces in sorted(shards.items()):
        pieces.sort(key=lambda p: p[0]["offset"])
        c = pieces[0][0]
        ks.require([i for _, b in pieces for i in b["start_index"].tolist()] ==
                   list(range(c["total"])), "Shard coverage mismatch")
        arms = {a: _cat([_trace(b, a) for _, b in pieces]) for a in ks.ARMS}
        out[key] = (c["horizon"], c["periods"], arms)
    return out, archives, collisions


def features(trace, zero, t, pulse):
    """Only observed sensors, already executed controls and, for a pulse, the candidate.

    Two extra benchmarks use privileged simulation. Neither is joined to the
    sensor features. The caller supplies a one-based time and fixed task.
    """
    ks.require(1 <= t <= trace["sensor"].shape[1], "Bad feature cutoff")
    y = trace["sensor"][:, :t].double()
    u = trace["action"][:, :t-int(pulse)].double()
    if pulse:
        u = torch.cat((u, trace["proposal"][:, t-1:t].double()), 1)

    def summary(a):
        return [a[:, 0], a[:, -1], a.mean(1), a.square().mean(1).sqrt()]

    history = torch.cat(summary(y)+summary(u), 1)
    loc = trace["pre" if pulse else "post"][:, t-1]
    out = dict(constant=torch.ones_like(loc), sensor_norm=y[:, -1].norm(dim=1),
               sensor_history=history, privileged_state=loc.sqrt())
    if pulse:
        out["privileged_window"] = -trace["local"][:, t-1]
    else:
        out["privileged_accumulated"] = (trace["cost"][:, :t]-zero["cost"][:, :t]).sum(1)
    return {k: value.reshape(len(y), -1).numpy() for k, value in out.items()}


def task(block, arm, kind, t):
    horizon, dates, arms = block
    trace, zero = arms[arm], arms["zero"]
    if kind == "pulse":
        ks.require(t in dates, "No continuation at this time")
        d = trace["D"][:, dates.index(t)]
        event = (d > 0).double()
    elif kind == "prefix":
        ks.require(t < horizon, "An endpoint is not a forecast")
        cost, base = trace["cost"].sum(1), zero["cost"].sum(1)
        d = (cost-base).masked_fill(~torch.isfinite(base) | (base <= 0), torch.nan)
        event = d > 0
        if arm.endswith("_checked"):
            # Complete-trajectory eligibility enters the label only.
            eligible = ((~trace["take"]) | (trace["local"] > 0)).all(1) & trace["take"].any(1)
            event &= eligible
        event = event.double()
    else:
        raise ValueError("Unknown prediction target")
    event = event.masked_fill(~torch.isfinite(d), torch.nan)
    return features(trace, zero, t, kind == "pulse"), d.numpy(), event.numpy()


def forecasts(training, evaluation, *, eligible=True):
    """Predictions from disjoint training fits. Invalid rows disable a full comparison."""
    x, loss, event = evaluation
    train_y = np.concatenate([z[1] for z in training])
    train_event = np.concatenate([z[2] for z in training])
    records, predictions = {}, {}
    for name, test_x in x.items():
        train_x = np.concatenate([z[0][name] for z in training])
        allowed = eligible and all(np.isfinite(a).all() for a in (train_y, train_event, train_x))
        score = np.full_like(loss, np.nan)
        prob = score.copy()
        weights = None
        if allowed and np.isfinite(test_x).all():
            model = risk.fit_prefix(train_x, train_y, train_event, alpha=.1, components=8)
            score, prob = model.predict(test_x)
            weights = cm.ident({k: cm.tensor_id(torch.as_tensor(v.copy()))
                                for k, v in model.state_dict().items() if v.size})
        measures = risk.metrics(loss, score, event, prob)
        records[name] = dict(**measures, eligible=bool(allowed), weights=weights, train_n=len(train_y))
        predictions[name] = (score, prob)
        if name in ("privileged_window", "privileged_accumulated"):
            direct = test_x[:, 0] if eligible else np.full_like(loss, np.nan)
            records[name+"_unscaled"] = risk.metrics(loss, direct, event)
            predictions[name+"_unscaled"] = (direct, None)
    return records, predictions


def values(series):
    return [float(x) if np.isfinite(x) else None for x in np.asarray(series)]


def _paired(raw, checked, zero, h):
    base = zero["cost"][:, :h].sum(1)
    a, b = (z["cost"][:, :h].sum(1) for z in (raw, checked))
    change = 100*(a-b)/base
    valid = torch.isfinite(change) & torch.isfinite(base) & (base > 0)
    return dict(changed_gain_pp=float(change.mean()) if valid.all() else None,
                improved=int((valid & (change > 0)).sum()),
                worse=int((valid & (change < 0)).sum()),
                invalid=int((~valid).sum()), paired=values(change.masked_fill(~valid, torch.nan)))


def pulse_summary(trace, dates):
    result = {}
    for i, t in enumerate(dates):
        s, d = trace["S"][:, i], trace["D"][:, i]
        valid = trace["branch_failure"][:, i] < 0
        accepted = trace["take"][:, t-1]
        values_by_label = {k: values(trace[k][:, i]) for k in ("S", "T", "D", "A", "Q")}
        result[str(t)] = dict(starts=len(s), invalid=int((~valid).sum()),
                              alarm=int(trace["branch_alarm"][:, i].sum()),
                              losses=int((valid & (d > 0)).sum()),
                              local_reversals=int((valid & (d > 0) & (s > 0)).sum()),
                              taken=int(accepted.sum()),
                              taken_losses=int((valid & accepted & (d > 0)).sum()),
                              labels=values_by_label)
    return result


def analyze(blocks, archives, collisions, phase):
    fits, scores, records = [], [], []
    role = "dev" if phase == "dev" else "trial"
    for (env, fit, split), block in blocks.items():
        if split != role:
            continue
        h, dates, arms = block
        ends = [t for t in ks.ENDS if t <= h]
        paired = {name: {str(t): _paired(arms[name+"_raw"], arms[name+"_checked"], arms["zero"], t)
                         for t in ends} for name in ks.PROPOSALS}
        summary = {}
        for arm, trace in arms.items():
            summary[arm] = dict(
                endpoints={str(t): ks.endpoint(trace, arms["zero"], arm.endswith("_checked"), t)
                           for t in ends},
                pulse=pulse_summary(trace, dates) if arm != "zero" else None,
                first={k: trace[k].tolist() for k in ("first_bad", "first_physical", "first_latent")})
        fits.append(dict(env=env, fit=fit, horizon=h, role=role, arms=summary, checked_vs_raw=paired))
        if phase != "dev":
            continue
        train_fits = [other for other in range(3) if fit != other]
        eligible = not any(x["env"] == env for x in collisions)
        for arm in ks.ARMS[1:]:
            for kind, times in (("pulse", dates), ("prefix", (20, 50))):
                for t in times:
                    evaluation = task(block, arm, kind, t)
                    train = [task(blocks[env, other, "train"], arm, kind, t) for other in train_fits]
                    metrics, predictions = forecasts(train, evaluation, eligible=eligible)
                    key = dict(env=env, fit=fit, arm=arm, kind=kind, t=t, horizon=h, train=train_fits)
                    scores.append(dict(**key, methods=metrics))
                    records.append(dict(**key, truth=values(evaluation[1]), event=values(evaluation[2]),
                                        predictions={name: dict(loss=values(y),
                                                      probability=None if p is None else values(p))
                                                     for name, (y, p) in predictions.items()}))
    total = dict(phase=phase, development_only=True, reader=cm.sha(Path(__file__)),
                 collisions=collisions, jobs=archives, by_fit=fits, forecasts=scores)
    return total, records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=io.ROOT/"v3")
    cli.add_argument("--phase", choices=("trial", "dev"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result, predictions = analyze(*collect(args.root, args.phase), args.phase)
    payload = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)+"\n"
    scores = json.dumps(predictions, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n"
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out/"summary.json").write_text(payload, encoding="utf-8")
    (args.out/"forecast.json.gz").write_bytes(gzip.compress(scores.encode("utf-8"), mtime=0))
    print("evaluated fits", len(result["by_fit"]), "forecasts", len(predictions),
          "overlap flags", len(result["collisions"]))


if __name__ == "__main__":
    main()
