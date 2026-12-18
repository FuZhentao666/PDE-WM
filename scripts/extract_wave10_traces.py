#!/usr/bin/env python3
"""Reduce raw BW1000 traces to time-aligned, small trajectory diagnostics."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pde_wm.wave10.bank import case
from pde_wm.wave10.common import ROOT, load, tensor_id
from pde_wm.wave10.recipes import recipe
from pde_wm.wave10.telemetry import MODULES


def clean(v):
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.float64, np.float32, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    return v


def job(spec):
    path = ROOT/"jobs"/spec["experiment_id"]/"status.json"
    record = json.loads(path.read_text())
    if record["status"] != "complete" or record["configuration"] != spec:
        raise ValueError(f"Missing or mismatched {path}")
    payload = load(Path(record["artifact_path"])/"trace.pt")
    metrics = record["metrics"]
    if payload["pair_id"] != metrics["pair_id"] or tensor_id(payload["trace"]["action"]) != metrics["action_sha256"]:
        raise ValueError("Stored trace disagrees with evaluated actions")
    return metrics, {k: v.numpy() for k, v in payload["trace"].items()}


def first(bad, valid):
    ok = bad & valid
    return np.where(ok.any(1), 1+ok.argmax(1), -1)


def running_length(active):
    # Longest run of consecutive time steps with at least half the channels saturated.
    t = np.arange(active.shape[1])+1
    last = np.maximum.accumulate(np.where(active, 0, t), axis=1)
    return (t-last).max(1)


def per_trajectory(t, m):
    h = t["field"].shape[1]
    idx = np.arange(h)[None, :]
    end = np.asarray(m["first_nonfinite"])
    stop = np.where(end < 0, h, end-1)
    valid = idx < stop[:, None]
    means = {}
    for name in ("courant", "gain", "posterior_norm", "prior_norm", "rel_l2", "control_error", "gradient_first",
                 "innovation", "nis", "dH_prop", "dH_assim", "correction", "covariance", "action_change",
                 "action_norm", "saturation", "planning_ms", "realized_one", "predicted_one", "kinetic"):
        if name not in t:
            continue
        x = t[name].astype(np.float64)
        means[name] = np.where(valid, x, 0.).sum(1) / np.maximum(1, stop)
    extreme = {}
    for name in ("peak", "courant", "action_norm", "gradient_first", "posterior_norm", "state_energy"):
        if name not in t:
            continue
        extreme[name] = np.where(valid, t[name], -np.inf).max(1)
    result = dict(finite_steps_before_event=stop, prefix_mean=means, prefix_max=extreme,
                  first_courant_above_one=first(t["courant"]>1., np.ones_like(valid)),
                  saturation_streak=running_length((t["saturation"] >= .5) & valid))
    if "spectrum" in t:
        power = t["spectrum"][:, -100:].astype(np.float64)
        # Only meaningful if all of the last 100 states are finite. Retain missing rows.
        valid_late = (stop == h)[:, None]
        relative = power/np.maximum(power.sum(-1, keepdims=True), 1e-30)
        result["late_k0_k1"] = np.where(valid_late, relative[:, :, :2].mean(1), np.nan)
    if "dH_assim" in t:
        # Compare the decomposition at the same timestamp, excluding the first observation.
        d = t["dH_prop"][:, 1:].astype(float)+t["dH_assim"][:, 1:]
        total = np.diff(.5*np.square(t["posterior"].astype(float)).sum(-1), axis=1)
        residual = abs(total-d)/(1.+abs(total)+np.square(t["posterior_norm"][:, 1:].astype(float)))
        result["energy_identity_max_scaled_error"] = np.where(valid[:, 1:], residual, 0.).max(1)
        result["assim_positive_fraction"] = ((t["dH_assim"] > 0) & valid).sum(1)/np.maximum(stop, 1)
    result["first"] = []
    for i, end_i in enumerate(end):
        if end_i < 0:
            result["first"].append(None)
            continue
        j = end_i-1
        item = dict(step=int(end_i), module=MODULES[t["module"][i, j]],
                    finite_action=bool(np.isfinite(t["action"][i, j]).all()),
                    pre_action={k:t[k][i, j] for k in ("courant", "state_energy", "peak", "action_norm",
                                                        "gradient_first", "mpc_issue_iter", "posterior_norm",
                                                        "dH_assim", "prior_norm", "predicted_one") if k in t},
                    post_cost=t["cost"][i, j])
        result["first"].append(item)
    return result


def exemplar(t, m, zero):
    # The row is fixed before looking at success, failure, or trajectory extremity.
    keys = ("action", "action_norm", "action_change", "saturation", "cost", "field", "effort",
            "state_energy", "kinetic", "peak", "courant", "gradient_first", "predicted", "predicted_one",
            "forecast_l2", "rel_l2", "innovation", "posterior_norm", "prior_norm", "gain", "nis",
            "dH_prop", "dH_assim", "covariance", "control_error", "module")
    row = {key:t[key][0] for key in keys if key in t}
    row.update(trajectory=0, zero=zero[0], spectrum=t["spectrum"][0, ::5],
               spectrum_steps=np.arange(0, len(row["field"]), 5), first_event=m["first_nonfinite"][0])
    return row


def replays():
    table = []
    for spec in recipe("replay"):
        m, t = job(spec)
        p = np.array(m["valid_action_prefix"])
        valid = np.arange(spec["horizon"])[None] < p[:, None]
        if spec["refine"] == 1 and spec["scale"] == 1. and not m["replay_bitwise_including_nan"]:
            raise ValueError("Replay differs under original solver")
        ix = np.arange(len(p)), np.maximum(0, p-1)
        zero = case(spec["env"], 42, spec["schedule"], "e4", spec["refine"])["zero"].numpy()
        table.append(dict(id=spec["experiment_id"], source=spec["source"], scale=spec["scale"],
                          refine=spec["refine"], valid=p, nonfinite=first((t["module"] != 0), valid),
                          physical=first(t["physical_flag"], valid), field_end=t["field"][ix],
                          prefix_cost=t["cumulative"][ix], zero_prefix_cost=zero.cumsum(1)[ix],
                          max_courant_before_input=np.where(valid,t["courant"],0.).max(1),
                          matched=bool(m.get("replay_bitwise_including_nan", False))))
    return table


def run(skip_replay):
    out = dict(protocol="aligned-traces-v1", original={}, interventions={}, checks=[], examples={})
    for phase in ("e4_check", "isolate"):
        for spec in recipe(phase):
            eid = spec["experiment_id"]
            env, schedule = spec["env"], spec["schedule"]
            m, t = job(spec)
            zero = case(env, 42, schedule, "e4", spec.get("refine", 1))["zero"].numpy()
            for h in (20, 50, 100, 200, 500):
                j = t["cumulative"][:, h-1]
                ref = zero.cumsum(1)[:, h-1]
                gain = np.where(np.isfinite(j) & np.isfinite(ref) & (ref>0), (ref-j)/ref*100, np.nan)
                assert np.array_equal(gain, np.asarray(m["by_horizon"][str(h)]["gain"],float), equal_nan=True)
            spec_energy = t["spectrum"].astype(float).sum(-1)
            energy_error = abs(spec_energy - t["state_energy"])/(1+t["state_energy"])
            keep = np.arange(500)[None,:] < np.where(np.asarray(m["first_nonfinite"]) < 0, 500,
                                                    np.asarray(m["first_nonfinite"])-1)[:,None]
            balanced = np.where(keep, energy_error, 0.)
            state_match = ((t["field"][:, :-1] == t["state_energy"][:, 1:]) |
                           (np.isnan(t["field"][:, :-1]) & np.isnan(t["state_energy"][:, 1:])))
            if not state_match.all():
                raise ValueError("State timestamps differ")
            valid = per_trajectory(t, m)
            record = dict(config=spec, pair_id=m["pair_id"], per_trajectory=valid,
                          max_spectral_identity_error=float(balanced.max()), module_counts=m["module_counts"],
                          max_energy_change_error=max(valid.get("energy_identity_max_scaled_error", [0.])))
            out["original" if phase=="e4_check" else "interventions"][eid] = record
            if spec["seed"] == 42 and (phase == "e4_check" or spec.get("scale") == .25 or
                                        spec.get("refine") == 4 or spec["mode"] == "projection"):
                out["examples"][eid] = exemplar(t, m, zero)
            if phase=="e4_check":
                from pde_wm.wave10.common import ENVS, METHODS
                name = f"e4_{ENVS[env]}_{schedule}_{METHODS[spec['method']]}_{spec['seed']}"
                origin = json.loads((ROOT/"e4"/name/"e4_long_summary.json").read_text())["records"][0]
                for h in ("20", "100", "500"):
                    q = np.asarray(origin["gains_by_step"][h]["per_traj_gain_pct"], float)
                    r = np.asarray(m["by_horizon"][h]["gain"], float)
                    valid = np.isfinite(q)
                    if not np.array_equal(valid, np.isfinite(r)) or not np.array_equal(q[valid], r[valid]):
                        raise ValueError(f"Unexplained numerical mismatch in {eid} at H{h}")
                    out["checks"].append(dict(id=eid, h=h, finite_match=int(valid.sum()),
                                              nan_pair=int(np.isnan(q).sum()), inf_to_null=int(np.isinf(q).sum())))
            print(phase, eid, flush=True)
    if not skip_replay:
        out["replay"] = replays()
    return clean(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT/"aligned.json.gz")
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = run(args.skip_replay)
    with args.out.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(result, allow_nan=False, separators=(",", ":")).encode())
    print(args.out, args.out.stat().st_size)
