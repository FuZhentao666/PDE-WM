"""Audit every fit, gain and pair. Independent blocks, with no path-level resampling."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_wave10_cg_blocks import records, require, ex, DEST
from scripts.summarize_wave10_external import _prefix_audit
from scripts.summarize_wave10_external_confirm import _audit_fit
from pde_wm.wave10 import replication as rep
from pde_wm.wave10.common import ident
from pde_wm.wave10.study import write_csv, write_gz
from pde_wm.wave10_batch_stats import aggregate, complete_mean, path_metrics, paired_metrics, BOOTSTRAP, DEFAULT_SEED

WHOLE = 155
PAIRS = ex.COMPARISONS
EXPECTED = tuple(d for d, _ in ex.BLOCKS)
HEAD = ("env", "objective", "horizon")


def fit(task, result, source):
    if task["stage"] != "fir":
        return _audit_fit(task, result, source)
    m = result["training"]
    require(m["state_id"] and m["anchor_id"] == source["anchor_id"] and m["seed"] == 42
            and m["stream_id"] == ident(source["train"]) and result["map_id"] == source["map_id"]
            and m["rows"] == 3360 and m["invalid_rows"] == 0 and m["deterministic"]
            and m["taps"] == 8 and m["ridge"] == .001 and m["action_scale"] == 3.
            and m["noise_std"] == .5 and not m["no_action"]
            and all(m[k] == task[k] for k in ("env", "ds", "coverage", "sensors", "objective", "device")),
            "Unmatched fixed task readout")
    return m["state_id"]


def validate_model(t, data, info, fits, designs):
    arm = t["arm"]
    classic = arm == "dmdc16"
    aid = ident(info["classical"]) if classic else info["anchor_id"]
    require(data["anchor_id"] == aid and data["audit"] == info["audit"] and data["action_sha256"]
            and data["evaluation_seed"] == info["evaluation_seed"] and data["dataset_sha256"] == info["dataset_sha256"]
            and data["pair_id"] == ident(info["pairing"]) and data["pairing"] == info["pairing"]
            and data["sensor_id"] == ident(info["sensor"]) and data["sensor"] == info["sensor"]
            and data["initial_ids"] == info["initial_ids"]["test"]
            and data["reset_seeds"] == ex.cg._seeds(t["env"], t["ds"], "test", ex.N)[0].tolist()
            and data["sensors"] == info["audit"]["sensors"] == list(range(0, 250, 25))
            and data["native_limit"] == info["audit"]["steps"] and data["noise_std"] == .5,
            "Test condition mismatch")
    if arm.startswith("half."):
        name = t["objective"]
        observer = t["method"] == "observer"
        stage = "fir" if name == "fir" else "observer"
        fid = fits[stage, name, t["seed"]] if observer else None
        did = None if observer else fits["train", "linear", 42]
        require(data["observer_id"] == fid and data["dynamics_id"] == did and data["map_id"] == info["map_id"]
                and data["stream_id"] == ident(info["train"])
                and data["output_space"] == ("p" if name in ("direct", "fir") else "z"),
                "Wrong matched-policy fit")
    else:
        model = aid if classic else fits["train", t["method"], t["seed"]]
        dim = 16 if classic else 32
        require(data["state_id"] == model and data["latent_dim"] == dim
                and data["planner"] == ("affine_lqr_clipped" if classic else "projected_adam")
                and designs.setdefault(dim, data["measurement_id"]) == data["measurement_id"],
                "Different checkpoint, rank, planner or measurement model")


def validate_path(t, data, reference):
    require(set(data["by_horizon"]) == {"20", "100"}, "Missing horizon")
    for h in (20, 100):
        zero = _prefix_audit(data, h)
        require(reference.setdefault(h, zero) == zero, "Changed zero trajectory")
        row = data["by_horizon"][str(h)]
        if t["arm"].startswith("half."):
            require(all(v is None or 0 <= v <= .01*h*.600001**2 for v in row["effort_cost"]),
                    "Wrong execution scale")
        if t["arm"] in ("half.direct", "half.fir"):
            require(all(v is None for v in row["relative_l2"]), "Invented reconstruction")
    a, b = (data["by_horizon"][k] for k in ("20", "100"))
    for k in ("first_invalid", "first_physical", "first_latent"):
        require(a[k] == [v if v <= 20 else -1 for v in b[k]], "Changed prefix event")
    for k in ("raw_cost", "zero_cost", "native_cost", "zero_native"):
        u, v = (np.asarray(d[k], dtype=np.float64) for d in (a, b))
        require(np.all(~np.isfinite(v) | (u <= v+1.e-11)), "Impossible prefix cost")


def batches(rows):
    """Payload order is frozen. Release the per-trajectory arrays after each batch."""
    cache, fits, count, attempts = {}, defaultdict(dict), Counter(), 0
    for r in rows:
        c, data = r["configuration"], r["data"]
        group = c["env"], c["ds"]
        name = c["stage"]
        count[name] += 1
        attempts += len(r["earlier_attempts"])
        if name == "prepare":
            s = data["protocol_info"]
            require(group not in cache and s["version"] == ex.cg.VERSION and s["meta"]["confirmation"] == ex.VERSION
                    and s["audit"]["controlgym"] == "1.0.0" and s["audit"]["process_cov"] == 0
                    and s["audit"]["observation_std"] == .5 and s["test_unique"] == ex.N
                    and s["all_initial_unique"] == {"f64": 448, "f32": 448}
                    and all(s["pairing"][k] == s["test"][k] for k in ("initial", "reset_seeds", "zero", "zero_native", "C")),
                    "Different protocol or reset generator")
            cache[group] = s
        elif name in ("train", "observer", "fir"):
            key = name, c["method"], c["seed"]
            require(key not in fits[group], "Duplicate fitted model")
            fits[group][key] = fit(c, data, cache[group])
        elif name == "eval":
            if c["arm"] == next(iter(ex.ARMS)):
                bank, designs, reference = {}, {}, {}
                require(len(fits[group]) == 9, "Incomplete fits")
            require(c["arm"] not in bank, "Repeated control arm")
            validate_model(c, data, cache[group], fits[group], designs)
            validate_path(c, data, reference)
            bank[c["arm"]] = data
            if c["arm"] == "half.fir":
                require(list(bank) == list(ex.ARMS), "Incomplete external policies")
                yield group, bank, dict(jobs=sum(count.values()), attempts=attempts, stages=dict(count))
        else:
            raise ValueError(name)
    require(count == {"prepare":96, "train":480, "observer":288, "fir":96, "eval":1152},
            "Incomplete external series")


def result(data, h, objective, arm):
    d = data["by_horizon"][str(h)]
    native = objective == "native"
    zero = d["zero_native" if native else "zero_cost"]
    ref = arm == "zero"
    c = zero if ref else d["native_cost" if native else "raw_cost"]
    y = np.zeros(len(zero), dtype=bool)
    trunc = np.asarray(d["zero_truncated"]) | (y if ref else np.asarray(d["truncated"]))
    base = np.asarray(d["zero_failure"]) | trunc
    physics = np.asarray(d["physical_failure"]) if not ref else np.asarray(d["zero_failure"])
    numerical = np.asarray(d["first_invalid"]) > 0 if not ref else ~np.isfinite(np.asarray(zero, dtype=float))
    monitor = np.asarray(d["latent_failure"]) if not ref else y
    state = None if native else (zero if ref else d["field_cost"])
    effort = None if native else (np.zeros(len(zero)) if ref else d["effort_cost"])
    output = arm in ("half.direct", "half.fir")
    x = path_metrics(c, zero, state=state, effort=effort, physical=physics, numerical=numerical,
                     latent=None if output or ref else monitor, other=base)
    g = x["gain"]
    common = base | physics | numerical | ~np.isfinite(g)
    x["common"] = common
    x["failure"] |= monitor
    x["metrics"].update(failure=float(x["failure"].mean()), common=float(common.mean()),
                        output=float(monitor.mean()) if output else None,
                        negative=float((g < 0).mean()) if np.isfinite(g).all() else None,
                        negative_all=float((g < 0).mean()), zero_alarm=float(base.mean()),
                        saturated=complete_mean(d["saturation"]) if not ref else 0.,
                        clipping=complete_mean(d["proxy_clip"]) if "proxy_clip" in d and not ref else None)
    return x


def comparison(a, b):
    u = paired_metrics(a, b)
    delta = a["gain"] - b["gain"]
    u.update(tie=float((delta == 0).mean()) if np.isfinite(delta).all() else None,
             common_union=float((a["common"] | b["common"]).mean()))
    return u


def events(env, d, t, bank):
    for x, y in PAIRS:
        a, b = bank[x], bank[y]
        alarms = int((a["common"] | b["common"]).sum())
        extra = int((a["failure"] | b["failure"]).sum())
        # A common alarm counts against both orderings. No dropped trials or inverted losses.
        delta = a["gain"] - b["gain"]
        m = math.fsum(map(float, delta))/len(delta) if np.isfinite(delta).all() else None
        for left, right, sign in ((x, y, 1.), (y, x, -1.)):
            margin = m*sign if m is not None else None
            positive = margin is not None and margin > 0
            yield dict(env=env, dataset=d, label=t, first=left, second=right, gain_pp=margin,
                       alarms=alarms, expanded_alarms=extra, win=int(positive and not alarms),
                       expanded_win=int(positive and not extra))


def decisions(rows):
    bins = defaultdict(dict)
    for r in rows:
        k = r["env"], r["first"], r["second"]
        require(r["dataset"] not in bins[k] and (r["dataset"], r["label"]) in ex.BLOCKS, "Duplicate batch")
        bins[k][r["dataset"]] = r
    targets = {(e, a, b) for e in ex.cg.ENV_IDS for x, y in PAIRS for a, b in ((x, y), (y, x))}
    require(bins.keys() == targets and len(bins) == ex.FAMILY, "Changed H100 family")
    for (e, x, y), group in sorted(bins.items()):
        require(set(group) == set(EXPECTED), "Missing H100 event")
        wins = sum(r["win"] for r in group.values())
        extra = sum(r["expanded_win"] for r in group.values())
        require(0 <= extra <= wins <= 32, "Invalid directional wins")
        p = rep.binom_tail(wins, 32)
        yield dict(env=e, first=x, second=y, wins=wins, blocks=32, expanded_wins=extra,
                   raw_p=p, adjusted=min(1., ex.FAMILY*p), pooled=min(1., WHOLE*p),
                   simultaneous_lower=rep.lower_bound(wins, 32, family=ex.FAMILY), passes=int(wins >= 26))


def summarize(raw, out):
    arms, pairs, votes, seen = [], [], [], set()
    for (e, d), bank, audit in batches(raw):
        require((e, d) not in seen, "Repeated environment and dataset")
        seen.add((e, d))
        t = dict(ex.BLOCKS)[d]
        for h in (20, 100):
            for objective in ("project", "native"):
                header = dict(env=e, objective=objective, horizon=h, dataset=d, label=t)
                panels = {a: result(data, h, objective, a) for a, data in bank.items()}
                panels["zero"] = result(bank["linear"], h, objective, "zero")
                for a, entry in panels.items():
                    arms.append(dict(**header, arm=a, fit_seed=42 if a in ex.FIXED else t, **entry["metrics"]))
                for a, b in PAIRS:
                    pairs.append(dict(**header, first=a, second=b, **comparison(panels[a], panels[b])))
                if h == 100 and objective == "project":
                    votes.extend(events(e, d, t, panels))
    require(seen == {(e, d) for d, _ in ex.BLOCKS for e in ex.cg.ENV_IDS}, "Incomplete dataset cohort")
    tests = list(decisions(votes))
    out.mkdir(exist_ok=True, parents=True)
    generated = {}
    for name, source, factors, key in (("policy", arms, ["arm"], "cost"),
                                       ("paired", pairs, ["first", "second"], "gain_pp")):
        fields = list(source[0])
        metrics = fields[fields.index(key):]
        table = aggregate(source, [*HEAD, *factors], EXPECTED, metrics)
        write_csv(out/(name+"_blocks.csv"), source)
        write_csv(out/(name+".csv"), table)
        generated[name] = table
    write_csv(out/"events.csv", votes)
    write_csv(out/"sign_tests.csv", tests)
    metadata = dict(**audit, design=ident(ex.design()), B=BOOTSTRAP, seed=DEFAULT_SEED,
                    blocks=32, independent_starts=3*32*ex.N, tested_arms=len(ex.ARMS),
                    directional_tests=len(tests), arm_blocks_including_zero=len(arms)//4,
                    evaluations=len(arms)//4*ex.N, control_rollouts=len(ex.ARMS)*len(seen)*ex.N)
    write_gz(out/"summary.json.gz", dict(validation=metadata, events=ident(votes), tests=tests, **generated))
    print(metadata)
    for row in tests:
        print(row["env"], row["first"], row["second"], row["wins"], row["adjusted"])
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    summarize(records(args.out), args.out)
