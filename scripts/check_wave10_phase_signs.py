#!/usr/bin/env python3
"""Rebuild the 32 registered phase tests from the independent public ledger.

Only the lossless array decoder is shared with the simulation package. This
reader neither runs a study recipe nor imports a statistical report writer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.public_arrays import unpack

ENVS = ("turb", "jets")
SEEDS = {7100399 + 971*i: 77000001 + 971*i for i in range(32)}
N, H = 256, 500
HORIZONS = (20, 50, 100, 200, H)
FROZEN = {
    "turb": "905c5df82898d2fd6e6b6081ba2f53cbf87cc79045e471a94e243c553b8bf9ee",
    "jets": "bce636bcbc8f5591e8b00637f17ef3539700067f270ca6c4320d675728bba6f7",
}
# Integration step, number of substeps, channels, noise SD.
SPEC = {"turb": (.00125, 80, 16, .03), "jets": (.005, 10, 36, .02)}
MODULE = {0: "ok", 1: "observation", 3: "assimilation", 6: "action",
          7: "pde_solver", 8: "physical_cost"}
LAGS = {"lag0", "lag2", "lag3", "lag4", "lag8"}
MOMENTS = {"zero", "nominal", "supervised", "match_nominal", "match_supervised",
           "unadjusted", "diagonal", "isotropic", "threehalf_supervised",
           "yoke_nominal", "yoke_supervised"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def ident(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def tensor_id(x):
    h = hashlib.sha256(str((x.dtype, x.shape)).encode())
    h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def sha(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def parse(data):
    def unique(items):
        result = dict(items)
        require(len(result) == len(items), "Duplicate JSON key")
        return result

    def finite(value):
        x = float(value)
        require(math.isfinite(x), "Nonfinite JSON number")
        return x

    return json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def registered(protocol):
    """Construct the declared cells and IDs without importing a runner."""
    for kind, offsets in (("parity", (0, 4)), ("moments", (None,))):
        for ds in SEEDS:
            for jet in offsets:
                for env in ENVS:
                    c = dict(kind=kind, env=env, ds=ds, n=N, horizon=H, split="independent",
                             refine=2, device="cuda", checkpoint=FROZEN[env], preregistration=protocol)
                    prefix = f"{kind}_independent_{env}_{ds}_"
                    if jet is None:
                        c["hypothesis"] = "Transport noise covariance versus supervised cross moment at matched effort"
                    else:
                        c["jet"] = jet
                        prefix += f"j{jet}_"
                        c["hypothesis"] = "Opposite array rankings under independent actuator shifts at fixed readout"
                    c["experiment_id"] = prefix + ident(c)[:16]
                    yield c


def eligibility(phase, lock):
    protocol = (ROOT / "docs/WAVE10_PHASE_PREREGISTRATION.md").read_bytes().replace(b"\r\n", b"\n")
    require(lock["protocol_sha256"] == hashlib.sha256(protocol).hexdigest()
            and sha(lock["source_sha256"]) and re.fullmatch("[0-9a-f]{40}", lock["git_commit"]),
            "Invalid publication lock or protocol digest")
    jobs = list(registered(lock["protocol_sha256"]))
    digest = hashlib.sha256(b"".join(canonical(c) + b"\n" for c in jobs)).hexdigest()
    require(lock["config_sha256"] == digest, "Unregistered job list")
    with gzip.open(phase / "preflight.json.gz", "rb") as f:
        gate = parse(f.read())
    stamp = gate.pop("sha256")
    require(stamp == ident(gate) and gate["publication"] == lock, "Preflight seal mismatch")
    banks = gate["banks"]
    require(set(banks) == {f"{e}_{d}" for e in ENVS for d in SEEDS}
            and set(gate["earlier"]) == set(gate["development"]) == set(ENVS),
            "Incomplete input audit")
    for env in ENVS:
        old, dev = gate["earlier"][env], gate["development"][env]
        starts = old["starts"]
        # The two development sets used 64 starts per evaluation split.
        # The five original and 32 replication sets used 256 per split.
        train_val = {"turb": 400+64, "jets": 256+32}[env]
        dev_count = 2*(train_val + 3*64)
        count = dev_count + 37*(train_val + 3*N)
        seen = set(starts)
        require(len(seen) == len(starts) == old["count"] == count and starts == sorted(starts)
                and old["ident"] == ident(starts) and all(map(sha, starts))
                and len(dev) == len(set(dev)) == dev_count and seen.issuperset(dev),
                f"{env} prior split evidence")
        used = {"initial": set(), "noise": set(), "forcing": set()}
        for ds, seed in SEEDS.items():
            bank = banks[f"{env}_{ds}"]
            ids, inputs = bank["starts"], bank["inputs"]
            require(len(ids) == len(set(ids)) == N and all(map(sha, ids)) and seen.isdisjoint(ids)
                    and bank["seed"] == seed and set(inputs) == set(used)
                    and bank["input_id"] == ident(inputs), f"{env}/{ds} preflight identities")
            seen.update(ids)
            for key, value in inputs.items():
                require(sha(value) and value not in used[key], f"{env}/{ds} reused {key}")
                used[key].add(value)
            require(inputs["forcing"] == banks[f"turb_{ds}"]["inputs"]["forcing"],
                    f"{ds} mismatched common forcing")
    return {c["experiment_id"]: c for c in jobs}, banks


def records(phase):
    files = parse((phase / "manifest.json").read_bytes())["files"]
    shards = {k for k in files if "independent" in Path(k).name}
    present = {f"records/{p.name}" for p in (phase / "records").glob("*independent*.jsonl.gz")}
    require(shards and shards == present, "Missing or unlisted independent shard")
    for name in sorted(shards):
        h = hashlib.sha256()
        count = 0
        path = (phase / name).resolve()
        require(path.is_relative_to(phase.resolve()), "Shard outside the phase archive")
        with gzip.open(path, "rb") as f:
            for count, line in enumerate(f, 1):
                h.update(line)
                yield unpack(parse(line))
        require(count == files[name]["records"] > 0 and h.hexdigest() == files[name]["uncompressed_sha256"],
                f"Corrupt shard {name}")


def check_attempts(r, config, lock):
    key = config["experiment_id"]
    prior = r["earlier_attempts"]
    require(isinstance(prior, list) and r["status"] == "complete" and r["exit_code"] == 0
            and r["failure_reason"] is None and number(r["runtime"]) and r["runtime"] > 0
            and r["node"] and type(r["card"]) is int and r["card"] >= 0
            and re.search(r"\bBW1000(?:_H)?\b", r["metrics"]["device_name"]),
            f"{key} incomplete execution evidence")
    for a in [*prior, r]:
        require(a["experiment_id"] == key and a["device"] == "cuda"
                and all(a[k] == lock[k] for k in ("git_commit", "source_sha256"))
                and canonical(a["configuration"]) == canonical(config), f"{key} configuration or source")
    for a in prior:
        require(a["status"] in ("failed", "interrupted") and a["failure_reason"]
                and a["failure_reason"] != "numerical" and not a.get("metrics"),
                f"{key} unexplained or numerical retry")


def offsets(jet):
    return {0, 4, jet+2, jet+3, jet+8, jet+16}


def check_design(design, env, jet):
    j = jet or 0
    arrays = design["arrays"]
    require(design["env"] == env and design["jet"] == j and design["precision"] == "float32"
            and all(sha(design[k]) for k in ("nominal_design", "inverse", "native", "load", "actuator", "projector"))
            and set(arrays) == set(map(str, offsets(j) if jet is not None else (0, 4))),
            "Wrong actuator or sensor design")
    # Reconstruct the ordered (y,x) sites from the cosine-grid orbits.
    starts = [(0, 0), (0, 8), (8, 32), (8, 24), (0, 16), (0, 56), (8, 16), (8, 40), (0, 48)]
    for label, entry in arrays.items():
        g = int(label)
        sites = [[(a+g+i) % 64, (b+g-i) % 64] for a, b in starts[:SPEC[env][2]//4]
                 for i in (0, 16, 32, 48)]
        require(entry["points"] == sites and entry["ids"] == tensor_id(np.array(sites, "<i8"))
                and sha(entry["response"]), "Sensor order or response")
        if jet is not None:
            require(entry["displacement"] == g-j and entry["phase_rad"] == math.pi*(g-j)/8
                    and (entry["response"] == design["fixed_response"]) == (g == j),
                    "Mismatched actuator-relative response")


def check_calibration(source, env, jet):
    windows = source["rows" if jet is not None else "windows"]
    require(type(windows) is int and 0 < windows <= 8*N*(192-6), "Impossible training count")
    if jet is not None:
        require(source["state_id"] == FROZEN[env] and source["env"] == env
                and source["ds"] == source["seed"] == 42 and source["objective"] == "load_filter"
                and source["coverage"] == "forcing" and source["sensors"] == "cosine_grid"
                and (source["taps"], source["rank"], source["noise_std"]) == (6, 2, SPEC[env][3])
                and (source["n"], source["horizon"]) == (8*N, 192)
                and sha(source["stream_id"]), "Parity calibration")
        return source["stream_id"], source["rows"]
    require(source["id"] == ident({k: v for k, v in source.items() if k != "id"})
            and source["training_data"] == 42 and source["frozen_id"] == FROZEN[env]
            and source["sigma"] == SPEC[env][3] and sha(source["stream"]) and sha(source["moments"])
            and set(source["inputs"]) == {"clean", "executed", "valid"}
            and set(source["weights"]).issuperset(MOMENTS - {"zero", "yoke_nominal", "yoke_supervised"})
            and all(map(sha, [*source["inputs"].values(), *source["weights"].values()])),
            "Moment calibration")
    norm = source["expected_norm"]
    require(all(number(x) and x > 0 for x in norm.values())
            and source["ratio"] == norm["supervised"]/norm["nominal"], "Training RMS ratio")
    return source["stream"], source["windows"]


def vector(values, name):
    require(isinstance(values, list) and len(values) == N
            and set(map(type, values)) <= {int, float, type(None)}, f"Malformed {name} vector")
    x = np.asarray(values, dtype=np.float64)
    require(not np.isinf(x).any(), f"Nonfinite {name} must be encoded as null")
    return x


def diagnostics(row, parity):
    flags = []
    for name in ("first_nonfinite", "first_physical", "first_readout"):
        seq = row[name]
        require(isinstance(seq, list) and len(seq) == N
                and all(type(t) is int and (t == -1 or 1 <= t <= H) for t in seq), name)
        flags.append(np.asarray(seq))
    module = row["first_module"]
    require(len(module) == N and all(type(t) is int and t in MODULE for t in module)
            and Counter(MODULE[t] for t in module) == row["module_counts"]
            and np.array_equal(np.asarray(module) != 0, flags[0] != -1)
            and row["first_latent"] is None, "Inconsistent numerical diagnostic")
    failed = np.any(np.asarray(flags) != -1, axis=0)
    for name in (("readout_l2", "mean_norm", "nominal_saving") if parity else ("readout_l2", "mean_norm")):
        values = vector(row[name], name)
        if name != "nominal_saving":
            require(not np.any(values < 0), f"Negative {name}")
        failed |= ~np.isfinite(values)
    return failed, flags[1]


def outcome(row, untreated, common, seed, parity):
    require(row["pair_id"] == ident(common) and row["input_id"] == common["input_id"]
            and (row["n"], row["horizon"], row["offset"], row["evaluation_seed"]) == (N, H, 0, seed)
            and (row["period"], row["pde_dt"], row["pde_substeps"]) ==
                (common["period"], common["dt"], common["substeps"])
            and sha(row["action_sha256"]) and sha(row["effort_sha256"]),
            "Mismatched path pairing or numerical evidence")
    failed, physical = diagnostics(row, parity)
    groups = row["by_horizon"]
    require(set(groups) == set(map(str, HORIZONS)), "Missing or extra horizon")
    for t in HORIZONS:
        g = groups[str(t)]
        require(g["n"] == N and g["zero_cost"] == untreated[str(t)]["raw_cost"]
                and g["physical_failures"] == np.count_nonzero((physical > 0) & (physical <= t)),
                f"H{t} denominator, count or physical flag")
    g = groups[str(H)]
    raw, zero, field, fee, saved = [vector(g[k], k) for k in
                                   ("raw_cost", "zero_cost", "state_cost", "action_cost", "gain")]
    require(not any(np.any(a < 0) for a in (raw, zero, field, fee))
            and not np.any(fee > .014401*H), "Physically impossible cost")
    # The accumulator and the two component reductions use different float32
    # summation orders. Bound the error of each by H+1 unit roundoffs.
    complete = np.isfinite(raw) & np.isfinite(field) & np.isfinite(fee)
    require(np.allclose(raw[complete], (field+fee)[complete], rtol=2*(H+2)*2.**-24, atol=0),
            "Field and effort do not account for total cost")
    bad_zero = ~np.isfinite(zero) | (zero <= 0)
    require(g["n_zero_invalid"] == np.count_nonzero(bad_zero)
            and g["n_nonfinite"] == np.count_nonzero(~np.isfinite(saved)), "Invalid counts")
    # The archived float32 gain is a diagnostic only. A new division is
    # essential even when the archived gain appears to be exactly zero.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        gain = 100. * (zero-raw) / zero
    failed |= bad_zero | ~complete | ~np.isfinite(gain) | ~np.isfinite(saved)
    return gain, failed


def check_replay(rows, jet, proof):
    src, opp = rows[f"g{jet}"], rows["reverse"]
    require(sha(proof["negated_source"]) and sha(proof["exact_effort"])
            and proof["negated_source"] == opp["action_sha256"] != src["action_sha256"]
            and proof["exact_effort"] == src["effort_sha256"] == opp["effort_sha256"]
            and all(src["by_horizon"][t]["action_cost"] == opp["by_horizon"][t]["action_cost"]
                    for t in src["by_horizon"]), "Negated replay or exact effort mismatch")


def check_yoke(proof):
    missing = proof["unevaluable_by_start"]
    excess = proof["max_excess_by_start"]
    require(proof["pairs"] == N*H and len(missing) == len(excess) == N
            and all(type(k) is int and 0 <= k <= H for k in missing)
            and sum(missing) == proof["unevaluable"], "Unevaluable effort counts")
    # Every coordinate is clipped to 1.2. A small float32 allowance on that
    # bound affects only the receipt sanity check, never the test of excess.
    limit = 5e-9 + 2e-6 * .014401
    for k, value in zip(missing, excess):
        require(value is None if k == H else number(value) and -limit <= value <= 0.,
                "Missing or positive effort excess")
    err = proof["max_finite_abs_error"]
    if sum(missing) == N*H:
        require(err is None, "No finite effort pairs")
    else:
        worst = max(x for x in excess if x is not None)
        require(number(err) and 0 <= err <= limit and err-limit <= worst <= err-5e-9+1e-14,
                "Inconsistent finite effort error")
    return np.asarray(missing) != 0


@lru_cache(maxsize=1)
def zero_hashes():
    return tensor_id(np.zeros((N, H, 8), "<f4")), tensor_id(np.zeros((N, H), "<f4"))


@dataclass
class Panel:
    gains: dict
    failures: dict
    zero_hash: str
    denominators: dict


def panel(m, config, bank):
    env, ds, jet = config["env"], config["ds"], config.get("jet")
    dt, steps, _, _ = SPEC[env]
    common = m["common"]
    require(m["inputs"] == bank["inputs"] and m["starts"] == bank["starts"]
            and m["evaluation_seed"] == bank["seed"] and sha(common["zero"])
            and common == dict(env=env, ds=ds, dt=dt, substeps=steps, period=dt*steps, n=N,
                               horizon=H, device="cuda", input_id=bank["input_id"], zero=common["zero"]),
            "Unmatched common inputs or integrator")
    parity = jet is not None
    rows = m["rows"]
    if parity:
        arms = {"zero", "fixed_cross", "corrected_pi", "reverse", "oracle", "half", "opposed"}
        arms |= LAGS | {f"g{i}" for i in offsets(jet)}
        privileged = LAGS | {"reverse", "oracle"}
    else:
        arms, privileged = MOMENTS, {"yoke_nominal", "yoke_supervised"}
    require(set(rows) == arms, "Wrong arm panel")
    zero = rows["zero"]
    untreated = zero["by_horizon"]
    require((zero["action_sha256"], zero["effort_sha256"]) == zero_hashes()
            and all(g["action_cost"] == [0.]*N for g in untreated.values()),
            "Nonzero untreated action")
    gains, failures = {}, {}
    for arm, row in rows.items():
        require(row["privileged"] is (arm in privileged), f"Wrong privilege for {arm}")
        gains[arm], failures[arm] = outcome(row, untreated, common, bank["seed"], parity)
    if parity:
        check_replay(rows, jet, m["replay"])
    else:
        unevaluable = check_yoke(m["yoke"])
        for arm in privileged:
            failures[arm] |= unevaluable
        # Consistency check between the per-step receipt and the separately
        # accumulated ledger totals, allowing float32 summation roundoff.
        u, v = [np.asarray(rows[arm]["by_horizon"][str(H)]["action_cost"], dtype=float)
                for arm in ("yoke_nominal", "yoke_supervised")]
        keep = ~unevaluable & np.isfinite(u) & np.isfinite(v)
        if keep.any():
            bound = H*m["yoke"]["max_finite_abs_error"] + (H+1)*2.**-24*(u[keep]+v[keep])
            require(np.all(np.abs(u[keep]-v[keep]) <= bound), "Inconsistent coupled effort totals")
    return Panel(gains, failures, common["zero"], {t: g["raw_cost"] for t, g in untreated.items()})


# Each tuple is (strict winner, strict loser). Zero is also included in the
# failure union for events that compare two nonzero arms directly.
def conditions(j):
    if j is None:
        return {
            8: (("nominal", "zero"),),
            9: (("nominal", "supervised"),),
            10: (("nominal", "match_supervised"),),
            11: (("match_nominal", "supervised"),),
            12: (("nominal", "threehalf_supervised"),),
            13: (("nominal", "diagonal"),),
            14: (("nominal", "isotropic"),),
            15: (("nominal", "unadjusted"),),
            16: (("yoke_nominal", "yoke_supervised"),),
        }
    a, p = f"g{j}", f"g{j+8}"
    return {
        1: ((a, "zero"), (a, f"g{4-j}")),
        2: ((a, "zero"), (a, "fixed_cross")),
        3: (("zero", p), ("corrected_pi", "zero"), ("corrected_pi", p), (f"g{j+16}", "zero")),
        4: ((a, "zero"), ("zero", "reverse")),
        5: ((f"g{j+2}", "zero"), ("zero", f"g{j+3}")),
        6: (("lag2", "zero"), ("zero", "lag3")),
        7: (("lag0", "zero"), ("zero", "lag4")),
    }


def score(panels):
    require(set(panels) == {0, 4, None}
            and panels[0].zero_hash == panels[4].zero_hash
            and panels[0].denominators == panels[4].denominators,
            "Parity positions have different untreated trajectories")
    bad = {i: np.zeros(N, dtype=bool) for i in range(1, 17)}
    wins = dict.fromkeys(bad, True)
    for j, p in panels.items():
        for event, comparisons in conditions(j).items():
            bad[event] |= p.failures["zero"]
            for winner, loser in comparisons:
                bad[event] |= p.failures[winner] | p.failures[loser]
                if wins[event] and not bad[event].any():
                    differences = p.gains[winner] - p.gains[loser]
                    wins[event] = math.fsum(differences) / N > 0.
    return {i: (wins[i] and not flags.any(), int(flags.sum())) for i, flags in bad.items()}


@lru_cache(maxsize=33)
def sign_test(wins):
    """Use integer fair-coin counts and invert the binomial tail for the lower bound."""
    require(type(wins) is int and 0 <= wins <= 32, "Invalid number of block wins")
    terms = [(k, math.comb(32, k)) for k in range(wins, 33)]
    p = sum(c for _, c in terms) / 2**32
    low, high = 0., 1.
    if wins:
        for _ in range(64):
            mid = (low+high)/2
            tail = math.fsum(c * mid**k * (1-mid)**(32-k) for k, c in terms)
            if tail < .05 / 32:
                low = mid
            else:
                high = mid
    return dict(exact_p=p, bonferroni_p=min(1., 32*p), sensitivity_85=min(1., 85*p),
                lower_simultaneous=low, passes=(32*p <= .05))


def read_table(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames
        require(names and len(names) == len(set(names)) and set(names).issuperset(required),
                f"{path.name} missing or repeated columns")
        for row in reader:
            require(None not in row and all(row[k] for k in required),
                    f"{path.name} malformed row {reader.line_num}")
            yield row


def logical(value):
    s = value.lower()
    require(s in {"true", "false", "0", "1"}, f"Invalid logical value {value!r}")
    return s in {"true", "1"}


def check_tables(phase, expected):
    batch_keys = {(env, event, ds) for env in ENVS for event in range(1, 17) for ds in SEEDS}
    require(set(expected) == batch_keys, "Incomplete independently calculated events")
    counts = Counter()
    for r in read_table(phase / "batch_events.csv", ("environment", "event", "dataset", "win", "failed_starts")):
        key = r["environment"], int(r["event"]), int(r["dataset"])
        require(key in batch_keys and (logical(r["win"]), int(r["failed_starts"])) == expected[key],
                f"Wrong or repeated batch event {key}")
        batch_keys.remove(key)
        counts[key[:2]] += int(expected[key][0])
    require(not batch_keys, "Missing batch event")
    fields = ("environment", "event", "wins", "n", *sign_test(0))
    passes = 0
    for r in read_table(phase / "sign_tests.csv", fields):
        key = r["environment"], int(r["event"])
        require(key in counts and int(r["wins"]) == counts[key] and int(r["n"]) == 32,
                f"Wrong or repeated sign count {key}")
        ref = sign_test(counts.pop(key))
        for name, x in ref.items():
            if name == "passes":
                require(logical(r[name]) == x, f"{key} adjusted decision")
                passes += int(x)
            else:
                require(math.isclose(float(r[name]), x, rel_tol=1e-11, abs_tol=0), f"{key} {name}")
    require(not counts, "Missing sign test")
    return passes


def audit(results):
    archive = Path(results) / "wave10_archive"
    phase = archive / "phase"
    lock = parse((archive / "planning/phase_lock.json").read_bytes())
    jobs, banks = eligibility(phase, lock)
    pending, expected, fixed = {}, {}, {}
    attempts = 0

    def same(key, value):
        require(fixed.setdefault(key, value) == value, f"Changed {key}")

    for r in records(phase):
        key = r["experiment_id"]
        require(key in jobs, f"Unknown or duplicate job {key}")
        c = jobs.pop(key)
        env, ds, jet = c["env"], c["ds"], c.get("jet")
        m = r["metrics"]
        try:
            check_attempts(r, c, lock)
            attempts += len(r["earlier_attempts"])
            source, design = m["source"], m["design"]
            same((env, "training stream and windows"), check_calibration(source, env, jet))
            if jet is None:
                same((env, "moment calibration"), source["id"])
            else:
                require(source["sensor_id"] == design["arrays"]["0"]["ids"], "Checkpoint sensor identity")
            check_design(design, env, jet)
            same((env, jet, "geometry"), ident(design))
            same((env, "aligned response"), design["arrays"][str(jet or 0)]["response"])
            for k in ("nominal_design", "inverse", "native", "projector"):
                same((env, k), design[k])
            same((env, jet or 0, "hardware"), (design["load"], design["actuator"]))
            group = pending.setdefault((env, ds), {})
            group[jet] = panel(m, c, banks[f"{env}_{ds}"])
            if len(group) == 3:
                for event, answer in score(group).items():
                    expected[env, event, ds] = answer
                del pending[env, ds]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key} — {exc}") from exc
    require(not jobs and not pending, f"Missing {len(jobs)} assigned jobs")
    passes = check_tables(phase, expected)
    return dict(jobs=3*len(banks), earlier_attempts=attempts,
                starts_per_flow=len(SEEDS)*N, blocks_per_flow=len(SEEDS),
                batch_events=len(expected), sign_tests=len(ENVS)*16, passes=passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        report = audit(args.results)
    except (OSError, EOFError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        parser.error(f"Phase audit failed — {exc}")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
