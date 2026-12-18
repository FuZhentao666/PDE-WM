#!/usr/bin/env python3
"""Rebuild the Wave-10 CPU filter, planner, observer and oracle development panels.

Read only the three development archives and the optional KS state-subspace
supplement. No solver, training, or GPU is needed to reproduce the tables.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pde_wm.wave10.recipes import TRAIN, recipe
from pde_wm.wave10.records import Group, Panel, read_records, same, timed_flag
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _estimates, _tail


ENVS = ("ks", "jets", "turb")
DATASETS = (42, 202709)
METHODS = ("linear", "free", "gru", "ph")
STAGES = ("filter_pilot", "filter_cross", "mpc_pilot", "long_pilot", "gate_pilot", "oracle", "mechanism")
BUDGETS = (1, 2, 5, 6, 10, 20, 40)
FILTERS = ("fixed", "no_history", "no_update", "clip", "mix0.5")
POLICIES = ("action", "smooth", "trust", "uncertainty", "anchor", "fallback")
MODULES = ("ok", "observation", "transition", "assimilation", "prediction", "mpc_gradient",
           "action", "pde_solver", "physical_cost")
TELEMETRY = ("rel_l2", "control_error", "prior_norm", "posterior_norm", "innovation", "nis",
             "gain", "gain_difference", "mixing", "dH_prop", "dH_assim", "action_norm",
             "action_change", "saturation", "predicted", "predicted_one", "realized_one",
             "gradient_first", "gradient_last", "planning_ms", "fallback")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def mean(x):
    a = np.asarray(x, dtype=float)
    return float(a.mean()) if a.size and np.isfinite(a).all() else None


def diff(a, b):
    return None if a is None or b is None else a-b


@dataclass(frozen=True, order=True)
class Setting:
    suite: str
    env: str
    schedule: str

    @property
    def terminal(self):
        return 100 if self.suite in ("screen100", "oracle") else 500

    @property
    def n(self):
        return 64 if self.suite == "mechanism" else 16

    def labels(self, h):
        return dict(suite=self.suite, env=self.env, schedule=self.schedule, horizon=h)


@dataclass(frozen=True, order=True)
class Arm:
    model: str
    variant: str = "adaptive"
    budget: int = 6

    @property
    def name(self):
        return f"{self.model}/{self.variant}/{self.budget}"

    @property
    def learned(self):
        return self.model not in ("linear", "oracle") or self.variant.startswith(("observer_", "subspace_"))


def _arm(c):
    model = c["method"]
    mode, policy, scale = c["mode"], c["policy"], c.get("scale", 1.)
    if model == "oracle":
        mode = "true_solver"
    elif policy == "work":
        return Arm(model, f"work_{scale:g}", 0)
    elif policy != "original":
        mode = policy
    elif scale != 1.:
        mode = f"scale_{scale:g}"
    elif mode in ("observer", "subspace"):
        mode += "_"+c["objective"]
    return Arm(model, mode, c["steps"])


def _setting(c):
    if c.get("length", 6) == 3:
        suite = "oracle"
    elif c["n"] == 64:
        suite = "mechanism"
    else:
        suite = f"screen{c['horizon']}"
    return Setting(suite, c["env"], c["schedule"])


def _seed(c):
    # The frozen Linear dynamics have label 42 even in learned posterior replacements.
    if c["mode"] in ("observer", "subspace"):
        actual = c["observer_seed"]
        check(c["method"] == "linear" or actual == c["seed"], "Unmatched training labels")
        return actual
    return c["seed"]


def _registered(include_ks_state):
    stages, want, membership = {}, {}, defaultdict(list)
    for stage in (*STAGES, *(("subspace_state",) if include_ks_state else ())):
        datasets = DATASETS if stage in ("mechanism", "subspace_state") else DATASETS[:1]
        envs = ("ks",) if stage == "subspace_state" else ENVS
        tasks = list(recipe(stage, envs=envs, datasets=datasets, seeds=TRAIN))
        check(tasks, "Empty stage "+stage)
        stages[stage] = len(tasks)
        for c in tasks:
            eid = c["experiment_id"]
            check(stage not in membership[eid], "Recipe duplicated a job within "+stage)
            check(c == want.setdefault(eid, c), "Colliding job IDs "+eid)
            membership[eid].append(stage)
    return want, membership, stages


def _read(root, supplement, include_ks_state):
    want, membership, stages = _registered(include_ks_state)
    jobs = {}
    sources = [(root, ["dev_"+e for e in ENVS])]
    if supplement is not None:
        sources.append((supplement, ["dev_ks"]))
    for j, (directory, stems) in enumerate(sources):
        for record in read_records(directory, stems=stems):
            eid = record["experiment_id"]
            if eid not in want:
                continue
            if j and membership[eid] != ["subspace_state"]:
                continue
            if eid in jobs:
                check(j and record["metrics"] == jobs[eid]["metrics"], "Divergent copies for "+eid)
                continue
            check(record["status"] == "complete" and record["exit_code"] == 0 and record["device"] == "cpu",
                  "Expected a completed CPU evaluation "+eid)
            check(record["configuration"] == want[eid], "Unexpected config for "+eid)
            jobs[eid] = record
    missing = sorted(set(want)-set(jobs))
    check(not missing, f"{len(missing)} registered jobs missing, first IDs {missing[:4]}")
    audit = dict(stage_counts=stages, unique_jobs=len(want), reused_ids=sum(stages.values())-len(want),
                 included_ks_subspace_state=include_ks_state, B=None, bootstrap_seed=DEFAULT_SEED,
                 source_counts=dict(sorted(Counter(r["source_sha256"] for r in jobs.values()).items())),
                 previous_attempts=sum(len(r.get("previous_attempts", [])) for r in jobs.values()))
    return jobs, membership, audit


def _match(registry, key, value, what):
    if value != registry.setdefault(key, value):
        raise ValueError(f"Inconsistent {what} for {key}")


def _check_prefix(short, long):
    """Verify that two different horizon hashes describe the exact same prefix."""
    h = short["horizon"]
    check(h < long["horizon"], "Impossible prefix")
    check(all(short[key] == long[key] for key in
              ("input_id", "evaluation_seed", "offset", "n", "period", "pde_dt", "pde_substeps")),
          "Incompatible prefix histories")
    for key, metrics in short["by_horizon"].items():
        check(metrics == long["by_horizon"][key], "Prefix outcome mismatch")
    for name in ("first_nonfinite", "first_physical", "first_latent"):
        if short[name] is None:
            check(long[name] is None, "Unavailable prefix flag")
            continue
        later = np.asarray(long[name])
        check(same(np.asarray(short[name]), np.where(later > h, -1, later)), "Prefix event mismatch")
    later = np.asarray(long["first_module"])
    check(same(np.asarray(short["first_module"]), np.where(timed_flag(long["first_nonfinite"], h), later, 0)),
          "Prefix numerical module mismatch")


def _validate_job(record, registry):
    c, m = record["configuration"], record["metrics"]
    eid = record["experiment_id"]
    env, ds, method = c["env"], c["ds"], c["method"]
    bank = (env, ds, c["schedule"])
    check(c["cohort"] == "dev" and c["kind"] == "eval" and c["detail"], "Wrong split or instrumentation")
    check(m["n"] == c["n"] and m["horizon"] == c["horizon"] and m["offset"] == 0, "Window mismatch "+eid)
    check(m["evaluation_seed"] == 740000+ds, "Unexpected evaluation draw "+eid)
    _match(registry["inputs"], bank, (m["input_id"], m["evaluation_seed"], m["pde_dt"], m["pde_substeps"]),
           "physical inputs, noise or masks")
    _match(registry["scenarios"], (*bank, c["n"], c["horizon"]), m["pair_id"], "scenario pairing")
    for name in ("first_physical", "first_nonfinite", "first_latent"):
        if method == "oracle" and name == "first_latent":
            check(m[name] is None, "Privileged solver has no latent flag")
            continue
        flags = np.asarray(m[name])
        check(flags.shape == (c["n"],) and np.all((flags == -1) | ((flags >= 1) & (flags <= c["horizon"]))),
              "Malformed event time "+eid)
    codes = np.asarray(m["first_module"])
    check(codes.shape == (c["n"],) and np.all((codes >= 0) & (codes < len(MODULES))) and
          same(codes > 0, np.asarray(m["first_nonfinite"]) > 0), "Malformed first event "+eid)
    check(dict(Counter(MODULES[i] for i in codes)) == m["module_counts"], "Event totals disagree "+eid)
    if method != "oracle":
        _match(registry["anchors"], (env, ds), (m["anchor_id"], m["filter_id"]), "anchor or measurement")
        _match(registry["checkpoints"], (env, ds, method, c["seed"]),
               (m["checkpoint_state"], m["selected_epoch"]), "frozen dynamics")
    if c["mode"] in ("gate_state", "gate_task"):
        _match(registry["training"], (env, ds), m["calibration_split"], "gate training split")
        _match(registry["gates"], (env, ds, method, c["seed"], c["mode"]), m["coefficients"], "gate fit")
    if c["policy"] == "fallback":
        _match(registry["classical"], (env, ds), m["classical_id"], "DMDc controller")
    if c["mode"] in ("observer", "subspace"):
        obs = m["observer"]
        check(obs["env"] == env and obs["ds"] == ds and obs["seed"] == _seed(c) and
              obs["anchor_id"] == m["anchor_id"] and obs["objective"] == c["objective"] and
              obs["coverage"] == "extended" and obs["sensors"] == "default" and
              obs["updates"] == obs["final"]["step"] == 800, "Observer protocol mismatch "+eid)
        _match(registry["teachers"], (env, ds), (obs["stream_id"], obs["rows"], obs["n"], obs["horizon"]),
               "teacher coverage")
        _match(registry["observers"], (env, ds, _seed(c), c["objective"]), obs["state_id"], "observer")
    for key, cp in m["by_horizon"].items():
        h = int(key)
        raw = np.asarray(cp["raw_cost"], float)
        field = np.asarray(cp["state_cost"], float)
        fee = np.asarray(cp["action_cost"], float)
        check(np.allclose(field+fee, raw, rtol=5.e-5, atol=5.e-6, equal_nan=True), "Cost mismatch "+eid)
        check(cp["n"] == c["n"] and cp["physical_failures"] == int(timed_flag(m["first_physical"], h).sum()),
              "Physical flags disagree "+eid)
        check(cp["n_nonfinite"] == sum(v is None for v in cp["gain"]), "Invalid control count "+eid)
        if m["first_latent"] is not None:
            check(cp["latent_failures"] == int(timed_flag(m["first_latent"], h).sum()),
                  "Latent flags disagree "+eid)
        _match(registry["zero"], (*bank, h), cp["zero_cost"][:16], "initial zero trajectories")


def _assemble(jobs, membership, audit):
    registry, repeats = defaultdict(dict), defaultdict(dict)
    table, catalog = defaultdict(lambda: defaultdict(list)), []
    for eid, record in sorted(jobs.items()):
        c, m = record["configuration"], record["metrics"]
        _validate_job(record, registry)
        setting, arm, seed = _setting(c), _arm(c), _seed(c)
        header = setting.labels(c["horizon"])
        catalog.append(dict(**header, arm=arm.name, dataset=c["ds"], model_seed=c["seed"],
                            training_label=seed, n=m["n"], stages="|".join(membership[eid]),
                            experiment_id=eid, source_sha256=record["source_sha256"], git_commit=record["git_commit"]))
        if c["n"] == 16:
            key = c["env"], c["schedule"], c.get("length", 6), arm
            check(c["horizon"] not in repeats[key], "Duplicate pilot arm "+eid)
            repeats[key][c["horizon"]] = m
        if setting.suite == "oracle" and c["horizon"] == 20:
            continue  # audited against the corresponding H100 record, never counted twice
        table[setting][arm].append(record)
    prefixes = Counter()
    for group in repeats.values():
        for h1, h2 in ((20, 100), (100, 500)):
            if h1 in group and h2 in group:
                _check_prefix(group[h1], group[h2])
                prefixes[f"{h1}_in_{h2}"] += 1
    check(prefixes["20_in_100"] == 5, "Missing matched oracle prefix")
    for env in ENVS:
        check(registry["teachers"][(env, 42)][0] != registry["teachers"][(env, 202709)][0],
              "Training data seeds share an observer stream")
    audit["prefix_equivalence"] = dict(prefixes)
    # With exact linear dynamics, the mixed objective has no extra information.
    # Distinct execution hashes warn against reading small effects as new control.
    control = []
    for key, group in sorted(repeats.items()):
        env, schedule, length, arm = key
        if arm != Arm("linear", "anchor"):
            continue
        base = repeats[env, schedule, length, Arm("linear")]
        for h, m in sorted(group.items()):
            reference, mixed = base[h]["action_sha256"], m["action_sha256"]
            control.append(dict(env=env, schedule=schedule, horizon=h, original=reference,
                                anchor=mixed, identical=reference == mixed))
    check(len(control) == 6, "Incomplete Linear anchor comparison")
    audit["linear_anchor_action_hashes"] = control
    digest = hashlib.sha256()
    for eid, job in sorted(jobs.items()):
        evidence = (eid, job["configuration"], job["metrics"], job["source_sha256"], job["git_commit"])
        digest.update((json.dumps(evidence, sort_keys=True, allow_nan=False)+"\n").encode())
    audit["outcome_sha256"] = digest.hexdigest()
    audit["registered_id_sha256"] = hashlib.sha256("\n".join(sorted(jobs)).encode()).hexdigest()
    audit["invariants_checked"] = {name: len(v) for name, v in sorted(registry.items())}
    audit["comparisons"] = [dict(env=e, ds=d, anchor_id=a, filter_id=f,
                                 teacher_stream=registry["teachers"][e, d][0],
                                 teacher_rows=registry["teachers"][e, d][1],
                                 gate_training=registry["training"][e, d])
                            for (e, d), (a, f) in sorted(registry["anchors"].items())]
    return table, catalog


def _panels(setting, group, h):
    panels = {}
    for arm, records in group.items():
        assembled = Group()
        for record in records:
            cfg = record["configuration"]
            assembled.add(cfg["ds"], _seed(cfg), record["metrics"], record["experiment_id"])
        panel = assembled.horizon(h, expected_n=setting.n)
        ds = DATASETS if setting.suite == "mechanism" else (42,)
        seeds = tuple(TRAIN) if setting.suite == "mechanism" else (101,)
        check(panel.ids == ds and panel.seeds == (seeds if arm.learned else (42,)),
              f"Unexpected data or training labels for {setting} {arm}")
        if panels:
            _paired(panel, next(iter(panels.values())))
        panels[arm] = panel
    return panels


def _paired(a: Panel, b: Panel):
    check(a.ids == b.ids and a.pairs == b.pairs and same(a.J0, b.J0),
          "Unmatched inputs, schedule, masks or denominators")
    check(a.seeds == b.seeds or min(len(a.seeds), len(b.seeds)) == 1, "Unmatched training labels")

class Intervals:
    """Couple bootstrap draws across estimands without forming one unbounded tensor."""

    def __init__(self, B, chunk=128):
        check(B > 0 and chunk > 0, "Positive resampling budget required")
        self.B, self.chunk = B, chunk
        self.pending = defaultdict(list)
        self.count = 0

    def add(self, row, features, tail=None):
        shape = None
        for name, array in features.items():
            row[name] = None if array is None else mean(array)
            row[name+"_lo"] = row[name+"_hi"] = None
            if array is not None:
                shape = shape or array.shape
                check(array.shape == shape and array.ndim == 3, "Expected balanced D x S x N contrasts")
        check(shape is not None, "Empty inference row")
        if tail is not None:
            check(tail.shape == shape, "Tail dimension mismatch")
            for label in ("worst10_pct", "cvar10_pct"):
                row[label] = row[label+"_lo"] = row[label+"_hi"] = None
        self.pending[shape].append((row, features, tail))

    def finish(self):
        for shape, rows in self.pending.items():
            width = max(len(x[1])+2 for x in rows)
            size = max(1, self.chunk//width)
            for start in range(0, len(rows), size):
                items = rows[start:start+size]
                linear, tails = {}, []
                for j, (_, features, tail) in enumerate(items):
                    for name, x in features.items():
                        linear[f"{j}.{name}"] = x
                    if tail is not None:
                        tails.append((f"{j}.", tail))
                stats = _estimates(linear, shape, self.B, DEFAULT_SEED, tails=tails)
                stats.pop("design")
                for key, value in stats.items():
                    idx, metric = key.split(".", 1)
                    row = items[int(idx)][0]
                    row[metric] = value["estimate"]
                    if value["ci95"] is not None:
                        row[metric+"_lo"], row[metric+"_hi"] = value["ci95"]
                        self.count += 1
        self.pending.clear()


def _diagnostics(records):
    # These are full-run, equal-size means. The lightweight CPU archive has
    # no trajectory-resolved reconstruction errors, gradients or timings.
    values = {("gain_norm" if k == "gain" else k): mean([row["metrics"].get(k) for row in records])
              for k in TELEMETRY}
    values["one_step_gap"] = diff(values["realized_one"], values["predicted_one"])
    return values


def _raw(g, cost, zero, physical, latent, numerical, field, action):
    valid = np.isfinite(g)
    adverse = ~valid | (g < 0.)
    return dict(n_total=int(g.size), n_nonfinite=int((~valid).sum()),
                n_nonfinite_cost=int((~np.isfinite(cost)).sum()),
                n_invalid_zero=int(((~np.isfinite(zero)) | (zero <= 0.)).sum()),
                n_negative_finite=int((valid & (g < 0.)).sum()),
                n_physical=int(physical.sum()), n_latent=None if latent is None else int(latent.sum()),
                n_numerical=int(numerical.sum()), n_adverse=int(adverse.sum()),
                mean_zero_cost=mean(zero), mean_field_cost=mean(field), mean_effort=mean(action),
                finite_only_gain=mean(g[valid]) if not valid.all() else None,
                median_gain=float(np.median(g)) if valid.all() else None,
                min_finite_gain=float(g[valid].min()) if valid.any() else None,
                max_finite_gain=float(g[valid].max()) if valid.any() else None)


def _summarize(setting, arm, h, panel, records, ci):
    g = panel.gain
    row = dict(**setting.labels(h), arm=arm.name, model=arm.model, variant=arm.variant,
               steps=arm.budget, length=3 if setting.suite == "oracle" else 6 if arm.budget else 0,
               datasets="|".join(map(str, panel.ids)), training="|".join(map(str, panel.seeds)), n=setting.n,
               **_raw(g, panel.J, panel.J0, panel.physical, panel.latent,
                      panel.numerical, panel.field, panel.action))
    valid = np.isfinite(g)
    features = dict(mean_cost=panel.J, gain_pct=g, negative_rate=g < 0 if valid.all() else None,
                    adverse_rate=(g < 0) | ~valid, nonfinite_rate=~valid, physical_rate=panel.physical,
                    latent_rate=panel.latent, numerical_rate=panel.numerical)
    if ci is not None:
        ci.add(row, features, tail=g)
    else:
        row.update({k: None if a is None else mean(a) for k, a in features.items()})
        if valid.all():
            w, c = _tail(g)
            row.update(worst10_pct=mean(w), cvar10_pct=mean(c))
        else:
            row.update(worst10_pct=None, cvar10_pct=None)
    first = Counter()
    for rec in records:
        m = rec["metrics"]
        for i, time in enumerate(m["first_nonfinite"]):
            if 0 < time <= h:
                first[MODULES[m["first_module"][i]]] += 1
    check(sum(first.values()) == row["n_numerical"], "Wrong first numerical counts")
    row.update({"first_"+name: first[name] for name in MODULES[1:]})
    diagnostics = _diagnostics(records)
    row.update(diagnostics if h == setting.terminal else {k: None for k in diagnostics})
    return row


def _replication(record, setting, arm):
    c, m = record["configuration"], record["metrics"]
    gp = Group()
    gp.add(c["ds"], _seed(c), m, record["experiment_id"])
    p = gp.horizon(setting.terminal)
    row = _summarize(setting, arm, setting.terminal, p, [record], None)
    row.update(experiment_id=record["experiment_id"], model_seed=c["seed"],
               observer_seed=c.get("observer_seed"))
    return row


def _effect(arms, weights, rows, ci):
    """A signed paired effect, allowing a single fixed fit on one or more sides."""
    check(len(arms) == len(weights) == len(rows) and sum(weights) == 0, "Expected a balanced contrast")
    ref = max(arms, key=lambda p: len(p.seeds))
    for other in arms:
        _paired(other, ref)
    shape = ref.J.shape

    def combined(values):
        if any(v is None for v in values):
            return None
        return sum((w*np.asarray(v, dtype=float) for w, v in zip(weights, values)),
                   np.zeros(shape, dtype=float))

    g = [a.gain for a in arms]
    delta = combined(g)
    valid = np.isfinite(delta)
    check(delta.shape == shape, "Invalid broadcast")
    cost = combined([a.J for a in arms])
    row = dict(datasets=len(ref.ids), training_labels=len(ref.seeds), n=shape[-1],
               n_pairs=int(delta.size), n_undefined=int((~valid).sum()),
               finite_only_delta_pp=mean(delta[valid]) if not valid.all() else None)
    ci.add(row, dict(delta_gain_pp=delta, absolute_saving=-cost,
                     positive_rate=delta > 0. if valid.all() else None,
                     tie_rate=delta == 0. if valid.all() else None,
                     delta_adverse=combined([(x < 0) | ~np.isfinite(x) for x in g]),
                     delta_nonfinite=combined([~np.isfinite(x) for x in g]),
                     delta_physical=combined([a.physical for a in arms]),
                     delta_numerical=combined([a.numerical for a in arms]),
                     delta_latent=combined([a.latent for a in arms])))
    for key in ("rel_l2", "control_error", "saturation", "action_norm", "planning_ms"):
        entries = [r.get(key) for r in rows]
        row["delta_"+key] = None if None in entries else sum(v*w for v, w in zip(entries, weights))
    return row


def _contrasts(setting, panels):
    """Yield each named comparison once per scenario, without substituting missing cells."""
    known = set(panels)
    made = set()

    def test(label, *terms):
        # Alternating signs give A-B, (A-B)-(C-D), and the three-way interaction.
        if not all(arm in known for arm in terms):
            return
        if terms in made:
            return
        made.add(terms)
        weights = {2: (1, -1), 4: (1, -1, -1, 1), 8: (1, -1, -1, 1, -1, 1, 1, -1)}[len(terms)]
        yield label, terms, weights

    if setting.suite == "oracle":
        exact = Arm("oracle", "true_solver", 2)
        for model in METHODS:
            a, z = Arm(model, "adaptive", 2), Arm(model, "projection", 2)
            yield from test("projection", z, a)
            yield from test("solver_vs_pod", exact, z)
            yield from test("solver_vs_deployed", exact, a)
            if model != "linear":
                yield from test("model_x_projection", z, a, Arm("linear", "projection", 2),
                                Arm("linear", "adaptive", 2))
                for mode in ("adaptive", "projection"):
                    yield from test("model", Arm(model, mode, 2), Arm("linear", mode, 2))
        return

    for m in METHODS:
        base = Arm(m)
        observed = sorted(a for a in known if a.model == m)
        for a in observed:
            if a == base:
                continue
            if a.variant == "adaptive":
                yield from test("budget", a, base)
            elif a.variant in FILTERS or a.variant in ("fixed0", "adaptive0", "alternate", "mix0.25",
                                                        "mix0.75", "projection"):
                yield from test("filter", a, Arm(m, "adaptive", a.budget))
            elif a.variant in POLICIES:
                yield from test("planner", a, base)
            elif a.variant.startswith("scale_"):
                yield from test("scale", a, base)
            elif a.variant.startswith(("observer_", "subspace_")):
                yield from test("replace", a, base)
            elif a.variant.startswith("gate_"):
                yield from test("gate", a, base)
                yield from test("gate_vs_fixed", a, Arm(m, "fixed"))
            elif a.variant.startswith("work_"):
                yield from test("work", a, base)
                yield from test("work_matched_scale", a, Arm(m, a.variant.replace("work_", "scale_")))
            else:
                raise ValueError("Unexpected arm "+a.name)
        for low, high in zip(BUDGETS, BUDGETS[1:]):
            yield from test("budget_adjacent", Arm(m, "adaptive", high), Arm(m, "adaptive", low))
        for high, low in ((40, 1), (40, 20), (20, 2), (6, 1)):
            yield from test("budget_endpoint", Arm(m, "adaptive", high), Arm(m, "adaptive", low))
        for variant in FILTERS:
            for high, low in ((20, 2), (20, 6), (6, 2)):
                yield from test("budget_with_filter", Arm(m, variant, high), Arm(m, variant, low))
                yield from test("filter_x_budget", Arm(m, variant, high), Arm(m, "adaptive", high),
                                Arm(m, variant, low), Arm(m, "adaptive", low))
                for ref in (["linear", "free"] if m == "ph" else ["linear"] if m != "linear" else []):
                    yield from test("model_x_budget", Arm(m, "adaptive", high), Arm(m, "adaptive", low),
                                    Arm(ref, "adaptive", high), Arm(ref, "adaptive", low))
                    yield from test("model_x_filter_x_budget", Arm(m, variant, high), Arm(m, "adaptive", high),
                                    Arm(m, variant, low), Arm(m, "adaptive", low),
                                    Arm(ref, variant, high), Arm(ref, "adaptive", high),
                                    Arm(ref, variant, low), Arm(ref, "adaptive", low))
        yield from test("initial_x_later", Arm(m, "fixed"), Arm(m, "adaptive0"), Arm(m, "fixed0"), base)
        yield from test("initial", Arm(m, "fixed"), Arm(m, "adaptive0"))
        yield from test("later", Arm(m, "fixed"), Arm(m, "fixed0"))
        for left, right, category in (
            ("gate_task", "gate_state", "gate_loss"),
            ("observer_contrast", "observer_state", "observer_loss"),
            ("subspace_contrast", "subspace_state", "subspace_loss"),
            ("subspace_state", "observer_state", "subspace_vs_full_state"),
            ("subspace_contrast", "observer_contrast", "subspace_vs_full_contrast"),
            ("scale_0.25", "scale_0.5", "quarter_vs_half"),
        ):
            yield from test(category, Arm(m, left), Arm(m, right))
            if m != "linear":
                yield from test("model_x_"+category, Arm(m, left), Arm(m, right),
                                Arm("linear", left), Arm("linear", right))
        yield from test("space_x_loss", Arm(m, "subspace_contrast"), Arm(m, "subspace_state"),
                        Arm(m, "observer_contrast"), Arm(m, "observer_state"))
        for comp in (["linear", "free", "gru"] if m == "ph" else (["linear"] if m != "linear" else [])):
            for a in observed:
                b = Arm(comp, a.variant, a.budget)
                yield from test("model", a, b)
                if a == base:
                    continue
                if comp == "linear":
                    yield from test("joint_vs_linear", a, Arm("linear"))
                ref = a.budget if a.variant != "adaptive" and a.budget else 6
                yield from test("model_x_intervention", a, Arm(m, "adaptive", ref),
                                b, Arm(comp, "adaptive", ref))


def _analyze(table, B):
    ci = Intervals(B)
    arms, effects, interactions, repetitions, prefixes = [], [], [], [], []
    for setting, group in sorted(table.items()):
        print("Assembling", setting, len(group), flush=True)
        if setting.suite == "mechanism":
            for arm, jobs in sorted(group.items()):
                repetitions.extend(_replication(job, setting, arm) for job in jobs)
        for h in (20, 50, 100, 200, 500):
            if h > setting.terminal:
                continue
            primary = (h == setting.terminal or (setting.suite == "oracle" and h == 20)
                       or (setting.suite == "mechanism" and h in (20, 100)))
            panels = _panels(setting, group, h)
            rows = {}
            for arm, panel in sorted(panels.items()):
                rows[arm] = _summarize(setting, arm, h, panel, group[arm], ci if primary else None)
            if not primary:
                prefixes.extend(rows.values())
                continue
            arms.extend(rows.values())
            for label, terms, weights in _contrasts(setting, panels):
                names = [r.name for r in terms]
                result = _effect([panels[a] for a in terms], weights, [rows[a] for a in terms], ci)
                result.update(**setting.labels(h), family=label, terms=len(terms),
                              **{f"arm_{i+1}": name for i, name in enumerate(names)})
                (effects if len(terms) == 2 else interactions).append(result)
    print("Paired bootstrap", B, "draws", len(arms), "arms", len(effects), "comparisons",
          len(interactions), "interactions", flush=True)
    ci.finish()
    return dict(arms=arms, pairs=effects, interactions=interactions, prefixes=prefixes,
                mechanism_runs=repetitions), ci.count


def _budgets(arms):
    """Descriptive paths of *different* controllers, evaluated on matched exogenous inputs."""
    indexed = {(a["env"], a["horizon"], a["model"], a["steps"]): a for a in arms
               if a["suite"] in ("screen100", "screen500") and a["variant"] == "adaptive"}
    keys = ("predicted", "predicted_one", "realized_one", "one_step_gap", "mean_cost", "gain_pct",
            "gain_pct_lo", "gain_pct_hi", "n_nonfinite", "adverse_rate", "action_norm", "saturation",
            "gradient_first", "gradient_last", "planning_ms")
    paths = []
    for env in ENVS:
        for h in (100, 500):
            for m in METHODS:
                previous = None
                for k in BUDGETS:
                    item = indexed[env, h, m, k]
                    path = {key: item[key] for key in ("suite", "env", "schedule", "horizon", "model", "steps", *keys)}
                    if previous is not None:
                        path["previous_steps"] = previous["steps"]
                        for key in ("predicted", "predicted_one", "realized_one", "gain_pct", "mean_cost"):
                            path["change_"+key] = diff(item[key], previous[key])
                        for kind in ("predicted", "predicted_one"):
                            dx, dy = path["change_"+kind], path["change_realized_one"]
                            path[kind+"_down_realized_up"] = None if None in (dx, dy) else int(dx < 0 < dy)
                    paths.append(path)
                    previous = item
    return paths


def _format(x):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        check(math.isfinite(x), "Unexpected nonfinite report cell")
        return f"{x:.9g}"
    return x


def _csv(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    first = ["suite", "env", "schedule", "horizon", "family", "terms"] + [f"arm_{k}" for k in range(1, 9)]
    columns = [k for k in first if k in columns]+[k for k in columns if k not in first]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format(v) for k, v in row.items()})


def build(root, supplement, include_ks_state, B, dest):
    jobs, membership, audit = _read(root, supplement, include_ks_state)
    table, catalog = _assemble(jobs, membership, audit)
    result, intervals = _analyze(table, B)
    result["jobs"] = catalog
    result["budget_paths"] = _budgets(result["arms"])
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in result.items():
        path = dest/(name+".csv")
        _csv(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    audit.update(B=B, defined_intervals=intervals, files=files)
    (dest/"audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return result, audit

NAMES = dict(ks="KS", jets="Jets", turb="Turb", linear="Linear", free="Free", gru="GRU", ph="pH")
COLORS = dict(linear="#355D99", free="#A65A22", gru="#7A498E", ph="#007A6D")
MARKERS = dict(linear="o", free="s", gru="^", ph="D")
PLOT_ORDER = ("linear", "free", "gru", "ph")


def _numbers(result):
    """Read only the numerical fields used by figures. Works on fresh rows and saved CSV."""
    indexed = {}
    for r in result["arms"]:
        if r["suite"] == "oracle":
            continue
        key = r["suite"], r["env"], int(r["horizon"]), r["arm"]
        check(key not in indexed, "Ambiguous display row")
        indexed[key] = {k: float(r[k]) if r[k] not in (None, "") else np.nan for k in
                        ("gain_pct", "gain_pct_lo", "gain_pct_hi", "adverse_rate", "nonfinite_rate",
                         "n_nonfinite", "n_total")}
    return indexed


def _budget_chart(values, plt, directory, preview):
    """Each point is a complete closed-loop job, independent of every other budget."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 9.4), facecolor="white")
    fig.subplots_adjust(top=.805, bottom=.145, left=.133, right=.974, wspace=.235, hspace=.25)
    dark, note = "#172F43", "#435C6E"
    fig.text(.024, .95, "MPC budget and closed-loop control", color=dark, weight="bold", size=20)
    fig.text(.024, .908, "One development dataset   ·   16 matched trajectories   ·   "
             "Six-step plans with recursive filtering   ·   Independent optimizer budgets", color=note, size=11)
    handles = [Line2D([0], [0], lw=1.7, marker=MARKERS[m], color=COLORS[m], label=NAMES[m], markersize=5)
               for m in PLOT_ORDER]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.992, .989), frameon=False,
               ncol=4, fontsize=10, handlelength=1.6, columnspacing=1.2)
    configs = ((100, "gain_pct", "Gain (%)"), (500, "gain_pct", "Gain (%)"),
               (500, "nonfinite_rate", "Invalid (%)"))
    for col, env in enumerate(ENVS):
        for row, (h, field, label) in enumerate(configs):
            ax = axes[row, col]
            if not row:
                ax.set_title(NAMES[env], pad=12, size=14, color=dark, weight="bold")
            if not col:
                box = ax.get_position()
                center = (box.y0+box.y1)*.5
                fig.text(.022, center+.01, f"H{h}", color=dark, weight="bold", size=11)
                fig.text(.022, center-.013, label, color=note, size=10)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.65, color="#DFE7E9")
            ax.tick_params(colors=note, labelsize=9, length=0, pad=5)
            for border in ax.spines.values():
                border.set_visible(False)
            has_data = False
            for j, model in enumerate(PLOT_ORDER):
                cells = [values[f"screen{h}", env, h, Arm(model, "adaptive", k).name] for k in BUDGETS]
                y = np.array([r[field] for r in cells])
                has_data |= bool(np.isfinite(y).any())
                x = np.arange(len(BUDGETS))+(j-1.5)*.058
                ax.plot(x, y*(100. if field == "nonfinite_rate" else 1.), color=COLORS[model], lw=1.6,
                        marker=MARKERS[model], markeredgewidth=.55, markeredgecolor="white", markersize=5)
            ax.set_xlim(-.29, 6.29)
            ax.set_xticks(range(len(BUDGETS)), labels=[str(k) for k in BUDGETS])
            if row != 2:
                ax.tick_params(labelbottom=False)
            if not has_data:
                ax.set_yticks([])
                ax.text(.5, .54, "No complete gain mean", ha="center", transform=ax.transAxes,
                        weight="bold", color=dark, size=11)
                ax.text(.5, .39, "All 28 arms had an invalid trajectory.", ha="center",
                        transform=ax.transAxes, size=9.5, color=note)
                ax.set_facecolor("#F1F5F6")
            elif field == "nonfinite_rate":
                ax.set_ylim(-4, 104)
                ax.set_yticks([0, 25, 50, 75, 100])
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                if ax.get_ylim()[0] < 0 < ax.get_ylim()[1]:
                    ax.axhline(0., color="#879CAA", lw=.85, zorder=1)
    fig.text(.55, .087, "Projected Adam updates per physical step", ha="center", color=dark, size=11)
    fig.text(.024, .047, "Gain compares total cost with zero action on each trajectory. A missing point "
             "means at least one gain is nonfinite.", color=note, size=9.5)
    fig.text(.024, .023, "Invalid rates retain every trajectory in the denominator. "
             "The gain axes have separate scales. Markers are offset for readability.", color=note, size=9.5)
    fig.savefig(directory/"budgets.svg", metadata={"Date": None})
    if preview:
        fig.savefig(directory/"budgets.png", dpi=105)
    plt.close(fig)


def _mechanism_chart(values, plt, directory, preview):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    labels = [("adaptive", "Recursive"), ("fixed", "Fixed"), ("gate_state", "Gate, state"),
              ("gate_task", "Gate, task"), ("scale_0.5", "Half action"), ("scale_0.25", "Quarter action"),
              ("observer_state", "Full, state"), ("observer_contrast", "Full, contrast"),
              ("subspace_state", "Subspace, state"), ("subspace_contrast", "Subspace, contrast")]
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 10.6), facecolor="white")
    fig.subplots_adjust(left=.171, right=.98, bottom=.115, top=.821, wspace=.09, hspace=.325)
    dark, note = "#162F43", "#4A6173"
    fig.text(.023, .958, "Which intervention transfers across dynamics?", color=dark, weight="bold", size=20)
    fig.text(.023, .924, "H500   ·   Two development datasets   ·   64 trajectories per dataset   ·   "
             "Three learned fits or one fixed Linear fit per dataset", color=note, size=11)
    fig.text(.023, .883, "Mean gain relative to zero action (%)", color=dark, weight="bold", size=12)
    fig.text(.023, .477, "Negative or nonfinite gain (%)", color=dark, weight="bold", size=12)
    success = LinearSegmentedColormap.from_list("gain", ["#994218", "#FDFBF7", "#006B6A"])
    risk = LinearSegmentedColormap.from_list("risk", ["#EDF6F8", "#F4C284", "#933824"])
    for row, (key, cmap, norm) in enumerate([("gain_pct", success, Normalize(-110., 110., clip=True)),
                                             ("adverse_rate", risk, Normalize(0., 100., clip=True))]):
        for col, env in enumerate(ENVS):
            ax = axes[row, col]
            ax.axis("off")
            ax.set_xlim(0, 4)
            ax.set_ylim(len(labels), 0)
            ax.text(.5, 1.102, NAMES[env], transform=ax.transAxes, size=12.5, color=dark, weight="bold",
                    ha="center", va="bottom")
            for j, model in enumerate(PLOT_ORDER):
                ax.text(j+.5, -.22, NAMES[model], size=10, color=note, ha="center", va="bottom")
            for i, (variant, title) in enumerate(labels):
                if not col:
                    ax.text(-.12, i+.5, title, color=dark, ha="right", va="center", size=9.5)
                for j, model in enumerate(PLOT_ORDER):
                    arm = values.get(("mechanism", env, 500, Arm(model, variant).name))
                    ink = dark
                    if arm is None:
                        fill, text = "#F6F8F9", "—"
                    elif not np.isfinite(arm[key]):
                        fill, text = "#DEE5E9", f"×{int(arm['n_nonfinite'])}"
                    else:
                        v = arm[key]*(100. if row else 1.)
                        fill, text = cmap(norm(v)), f"{v:.1f}".replace("-", "−")
                        if (not row and abs(v)>67.) or (row and v>79.):
                            ink = "white"
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fill, linewidth=1., edgecolor="white"))
                    ax.text(j+.5, i+.5, text, color=ink, size=9.5, va="center", ha="center")
    fig.text(.023, .068, "×n marks n undefined gains, so the full mean is unavailable. "
             "A dash marks an untested arm. Every failure remains in the risk denominator.", size=9.3, color=note)
    fig.text(.023, .042, "Full replaces the entire posterior. Subspace replaces only the actuator coordinates. "
             "The two losses use identical observer training streams.", size=9.3, color=note)
    fig.text(.023, .016, "A fixed Linear predictor with a trained observer uses three observer labels. "
             "Other Linear arms use one fit. Expanded subspace tests cover KS only.", size=9.3, color=note)
    fig.savefig(directory/"mechanisms.svg", metadata={"Date": None})
    if preview:
        fig.savefig(directory/"mechanisms.png", dpi=105)
    plt.close(fig)


def _figures(result, directory, preview=False):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    values = _numbers(result)
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                                "svg.hashsalt": "wm-pde-planner-cpu", "axes.unicode_minus": True}):
        _budget_chart(values, plt, directory, preview)
        _mechanism_chart(values, plt, directory, preview)
    for filename in ("budgets.svg","mechanisms.svg"):
        path = directory/filename
        text = "\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines())
        path.write_bytes((text+"\n").encode("utf-8"))


def _reference_cell(row, key, reference):
    for suffix, value in zip(("", "_lo", "_hi"),
                             [reference["estimate"], *(reference["ci95"] or [None, None])]):
        actual = row[key+suffix]
        if value is None:
            check(actual == "", f"Expected missing {key+suffix}, found {actual}")
        else:
            check(actual and math.isclose(float(actual), value, rel_tol=1.e-7, abs_tol=1.e-8),
                  f"Mismatch in {key+suffix}, found {actual}, expected {value}")


def _verify(root, supplement, include_ks_state, B, dest):
    """Recheck raw inputs and table hashes, then refit representative intervals one at a time."""
    from xml.etree import ElementTree

    jobs, membership, derived = _read(root, supplement, include_ks_state)
    table, _ = _assemble(jobs, membership, derived)
    derived["B"] = B
    audit = json.loads((dest/"audit.json").read_text(encoding="utf-8"))
    for key, value in derived.items():
        check(audit[key] == value, "Raw inputs differ for "+key)
    names = {"arms", "jobs", "prefixes", "budget_paths", "pairs", "interactions", "mechanism_runs"}
    check(set(audit["files"]) == {s+".csv" for s in names}, "Incomplete archive")
    contents = {}
    for name in sorted(names):
        path = dest/(name+".csv")
        info = audit["files"][path.name]
        check(hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], "Changed "+path.name)
        with path.open(encoding="utf-8", newline="") as f:
            contents[name] = list(csv.DictReader(f))
        check(len(contents[name]) == info["rows"], "Row mismatch in "+path.name)
    check(sorted(r["experiment_id"] for r in contents["jobs"]) == sorted(jobs), "Job set mismatch")
    check(_screen_tables(contents["arms"]) == (dest/"screens.md").read_text(encoding="utf-8"),
          "Screen tables differ from raw arm means")
    for name in ("budgets.svg", "mechanisms.svg"):
        check(ElementTree.parse(dest/name).getroot().tag.endswith("}svg"), "Bad figure "+name)

    # Include both conditional pilot and crossed designs, invalid outcomes, a
    # privileged comparison, and a fixed predictor with three observer labels.
    cases = [
        ("screen100", "ks", "stationary", 100, Arm("ph", "fixed", 20), Arm("ph", "adaptive", 20)),
        ("screen500", "jets", "multi_jump", 500, Arm("gru", "adaptive", 40), Arm("gru")),
        ("oracle", "turb", "drift", 20, Arm("oracle", "true_solver", 2), Arm("ph", "projection", 2)),
        ("mechanism", "ks", "stationary", 500, Arm("ph", "subspace_contrast"), Arm("ph", "observer_contrast")),
        ("mechanism", "jets", "multi_jump", 500, Arm("linear", "observer_contrast"), Arm("linear")),
        ("mechanism", "turb", "multi_jump", 500, Arm("ph", "scale_0.25"), Arm("linear", "scale_0.25")),
    ]
    if include_ks_state:
        cases.append(("mechanism", "ks", "stationary", 500,
                      Arm("ph", "subspace_contrast"), Arm("ph", "subspace_state")))

    def index(row):
        return row["suite"], row["env"], row["schedule"], int(row["horizon"])

    arms = {(*index(r), r["arm"]): r for r in contents["arms"]}
    pairs = {(*index(r), r["arm_1"], r["arm_2"]): r for r in contents["pairs"]}
    check(len(arms) == len(contents["arms"]) and len(pairs) == len(contents["pairs"]), "Duplicate rows")
    for suite, env, schedule, h, a, b in cases:
        key = suite, env, schedule, h
        setting = Setting(suite, env, schedule)
        panels = _panels(setting, table[setting], h)
        row = arms[(*key, a.name)]
        ref = panels[a].summarize(B)
        for label, target in (("mean_cost", "mean_cost"), ("gain_pct", "mean_gain_pct"),
                              ("cvar10_pct", "cvar10_pct"), ("worst10_pct", "worst10_pct"),
                              ("adverse_rate", "negative_or_nonfinite_rate"),
                              ("physical_rate", "physical_failure_rate"), ("latent_rate", "latent_failure_rate")):
            _reference_cell(row, label, ref[target])
        comp = pairs[(*key, a.name, b.name)]
        direct = panels[a].compare(panels[b], B)
        for label, target in (("delta_gain_pp", "delta_gain_pp"), ("absolute_saving", "absolute_cost_saving"),
                              ("positive_rate", "win_rate"), ("delta_adverse", "delta_negative_or_nonfinite_rate"),
                              ("delta_nonfinite", "delta_nonfinite_rate"), ("delta_latent", "delta_latent_failure_rate")):
            _reference_cell(comp, label, direct[target])
    print("Verified", len(jobs), "raw jobs,", len(names), "tables, 2 SVGs and", len(cases),
          "individually recomputed paired comparisons.")


def _screen_tables(arms):
    """Compact, complete grids for the 16-trajectory screens, including the invalid cells."""
    rows = {}
    for r in arms:
        if r["suite"] == "mechanism":
            continue
        key = r["suite"], r["env"], r["schedule"], int(r["horizon"]), r["arm"]
        check(key not in rows, "Duplicate grid key")
        rows[key] = r
    displayed = set()
    lines = ["# 十六条轨迹的完整筛选表", "",
             "本表按实际配方分开显示各项对照。各格为相对零控制的平均收益百分比 / 负收益或非有限收益条数。"
             "×n 表示 n 条非有限收益使完整均值无定义，斜杠后仍显示全部不良结果数。"
             "每个分母均为 16。有限极值照录。各表有共享配置，不能将总格数视为独立试验数。", "",
             "数据种子 42。KS 采用平稳系统，Jets 与 Turb 默认采用多次跳变。"
             "仅末表另列漂移。各配置的原始成本、尾部及点态区间见 [arms.csv](arms.csv)，"
             "差值见 [pairs.csv](pairs.csv)。[返回解释](README.md)", ""]

    def scores(suite, env, h, variants, schedule=None):
        if schedule is None:
            schedule = "stationary" if env == "ks" else "multi_jump"
        cells = []
        for a in variants:
            key = suite, env, schedule, h, a.name
            r = rows[key]
            displayed.add(key)
            if r["gain_pct"] in ("", None):
                label = "×"+str(r["n_nonfinite"])
            else:
                gain = float(r["gain_pct"])
                label = (f"{gain:.3g}" if abs(gain) >= 1000. else f"{gain:.1f}").replace("-", "−")
            cells.append(label+" / "+str(r["n_adverse"]))
        return cells

    def line(values):
        lines.append("| "+" | ".join(map(str, values))+" |")

    def title(text, note, headers, left):
        lines.extend(("## "+text, "", note, ""))
        line(headers)
        line(["---"]*left+["---:"]*(len(headers)-left))

    title("冻结动力学后更换同化规则", "H100。步数为每次重规划的优化次数。混合列采用一半递推和一半固定增益。",
          ["系统", "模型", "步数", "递推", "固定", "重置先验", "仅首帧同化", "新息截断", "混合"], 2)
    for env in ENVS:
        for model in ("linear", "free", "ph"):
            for budget in (2, 6, 20):
                options = [Arm(model, v, budget) for v in ("adaptive", *FILTERS)]
                line([NAMES[env], NAMES[model], budget, *scores("screen100", env, 100, options)])
    lines.append("")
    title("首帧与后续更新", "H100。每次优化 6 步。两端均值与首表共用配置。λ 为递推增益权重。",
          ["系统", "模型", "全递推", "首帧固定", "首帧递推", "全固定", "λ=0.25", "λ=0.5", "λ=0.75"], 2)
    for env in ENVS:
        for model in ("linear", "free", "ph"):
            options = [Arm(model, v) for v in ("adaptive", "fixed0", "adaptive0", "fixed", "mix0.25", "mix0.5", "mix0.75")]
            line([NAMES[env], NAMES[model], *scores("screen100", env, 100, options)])
        recursive, fixed = scores("screen100", env, 100, [Arm("gru"), Arm("gru", "fixed")])
        line([NAMES[env], "GRU", recursive, "—", "—", fixed, "—", "—", "—"])
    lines.extend(("", "横线标记未运行的配置。", ""))
    title("更改优化预算", "每个单元独立重规划，均使用递推增益。", ["系统", "模型", "H", *BUDGETS], 2)
    for env in ENVS:
        for model in METHODS:
            for h in (100, 500):
                options = [Arm(model, "adaptive", k) for k in BUDGETS]
                line([NAMES[env], NAMES[model], h, *scores(f"screen{h}", env, h, options)])
    lines.append("")
    title("控制器内部正则与回退", "每次优化 6 步。真实评估统一收取原始状态与动作代价。",
          ["系统", "模型", "H", "原始", "动作", "平滑", "信赖域", "不确定性", "线性混合", "回退"], 2)
    for env in ENVS:
        for model in METHODS:
            for h in (100, 500):
                options = [Arm(model, v) for v in ("adaptive", *POLICIES)]
                line([NAMES[env], NAMES[model], h, *scores(f"screen{h}", env, h, options)])
    lines.append("")
    title("短窗执行动作缩放", "H100。仅改变每次实际执行的首个动作。", ["系统", "模型", "原始", "×0.75", "×0.5", "×0.25"], 2)
    for env in ENVS:
        for model in METHODS:
            options = [Arm(model, v) for v in ("adaptive", "scale_0.75", "scale_0.5", "scale_0.25")]
            line([NAMES[env], NAMES[model], *scores("screen100", env, 100, options)])
    lines.append("")
    title("动作缩放和简化反馈", "H500。前五列在规划后缩放执行动作，末三列直接对递推估计的致动方向作反馈。",
          ["系统", "模型", "原始", "×0.75", "×0.5", "×0.25", "×0.1", "反馈 ×1", "反馈 ×0.5", "反馈 ×0.25"], 2)
    for env in ENVS:
        for model in METHODS:
            options = [Arm(model, v) for v in ("adaptive", "scale_0.75", "scale_0.5", "scale_0.25", "scale_0.1")]
            options.extend(Arm(model, "work_"+v, 0) for v in ("1", "0.5", "0.25"))
            line([NAMES[env], NAMES[model], *scores("screen500", env, 500, options)])
    lines.append("")
    title("更换增益和后验", "H500。扩展机制实验另见主报告。本表同时保留 Jets 和 Turb 的小样本子空间干预。",
          ["系统", "模型", "递推", "固定", "隔帧", "截断", "门控状态", "门控任务", "整状态 S",
           "整状态 C", "子空间 S", "子空间 C"], 2)
    for env in ENVS:
        for model in METHODS:
            options = [Arm(model, v) for v in ("adaptive", "fixed", "alternate", "clip", "gate_state",
                       "gate_task", "observer_state", "observer_contrast", "subspace_state", "subspace_contrast")]
            line([NAMES[env], NAMES[model], *scores("screen500", env, 500, options)])
    lines.extend(("", "S 使用 POD 状态监督，C 使用动作代价对比监督与 0.1 倍状态损失。", ""))
    title("pH 的其他同化筛选", "使用长度 6、优化 6 步。首列隔帧控制为 H100，其余为 H500。投影需要真实状态。",
          ["系统", "隔帧 H100", "重置先验", "仅首帧同化", "λ=0.25", "λ=0.5", "λ=0.75", "真实投影"], 1)
    for env in ENVS:
        options = [Arm("ph", v) for v in ("no_history", "no_update", "mix0.25", "mix0.5", "mix0.75", "projection")]
        line([NAMES[env], *scores("screen100", env, 100, [Arm("ph", "alternate")]),
              *scores("screen500", env, 500, options)])
    lines.append("")
    title("特权参考", "全部为长度 3、优化 2 步的配对闭环。各模型依次列出稀疏同化和真实场 POD 投影。",
          ["系统", "扰动", "H", *[NAMES[m]+t for m in METHODS for t in ("", " 投影")], "求解器"], 2)
    for env in ENVS:
        for schedule in (("stationary",) if env == "ks" else ("multi_jump", "drift")):
            for h in (20, 100):
                options = [Arm(m, v, 2) for m in METHODS for v in ("adaptive", "projection")]
                options.append(Arm("oracle", "true_solver", 2))
                line([NAMES[env], schedule, h, *scores("oracle", env, h, options, schedule)])
    check(displayed == set(rows), f"Omitted screen cells {sorted(set(rows)-displayed)[:3]}")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--supplement", type=Path,
                        help="Optional second results tree. Only the 24 KS state-subspace jobs are read.")
    parser.add_argument("--omit-ks-subspace-state", action="store_true",
                        help="Development only. Use an archive predating the additional KS controls.")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_B)
    parser.add_argument("--out", type=Path, default=Path("results/wave10_archive/planners"))
    parser.add_argument("--verify", action="store_true", help="Verify a completed report without rewriting it.")
    args = parser.parse_args()
    if args.supplement and args.omit_ks_subspace_state:
        parser.error("Choose either --supplement or --omit-ks-subspace-state")
    parameters = args.results, args.supplement, not args.omit_ks_subspace_state, args.bootstrap, args.out
    if args.verify:
        _verify(*parameters)
    else:
        if args.omit_ks_subspace_state:
            print("Development build without the 24 KS state-subspace jobs.", file=sys.stderr)
        result, audit = build(*parameters)
        _figures(result, args.out)
        with (args.out/"arms.csv").open(encoding="utf-8", newline="") as f:
            (args.out/"screens.md").write_text(_screen_tables(csv.DictReader(f)), encoding="utf-8")
        print("Wrote", audit["unique_jobs"], "jobs and", audit["defined_intervals"], "pointwise intervals to", args.out)


if __name__ == "__main__":
    main()
