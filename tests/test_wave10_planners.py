"""Protocol and paired-estimator tests for the CPU planner report."""
from __future__ import annotations

from copy import deepcopy
import os
import sys
import unittest

if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np

from pde_wm.wave10.records import Panel
from pde_wm.wave10.statistics import group_summary, paired_gain_summary, paired_summary
from scripts.summarize_wave10_planners import (
    BUDGETS, ENVS, METHODS, Arm, Intervals, Setting, _arm, _budgets, _check_prefix,
    _contrasts, _effect, _match, _paired, _reference_cell, _registered, _screen_tables, _seed, _setting, _summarize,
)


def panel(gains):
    g = np.array(gains, dtype=float)
    d, s, n = g.shape
    zero = np.arange(1, n+1, dtype=float)[None, None].repeat(d, axis=0)
    cost = zero*(1.-g/100.)
    bad = ~np.isfinite(cost)
    return Panel(ids=(42, 202709)[:d], seeds=(42,) if s == 1 else tuple(range(101, 101+s)),
                 pairs=tuple(((0, n, f"hash{i}"),) for i in range(d)), J=cost, J0=zero,
                 physical=bad, latent=bad.copy(), numerical=bad, field=cost*.9, action=cost*.1)


class CoverageTests(unittest.TestCase):
    def test_recipe_overlaps_are_deduplicated(self):
        jobs, membership, stages = _registered(True)
        self.assertEqual(stages["filter_cross"], 198)
        self.assertEqual(stages["oracle"], 50)
        self.assertEqual(stages["mechanism"], 528)
        self.assertEqual(stages["subspace_state"], 24)
        self.assertEqual(len(jobs), 1337)
        self.assertEqual(sum(stages.values())-len(jobs), 132)
        self.assertTrue(any(set(x) == {"filter_pilot", "filter_cross", "mpc_pilot"}
                            for x in membership.values()))
        self.assertEqual(len(_registered(False)[0]), 1313)

    def test_fixed_predictor_uses_observer_label_only_when_replaced(self):
        jobs, membership, _ = _registered(True)
        linear = [c for e, c in jobs.items() if c["env"] == "ks" and c["ds"] == 42
                  and "mechanism" in membership[e] and c["method"] == "linear"]
        originals = [c for c in linear if c["mode"] == "adaptive"]
        observers = [c for c in linear if c["mode"] == "observer"]
        self.assertEqual({_seed(c) for c in originals}, {42})
        self.assertEqual({_seed(c) for c in observers}, {101, 102, 103})
        self.assertTrue(all(c["seed"] == 42 and _arm(c).learned for c in observers))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            _seed(dict(mode="observer", method="ph", seed=102, observer_seed=101))

    def test_coverage_of_paired_and_three_way_contrasts(self):
        jobs, _, _ = _registered(True)
        for suite in ("screen100", "screen500", "mechanism", "oracle"):
            s = Setting(suite, "ks", "stationary")
            arms = {_arm(c) for c in jobs.values() if _setting(c) == s}
            definitions = list(_contrasts(s, arms))
            unique = {a for name, a, _ in definitions}
            self.assertEqual(len(definitions), len(unique))
            self.assertTrue(all(sum(w) == 0 and len(a) == len(w) for _, a, w in definitions))
            kinds = {name for name, _, _ in definitions}
            if suite == "mechanism":
                self.assertTrue({"space_x_loss", "gate_loss", "model_x_observer_loss",
                                 "subspace_vs_full_state"}.issubset(kinds))
            if suite == "screen100":
                self.assertTrue({"budget_endpoint", "model_x_filter_x_budget", "initial_x_later",
                                 "filter_x_budget"}.issubset(kinds))
                self.assertIn((Arm("ph", "fixed", 20), Arm("ph", "adaptive", 20)), unique)
                self.assertIn((Arm("ph", "fixed", 20), Arm("ph", "fixed", 2)), unique)
                self.assertIn((Arm("ph", "clip", 20), Arm("linear")), unique)
                self.assertEqual(sum(name == "model_x_filter_x_budget" for name, _, _ in definitions), 45)
                self.assertEqual(sum(name == "budget_with_filter" for name, _, _ in definitions), 45)
                self.assertEqual(sum(name == "filter_x_budget" for name, _, _ in definitions), 45)
            if suite == "screen500":
                self.assertIn((Arm("ph", "work_0.25", 0), Arm("ph", "scale_0.25")), unique)
            if suite == "oracle":
                self.assertIn((Arm("oracle", "true_solver", 2), Arm("ph", "projection", 2)), unique)

    def test_all_registered_pilot_arms_appear_in_display_tables(self):
        jobs, _, _ = _registered(True)
        rows = []
        for cfg in jobs.values():
            setting = _setting(cfg)
            if setting.suite == "mechanism" or cfg["horizon"] == 20:
                continue
            for h in ((20, 100) if setting.suite == "oracle" else (setting.terminal,)):
                rows.append(dict(**setting.labels(h), arm=_arm(cfg).name, gain_pct=None,
                                 n_nonfinite=2, n_adverse=7))
        self.assertEqual(len(rows), 825)
        text = _screen_tables(rows)
        self.assertIn("×2 / 7", text)
        with self.assertRaisesRegex(ValueError, "Omitted"):
            _screen_tables(rows+[{**rows[0], "arm": "unknown"}])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _screen_tables(rows+[rows[0]])

    def test_comparing_common_prefix_requires_same_inputs_outcomes_and_events(self):
        short = dict(horizon=20, input_id="a", evaluation_seed=74, offset=0, n=2, period=.5,
                     pde_dt=.1, pde_substeps=5, pair_id="h20", by_horizon={"20": {"gain": [5, None]}},
                     first_nonfinite=[-1, 19], first_physical=[-1, 19], first_latent=None,
                     first_module=[0, 7])
        long = deepcopy(short)
        long.update(pair_id="h100", horizon=100, first_nonfinite=[80, 19], first_physical=[80, 19],
                    first_module=[7, 7])
        _check_prefix(short, long)
        for key, value in (("first_module", [7, 1]), ("first_physical", [20, 19]),
                           ("input_id", "b"), ("by_horizon", {"20": {"gain": [5, 6]}})):
            with self.assertRaises(ValueError):
                _check_prefix(short, {**long, key: value})

    def test_invariant_cannot_change_between_jobs(self):
        cache = {}
        _match(cache, ("ks", "ph"), "held", "checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            _match(cache, ("ks", "ph"), "swapped", "checkpoint")


class StatisticsTests(unittest.TestCase):
    def test_crossed_paired_batch_matches_reference_and_direction(self):
        rng = np.random.default_rng(98)
        a, b = panel(rng.normal(7., 3., size=(2, 3, 17))), panel(rng.normal(size=(2, 1, 17)))
        x = Intervals(257)
        result = _effect([a, b], [1, -1], [dict(rel_l2=.5), dict(rel_l2=.2)], x)
        x.finish()
        ref = paired_summary(a.J, b.J, a.J0, physical_failure=a.physical, latent_failure=a.latent,
                             reference_physical_failure=b.physical, reference_latent_failure=b.latent, B=257)
        for key, refkey in (("delta_gain_pp", "delta_gain_pp"), ("absolute_saving", "absolute_cost_saving"),
                            ("positive_rate", "win_rate"), ("delta_adverse", "delta_negative_or_nonfinite_rate")):
            self.assertAlmostEqual(result[key], ref[refkey]["estimate"])
            np.testing.assert_allclose([result[key+"_lo"], result[key+"_hi"]], ref[refkey]["ci95"])
        self.assertAlmostEqual(result["delta_rel_l2"], .3)
        self.assertEqual(result["n_pairs"], 102)
        check = Intervals(7)
        fixed = _effect([b, b], [1, -1], [{}, {}], check)
        check.finish()
        self.assertEqual(fixed["n_pairs"], 34)
        self.assertEqual(fixed["tie_rate"], 1.)
        self.assertEqual(fixed["positive_rate"], 0.)

    def test_tails_include_fractional_boundary_and_unavailable_prefix_telemetry(self):
        g = np.array([[[float(i) for i in range(16)]]])
        p = panel(g)
        records = [dict(metrics=dict(first_nonfinite=[-1]*16, first_module=[0]*16,
                                     rel_l2=.7, predicted_one=2., realized_one=3.))]
        ci = Intervals(211)
        row = _summarize(Setting("screen500", "ks", "stationary"), Arm("linear"), 100, p, records, ci)
        full = _summarize(Setting("screen500", "ks", "stationary"), Arm("linear"), 500, p, records, ci)
        ci.finish()
        ref = group_summary(p.J, p.J0, B=211)
        self.assertAlmostEqual(row["cvar10_pct"], .375)
        self.assertAlmostEqual(row["worst10_pct"], .5)
        self.assertIsNone(row["rel_l2"])
        self.assertAlmostEqual(full["rel_l2"], .7)
        self.assertEqual(full["one_step_gap"], 1.)
        np.testing.assert_allclose([row["cvar10_pct_lo"], row["cvar10_pct_hi"]],
                                   ref["cvar10_pct"]["ci95"])

    def test_nonfinite_is_an_adverse_event_without_a_finite_mean_or_win(self):
        a = panel([[[1., 3., -1., np.nan]]])
        b = panel([[[0., 0., 0., 1.]]])
        b.latent = None
        events = [dict(metrics=dict(first_nonfinite=[-1, -1, -1, 50], first_module=[0, 0, 0, 4]))]
        ci = Intervals(157)
        row = _summarize(Setting("screen100", "jets", "multi_jump"), Arm("linear"), 100, a, events, ci)
        effect = _effect([a, b], [1, -1], [{}, {}], ci)
        ci.finish()
        for key in ("gain_pct", "mean_cost", "negative_rate", "cvar10_pct", "worst10_pct"):
            self.assertIsNone(row[key])
        self.assertEqual(row["first_prediction"], 1)
        self.assertAlmostEqual(row["adverse_rate"], .5)
        self.assertAlmostEqual(row["finite_only_gain"], 1.)
        self.assertEqual(effect["n_undefined"], 1)
        self.assertIsNone(effect["delta_gain_pp"])
        self.assertIsNone(effect["positive_rate"])
        self.assertIsNone(effect["delta_latent"])
        self.assertAlmostEqual(effect["delta_nonfinite"], .25)
        self.assertAlmostEqual(effect["delta_adverse"], .5)

    def test_interactions_use_the_same_trajectories_for_all_terms(self):
        rng = np.random.default_rng(34)
        tables = [panel(rng.normal(size=(2, labels, 16))) for labels in (3, 3, 3, 1)]
        ci = Intervals(313, chunk=8)
        row = _effect(tables, [1,-1,-1,1], [{}]*4, ci)
        ci.finish()
        a, b, c, d = [x.gain for x in tables]
        ref = paired_gain_summary(a-b, c-d, B=313)["delta_gain_pp"]
        self.assertAlmostEqual(row["delta_gain_pp"], ref["estimate"])
        np.testing.assert_allclose([row["delta_gain_pp_lo"], row["delta_gain_pp_hi"]], ref["ci95"])
        tables[-1].pairs = ("different",)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            _effect(tables, [1,-1,-1,1], [{}]*4, Intervals(7))
        tables[1].seeds = (103, 102, 101)
        with self.assertRaisesRegex(ValueError, "training"):
            _paired(tables[0], tables[1])


    def test_numeric_verification_checks_missingness_and_both_limits(self):
        result = dict(g="1.23456789", g_lo="0", g_hi="2")
        ref = dict(estimate=1.234567891, ci95=[0., 2.])
        _reference_cell(result, "g", ref)
        for label in ("g", "g_lo", "g_hi"):
            with self.assertRaisesRegex(ValueError, "Mismatch"):
                _reference_cell({**result, label: "6"}, "g", ref)
        na = dict(estimate=None, ci95=None)
        _reference_cell(dict(g="", g_lo="", g_hi=""), "g", na)
        with self.assertRaisesRegex(ValueError, "Expected missing"):
            _reference_cell(result, "g", na)

    def test_budget_paths_never_skip_an_intervening_invalid_job(self):
        rows = []
        for env in ENVS:
            for h in (100, 500):
                for m in METHODS:
                    for k in BUDGETS:
                        rows.append(dict(suite=f"screen{h}", env=env, schedule="example", horizon=h,
                                         model=m, variant="adaptive", steps=k, predicted=30.-k,
                                         predicted_one=3.+k, realized_one=None if k == 5 else 3.+k,
                                         one_step_gap=0., mean_cost=50.+k, gain_pct=4., gain_pct_lo=1.,
                                         gain_pct_hi=6., n_nonfinite=int(k == 5), adverse_rate=.1,
                                         action_norm=1., saturation=.5, gradient_first=5.,
                                         gradient_last=.5, planning_ms=70.))
        paths = _budgets(rows)
        self.assertEqual(len(paths), 168)
        self.assertNotIn("previous_steps", paths[0])
        self.assertEqual(paths[1]["predicted_down_realized_up"], 1)
        self.assertEqual(paths[1]["predicted_one_down_realized_up"], 0)
        self.assertIsNone(paths[2]["predicted_down_realized_up"])
        self.assertIsNone(paths[3]["predicted_down_realized_up"])
        self.assertEqual(paths[3]["previous_steps"], 5)


if __name__ == "__main__":
    unittest.main()
