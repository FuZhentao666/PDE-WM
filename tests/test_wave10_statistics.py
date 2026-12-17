"""Independent, CPU-only checks for crossed resampling and audit invariants."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from pde_wm.wave10.statistics import (
    DEFAULT_B,
    group_gain_summary,
    group_summary,
    paired_gain_summary,
    paired_summary,
)


def _slow_reference(a, b, zero, B, seed):
    """Literal resampling, independent of production weights and partition."""
    d, s, n = a.shape
    gen_d, gen_s, gen_n = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    estimates = []
    for _ in range(B):
        ds = gen_d.integers(d, size=d)
        ts = gen_s.integers(s, size=s)
        js = gen_n.integers(n, size=(d, n))
        delta, wins, costs, worst, tail = [], [], [], [], []
        for i, di in enumerate(ds):
            for si in ts:
                gains = []
                for ni in js[i]:
                    x, y, z = a[di, si, ni], b[di, 0, ni], zero[di, 0, ni]
                    delta.append(100 * (y - x) / z)
                    wins.append(y > x)
                    costs.append(x)
                    gains.append(100 * (z - x) / z)
                gs = sorted(gains)
                worst.append(np.mean(gs[: int(np.ceil(n / 10))]))
                # Replicate each of N equally weighted atoms ten times.
                tail.append(np.repeat(gs, 10)[:n].mean())
        estimates.append([np.mean(v) for v in (delta, wins, costs, worst, tail)])
    return np.quantile(estimates, [0.025, 0.975], axis=0)


class CrossedBootstrapTests(unittest.TestCase):
    def test_literal_nested_draws_and_fixed_baseline(self):
        rng = np.random.default_rng(456)
        a = rng.normal(2, 0.2, (3, 3, 13))
        b = rng.normal(2, 0.2, (3, 1, 13))
        z = rng.normal(3, 0.2, (3, 1, 13))
        B, seed = 173, 8
        expect = _slow_reference(a, b, z, B, seed)
        pair = paired_summary(a, b, z, B=B, seed=seed)
        group = group_summary(a, z, B=B, seed=seed)
        cols = [pair["delta_gain_pp"], pair["win_rate"], group["mean_cost"],
                group["worst10_pct"], group["cvar10_pct"]]
        np.testing.assert_allclose(np.array([x["ci95"] for x in cols]).T, expect, atol=1e-12)
        self.assertEqual(pair["design"]["reference_rows"], 1)
        self.assertEqual(pair["design"]["training"], 3)
        self.assertEqual(pair["design"]["datasets"], 3)
        self.assertEqual(pair["design"]["trajectories_per_dataset"], 13)

    def test_repeating_one_trajectory_vector_does_not_narrow_ci(self):
        g = np.arange(-4, 6, dtype=float)
        original = paired_gain_summary(g, g * 0, B=500)
        shared = paired_gain_summary(np.tile(g, (3, 1)), g * 0, B=500)
        for k in ("delta_gain_pp", "win_rate"):
            np.testing.assert_allclose(original[k]["ci95"], shared[k]["ci95"], atol=1e-12)
        self.assertEqual(shared["win_rate"]["estimate"], 0.5)
        self.assertEqual(shared["tie_rate"]["estimate"], 0.1)
        self.assertIsNone(shared["absolute_cost_saving"]["estimate"])

    def test_sampling_training_axis_cannot_be_replaced_by_pooling(self):
        g = np.broadcast_to([[-10], [0], [10]], (3, 64))
        p = paired_gain_summary(g, np.zeros(64), B=2000)
        self.assertLess(p["delta_gain_pp"]["ci95"][0], -5)
        self.assertGreater(p["delta_gain_pp"]["ci95"][1], 5)

    def test_effects_are_paired_and_trajectory_normalized(self):
        x = np.array([[4, 2, 5], [3, 1, 4]])
        y = np.array([5, 1, 5])
        z = np.array([4, 8, 5])
        p = paired_summary(x, y, z, B=211)
        self.assertAlmostEqual(p["absolute_cost_saving"]["estimate"], (y - x).mean())
        self.assertAlmostEqual(p["delta_gain_pp"]["estimate"], (100 * (y - x) / z).mean())
        self.assertEqual(p["win_rate"]["estimate"], 3 / 6)
        self.assertEqual(p["tie_rate"]["estimate"], 2 / 6)
        opposite = paired_summary(y, x, z, B=211)
        np.testing.assert_allclose(p["delta_gain_pp"]["ci95"],
                                   -np.array(opposite["delta_gain_pp"]["ci95"])[::-1])
        self.assertEqual(p, paired_summary(x, y, z, B=211))
        self.assertEqual(DEFAULT_B, 20_000)

    def test_tails_average_within_seed_without_pooling(self):
        g = np.vstack([np.arange(16), np.arange(16) + 100])
        s = group_gain_summary(g, B=53)
        self.assertEqual(s["worst10_pct"]["estimate"], 50.5)
        self.assertEqual(s["cvar10_pct"]["estimate"], 50.375)
        self.assertIsNone(s["physical_failure_rate"]["estimate"])
        self.assertIsNone(s["latent_failure_rate"]["estimate"])
        self.assertIsNone(s["mean_cost"]["estimate"])

    def test_nonfinite_never_yields_normal_gain_or_tail_estimate(self):
        a = np.array([[np.nan, 4, 6, np.inf]])
        z = np.full(4, 5.0)
        p = [0, 1, 0, 1]
        l = [0, 0, 0, 1]
        g = group_summary(a, z, physical_failure=p, latent_failure=l, B=61)
        for metric in ["mean_gain_pct", "mean_cost", "negative_rate", "worst10_pct", "cvar10_pct"]:
            self.assertEqual(g[metric], {"estimate": None, "ci95": None})
        self.assertEqual(g["finite_only"]["n"], 2)
        self.assertEqual(g["n_nonfinite"], 2)
        self.assertEqual(g["negative_or_nonfinite_rate"]["estimate"], 0.75)
        self.assertEqual(g["physical_failure_rate"]["estimate"], 0.50)
        self.assertEqual(g["latent_failure_rate"]["estimate"], 0.25)
        self.assertEqual(g["observed_failure_rate"]["estimate"], 0.75)
        q = paired_summary(a, z, z, physical_failure=p, reference_physical_failure=[1] * 4, B=61)
        self.assertIsNone(q["delta_gain_pp"]["estimate"])
        self.assertIsNone(q["win_rate"]["estimate"])
        self.assertEqual(q["n_nonfinite_pairs"], 2)
        self.assertEqual(q["delta_physical_failure_rate"]["estimate"], -0.50)
        self.assertEqual(q["finite_only"]["win_rate"], 0.50)
        no_pairs = paired_gain_summary([np.inf], [-np.inf], B=21)
        self.assertEqual(no_pairs["finite_only"]["n"], 0)
        self.assertIsNone(no_pairs["finite_only"]["delta_gain_pp"])
        json.dumps([g, q, no_pairs], allow_nan=False)

    def test_thresholds_do_not_remove_finite_samples(self):
        g = group_summary([2, 4], [4, 4], physical_failure=[0, 1], B=67)
        self.assertEqual(g["mean_cost"]["estimate"], 3)
        self.assertEqual(g["mean_gain_pct"]["estimate"], 25)
        self.assertEqual(g["physical_failure_rate"]["estimate"], 0.5)
        self.assertIsNone(g["latent_failure_rate"]["estimate"])

    def test_undefined_zero_cost_is_flagged_without_flooring(self):
        g = group_summary([1, 1, 1], [2, 0, np.nan], B=55)
        self.assertIsNone(g["mean_gain_pct"]["estimate"])
        self.assertEqual(g["mean_cost"]["estimate"], 1)
        self.assertEqual(g["n_nonfinite"], 2)
        self.assertEqual(g["finite_only"]["mean_gain_pct"], 50)
        q = paired_summary([0], [1], [0], B=55)
        self.assertIsNone(q["delta_gain_pp"]["estimate"])
        self.assertEqual(q["absolute_cost_saving"]["estimate"], 1)
        self.assertIsNone(q["absolute_cost_saving"]["ci95"])

    def test_rejects_silent_truncation_misaligned_zero_and_bad_flags(self):
        with self.assertRaises(ValueError):
            paired_gain_summary([1], [1, 2])
        with self.assertRaises(ValueError):
            paired_gain_summary(np.ones((2, 3)), np.ones((3, 3)))
        with self.assertRaises(ValueError):
            paired_summary(np.ones((2, 3, 4)), np.ones((1, 3, 4)), np.ones((2, 1, 4)))
        with self.assertRaises(ValueError):
            group_summary([[2, 3], [2, 3]], [[3, 5], [3, 6]])
        with self.assertRaises(ValueError):
            group_summary([[2, 3], [2, 3]], [3, 5], physical_failure=[1, 0])
        with self.assertRaises(ValueError):
            group_summary([1, 2], [3, 5], latent_failure=[1, np.nan])
        with self.assertRaises(ValueError):
            group_gain_summary([], B=5)
        with self.assertRaises(ValueError):
            group_gain_summary([0, 1], B=0)


if __name__ == "__main__":
    unittest.main()
