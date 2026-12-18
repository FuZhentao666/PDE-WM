"""Independent checks of the development work audit and crossed inference."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import summarize_wave10_work as work
from pde_wm.wave10.statistics import _estimates

RESULTS = work.ROOT/"results"
ARCHIVE = RESULTS/"wave10_archive/work"


class WorkArithmetic(unittest.TestCase):
    def test_history_term_is_the_difference_of_two_free_state_costs(self):
        # A positive action saving on each visited state can accompany a net loss.
        x = np.array([1., -8.])
        baseline = x.copy()
        transition = np.array([[1., 0.], [4., 1.]])
        zero, actual, local, history = [], [], [], []
        for _ in range(2):
            free = transition @ x
            action = -.5*x[0]/1.01
            x = free + [action, 0.]
            baseline = transition @ baseline
            zero.append(baseline @ baseline)
            actual.append(x @ x + .01*action**2)
            local.append(free @ free-actual[-1])
            history.append(zero[-1]-free @ free)
        net = (sum(zero)-sum(actual))/2.
        self.assertGreater(min(local), 0.)
        self.assertLess(net, 0.)
        self.assertAlmostEqual(net-np.mean(local), np.mean(history))

    def test_scale_is_the_optimum_of_pooled_cost_not_mean_of_optima(self):
        # Current targets include clipping, opposite signs and unequal magnitudes.
        reading = np.array([.1, 2., -.75])
        c, s = np.clip(reading, -1.2, 1.2), work.S
        target = np.array([-.8, .9, -.25])
        free = np.array([.1, .65, 0.])
        d = s*(2.-s)*c**2
        l = 2*s*c*(reading-c)
        e = 2*s*c*(target-reading)
        t = 2*s*c*(free-target)
        result = work.curves(*(v.mean() for v in (d,l,e,t)))
        for name, y in (("x", target), ("v", free)):
            opt = np.clip(np.dot(c, y)/np.dot(c, c),0.,1.)
            self.assertAlmostEqual(result["scale_"+name], opt)
            self.assertNotAlmostEqual(opt, np.mean(np.clip(y/c,0.,1.)))
            self.assertAlmostEqual(result["frozen_opt_"+name], np.mean(y**2-(y-opt*c)**2))
            self.assertAlmostEqual(result["frozen_half_"+name], np.mean(y**2-(y-.5*c)**2))
        self.assertEqual(work.curves(1., 0., -9., 0.)["scale_x"], 0.)
        self.assertEqual(work.curves(1., 0., 9., 0.)["scale_x"], 1.)
        with self.assertRaisesRegex(ValueError, "unidentified"):
            work.curves(0., 0., 0., 0.)

    def test_shared_draws_against_explicit_nested_resampling(self):
        # Use visibly different dataset, training and scenario effects.
        rng = np.random.default_rng(102)
        shape, n_draws, seed = (2,3,8), 83, 123
        panel = {}
        for i, arm in enumerate(work.LABELS):
            d = rng.uniform(.2, 1., shape)
            z = rng.normal(size=shape)
            panel[arm] = dict(D=d, L=np.zeros(shape), E=z/20-.41*d, T=z/30, net=z+.25*i)
        a, diffs = work.infer(panel, n_draws, seed)
        dr, sr, tr = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
        d, s, n = shape
        ds = dr.integers(d, size=(n_draws, d))
        ss = sr.integers(s, size=(n_draws, s))
        ts = tr.integers(n, size=(n_draws, d, n))
        estimates = []
        for b in range(n_draws):
            def sample(x):
                return np.mean([x[ds[b,i],ss[b,j],ts[b,i,k]]
                                for i in range(d) for j in range(s) for k in range(n)])
            v, ref = panel["Contrast"], panel["Direct"]
            magnitude = sample(v["D"])/(.25*1.75)
            estimates.append([sample(v["net"]-ref["net"]), sample(v["net"]>ref["net"]),
                              np.clip(1.+sample(v["E"])*2./magnitude, 0., 1.)])
        diff = diffs["Contrast-Direct"]
        expected = np.quantile(estimates, (.025,.975), axis=0).T
        actual = [diff["net"]["ci95"],diff["win"]["ci95"],a["Contrast"]["scale_x"]["ci95"]]
        np.testing.assert_allclose(expected, actual, atol=1.e-14)

    def test_reversal_count_keeps_the_training_axis(self):
        rev = np.array([[[1,0,1,0],[0,1,1,0],[0,0,1,0]], [[0,1,1,0],[0,1,1,0],[0,0,1,0]]])
        zeros = np.zeros_like(rev)
        x = dict(positive_local=rev, negative_net=rev, reversal=rev, local=rev, net=-rev,
                 physical_rate=zeros, latent_rate=zeros, nonfinite_rate=zeros)
        counts = work.cases({"A": x})["A"]
        self.assertEqual(counts["by_reversing_labels"], [3,2,1,2])
        self.assertEqual(counts["reversal"], 10)


@unittest.skipUnless((RESULTS/"wave10_manifest.json").exists(), "Wave 10 archive unavailable")
class WorkArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [r for r in work.read_records(RESULTS, ["dev_jets","dev_ks","dev_turb"])
                       if r["configuration"].get("work_audit")]
        with patch.object(work, "read_records", return_value=cls.records):
            cls.cells, cls.sources = work.collect(RESULTS)
        cls.saved = json.loads((ARCHIVE/"summary.json").read_text(encoding="utf-8"))

    def test_source_hashes_identity_and_empirical_count(self):
        self.assertEqual(len(self.records), 18)
        self.assertEqual(self.sources, self.saved["sources"])
        self.assertEqual(len(self.cells), 90)
        self.assertLess(max(r["max_residual"] for r in self.sources), 1.e-11)
        expected = {"positive_local":384, "negative_net":344, "reversal":344,
                    "by_reversing_labels":[5,6,13,104]}
        actual = self.saved["tasks"]["turb"]["cases"]["Contrast"]
        for k, v in expected.items():
            self.assertEqual(actual[k], v)
        with (ARCHIVE/"turb_contrast.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 384)
        self.assertEqual(len({(r["ds"], r["training"], r["trajectory"]) for r in rows}), 384)
        for row in rows:
            source = self.cells["turb", int(row["ds"]), int(row["training"]), "Contrast"]
            for k in ("local","net","history","gain500_pct"):
                self.assertAlmostEqual(float(row[k]), source[k][int(row["trajectory"])])

    def test_paired_intervals_against_project_estimator(self):
        for env in work.ENVS:
            x = work.assemble(self.cells, env)
            a, b, c = x["Contrast"], x["State"], x["Direct"]
            measurements = dict(local=a["local"], net=a["net"], history=a["history"],
                                vs_state=b["cost"]-a["cost"], vs_direct=c["cost"]-a["cost"],
                                relative=100.*(c["cost"]-a["cost"])/a["zero"])
            z = _estimates(measurements, (2,3,64), 20_000, 20261217)
            task = self.saved["tasks"][env]
            obs = task["arms"]["Contrast"]
            pairs = task["comparisons"]
            results = dict(local=obs["local"], net=obs["net"], history=obs["history"],
                           vs_state=pairs["Contrast-State"]["net"], vs_direct=pairs["Contrast-Direct"]["net"],
                           relative=pairs["Contrast-Direct"]["gain500_pct"])
            for k in results:
                for key in ("estimate","ci95"):
                    np.testing.assert_allclose(results[k][key], z[k][key], atol=1.e-12, rtol=1.e-10)

    def test_all_arm_means_match_raw_per_trajectory_accounting(self):
        for r in self.records:
            cfg = r["configuration"]
            for name, arm in work.LABELS.items():
                m = r["metrics"]["rows"][arm]
                h = m["by_horizon"]["500"]
                x = self.cells[cfg["env"], cfg["ds"], cfg["seed"], name]
                direct = np.asarray(h["zero_cost"])-np.asarray(h["raw_cost"])
                np.testing.assert_allclose(x["local"]+x["history"], direct/500., atol=1.e-13)
                np.testing.assert_allclose(x["local_pct"]+x["history_pct"], x["gain500_pct"], atol=1.e-12)
                np.testing.assert_allclose(sum(x[k] for k in "DLETR"), m["audit"]["saving"], atol=1.e-12)
                self.assertAlmostEqual(float(np.mean(x["positive_local"])),
                                       np.mean(np.asarray(m["audit"]["saving"])>0))
                z = r["metrics"]["rows"]["zero"]["by_horizon"]["500"]
                split = (np.asarray(z["state_cost"])-h["state_cost"]-h["action_cost"])/500.
                np.testing.assert_allclose(x["net_split"], split, atol=1.e-12)
                np.testing.assert_array_equal(split<0, direct<0)
                self.assertFalse(x["split_sign_change"].any())

    def test_finite_threshold_events_remain_in_estimates(self):
        rows = self.records[0]["metrics"]["rows"]
        m = deepcopy(rows[work.LABELS["State"]])
        m["first_physical"][0] = 4
        m["by_horizon"]["500"]["physical_failures"] = 1
        out = work.numbers(m, rows["zero"])
        self.assertEqual(out["physical_rate"].mean(), 1./64.)
        self.assertEqual(len(out["net"]), 64)
        self.assertEqual(float(out["local"][0]), m["audit"]["saving"][0])

    def test_archived_tables_cover_all_arms_and_intervals(self):
        with (ARCHIVE/"per_seed.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = {(r["env"], int(r["ds"]), int(r["training"]), r["arm"]) for r in rows}
        self.assertEqual((len(rows), ids), (len(self.cells), set(self.cells)))
        for row in rows:
            x = self.cells[row["env"], int(row["ds"]), int(row["training"]), row["arm"]]
            for k, v in x.items():
                self.assertAlmostEqual(float(row[k]), v.mean())
        with (ARCHIVE/"intervals.csv").open(encoding="utf-8", newline="") as f:
            intervals = list(csv.DictReader(f))
        expected = {(env, kind, label, metric): data for env, task in self.saved["tasks"].items()
                    for kind in ("arms", "comparisons") for label, x in task[kind].items()
                    for metric, data in x.items()}
        for row in intervals:
            key = tuple(row[k] for k in ("env", "unit", "comparison", "metric"))
            actual = [float(row[k]) for k in ("mean","lower95","upper95")]
            value = expected.pop(key)
            np.testing.assert_allclose(actual, [value["estimate"], *value["ci95"]])
        self.assertFalse(expected)

    def test_corrupt_incomplete_or_unpaired_input_is_rejected(self):
        for bad in (self.records[:-1], self.records+[self.records[0]]):
            with patch.object(work, "read_records", return_value=bad), self.assertRaises(ValueError):
                work.collect(RESULTS)
        for kind in ("residual","null","zero","pair","source","state"):
            bad = deepcopy(self.records[0])
            ref = bad["metrics"]["rows"][work.LABELS["Contrast"]]
            if kind == "residual":
                ref["audit"]["drift"][1] += 1.
            elif kind == "null":
                ref["audit"]["saving"][5] = None
            elif kind == "zero":
                ref["by_horizon"]["500"]["zero_cost"][0] += .1
            elif kind == "pair":
                ref["pair_id"] = "other"
            elif kind == "source":
                bad["source_sha256"] = "other"
            else:
                bad["metrics"]["observer"][work.LABELS["State"]]["seed"] = 200
            with self.subTest(kind=kind), patch.object(work, "read_records",
                    return_value=[bad]+self.records[1:]), self.assertRaises(ValueError):
                work.collect(RESULTS)


if __name__ == "__main__":
    unittest.main()
