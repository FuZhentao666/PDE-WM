"""Common-state decision audit tests. No checkpoints or accelerator required."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Windows Anaconda MKL and torch ship separate OpenMP runtimes. Use sequential
# MKL in this mixed-runtime test process so BLAS never loads a second runtime.
if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

from pde_wm.wave10.decision import (
    METHODS, _decomposition, _gradient, _indicators, _noise, _pool,
    _publish, _rank, _truth, _windows, recipes,
)
from pde_wm.wave10.filters import projections
from pde_wm.wave10.planning import latent_cost, true_rollout
from pde_wm.wave10.statistics import group_gain_summary, paired_gain_summary
from scripts.summarize_wave10_decision import (
    DEFAULT_SEED, GROUP, MAIN, PROTOCOL, _array_path, _bootstrap, _candidate_source, _crossed,
    _files, _path_extrema, _restricted, _rounded, _verify,
)


class LinearModel:
    spatial_shape = (2,)

    def __init__(self):
        self.a = torch.tensor([[.74, -.1], [.06, .84]], dtype=torch.float64)
        self.b = torch.tensor([[.23], [-.2]], dtype=torch.float64)

    def rollout_latent(self, z, actions):
        zs = []
        for act in actions.unbind(1):
            z = z@self.a.T + act@self.b.T + .04
            zs.append(z)
        return torch.stack(zs, 1)


class ForcedScalar:
    spatial_dim = 1

    @staticmethod
    def step(state, action, param_override=None, forcing_params=None):
        return (param_override*state + action[:, None] + forcing_params[:, None])


class DecisionTests(unittest.TestCase):
    def test_shard_schedule_and_exact_reuse(self):
        args = (["ks", "jets", "turb"], [42], [101, 102, 103])
        pilot = list(recipes("decision_pilot", *args))
        dev = list(recipes("decision_dev", *args))
        self.assertEqual((len(pilot), len(dev)), (12, 144))
        self.assertEqual(len(set(t["experiment_id"] for t in dev)), len(dev))
        for task in pilot:
            self.assertIn(task, dev)
            self.assertEqual(task["n"], 4)
        dmdc = list(recipes("decision_dmdc", *args))
        self.assertTrue(all(t["reference"] == "dmdc" and t["span"] == 500 for t in dmdc))

    def test_times_and_lookahead(self):
        for span in [100, 500]:
            windows, start = _windows(span, 6)
            self.assertEqual(start, 40)
            self.assertEqual(windows["blackout"], windows["paired_clean"])
            self.assertEqual(windows["blackout"], 45)
            self.assertEqual(windows["late"]+6, span)
        with self.assertRaises(ValueError):
            _windows(7, 6)

    def test_rng_independent_of_fragment_size_and_global_state(self):
        full = _noise(7, 0, 3, 6, 23, "case")
        torch.rand(200)
        part = torch.cat((_noise(5, 0, 3, 6, 23, "case"), _noise(2, 5, 3, 6, 23, "case")))
        self.assertTrue(torch.equal(full, part))
        self.assertFalse(torch.equal(full, _noise(7, 0, 3, 6, 23, "different")))

    def test_pool_uses_predicted_best_and_balanced_neighbours(self):
        paths = {}
        endpoints = {}
        for name in METHODS:
            paths[name] = dict(pred=(torch.arange(41)[None]-13).square(),
                               plan=torch.arange(41).view(1, 41, 1, 1).expand(-1, -1, 6, 2)*.01)
            for mode in ("adaptive", "fixed"):
                endpoints[name+"/"+mode] = torch.full((1, 6, 2), .31)
        pool, labels = _pool(paths, endpoints, 23, 8, "case", 0)
        self.assertEqual(pool.shape, (1, 64, 6, 2))
        self.assertEqual(len(set(labels)), 64)
        self.assertTrue(torch.equal(pool[:, 0], torch.zeros_like(pool[:, 0])))
        self.assertTrue(pool.abs().max() <= 1.2)
        torch.testing.assert_close(pool[:, -8:].reshape(1, 4, 2, 6, 2).mean(2),
                                   torch.full((1, 4, 6, 2), .13))
        for name in METHODS:
            for budget in (1, 2, 5, 10, 20, 40):
                self.assertIn(f"path_{name}_{budget}", labels)

    def test_ties_match_independent_rank_and_tau_b_reference(self):
        # scipy.stats.spearmanr and kendalltau(..., variant="b") on these arrays.
        out, _ = _rank([1, 2, 2, 4, 2, 3, 6], [0, 0, 2, 1, 0, 1, 2])
        self.assertAlmostEqual(out["spearman"], .6471832459560074, places=13)
        self.assertAlmostEqual(out["kendall"], .5892556509887896, places=13)
        out, p = _rank([0, 0, 0, 0], [1, 2, 3, 4])
        self.assertTrue(math.isnan(out["spearman"]))
        self.assertAlmostEqual(out["regret"], 1.5)
        self.assertAlmostEqual(out["worst_tie_regret"], 3.)
        np.testing.assert_allclose(p, .25)
        self.assertAlmostEqual(out["top1"], .25)
        invalid, _ = _rank([5, 6, 7], [5, math.inf, 3])
        self.assertTrue(math.isnan(invalid["regret"]))

    def test_true_cost_keeps_step_specific_forcing_and_exact_gradient(self):
        n, c, h = 2, 3, 5
        x = torch.tensor([.2, -.1], dtype=torch.float64).view(n, 1, 1)
        forcing = torch.linspace(-.3, .7, n*h, dtype=torch.float64).view(n, h, 1)
        controls = torch.linspace(-.9, .8, n*c*h, dtype=torch.float64).view(n, c, h, 1)
        out = _truth(ForcedScalar(), dict(x=x, forcing=forcing), controls, .75, grad=True, fields=True)
        scale = torch.arange(h)
        propagation = torch.tril(.75**(scale[:, None]-scale[None, :]).double())
        target = x.squeeze(-1)*(.75**(scale.double()+1))[None]
        y = target[:, None] + (forcing[:, None, :, 0]+controls[..., 0]) @ propagation.T
        torch.testing.assert_close(out["fields"][..., 0, 0], y)
        expected = (y.square()+.01*controls[..., 0].square()).sum(-1)
        torch.testing.assert_close(out["cost"], expected)
        torch.testing.assert_close(out["grad"][..., 0], 2.*y@propagation + .02*controls[..., 0])
        with self.assertRaises(ValueError):
            true_rollout(ForcedScalar(), x, controls[:, 0], forcing[:, :-1], .75)

    def test_control_direction_and_cross_term(self):
        net = LinearModel()
        z = torch.tensor([[.8, -.1], [.3, .2]], dtype=torch.float64)
        diff = torch.tensor([[.2, .1], [-.1, .4]], dtype=torch.float64)
        actions = torch.linspace(-.9, .8, 42, dtype=torch.float64).view(2, 7, 3, 1)
        actions[:, 0] = 0.
        def cost(latent):
            return (latent_cost(net, latent.repeat_interleave(7, 0), actions.flatten(0, 1))[0]*3).view(2, 7)
        oracle, pred = cost(z), cost(z+diff)
        actual = pred + .3
        values, df = _decomposition(pred, oracle, actual)
        weight = projections(dict(a_lin=net.a, b_lin=net.b), horizon=3)
        expected = 2.*(actions.squeeze(-1)*(diff @ weight.T)[:, None]).sum(-1)
        torch.testing.assert_close(df, expected)
        torch.testing.assert_close(values["relcost_mse"], values["dm_mse"]+values["excess_over_projection"])
        self.assertTrue((values["twice_cross"] < -values["df_mse"]).all())
        torch.testing.assert_close(_gradient(net, z+diff, actions)-_gradient(net, z, actions),
                                   2.*(diff @ weight.T)[:, None, :, None].expand(-1, 7, -1, -1))

    def test_optimizer_disagreement_and_precision_guard(self):
        p = torch.tensor([[10., 9., 8., 7., 6., 5.], [20., 19., 18., 17., 16., 15.]], dtype=torch.float64)
        t = torch.tensor([[1., 2., 3., 2., 3., 4.], [2., 2.+1e-8, 1., 2., 1., .9]], dtype=torch.float64)
        v = _indicators(p, t)
        self.assertAlmostEqual(v["strict_flip_rate"][1].item(), .4)
        self.assertAlmostEqual(v["flip_rate"][1].item(), .2)
        self.assertEqual(v["longest_run"][0].item(), 2.)
        t[0, 3] = torch.nan
        self.assertTrue(torch.isnan(_indicators(p, t)["flip_rate"][0]))

    def test_failed_samples_are_never_dropped_in_serialization(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"status.json.gz"
            _publish(path, {"data": torch.tensor([0., torch.inf, torch.nan, 1.])})
            self.assertEqual(json.loads(gzip.decompress(path.read_bytes()))["data"], [0., None, None, 1.])


class AggregationTests(unittest.TestCase):
    @staticmethod
    def block(seed, start):
        rows = {}
        for i, phase in enumerate(MAIN):
            matrix = (np.arange(41)[None] + i*100 + (np.arange(2)+start)[:, None]*1000 + 10000*seed)
            path = dict(true=matrix.tolist(), batch_ms=np.arange(41).tolist())
            independent = {str(k): dict(true=(matrix[:, k]+.5).tolist(), batch_ms=k+.25)
                           for k in (1, 2, 5, 10, 20, 40)}
            rows[phase] = dict(true_cost=[[0], [1]], path_data={
                "ph": dict(path=path, independent=independent)})
        return rows

    def test_optimizer_axis_is_iteration_and_time_repeats_within_batch(self):
        blocks = [[self.block(seed, start) for start in (0, 2)] for seed in (0, 1)]
        path = _array_path(blocks, "ph", "true", independent=False)
        own = _array_path(blocks, "ph", "true", independent=True)
        clock = _array_path(blocks, "ph", "batch_ms", independent=True)
        self.assertEqual(path.shape, (2, 4, 4, 41))
        self.assertEqual(own.shape, (2, 4, 4, 6))
        self.assertEqual(path[1, 3, 2, 40], 13240.)
        self.assertEqual(own[1, 3, 2, 4], 13220.5)
        self.assertTrue((clock[..., 3] == 10.25).all())
        np.testing.assert_equal(path[..., -1]-path[..., 1], 39.)

    def test_crossed_bootstrap_consistency_direction_and_failure_preservation(self):
        rng = np.random.default_rng(212)
        a, b = rng.normal(size=(2, 2, 3, 11))
        bad = np.zeros_like(a)
        bad[-1, 1, 1] = np.nan
        fixed = np.broadcast_to(b[:, :1], a.shape)
        out = _bootstrap({"a-b": a-b, "bad": bad, "linear path": fixed}, 257, {"a": a})
        ref = paired_gain_summary(a, b, B=257)["delta_gain_pp"]
        tail = group_gain_summary(-a, B=257)["cvar10_pct"]
        np.testing.assert_allclose(out["a-b"]["ci95"], ref["ci95"])
        np.testing.assert_allclose(out["a cvar10_pct"]["ci95"], [-x for x in tail["ci95"][::-1]])
        self.assertAlmostEqual(out["a cvar10_pct"]["estimate"], -tail["estimate"])
        self.assertIsNone(out["bad"]["estimate"])
        self.assertEqual(out["bad"]["n_undefined"], 1)
        self.assertEqual(out["fixed_design"]["training"], 1)
        self.assertEqual(out["design"]["training"], 3)
        with self.assertRaisesRegex(ValueError, "Shared Linear"):
            _bootstrap({"linear path": a}, 17)
        self.assertIsNone(_rounded(bad, full=True)[1][1][1])
        self.assertEqual(_rounded(a, full=True)[0][0][0], float(a[0, 0, 0]))

    def test_source_ablation_removes_fixed_columns_only(self):
        labels = ["zero", "random_0", "path_free_2", "individual_free/fixed",
                  "local_free_0_-1", "individual_gru/fixed"]
        orig = np.array([_candidate_source(label) for label in labels])
        keep = orig != "free"
        np.testing.assert_array_equal(np.flatnonzero(keep), [0, 1, 5])
        truth = np.array([[10., 8., 1., np.nan, 6., 4.], [20., 3., 1., 2., 2., 5.]])
        pred = np.array([[9., 4., 2., np.nan, 6., 4.], [np.nan, 1., 2., 2., 3., 3.]])
        oracle = np.array([[10., 7., 7., np.nan, 1., 3.], [10., 1., 2., 2., 3., 3.]])
        full = _restricted(pred, truth, oracle)
        self.assertTrue(np.isnan(full["regret_pct_zero"]).all())
        cut = _restricted(pred[:, keep], truth[:, keep], oracle[:, keep])
        self.assertEqual(cut["regret_pct_zero"].shape, (2,))
        self.assertEqual(cut["regret_pct_zero"][0], 20.)
        self.assertEqual(cut["selection_gain"][0], 40.)
        self.assertEqual(cut["top1"][0], .5)
        self.assertTrue(np.isnan(cut["regret_pct_zero"][1]))
        score, _ = _rank(pred[0, keep], truth[0, keep])
        self.assertAlmostEqual((score["regret"]/truth[0, 0])*100, cut["regret_pct_zero"][0])
        with self.assertRaisesRegex(ValueError, "Unknown plan"):
            _candidate_source("path_foreign_1")

    def test_datasets_must_not_reuse_evaluation_inputs(self):
        reports, panels = [], []
        for ds in (42, 202709):
            cfg = {key: 1 for key in GROUP}
            cfg["ds"] = ds
            inputs = dict(input_id=str(ds), evaluation_seed=ds)
            reports.append(dict(configuration=cfg, audit=dict(fixed_inputs=inputs)))
            panels.append(dict(configuration=cfg, train_labels=[101, 102, 103],
                               trajectory_ids=list(range(7)), contrasts={"diff": np.full((3, 7), ds)},
                               tails={}))
        merged = _crossed(reports, panels, 17)
        self.assertEqual(merged[0]["contrasts"]["design"]["datasets"], 2)
        self.assertEqual(merged[0]["contrasts"]["diff"]["estimate"], (42+202709)*.5)
        reports[0]["audit"]["fixed_inputs"]["input_id"] = "202709"
        with self.assertRaisesRegex(ValueError, "share input_id"):
            _crossed(reports, panels, 17)

    def test_extreme_finite_predictions_are_indexed(self):
        v = np.zeros((3, 4, len(MAIN), 2))
        v[1, 2, 2, 1] = 1.e26
        v[2, 2, 2, 1] = np.nan
        report = _path_extrema(dict(pred=v, true=v*0, gradient_norm=v), [101, 102, 103])
        self.assertEqual(report["pred"]["n_finite"], v.size-1)
        self.assertEqual(report["pred"]["max_finite"], 1.e26)
        self.assertEqual(report["pred"]["bundle_seed"], 102)
        self.assertEqual(report["pred"]["phase"], "late")

    def test_archived_interval_reproduction_and_digest_failure(self):
        cfg = {k: 1 for k in GROUP}
        x = np.array([[.2, .4, .8, .5, .1, .3]])
        delta = {"contrast": x}
        tail = {"regret": x}
        record = dict(configuration=cfg, train_labels=[101], trajectory_ids=list(range(6)),
                      contrasts=delta, tails=tail)
        raw = gzip.compress(json.dumps(_rounded([record], full=True)).encode())
        summary = dict(protocol=PROTOCOL, seed=DEFAULT_SEED, resamples=67,
                       paired_sha256=hashlib.sha256(raw).hexdigest(), cross_dataset=[],
                       groups=[dict(configuration=cfg, audit=dict(train_labels=[101]),
                                    contrasts=_bootstrap(delta, 67, tail))])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"summary.json").write_text(json.dumps(_rounded(summary)), encoding="utf-8")
            paired = folder/"paired.json.gz"
            paired.write_bytes(raw)
            _verify(folder)
            paired.write_bytes(raw+b"!")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                _verify(folder)

    def test_ignore_unsuccessful_attempts(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)/"job"
            for k in (1, 2):
                p = parent/f"attempt_{k}"/"decision.json.gz"
                p.parent.mkdir(parents=True)
                p.touch()
            status = parent/"status.json"
            status.write_text(json.dumps(dict(status="running", artifact_path="path/attempt_2")))
            self.assertEqual(list(_files(parent)), [])
            status.write_text(json.dumps(dict(status="complete", artifact_path="path/attempt_2")))
            self.assertEqual(list(_files(parent)), [p])


if __name__ == "__main__":
    unittest.main()
