"""Common-state decision audit tests. No checkpoints or accelerator required."""
from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pde_wm.wave10.decision import (
    METHODS, _decomposition, _gradient, _indicators, _noise, _pool,
    _publish, _rank, _truth, _windows, recipes,
)
from pde_wm.wave10.filters import projections
from pde_wm.wave10.planning import latent_cost, true_rollout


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


if __name__ == "__main__":
    unittest.main()
