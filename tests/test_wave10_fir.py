"""Synthetic tests for the fixed causal control-coordinate baseline."""
from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch

from pde_wm.wave10 import fir
from pde_wm.wave10.observer import Causal


def samples(n=9, t=12, s=3, m=8):
    g = torch.Generator().manual_seed(3928)
    clean = torch.randn(n, t, s, generator=g)
    action = .2*torch.randn(n, t-1, m, generator=g)
    prev = torch.cat((torch.zeros(n, 1, m), action), 1)
    work = .4*prev + clean @ torch.randn(s, m, generator=g)
    return dict(clean=clean, action=action, work=work, valid=torch.ones(n, t, dtype=torch.bool))


class FIRTests(unittest.TestCase):
    def test_exact_moments_match_exhaustive_masks_and_noise(self):
        # Two sensors at two times. A single draw of q governs all four events.
        # A symmetric +/- sigma probe has the same relevant moments as Gaussian noise.
        data = samples(1, 2, 2, 1)
        noise = .29
        gram, cross, mean, yy, target, level, count = fir._moments(
            data, no_action=False, noise=noise, taps=2)
        self.assertEqual(count, 2)
        values, weights, labels = [], [], []
        for q, prob in ((1., .75), (.65, .25)):
            for outcomes in itertools.product((0, -1, 1), repeat=4):
                r = torch.tensor(outcomes, dtype=torch.float64).reshape(1, 2, 2)
                weight = prob
                for draw in outcomes:
                    weight *= (1.-q) if draw == 0 else q/2
                mask = (r != 0.).double()
                observed = (data["clean"].double()+noise*r)*mask/level.double()
                control = 3.*torch.cat((torch.zeros(1, 1, 1), data["action"]), dim=1).double()
                x = torch.cat((observed, mask, control), dim=-1)
                values.append(torch.cat((torch.cat((torch.zeros_like(x[:, 0]), x[:, 0]), 1),
                                         x.reshape(1, -1)), 0))
                labels.append(data["work"][0].double())
                weights.extend((weight/2, weight/2))
        w = torch.tensor(weights, dtype=torch.float64)[:, None]
        x, y = torch.cat(values), torch.cat(labels)
        for got, expected in ((gram, x.T @ (w*x)), (cross, x.T @ (w*y)), (mean, (w*x).sum(0)),
                              (yy, y.T @ (w*y)), (target, (w*y).sum(0))):
            torch.testing.assert_close(got, expected, rtol=1.e-12, atol=1.e-12)

    def test_past_control_alignment_in_training(self):
        data = samples(1, 4, 2, 2)
        data["work"] = torch.tensor([[[1., 0.], [0., 0.], [0., 1.], [0., 0.]]])
        _, xy, *_ = fir._moments(data, no_action=False, noise=0., taps=2)
        # The first state never sees an action. At t=2 newest is a1, previous is a0.
        self.assertTrue((xy[[4, 5, 10, 11], 0] == 0).all())
        torch.testing.assert_close(xy[-2:, 1], .75*data["action"][0, 1].double())
        torch.testing.assert_close(xy[4:6, 1], .75*data["action"][0, 0].double())

    def test_deterministic_fit_and_bounded_block_reduction(self):
        data = samples()
        first, info = fir.fit(data, .03, block_frames=1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(239)
            torch.rand(1000)
            second, info2 = fir.fit(data, .03, block_frames=1000)
        torch.testing.assert_close(first.weight, second.weight)
        torch.testing.assert_close(first.bias, second.bias)
        self.assertLess(info["normal_equation_residual"], 1.e-12)
        self.assertAlmostEqual(info["expected_train_mse"], info2["expected_train_mse"], places=10)
        self.assertGreaterEqual(info["expected_train_mse"], 0.)
        self.assertEqual(info["rows"], data["valid"].numel())
        self.assertEqual(info["features"], 8*(2*3+8))
        self.assertEqual(len(list(first.parameters())), 0)

    def test_invalid_suffix_cannot_change_any_fit_parameter(self):
        a = samples()
        a["valid"][3, 5:] = False
        a["valid"][7, :] = False
        b = {k: v.clone() for k, v in a.items()}
        b["clean"][~a["valid"]] = torch.nan
        b["work"][~a["valid"]] = torch.inf
        b["action"][~a["valid"][:, 1:]] = torch.nan
        a_net, info = fir.fit(a, .04)
        b_net, _ = fir.fit(b, .04)
        self.assertEqual(info["rows"], int(a["valid"].sum()))
        for k, v in a_net.state_dict().items():
            self.assertTrue(torch.equal(v, b_net.state_dict()[k]))
        b["valid"][3, -1] = True
        with self.assertRaisesRegex(ValueError, "prefix"):
            fir.fit(b, .04)
        a["work"][0, 0] = torch.nan
        with self.assertRaisesRegex(FloatingPointError, "task target"):
            fir.fit(a, .04)

    def test_strict_eight_frame_history_and_no_peeking(self):
        net = fir.FIR(2, 1)
        # Read the oldest sensor and the previous action from the newest frame.
        net.weight[0, 0] = 1.
        net.weight[-1, 0] = 1.
        y = torch.zeros(2, 12, 2)
        mask = torch.ones_like(y)
        prev = torch.zeros(2, 12, 1)
        y[0, 0, 0], y[1, 3, 0] = 7., -5.
        prev[:, 0] = 100.  # ignored at episode reset
        prev[0, 10] = .4
        p, _, state = net(y, None, mask, None, prev)
        expected = torch.zeros_like(p)
        expected[0, 7, 0], expected[1, 10, 0], expected[0, 10, 0] = 7., -5., 1.2
        torch.testing.assert_close(p, expected)
        self.assertEqual(state.shape, (1, 2, 7*5))
        y[:, 8:] += 1.e5
        prev[:, 8:] -= 3.
        after = net(y, None, mask, None, prev)[1]
        torch.testing.assert_close(after[:, :8], p[:, :8])

    def test_causal_wrapper_batch_reset_and_masked_values(self):
        data = samples()
        model, _ = fir.fit(data, .02)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            model.to(device)
            y = data["clean"].clone().to(device)
            a = data["action"].to(device)
            prev = torch.cat((torch.zeros_like(a[:, :1]), a), 1)
            mask = torch.ones_like(y)
            mask[:, 2:5] = 0.
            mask[:, 6:, 0] = 0.
            y[mask == 0.] = torch.nan
            stream = Causal(model)
            # Two independent arms share frozen weights but not their histories.
            reset = Causal(model, reset=True)
            full = model(y, None, mask, None, prev)[1]
            self.assertTrue(torch.isfinite(full).all())
            for k in range(y.shape[1]):
                _, got = stream.update(k, y[:, k], mask[:, k], prev[:, k])
                _, fresh = reset.update(k, y[:, k], mask[:, k], prev[:, k])
                current = model(y[:, k:k+1], None, mask[:, k:k+1], None, prev[:, k:k+1])[1]
                torch.testing.assert_close(got, full[:, k], rtol=2.e-5, atol=2.e-5)
                torch.testing.assert_close(fresh, current[:, 0])
            first = stream.update(0, y[:, 0], mask[:, 0], prev[:, 0])[1]
            torch.testing.assert_close(first, full[:, 0], rtol=2.e-5, atol=2.e-5)
            begin = model(y[:, :4], None, mask[:, :4], None, prev[:, :4])
            rest = model(y[:, 4:], None, mask[:, 4:], None, prev[:, 4:], begin[-1])[1]
            torch.testing.assert_close(rest, full[:, 4:], rtol=2.e-5, atol=2.e-5)

    def test_noact_is_independent_during_fit_and_inference(self):
        data = samples()
        net, info = fir.fit(data, .03, no_action=True)
        self.assertEqual(info["features"], 8*2*3)
        y = data["clean"]
        m = torch.ones_like(y)
        u = torch.zeros(*y.shape[:2], 8)
        expected = net(y, None, m, None, u)[1]
        data["action"].fill_(torch.nan)
        refit, _ = fir.fit(data, .03, no_action=True)
        got = refit(y, None, m, None, u.fill_(torch.nan))[1]
        self.assertTrue(torch.equal(net.weight, refit.weight))
        self.assertTrue(torch.equal(expected, got))
        self.assertTrue(torch.isfinite(got).all())

    def test_checkpoint_invariance_cache_and_integrity(self):
        data = samples()
        teachers = (data, None, None, "stream-id", "anchor-id", .03)
        with tempfile.TemporaryDirectory() as tmp, patch.object(fir, "labels", return_value=teachers) as label:
            path = Path(tmp)/"fixed.pt"
            with patch.object(fir, "observer_path", return_value=path) as resolve:
                meta = fir.train(None, env="ks", ds=981)
                label.assert_called_once_with("ks", 981, "extended", "default")
                self.assertEqual(meta["seed"], 42)
                self.assertEqual(meta["anchor_id"], "anchor-id")
                self.assertEqual(meta, fir.train(None, env="ks", ds=981))
                model, info = fir.restore_observer("ks", 981, 103, "fir", "extended")
                resolve.assert_called_with("ks", 981, 42, "fir", "extended", "default")
                self.assertEqual(meta["state_id"], info["state_id"])
                self.assertFalse(model.training)
                with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                    fir.restore_observer("ks", 981, 101, "fir", "noact")
                obj = torch.load(path, map_location="cpu", weights_only=True)
                obj["model"]["weight"][0, 0] += 1.
                path2 = Path(tmp)/"changed.pt"
                torch.save(obj, path2)
                resolve.return_value = path2
                with self.assertRaisesRegex(ValueError, "content mismatch"):
                    fir.restore_observer("ks", 981, 101, "fir", "extended")


if __name__ == "__main__":
    unittest.main()
