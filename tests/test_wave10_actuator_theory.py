"""Algebra, production losses and physical witnesses for Wave 10."""
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from pde_wm.wave10.filters import FrozenFilter
    from pde_wm.wave10.observer import Causal, Observer, losses
    from pde_wm.wave10.work import WorkAudit
    from scripts import verify_wave10_actuator as audit


@unittest.skipUnless(torch is not None, "Requires PyTorch")
class ActuatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.results = audit.report()

    def test_action_contrasts_and_unconstrained_regret(self):
        rng = torch.Generator().manual_seed(331)
        for key, name, sensors in audit.TASKS:
            with self.subTest(task=key):
                pde = audit.build_env(name)
                u, h, q, alpha = audit.design(pde)
                x = torch.randn(7, len(q), generator=rng, dtype=torch.float64)
                a = torch.randn(7, len(u), generator=rng, dtype=torch.float64)
                p = x @ q

                def cost(b):
                    return alpha*(x+b @ u).square().sum(1)+.01*b.square().mean(1)

                torch.testing.assert_close(cost(a)-cost(-a), 4*audit.bilinear(a, h, p))
                torch.testing.assert_close(cost(-a)-cost(-p), audit.bilinear(a-p, h, a-p))
                self.assertLess(self.results["tasks"][key]["matrix"]["max_Q_error"], 1.e-6)

    def test_row_margins_on_every_box_vertex(self):
        for _, name, _ in audit.TASKS:
            h = audit.design(audit.build_env(name))[1]
            b = audit.BOUND
            corners = torch.cartesian_prod(*[torch.tensor([-b, b], dtype=h.dtype)]*len(h))
            worst = ((corners @ h)*corners).amin(0)
            expected = b**2 * (2*h.diag()-h.abs().sum(1))
            torch.testing.assert_close(worst, expected)
            self.assertGreater(float(worst.min()), 0.)

    def test_non_dominance_and_box_optimality_failures(self):
        r = self.results["algebra"]
        self.assertAlmostEqual(r["box_gap"], .32)
        self.assertAlmostEqual(r["non_dominant_saving"], -2.88)
        h = torch.tensor([[2., 1.], [1., 2.]], dtype=torch.float64)
        kkt = h @ torch.tensor([1.2-2., .4], dtype=h.dtype)
        self.assertLess(float(kkt[0]), 0.)
        self.assertAlmostEqual(float(kkt[1]), 0.)

    def test_exact_five_term_decomposition_with_clipping_and_error(self):
        rng = torch.Generator().manual_seed(2)
        for key, name, _ in audit.TASKS:
            mats = audit.design(audit.build_env(name))
            u, h, q, _ = mats
            x, v, w = torch.randn(3, 11, len(q), dtype=h.dtype, generator=rng)
            predicted = 3*torch.randn(11, len(u), dtype=h.dtype, generator=rng)
            for scale in (.25, .5, .75, 1.):
                with self.subTest(task=key, scale=scale):
                    r = audit.decompose(x, v, w, predicted, scale, mats)
                    self.assertLess(float(r["residual"].abs().max()), 1.e-12)
                    self.assertLess(float(r["proxy_residual"].abs().max()), 1.e-12)
                    self.assertTrue(bool((r["L"] >= -1.e-12).all()))
                    self.assertGreater(float(r["L"].max()), 0.)
                    self.assertGreater(float(r["E"].abs().max()), 0.)

    def test_loss_is_normalized_quadratic_regret_including_rank_term(self):
        h = torch.tensor([[2., 1.], [1., 3.]], dtype=torch.float64)
        net = SimpleNamespace(hess=h/h.diagonal().mean(), target=torch.tensor(.5),
                              action_rms=torch.tensor(2.))
        z = torch.tensor([[[1., 0.], [10., -2.]]], dtype=h.dtype)
        estimate = z+.25
        target = torch.tensor([[[1.2, -3.], [0., 0.]]], dtype=h.dtype)
        action = torch.tensor([[[.2, -.5], [40., 100.]]], dtype=h.dtype)
        valid = torch.tensor([[1., 0.]])
        delta = action[0, 0]-target[0, 0]
        regret = (delta @ h @ delta)/(2.*4.*h.diag().mean())
        score = ((action[0, 0] @ net.hess)/2.)
        label = ((target[0, 0] @ net.hess)/2.)
        bce = ((1+torch.exp(-4*label.sign()*score)).log()*label.abs().clamp_max(3.)).mean()
        truth = dict(state=.25, contrast=regret+.025, direct=regret, rank=regret+.5*bce)
        for mode in truth:
            total, _, actual = losses(net, estimate, action, z, target, valid, mode)
            torch.testing.assert_close(actual, regret)
            self.assertAlmostEqual(float(total), float(truth[mode]), places=10)

    def test_runtime_audit_matches_independent_algebra_and_true_steps(self):
        for key, name, sensors in audit.TASKS:
            pde = audit.build_env(name)
            x, _ = audit.invisible_pair(pde, sensors)
            x = x.repeat_interleave(2, 0)
            scales = torch.tensor([.25, .5, .75, 1.])
            reading = torch.linspace(-2., 2., pde.action_dim).repeat(4, 1)
            action = -scales[:, None] * reading.clamp(-1.2, 1.2)
            free = audit.dynamics(pde, x, torch.zeros_like(action))
            actual = audit.dynamics(pde, x, action)
            f = x.new_tensor(audit.FORCING).expand(4, -1) if pde.spatial_dim == 2 else None
            live = WorkAudit(pde, scales.tolist(), "cpu")
            got = live.record(pde, x, reading, action, actual, f, None)
            self.assertLess(float(got["absolute_residual"].max()), 1.e-12)
            self.assertEqual(float(got["saturation_after_scale"][:3].sum()), 0.)
            self.assertTrue(bool((got["saturation_before_scale"] > 0).all()))
            for i in range(4):
                ref = audit.decompose(x[i:i+1], free[i:i+1], actual[i:i+1], reading[i:i+1],
                                      float(scales[i]), audit.design(pde))
                for k, t in zip(("D", "L", "E", "T", "R", "true_saving"),
                                ("magnitude", "clipping", "estimation", "drift", "response", "saving")):
                    with self.subTest(task=key, term=k, scale=float(scales[i])):
                        self.assertAlmostEqual(float(ref[k][0]), float(got[t][i]), delta=2.e-6)

    def test_removing_action_features_preserves_sensor_history(self):
        net = Observer(3, 2, 2, hidden=4)
        net.direction.copy_(torch.eye(2))
        with torch.no_grad():
            for value in net.parameters():
                value.fill_(.1)
        x, y = Causal(net, no_action=True), Causal(net, no_action=True)
        reset = Causal(net, reset=True)
        for k in range(4):
            measurement, mask = torch.ones(1, 3), torch.ones(1, 3)
            previous = torch.ones(1, 2)
            first = x.update(k, measurement, mask, previous)[1]
            second = y.update(k, measurement, mask, -previous)[1]
            torch.testing.assert_close(first, second)
        self.assertFalse(torch.allclose(first, reset.update(4, measurement, mask, previous)[1]))

    def test_conditional_mean_and_latent_risk_minimizers(self):
        # The sensor cannot distinguish two targets. POD discards coordinate 3.
        target = torch.tensor([[0., 3.], [4., 1.]], dtype=torch.float64)
        z = torch.tensor([[1., 0.], [-2., .5]], dtype=torch.float64)
        weight = torch.tensor([.75, .25], dtype=torch.float64)
        w = torch.tensor([[1., 2.], [.5, 1.]], dtype=torch.float64)  # rank deficient
        h = torch.tensor([[2., -.2], [-.2, 1.]], dtype=torch.float64)
        tau = .3
        mu, nu = weight @ target, weight @ z
        candidate = torch.linalg.solve(w @ h @ w.T+tau*torch.eye(2, dtype=w.dtype),
                                       w @ h @ mu + tau*nu)
        x = candidate.detach().requires_grad_()
        err = x @ w-target
        loss = weight @ (audit.bilinear(err, h, err)+tau*(x-z).square().sum(1))
        grad = torch.autograd.grad(loss, x)[0]
        self.assertLess(float(grad.norm()), 1.e-12)
        self.assertGreater(float((candidate-nu).norm()), 1.e-4)
        shifted = nu + torch.tensor([.2, -.4], dtype=w.dtype)
        torch.testing.assert_close(shifted @ w, nu @ w)

    def test_woodbury_lift_and_projection_risk_with_rank_loss(self):
        # Compare independent d-dimensional and m-dimensional solves. The
        # discarded field component contributes a nonzero conditional mean.
        rng = torch.Generator().manual_seed(373)
        for _, name, _ in audit.TASKS[:3]:
            u, h, q, alpha = audit.design(audit.build_env(name))
            n, m, d = len(q), len(h), 12
            basis = torch.randn(n, d, dtype=torch.float64, generator=rng)
            phi = torch.linalg.qr(basis, mode="reduced").Q * n**.5
            w = phi.T @ q
            x = torch.randn(n, dtype=torch.float64, generator=rng)
            nu = phi.T @ x / n
            mu = q.T @ x
            torch.testing.assert_close(mu, w.T @ nu + q.T @ (x-phi @ nu))
            # A Cholesky factor R, R.T R = H, is an equally valid whitening.
            root = torch.linalg.cholesky(h).T
            for matrix in (w, w.clone().index_fill(1, torch.tensor([2, 6]), 0.)):
                tau = .033
                a = root @ matrix.T
                delta = root @ (mu - matrix.T @ nu)
                direct = torch.linalg.solve(matrix @ h @ matrix.T + tau*torch.eye(d, dtype=h.dtype),
                                            matrix @ h @ mu + tau*nu)
                inv_delta = torch.linalg.solve(a @ a.T + tau*torch.eye(m, dtype=h.dtype), delta)
                lifted = nu + a.T @ inv_delta
                torch.testing.assert_close(lifted, direct, rtol=1.e-11, atol=1.e-13)
                torch.testing.assert_close(root @ (mu-matrix.T @ lifted), tau*inv_delta)
                self.assertLess(float(tau*inv_delta.norm()), float(delta.norm()))
                # True field evaluated under the same one-shot additive proxy.
                def saving(z):
                    control = -matrix.T @ z
                    return (alpha*(x.square()-(x+control @ u).square()).sum()
                            - .01*control.square().mean())

                gain = delta.square().sum() - (tau*inv_delta).square().sum()
                torch.testing.assert_close(saving(lifted)-saving(nu), gain, atol=1.e-13, rtol=1.e-11)

    def test_biased_readout_can_beat_a_perfect_target_after_scaling(self):
        h, p, scale = 1., .5, .5
        readings = torch.tensor([p, 1., 3.], dtype=torch.float64)
        action = -scale*readings.clamp(-audit.BOUND, audit.BOUND)
        savings = -h*action*(2*p+action)
        self.assertAlmostEqual(float(savings[0]), .1875)
        self.assertAlmostEqual(float(savings[1]), .25)
        self.assertEqual(int(savings.argmax()), 1)
        self.assertEqual(int((readings-p).square().argmin()), 0)

    def test_frozen_scale_curves_are_recoverable_from_means(self):
        for _, name, sensors in audit.TASKS[:3]:
            pde = audit.build_env(name)
            x, _ = audit.invisible_pair(pde, sensors)
            u, _, _, alpha = mats = audit.design(pde)
            base = .5
            reading = torch.linspace(-2., 2., len(u), dtype=u.dtype).repeat(2, 1)
            reading[1, :4] *= -.25
            c = reading.clamp(-audit.BOUND, audit.BOUND)
            v = audit.dynamics(pde, x, torch.zeros_like(c, dtype=x.dtype))
            w = audit.dynamics(pde, x, (-base*c).to(x.dtype))
            parts = audit.decompose(x, v, w, reading, base, mats)
            d, l, e, t = [parts[key].mean() for key in ("D", "L", "E", "T")]
            norm = d/(base*(2-base))
            bx = norm + (l+e)/(2*base)
            bv = bx + t/(2*base)
            for field, dot in ((x, bx), (v, bv)):
                state = field.double().flatten(1)
                for scale in (0., .25, .5, 1.):
                    a = -scale*c.double()
                    saving = alpha*(state.square()-(state+a @ u).square()).sum(1)
                    actual = (saving-.01*a.square().mean(1)).mean()
                    recovered = 2*scale*dot-scale**2*norm
                    self.assertAlmostEqual(float(actual), float(recovered), places=12)

    def test_subspace_correction_preserves_orthogonal_component(self):
        # Use the actual filter with a rank-deficient task matrix.
        d = torch.tensor([[1., 2.], [2., 4.], [0., 0.]])
        initial = torch.tensor([1., 3., 5.])
        estimate = torch.tensor([[4., 0., 0.]])
        obs = SimpleNamespace(observer=SimpleNamespace(direction=d),
                              update=lambda *args: (estimate, estimate @ d))
        f = SimpleNamespace(a_lin=torch.eye(3), b_lin=d, mu0_prior=initial, p0_cov=torch.eye(3),
                            c_site=torch.ones(1, 3), r_obs_cov=torch.eye(1), eye_lat=torch.eye(3),
                            k_fixed=torch.zeros(3, 1))
        net = SimpleNamespace(use_disturbance_port=False, obs_pred_head=None, pod_anchored=True,
                              belief_filter=f)
        filt = FrozenFilter(net, mode="subspace", observer=obs)
        z, _ = filt.update(0, torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 2))
        null = torch.tensor([2., -1., 0.])
        torch.testing.assert_close(z @ d, estimate @ d)
        torch.testing.assert_close((z-initial) @ null, torch.zeros(1))
        self.assertEqual(float(z[0, -1]), float(initial[-1]))

    def test_observer_causality_history_and_mask(self):
        net = Observer(3, 2, 2, hidden=4)
        net.direction.copy_(torch.eye(2))
        with torch.no_grad():
            for v in net.parameters():
                v.fill_(.1)
        one, two = Causal(net), Causal(net)
        for k in range(4):
            y, mask = torch.ones(1, 3), torch.tensor([[1., 0., 1.]])
            previous = torch.full((1, 2), float(k))
            other = y.clone()
            other[0, 1] = 1.e5
            a = one.update(k, y, mask, previous)[1]
            b = two.update(k, other, mask, previous)[1]
            torch.testing.assert_close(a, b)
        empty = torch.zeros(1, 3)
        keep = one.update(4, y, empty, previous)[1]
        reset = Causal(net, reset=True).update(4, y, empty, previous)[1]
        self.assertFalse(torch.allclose(keep, reset))

    def test_sensor_ambiguity_and_paired_regret(self):
        for key, task in self.results["tasks"].items():
            self.assertEqual(task["construction"]["max_after_clear"], 0.)
            self.assertEqual(task["construction"]["invisible_control_rank"], 2 if key=="KS" else 8)
            for r in task["refinements"].values():
                pair, matrix = r["pair"], task["matrix"]
                self.assertAlmostEqual(r["dt"]*r["substeps"], matrix["period"])
                self.assertGreater(pair["best_shared_regret"], .001)
                self.assertGreater(pair["plus_minus_gap"][0], .001)
                self.assertLess(pair["plus_minus_gap"][1], -.001)
                self.assertAlmostEqual(pair["best_binary_regret"], min(map(abs, pair["plus_minus_gap"]))/2)

    def test_perfect_state_can_harm_true_one_step_cost(self):
        for task in self.results["tasks"].values():
            for r in task["refinements"].values():
                drift = r["drift"]
                self.assertGreater(drift["proxy_saving"], 0.)
                self.assertLess(drift["physical_fp32_saving"], 0.)
                self.assertLess(drift["T"], -drift["proxy_saving"])
                self.assertLess((drift["D"]/.75 + drift["E"] + drift["L"] + drift["T"]), 0.)
                self.assertLess(abs(drift["residual"]), 1.e-13)

    def test_conditional_correlation_changes_with_policy(self):
        shift = self.results["algebra"]["information_shift"]
        self.assertEqual(shift["teacher"]["history_mse"], 0.)
        self.assertEqual(shift["deployed"]["history_mse"], 2.)
        self.assertEqual(shift["deployed"]["history_saving"], -.25)
        self.assertEqual(shift["deployed"]["sensor_only_saving"], .1875)

    def test_instantaneous_success_can_reverse_closed_loop(self):
        horizon = self.results["algebra"]["horizon"]
        self.assertGreater(min(horizon["local_savings"]), 0.)
        self.assertLess(horizon["actual_saving"], -2.)
        self.assertAlmostEqual(horizon["J_zero"], 18.)


if __name__ == "__main__":
    unittest.main()
