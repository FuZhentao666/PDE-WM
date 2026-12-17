"""W10-F regression tests. Run via python -m unittest tests.test_wave10_theory."""

import itertools
import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.models.route_b_ph_wm import DissipativePortHamiltonianCell
    from scripts import verify_wave10_theory as checks


@unittest.skipUnless(torch is not None, "Requires PyTorch")
class Wave10TheoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.old_threads)

    def test_dense_and_woodbury_two_production_branches(self):
        for anchored, h in itertools.product((True, False), (0.2, 0.08)):
            with self.subTest(anchored=anchored, h=h):
                r = checks.verify_solvers(1042, anchored=anchored, h=h)
                self.assertLess(r["power_direct_fp64"], 1e-12)
                self.assertLess(r["state_direct_vs_woodbury_fp64"], 1e-12)
                self.assertLess(r["gradient_actual_vs_direct"], 5e-6)
                self.assertGreater(r["operator_at_midpoint_wrong_residual"], 1e-5)

    def test_constant_supply_growth_and_theta_intervention(self):
        # The executable audit unrolls 4096 steps. A prefix suffices for CI.
        rows = checks.verify_counterexample(steps=128)["checkpoints"]
        for row in rows:
            case = row["B=0.52"]
            self.assertGreaterEqual(case["H_actual_fp32"], case["H_lower"])
            self.assertLessEqual(case["H_recurrence_fp64"], case["H_upper_exact_arithmetic"])
            self.assertLess(case["H_theta_fp64"], case["H_recurrence_fp64"])
        self.assertGreater(rows[-1]["B=0.04"]["fraction_of_allowed_growth_fp64"], 0.999)

    def test_contraction_and_threshold(self):
        self.assertLess(checks.verify_contraction()["largest_spectral_norm_minus_bound"], 1e-11)
        for c in (0.004, 0.1, 1.0, 10.0):
            theta = 0.5 * (1 + c / (1 + math.hypot(1, c)))
            q = checks.theta_bound(theta, c)
            self.assertAlmostEqual(q, 1 - c/(1 + theta*c), places=13)
            self.assertAlmostEqual(q, (1-theta)/theta, places=13)
            self.assertLess(q, 1)
            self.assertEqual(checks.theta_bound(0.5, c), 1)

    def test_implicit_positive_anchor_counterexample(self):
        # Positive S_+ now enters the operator. A zero b cannot certify decay.
        cell = DissipativePortHamiltonianCell(
            latent_dim=1, action_dim=1, pod_anchored=True, zero_residual=True,
            s_pos_placement="implicit", s_pos_saturate=True,
        ).eval()
        cell.set_linear_anchor({
            "s_pos": torch.tensor([[0.5]]), "a_lin": torch.tensor([[(1+0.048)/(1-0.048)]]),
        })
        z = torch.tensor([[0.1]])
        nxt, aux = cell.forward_step(z, torch.zeros_like(z))
        self.assertEqual(float(aux["b_norm_sq_sample"].item()), 0.0)
        self.assertGreater(float(nxt.square().item()), float(z.square().item()))
        self.assertGreater(float(aux["power_residual"]), 0.0)

    def test_masked_joseph_update_and_signed_injection(self):
        r = checks.verify_assimilation()
        full, first, _, blackout = r["adaptive_dH_full_first_second_blackout"]
        self.assertGreater(full, 0)
        self.assertLess(first, 0)
        self.assertAlmostEqual(blackout, 0, places=7)
        self.assertLess(r["max_cov_error"], 2e-6)
        self.assertLess(r["max_power_error"], 5e-6)

    def test_interpolation_and_energy_budget(self):
        for z, d0, d1 in ((1.0, -0.5, 2.0), (-0.5, -1.0, 0.0), (0.1, -3.0, 0.1)):
            for weight in (0, 0.25, 0.5, 0.75, 1):
                delta = (1-weight)*d0 + weight*d1
                energy = lambda d: z*d + d*d/2
                convex = (1-weight)*energy(d0) + weight*energy(d1)
                self.assertAlmostEqual(energy(delta), convex - weight*(1-weight)*(d1-d0)**2/2)
                for budget in (0, 0.1):
                    if delta == 0:
                        scale = 1.0
                    else:
                        b = z*delta
                        scale = min(1.0, (math.sqrt(b*b + 2*delta**2*budget) - b) / delta**2)
                    self.assertGreaterEqual(scale, 0.0)
                    self.assertLessEqual(energy(scale*delta), budget + 1e-12)
                    if scale < 1:
                        self.assertAlmostEqual(energy(scale*delta), budget)

    def test_single_realization_and_population_kalman_risk(self):
        r = checks.verify_estimation_reversal()
        self.assertLess(r["kalman"]["l2"], r["fixed_gain_anchored"]["l2"])
        self.assertGreater(r["kalman"]["regret"], r["fixed_gain_anchored"]["regret"])
        self.assertGreater(r["fixed_minus_kalman_expected_weighted_risk_under_assumed_moments"], 0)

    def test_frozen_filter_interpolation_and_energy_split(self):
        from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
        from pde_wm.wave10.filters import FrozenFilter

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1042)
            net = PortHamiltonianPDEWorldModel(
                spatial_dim=1, spatial_shape=(2,), action_dim=1, obs_dim=1,
                latent_dim=2, pod_anchored=True, integrator="linear_exact",
            ).eval()
        anchor = {
            "a_lin": 0.9 * torch.eye(2), "b_lin": torch.tensor([[1.0], [0.0]]),
            "q_cov": 0.01 * torch.eye(2), "p0_cov": torch.eye(2),
            "c_site": torch.tensor([[1.0, 0.5]]), "r_obs_cov": torch.tensor([[0.2]]),
        }
        net.dynamics.set_linear_anchor(anchor)
        net.belief_filter.set_linear_anchor(anchor)
        update = lambda mode: FrozenFilter(net, mode)
        dynamic, fixed, mixed = (update(mode) for mode in ("adaptive", "fixed", "mix0.25"))
        y = torch.tensor([[1.0], [-0.4]])
        ymask = torch.ones_like(y)
        a = dynamic.update(0, y, ymask, None)[0]
        f = fixed.update(0, y, ymask, None)[0]
        z, stats = mixed.update(0, y, ymask, None)
        torch.testing.assert_close(z, 0.25*a + 0.75*f)
        torch.testing.assert_close(stats["dH_assim"], checks._energy(z))
        new, stats = mixed.update(1, 0*y, 0*ymask, 0.1*y)
        torch.testing.assert_close(stats["dH_assim"], torch.zeros_like(y[:, 0]))
        torch.testing.assert_close(stats["dH_prop"] + stats["dH_assim"], checks._energy(new)-checks._energy(z))

    def test_wave10_projection_matches_action_gradient_difference(self):
        from pde_wm.wave10.filters import projections

        a = torch.tensor([[0.85, 0.2, 0.3], [0.08, 0.75, 0.4], [0.02, 0.0, 0.7]])
        b = torch.tensor([[0.3, 0.2], [-0.2, 0.05], [0.0, 0.01]])
        offset = torch.tensor([-0.35, 0.17, 0.56])
        z = torch.tensor([0.2, 0.4, -1.0])
        e = torch.tensor([0.31, -0.09, 0.6])
        horizon = 6
        controls = torch.linspace(-1, 1, 2*horizon).reshape(horizon, 2).requires_grad_()
        weight = projections({"a_lin": a, "b_lin": b}, horizon=horizon)

        def gradient(initial):
            state = initial
            loss = 0
            for u in controls:
                state = a @ state + b @ u + offset
                loss += 0.5*state.square().sum() + 0.01*u.square().mean()
            return torch.autograd.grad(loss, controls)[0].flatten()

        torch.testing.assert_close(gradient(z + e) - gradient(z), weight @ e, atol=8e-7, rtol=3e-6)

    def test_pod_cost_decomposition_in_real_environments(self):
        gen = torch.Generator().manual_seed(1042)
        for name, kwargs, beta in (
            ("ks1d_burnin", {"n_grid": 64}, 1.0),
            ("ns2d_jets_switch", {"resolution": 32}, 0.5),
            ("ns2d_turb_switch", {"resolution": 32}, 0.5),
        ):
            with self.subTest(name=name):
                env = build_env(name, **kwargs).double()
                shape = (64,) if env.spatial_dim == 1 else (32, 32)
                n = math.prod(shape)
                rand = lambda *dims: torch.randn(*dims, generator=gen, dtype=torch.float64)
                u = rand(3, n)
                phi = torch.linalg.qr(rand(n, 6), mode="reduced").Q * math.sqrt(n)
                z = u @ phi / n
                e = rand(3, 6)
                controls = rand(3, env.action_dim).clamp(-1.2, 1.2)
                tau2 = (u - z @ phi.T).square().mean(-1)
                true = env.compute_step_cost(u.reshape(3, 1, *shape), controls)
                pred = beta * (z + e).square().sum(-1) + 0.01 * controls.square().mean(-1)
                gap = beta * ((2*z*e + e.square()).sum(-1) - tau2)
                torch.testing.assert_close(pred - true, gap, atol=2e-13, rtol=2e-13)

    def test_lifted_action_metric_and_constrained_regret(self):
        # Scalar action and a two-output quadratic objective with an affine offset.
        f0, f1, b0, b1, r = 1.2, -0.3, 0.9, 0.7, 0.01
        h = b0*b0 + b1*b1 + r
        cost = lambda a: (f0+b0*a)**2 + (f1+b1*a)**2 + r*a*a
        for error in ((0.4, -0.1), (-b1, b0), (3.0, 1.0)):
            d = b0*error[0] + b1*error[1]
            estimate = lambda a: (f0 + error[0]+b0*a)**2 + (f1 + error[1]+b1*a)**2 + r*a*a
            a_star = -(b0*f0 + b1*f1)/h
            a_hat = a_star - d/h
            self.assertAlmostEqual(cost(a_hat) - cost(a_star), d*d/h)
            clip = lambda a: max(-0.5, min(0.5, a))
            self.assertLessEqual(cost(clip(a_hat)) - cost(clip(a_star)), d*d/h + 1e-14)
            self.assertAlmostEqual((estimate(1)-cost(1))-(estimate(-0.2)-cost(-0.2)), 2*1.2*d)

    def test_optimizer_exploiting_wrong_input_sign(self):
        rows = checks.verify_overoptimization()
        self.assertEqual([row["steps"] for row in rows], [1, 2, 5, 10, 20, 40])
        self.assertLess(rows[-1]["predicted"], rows[0]["predicted"])
        self.assertGreater(rows[-1]["true"], rows[0]["true"])

    def test_receding_horizon_regret_needs_tail_and_coverage(self):
        # Exhaust a finite control problem. A perfect short model can omit good continuations.
        def value(x, length):
            if not length:
                return 0.0
            return min((x+a)**2 + 0.1*a*a + value(x+a, length-1) for a in (-1, 0, 1))

        x, length = 2, 4
        optimal = value(x, length)
        total = sum_advantage = sum_bound = 0.0
        for remaining in range(length, 0, -1):
            candidates = (0, 1) if remaining == length else (-1, 0, 1)
            costs = [(x+a)**2 + 0.1*a*a for a in candidates]
            q = [cost + value(x+a, remaining-1) for a, cost in zip(candidates, costs)]
            current = value(x, remaining)
            gap = min(q) - current
            tail = [cost - qi for cost, qi in zip(costs, q)]
            i = costs.index(min(costs))
            sum_advantage += q[i] - current
            sum_bound += gap + max(tail) - min(tail)
            total += costs[i]
            x += candidates[i]
        self.assertGreater(total, optimal)
        self.assertAlmostEqual(total - optimal, sum_advantage)
        self.assertLessEqual(sum_advantage, sum_bound + 1e-12)


if __name__ == "__main__":
    unittest.main()
