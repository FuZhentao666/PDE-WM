"""Wave-9 Sanity & Mathematical Verification Tests."""

from __future__ import annotations

import ast
import math
import py_compile
import re
import unittest
from pathlib import Path

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE9_PY_FILES = [
    "pde_wm/models/route_b_ph_wm.py",
    "pde_wm/envs/spectral_control_envs.py",
    "scripts/run_experiment.py",
    "scripts/run_pdebench_eval.py",
    "scripts/run_controlgym_v2_benchmark.py",
    "scripts/run_wave9_long_closed_loop.py",
    "scripts/run_wave9_decision_efficiency_audit.py",
    "scripts/run_wave9_orchestrator.py",
]

OPT_PY_FILES = [
    "scripts/run_wave9_sensor_study.py",
    "scripts/run_wave9_nonstationary_and_filter_audit.py",
    "scripts/build_wave9_report.py",
]


def _make_synthetic_data(nx: int = 64, n_tr: int = 24, t_len: int = 10):
    from pde_wm.envs.spectral_control_envs import build_env

    torch.manual_seed(7)
    env = build_env("ks1d", n_grid=nx)
    modes, _ = torch.linalg.qr(torch.randn(nx, 8))
    a_true = torch.diag(torch.tensor([1.07, 1.02, 0.96, 0.92, 0.88, 0.85, 0.82, 0.80]))
    b_true = torch.randn(8, env.action_dim) * 0.15
    z_lat = torch.zeros(n_tr, t_len, 8)
    z_lat[:, 0] = torch.randn(n_tr, 8) * 0.5
    a_tr = (torch.rand(n_tr, t_len - 1, env.action_dim) * 2.0 - 1.0) * 0.8
    for k in range(t_len - 1):
        z_lat[:, k + 1] = z_lat[:, k] @ a_true.T + a_tr[:, k] @ b_true.T
    u_tr = (z_lat @ modes.T).unsqueeze(2)
    meta = {
        "env": "ks1d",
        "spatial_dim": 1,
        "spatial_shape": [nx],
        "action_dim": env.action_dim,
        "observable_dim": 3,
        "channels": 1,
        "num_sensors": 8,
        "noise_std": 0.02,
    }
    return env, u_tr, a_tr, meta


class Wave9SanityTests(unittest.TestCase):
    def test_compile_and_no_hardcoded_remote_secrets(self) -> None:
        files = list(WAVE9_PY_FILES)
        for rel in OPT_PY_FILES:
            if (REPO_ROOT / rel).exists():
                files.append(rel)

        for rel in files:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            py_compile.compile(str(p), doraise=True)
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
            self.assertIsNone(re.search(r"/data\d+/fzt|\b43\.138\.\d+\.\d+\b", src), f"Hardcoded host/path in {rel}")

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_linear_exact_vs_zero_res_equivalence_and_thm1_bound(self) -> None:
        from scripts.run_experiment import build_method

        env, u_tr, a_tr, meta = _make_synthetic_data()
        y_clean_fn = lambda u_in: env.observe_sparse(u_in, num_sensors=8, noise_std=0.0)[0]

        m_lin = build_method("res_linear_exact", meta, torch.device("cpu"), dt=0.2)
        m_z_imp = build_method("res_zero_imp_nosat", meta, torch.device("cpu"), dt=0.2)
        m_z_exp = build_method("res_zero_exp_sat", meta, torch.device("cpu"), dt=0.2)
        m_ph = build_method("res_ph_cayley", meta, torch.device("cpu"), dt=0.2)

        for mod in (m_lin, m_z_imp, m_z_exp, m_ph):
            mod.init_pod_anchor(u_tr, a_tr, y_clean_fn, noise_std=0.02)
            mod.eval()

        with torch.no_grad():
            z0 = m_lin.encode_privileged(u_tr[:6, 0])
            z_lin = z0.clone()
            z_zimp = z0.clone()
            z_ph = z0.clone()
            h0 = 0.5 * z_ph.square().sum(dim=-1)
            sum_b2 = torch.zeros_like(h0)
            alpha = float(m_ph.alpha_diss)
            h_dt = float(m_ph.dt_default)

            for k in range(a_tr.shape[1]):
                ak = a_tr[:6, k]
                z_lin, _ = m_lin.dynamics.forward_step(z_lin, ak, return_aux=True)
                z_zimp, _ = m_z_imp.dynamics.forward_step(z_zimp, ak, return_aux=True)
                z_ph, aux_ph = m_ph.dynamics.forward_step(z_ph, ak, return_aux=True)

                diff_lz = (z_lin - z_zimp).abs().max().item()
                self.assertLess(diff_lz, 1e-4, f"res_linear_exact != res_zero_imp_nosat at step {k}: {diff_lz}")
                self.assertLess(float(aux_ph["power_residual"].item()), 1e-5)

                sum_b2 = sum_b2 + aux_ph["b_norm_sq_sample"]
                ht = 0.5 * z_ph.square().sum(dim=-1)
                rhs_bound = h0 + (h_dt / (4.0 * alpha)) * sum_b2
                ratio = (ht / rhs_bound.clamp(min=1e-8)).amax().item()
                self.assertLessEqual(ratio, 1.0001, f"Theorem 1 energy bound violated: ratio={ratio}")

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_2x2x2_factorial_variants_and_e9_filter_modes(self) -> None:
        from scripts.run_experiment import build_method

        env, u_tr, a_tr, meta = _make_synthetic_data()
        y_clean_fn = lambda u_in: env.observe_sparse(u_in, num_sensors=8, noise_std=0.0)[0]

        variants = [
            "res_ph_cayley",
            "res_ph_exp_nosat",
            "res_ph_imp_nosat",
            "res_ph_imp_sat",
            "res_free_exp_sat",
            "res_free_exp_nosat",
            "res_free_imp_sat",
            "res_free_lowrank",
            "res_ph_diag_r",
            "res_ph_fixed_gain",
            "res_ph_lmmse_alltime",
        ]
        y_seq, m_seq = env.observe_sparse(u_tr[:4].reshape(-1, 1, 64), num_sensors=8, noise_std=0.02)
        y_seq = y_seq.view(4, u_tr.shape[1], -1)
        m_seq = m_seq.view(4, u_tr.shape[1], -1)

        for name in variants:
            mod = build_method(name, meta, torch.device("cpu"), dt=0.2, latent_dim=24, gal_kj=16, gal_kr=4)
            mod.init_pod_anchor(u_tr, a_tr, y_clean_fn, noise_std=0.02)
            mod.train()
            loss, _ = mod.compute_training_loss(u_tr[:4], a_tr[:4], y_seq, m_seq)
            self.assertTrue(bool(torch.isfinite(loss)), f"Non-finite loss for {name}")
            loss.backward()
            has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters() if p.requires_grad)
            self.assertTrue(has_grad, f"Missing finite grad for {name}")

            if name == "res_ph_lmmse_alltime":
                mod.eval()
                with torch.no_grad():
                    mu0, _, _ = mod.belief_init_online(y_seq[:, 0], m_seq[:, 0])
                    mu1, _, _ = mod.belief_step_online(mu0, None, a_tr[:4, 0], y_seq[:, 1], m_seq[:, 1])
                    self.assertTrue(bool(torch.isfinite(mu1).all()))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_custom_2d_sensor_coords_and_nonstationary_schedules(self) -> None:
        from pde_wm.envs.spectral_control_envs import build_env

        env2d = build_env("ns2d_jets_switch", resolution=32)
        u0 = env2d.sample_initial_state(4, torch.device("cpu"))
        coords = torch.tensor([[i, (i * 3) % 32] for i in range(16)], dtype=torch.long)
        y_custom, m_custom = env2d.observe_sparse(u0, num_sensors=16, noise_std=0.0, sensor_coords=coords)
        self.assertEqual(y_custom.shape, (4, 16))
        self.assertEqual(m_custom.shape, (4, 16))
        for j in range(16):
            expected = u0[:, 0, int(coords[j, 0]), int(coords[j, 1])]
            self.assertTrue(torch.allclose(y_custom[:, j], expected))

        for mode in ("multi_jump", "fast_drift"):
            fp_seq, sw = env2d.sample_forcing_schedule(4, 30, torch.device("cpu"), mode=mode)
            self.assertEqual(fp_seq.shape, (4, 30, 3))
            self.assertEqual(sw.shape, (4,))
            self.assertTrue(bool(torch.isfinite(fp_seq).all()))

    def test_bootstrap_ci_local(self) -> None:
        from scripts.build_wave9_report import paired_bootstrap_ci

        a = [10.0, 12.0, 14.0, 11.0, 15.0, 13.0]
        b = [5.0, 6.0, 8.0, 5.5, 9.0, 7.0]
        res = paired_bootstrap_ci(a, b, n_boot=20000, seed=202709)
        self.assertEqual(res["n"], 6)
        self.assertGreater(res["ci95_lo"], 4.0)
        self.assertAlmostEqual(res["win_rate_pct"], 100.0, places=5)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_sensor_aliasing_and_single_frame_mlp_wrapper(self) -> None:
        from scripts.run_wave9_sensor_study import audit_layout_observability, build_sensor_coords
        from scripts.run_wave9_nonstationary_and_filter_audit import _SingleFrameMLPBeliefWrapper
        from scripts.run_experiment import build_method, evaluate_closed_loop_control, evaluate_filter_field_audit

        phi_dummy, _ = torch.linalg.qr(torch.randn(64 * 64, 16, dtype=torch.float64))
        c_per = build_sensor_coords("periodic_uniform", (64, 64), 16, phi_dummy)
        c_jit = build_sensor_coords("jittered_0", (64, 64), 16, phi_dummy)
        c_qr = build_sensor_coords("pod_qr", (64, 64), 16, phi_dummy)
        self.assertEqual(c_per.shape, (16, 2))
        self.assertEqual(c_qr.shape, (16, 2))

        aud_per = audit_layout_observability(c_per, (64, 64), phi_dummy)
        aud_jit = audit_layout_observability(c_jit, (64, 64), phi_dummy)
        self.assertGreater(aud_per["aliasing_max_mag_kf4"], 0.99)
        self.assertLess(aud_jit["aliasing_max_mag_kf4"], 0.80)

        env, u_tr, a_tr, meta = _make_synthetic_data()
        y_clean_fn = lambda u_in: env.observe_sparse(u_in, num_sensors=8, noise_std=0.0)[0]
        base = build_method("res_ph_cayley", meta, torch.device("cpu"), dt=0.2)
        base.init_pod_anchor(u_tr, a_tr, y_clean_fn, noise_std=0.02)
        wrap = _SingleFrameMLPBeliefWrapper(base, obs_dim=8, latent_dim=base.latent_dim)
        y_sp, m_sp = env.observe_sparse(u_tr[:2, :3].reshape(-1, 1, 64), num_sensors=8, noise_std=0.02)
        y_sp, m_sp = y_sp.view(2, 3, -1), m_sp.view(2, 3, -1)
        with torch.no_grad():
            mus, _, priors = wrap.filter_sparse_sequence(y_sp, m_sp, a_tr[:2, :2], return_priors=True)
            self.assertEqual(mus.shape, (2, 3, base.latent_dim))
            self.assertEqual(priors.shape, (2, 3, base.latent_dim))
            self.assertTrue(bool(torch.isfinite(mus).all()))
        fa = evaluate_filter_field_audit(env, wrap, u_tr[:2, 0], steps=3, num_sensors=8, noise_std=0.02)
        self.assertIn("clean_post_rel_l2", fa)
        self.assertTrue(math.isfinite(fa["clean_post_rel_l2"]))
        cl = evaluate_closed_loop_control(
            env,
            wrap,
            "single_frame_mlp_alltime",
            u_tr[:2, 0],
            horizon=2,
            num_sensors=8,
            noise_std=0.02,
            planner_cost="decode",
            mpc_mode="grad",
            plan_horizon=2,
            grad_steps=2,
        )
        self.assertTrue(math.isfinite(float(cl["paired_gain_pct"])))


if __name__ == "__main__":
    unittest.main()
