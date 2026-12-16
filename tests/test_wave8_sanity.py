"""Wave-8 sanity & runtime verification tests (POD-anchored Route B, PureGrad MPC, ns2d_turb_switch, ControlGym v2)."""

from __future__ import annotations

import ast
import py_compile
import re
import tempfile
import unittest
from pathlib import Path

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE8_PY_FILES = [
    "pde_wm/models/route_b_ph_wm.py",
    "pde_wm/models/fno_baseline.py",
    "pde_wm/planners/latent_mpc.py",
    "pde_wm/envs/spectral_control_envs.py",
    "scripts/generate_datasets.py",
    "scripts/run_experiment.py",
    "scripts/run_p0_replay_audit.py",
    "scripts/run_controlgym_v2_benchmark.py",
    "scripts/run_candidate_regret_audit.py",
]


class Wave8SanityTests(unittest.TestCase):
    def test_python_compile_and_no_hardcoded_remote_secrets(self) -> None:
        files_to_check = list(WAVE8_PY_FILES)
        gate_script = REPO_ROOT / "scripts/run_wave8_gate.py"
        if gate_script.exists():
            files_to_check.append("scripts/run_wave8_gate.py")

        for rel in files_to_check:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            py_compile.compile(str(p), doraise=True)
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
            self.assertIsNone(re.search(r"/data\d+/fzt|\b43\.138\.\d+\.\d+\b", src), f"Hardcoded host/path in {rel}")

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_pod_anchored_epoch0_matches_dmdc(self) -> None:
        from pde_wm.envs.spectral_control_envs import build_env
        from scripts.run_experiment import build_method

        torch.manual_seed(42)
        env = build_env("ks1d", n_grid=64)
        nx = 64
        latent_dim = 32
        adim = env.action_dim
        meta = {
            "env": "ks1d",
            "spatial_dim": 1,
            "spatial_shape": [nx],
            "action_dim": adim,
            "observable_dim": 3,
            "channels": 1,
            "num_sensors": 8,
            "noise_std": 0.02,
        }

        # Synthetic trajectories with both stable and unstable linear modes so s_pos != 0 is exercised
        n_tr, t_len = 24, 10
        modes = torch.randn(nx, 8)
        modes, _ = torch.linalg.qr(modes)
        a_true = torch.diag(torch.tensor([1.08, 1.03, 0.96, 0.92, 0.88, 0.85, 0.82, 0.80]))
        b_true = torch.randn(8, adim) * 0.15
        z_lat = torch.zeros(n_tr, t_len, 8)
        z_lat[:, 0] = torch.randn(n_tr, 8) * 0.5
        a_tr = (torch.rand(n_tr, t_len - 1, adim) * 2.0 - 1.0) * 0.8
        for k in range(t_len - 1):
            z_lat[:, k + 1] = z_lat[:, k] @ a_true.T + a_tr[:, k] @ b_true.T
        u_tr = (z_lat @ modes.T).unsqueeze(2)  # [N, T, 1, nx]

        m_ph = build_method("res_ph_cayley", meta, torch.device("cpu"), dt=0.2)
        m_flr = build_method("res_free_lowrank", meta, torch.device("cpu"), dt=0.2)
        self.assertEqual(sum(p.numel() for p in m_ph.parameters()), sum(p.numel() for p in m_flr.parameters()))

        y_clean_fn = lambda u_in: env.observe_sparse(u_in, num_sensors=8, noise_std=0.0)[0]
        anch_ph = m_ph.init_pod_anchor(u_tr, a_tr, y_clean_fn, noise_std=0.02)
        m_flr.init_pod_anchor(u_tr, a_tr, y_clean_fn, noise_std=0.02)
        self.assertGreater(float(anch_ph["s_pos"].abs().max().item()), 1e-3)

        m_ph.eval()
        m_flr.eval()
        with torch.no_grad():
            z0 = m_ph.encode_privileged(u_tr[:4, 0])
            a0 = a_tr[:4, 0]
            z_dmdc = z0 @ m_ph.dynamics.a_lin.T + a0 @ m_ph.dynamics.b_lin.T + m_ph.dynamics.f_lin
            z_ph, _ = m_ph.dynamics.forward_step(z0, a0)
            z_flr, _ = m_flr.dynamics.forward_step(z0, a0)
            self.assertLess(float((z_ph - z_dmdc).abs().max().item()), 2e-2)
            self.assertLess(float((z_flr - z_dmdc).abs().max().item()), 2e-2)

            # Parseval POD energy identity: mean_x decode(z)^2 == sum_d z^2
            u_dec = m_ph.decode(z0).reshape(4, -1)
            parseval_diff = (u_dec.square().mean(dim=-1) - z0.square().sum(dim=-1)).abs().max().item()
            self.assertLess(float(parseval_diff), 1e-4)

            # Random nonzero Galerkin weights: verify exact skew J_theta, PSD R_theta, & Cayley power balance
            for p in m_ph.dynamics.parameters():
                p.data.normal_(mean=0.0, std=0.05)
            _, j_th, r_th = m_ph.dynamics._galerkin_residuals(z0)
            self.assertLess(float((j_th + j_th.transpose(-1, -2)).abs().max().item()), 1e-6)
            self.assertGreaterEqual(float(torch.linalg.eigvalsh(r_th).min().item()), -1e-6)
            _, aux_gal = m_ph.dynamics.forward_step(z0, a0, dt=0.2, return_aux=True)
            self.assertLess(float(aux_gal["power_residual"].item()), 1e-4)

            a_roll = torch.zeros(4, 20, adim)
            r_ph = m_ph.rollout_latent(z0, a_roll)
            r_flr = m_flr.rollout_latent(z0, a_roll)
            self.assertEqual(r_ph.shape, (4, 20, latent_dim))
            self.assertTrue(torch.isfinite(r_ph).all())
            self.assertTrue(torch.isfinite(r_flr).all())

        # Readout decoupling & res_gru_rssm compatibility check
        q_tr = torch.rand(4, t_len, 3)
        y_tr = y_clean_fn(u_tr[:4].reshape(-1, 1, nx)).view(4, t_len, 8)
        m_tr = torch.ones_like(y_tr)
        m_ph.eval()
        with torch.no_grad():
            _, st1 = m_ph.compute_training_loss(u_tr[:4], a_tr[:4], y_tr, m_tr, q_tr)
            for p in m_ph.readout_head.parameters():
                p.data.add_(10.0)
            _, st2 = m_ph.compute_training_loss(u_tr[:4], a_tr[:4], y_tr, m_tr, q_tr)
            self.assertAlmostEqual(st1["val_loss_clean"], st2["val_loss_clean"], places=6)

        m_gru = build_method("res_gru_rssm", meta, torch.device("cpu"), dt=0.2)
        m_gru.init_pod_anchor(u_tr, a_tr, y_clean_fn, noise_std=0.02)
        loss_gru, _ = m_gru.compute_training_loss(u_tr[:4], a_tr[:4], y_tr, m_tr, q_tr)
        self.assertTrue(torch.isfinite(loss_gru))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_anchored_kf_and_no_history_ablation(self) -> None:
        from pde_wm.envs.spectral_control_envs import build_env
        from scripts.run_experiment import build_method

        torch.manual_seed(7)
        env = build_env("ks1d", n_grid=64)
        meta = {
            "env": "ks1d",
            "spatial_dim": 1,
            "spatial_shape": [64],
            "action_dim": env.action_dim,
            "observable_dim": 3,
            "channels": 1,
            "num_sensors": 8,
            "noise_std": 0.02,
        }
        u0 = env.sample_initial_state(8, torch.device("cpu"))
        a_seq = (torch.rand(8, 8, env.action_dim) * 2.0 - 1.0) * 0.5
        u_list = [u0]
        cur = u0
        for k in range(8):
            cur = env.step(cur, a_seq[:, k])
            u_list.append(cur)
        u_seq = torch.stack(u_list, dim=1)

        m_kf = build_method("res_ph_cayley", meta, torch.device("cpu"), dt=0.2)
        m_nh = build_method("res_ph_no_history", meta, torch.device("cpu"), dt=0.2)
        y_fn = lambda u_in: env.observe_sparse(u_in, num_sensors=8, noise_std=0.0)[0]
        anch = m_kf.init_pod_anchor(u_seq, a_seq, y_fn, noise_std=0.02)
        m_nh.init_pod_anchor(u_seq, a_seq, y_fn, noise_std=0.02)
        self.assertIn("r_obs_cov", anch)
        self.assertIn("dist_basis", anch)

        # Online 50% dropout AND 100% blackout covariance test: full r_obs_cov preserves finite SPD covariance
        y0, m0 = env.observe_sparse(u_seq[:2, 0], num_sensors=8, noise_std=0.02)
        mu, st, w = m_kf.belief_init_online(y0, m0)
        for k in range(6):
            mk = (torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=m0.dtype).expand_as(m0)) if k < 3 else torch.zeros_like(m0)
            yk = y0 * mk
            mu, st, w = m_kf.belief_step_online(mu, st, a_seq[:2, k], yk, mk, w_prev=w)
            self.assertTrue(torch.isfinite(mu).all())
            self.assertTrue(torch.isfinite(st).all())
            self.assertTrue((st.diagonal(dim1=-2, dim2=-1) > 0).all())
            self.assertGreater(float(torch.linalg.eigvalsh(st).min().item()), 0.0)
            self.assertLess(float((st - st.transpose(-1, -2)).abs().max().item()), 1e-5)

        # No-history ablation must be invariant to shuffling past frames
        y_all = y_fn(u_seq.reshape(-1, 1, 64)).view(8, 9, 8)
        m_all = torch.ones_like(y_all)
        mu_orig, _ = m_nh.filter_sparse_sequence(y_all, m_all, a_seq)
        perm = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4])
        y_shuf = torch.cat([y_all[:, perm], y_all[:, -1:]], dim=1)
        m_shuf = torch.cat([m_all[:, perm], m_all[:, -1:]], dim=1)
        mu_shuf, _ = m_nh.filter_sparse_sequence(y_shuf, m_shuf, a_seq[:, perm])
        self.assertLess(float((mu_orig[:, -1] - mu_shuf[:, -1]).abs().max().item()), 1e-5)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_puregrad_mpc_and_decode_cost(self) -> None:
        from pde_wm.planners.latent_mpc import GradientHybridLatentMPC

        torch.manual_seed(11)
        mpc = GradientHybridLatentMPC(
            action_dim=4,
            horizon=4,
            cem_samples=0,
            cem_iters=0,
            cem_elites=1,
            grad_steps=12,
            grad_lr=0.15,
            action_bound=1.2,
        )
        z0 = torch.randn(3, 6)
        b_mat = torch.eye(6, 4)

        def _lin_rollout(z_s: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
            cur = z_s
            zs = []
            for k in range(a_seq.shape[1]):
                cur = cur + a_seq[:, k] @ b_mat.T
                zs.append(cur)
            return torch.stack(zs, dim=1)

        field_cost_fn = lambda z_tr: z_tr.square().mean(dim=(-2, -1))
        zero_cost = float(field_cost_fn(_lin_rollout(z0, torch.zeros(3, 4, 4))).mean().item())
        act, _, seq = mpc.plan_step(z0, _lin_rollout, field_cost_fn=field_cost_fn, return_seq=True)
        warm = torch.cat([seq[:, 1:], seq.new_zeros((3, 1, 4))], dim=1)
        act2, _, seq2 = mpc.plan_step(z0, _lin_rollout, field_cost_fn=field_cost_fn, return_seq=True, warm_start=warm)
        opt_cost = float(field_cost_fn(_lin_rollout(z0, seq2)).mean().item())
        self.assertTrue(torch.isfinite(act).all() and torch.isfinite(act2).all())
        self.assertLessEqual(float(seq2.abs().max().item()), 1.2 + 1e-6)
        self.assertLess(opt_cost, zero_cost)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_ns2d_turb_switch_finite(self) -> None:
        from pde_wm.envs.spectral_control_envs import build_env

        torch.manual_seed(13)
        env = build_env("ns2d_turb_switch", resolution=64)
        self.assertEqual(env.name, "ns2d_turb_switch")
        self.assertAlmostEqual(float(env.reynolds), 1000.0)
        self.assertAlmostEqual(float(env.dt), 0.0025)
        self.assertEqual(int(env.substeps), 40)

        w = env.sample_initial_state(2, torch.device("cpu"), param_scale=2.0)
        fp, _ = env.sample_forcing_schedule(2, 20, torch.device("cpu"), mode="jump")
        for k in range(20):
            act = torch.randn(2, env.action_dim).clamp(-1.0, 1.0)
            w = env.step(w, act, forcing_params=fp[:, k])
            q = env.compute_functionals(w)
            self.assertTrue(torch.isfinite(w).all())
            self.assertTrue(torch.isfinite(q).all())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_controlgym_burgers_and_allen_cahn_sym_smoke(self) -> None:
        from scripts.run_controlgym_v2_benchmark import (
            evaluate_classical_controlgym_baselines,
            load_or_build_v2_dataset,
            run_one_model,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for env_name in ("allen_cahn_sym", "burgers"):
                cache_p = Path(tmpdir) / f"{env_name}.pt"
                env, data = load_or_build_v2_dataset(
                    env_name=env_name,
                    cache_path=cache_p,
                    horizon=6,
                    noise_std=0.2,
                    sensor_mode="full",
                    device=torch.device("cpu"),
                    smoke=True,
                    synthetic_fallback=True,
                )
                base_rows = evaluate_classical_controlgym_baselines(env, env_name, data, plan_horizon=4)
                methods_seen = {r["method"] for r in base_rows}
                self.assertIn("DMDc_KF_LQR_Hmatch", methods_seen)
                self.assertIn("DMDc_KF_LQR_Hfull", methods_seen)

                for m_name in ("res_ph_cayley", "res_ph_cayley_do", "res_gru_rssm"):
                    rec = run_one_model(
                        env,
                        data,
                        method=m_name,
                        seed=42,
                        epochs=2,
                        batch_size=8,
                        device=torch.device("cpu"),
                        planner_cost="decode",
                        mpc_mode="grad",
                        plan_horizon=4,
                    )
                    self.assertTrue(rec["pod_anchored"])
                    self.assertIsNotNone(rec["id_control"]["paired_gain_pct"])
                    self.assertEqual(rec["id_control"]["failure_rate"], 0.0)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in local environment")
    def test_saddle_free_galerkin_init_has_nonzero_first_step_grads(self) -> None:
        from pde_wm.models.route_b_ph_wm import DissipativePortHamiltonianCell

        torch.manual_seed(17)
        cell = DissipativePortHamiltonianCell(
            latent_dim=16,
            action_dim=4,
            integrator="cayley",
            dynamics_structure="ph",
            pod_anchored=True,
        )
        z = torch.randn(8, 16)
        m_res, j_theta, r_theta = cell._galerkin_residuals(z)
        self.assertLess(float(j_theta.abs().max().item()), 1e-7)
        r_sym = 0.5 * (r_theta + r_theta.transpose(-1, -2))
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(r_sym).min().item()), -1e-6)
        self.assertLess(float(r_theta.abs().max().item()), 0.05)

        loss = (m_res @ z.unsqueeze(-1)).square().mean() + (m_res * torch.randn_like(m_res)).mean()
        loss.backward()
        self.assertGreater(float(cell.gal_wj.grad.norm().item()), 1e-4)
        self.assertGreater(float(cell.gal_wr.grad.norm().item()), 1e-6)
        self.assertGreater(float(cell.gal_l1.grad.norm().item()), 1e-5)
        self.assertGreater(float(cell.gal_l2.grad.norm().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
