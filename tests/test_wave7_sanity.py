"""Comprehensive Wave-7 sanity & runtime verification test suite."""

from __future__ import annotations

import ast
import py_compile
import re
import shutil
import subprocess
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

WAVE7_PY_FILES = [
    "pde_wm/models/route_b_ph_wm.py",
    "pde_wm/envs/spectral_control_envs.py",
    "pde_wm/planners/latent_mpc.py",
    "scripts/generate_datasets.py",
    "scripts/run_experiment.py",
    "scripts/run_p0_replay_audit.py",
    "scripts/run_controlgym_v2_benchmark.py",
    "scripts/run_pdebench_eval.py",
    "scripts/run_candidate_regret_audit.py",
]


class Wave7SanityTests(unittest.TestCase):
    def test_python_compile_and_shell_security_contracts(self) -> None:
        for rel in WAVE7_PY_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            py_compile.compile(str(p), doraise=True)
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)

        sh = REPO_ROOT / "scripts/run_pro5000_wave7.sh"
        self.assertTrue(sh.exists())
        proc = subprocess.run([shutil.which("bash") or "bash", "-n", str(sh)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        txt = sh.read_text(encoding="utf-8")
        self.assertIn('REPO_DIR="${1:-$(pwd)}"', txt)
        self.assertIsNone(re.search(r"/data\d+/fzt|\b43\.138\.\d+\.\d+\b", txt))

        rb_src = (REPO_ROOT / "pde_wm/models/route_b_ph_wm.py").read_text(encoding="utf-8")
        for tok in (
            "dynamics_structure",
            "free_lowrank",
            "use_disturbance_port",
            "core_parameters",
            "assimilation_parameters",
            "grad_isolation",
            "delta_max",
        ):
            self.assertIn(tok, rb_src)

        exp_src = (REPO_ROOT / "scripts/run_experiment.py").read_text(encoding="utf-8")
        for tok in (
            "ph_wm_cayley_do",
            "ph_wm_free_lowrank",
            "--use-barrier",
            "zero_shot_goal_phys_control",
            "block_blackout_control",
            "drift_control",
            "delta_j_abs",
            "worst_10pct_gain_pct",
        ):
            self.assertIn(tok, exp_src)

    @unittest.skipUnless(TORCH_AVAILABLE, "Requires PyTorch")
    def test_matched_params_woodbury_and_disturbance_port(self) -> None:
        from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel

        torch.manual_seed(12558)
        m_ph = PortHamiltonianPDEWorldModel(
            1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, dynamics_structure="ph", grad_isolation=True
        )
        m_flr = PortHamiltonianPDEWorldModel(
            1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, dynamics_structure="free_lowrank", grad_isolation=True
        )
        n_ph = sum(p.numel() for p in m_ph.parameters())
        n_flr = sum(p.numel() for p in m_flr.parameters())
        self.assertEqual(n_ph, n_flr)

        cell = m_ph.dynamics
        cell.eval()

        def _mv(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return (m @ x.unsqueeze(-1)).squeeze(-1)

        def _dense(z: torch.Tensor, a: torch.Tensor, h: float) -> torch.Tensor:
            j, r, g, f = cell._operators(z)
            anchor = z + h * 0.5 * (_mv(j - r, z) + _mv(g, a) + f)
            j, r, g, f = cell._operators(anchor)
            mat = (h * 0.5) * (j - r)
            return torch.linalg.solve(cell.eye_d - mat, (z + _mv(mat, z) + h * (_mv(g, a) + f)).unsqueeze(-1)).squeeze(-1)

        for h in (0.05, 0.2, 2.0, 16.0):
            z = torch.randn(16, 64)
            a = torch.randn(16, 4).clamp(-1.2, 1.2)
            x, aux = cell.forward_step(z, a, h)
            y = _dense(z, a, h)
            rel = ((x - y).norm() / y.norm().clamp(min=1e-12)).item()
            self.assertLess(rel, 1e-5, msg=f"Woodbury error too large at dt={h}: {rel}")
            self.assertLess(aux["power_residual"].item(), 1e-4)

        m_do = PortHamiltonianPDEWorldModel(
            1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, use_disturbance_port=True, delta_max=2.0
        )
        mu_p = torch.randn(8, 64)
        lv_p = torch.zeros(8, 64)
        a_p = torch.randn(8, 4)
        y_huge = torch.randn(8, 8) * 1e4
        m_full = torch.ones(8, 8)
        mu_post, _, w_post = m_do.belief_filter.assimilate_step(
            mu_p, lv_p, a_p, y_huge, m_full, y_prior_hat=torch.zeros(8, 8), w_prev=torch.zeros(8, 8), return_disturbance=True
        )
        max_delta = (mu_post - mu_p).norm(dim=-1).amax().item()
        self.assertLessEqual(max_delta, 2.0 + 1e-5)
        self.assertLessEqual(w_post.abs().amax().item(), 3.0 + 1e-5)

    @unittest.skipUnless(TORCH_AVAILABLE, "Requires PyTorch")
    def test_post_clip_core_grad_isolation(self) -> None:
        from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel

        torch.manual_seed(1103)
        u = torch.randn(6, 5, 1, 128)
        a = torch.randn(6, 4, 4)
        q = torch.rand(6, 5, 3)
        base_y = torch.randn(6, 5, 8)
        mask = torch.ones_like(base_y)

        for use_do in (False, True):
            model = PortHamiltonianPDEWorldModel(
                1,
                (128,),
                4,
                8,
                rank=8,
                filter_v2=True,
                route_b_v3=True,
                grad_isolation=True,
                use_disturbance_port=use_do,
            )

            def _take(y_in: torch.Tensor) -> torch.Tensor:
                torch.manual_seed(1103)
                model.train()
                model.zero_grad(set_to_none=True)
                loss, _ = model.compute_training_loss(u, a, y_in, mask, q)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.core_parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(model.assimilation_parameters(), 1.0)
                return torch.cat(
                    [
                        p.grad.detach().flatten().clone()
                        for n, p in model.named_parameters()
                        if n.split(".")[0] in ("decoder", "dynamics", "priv_encoder", "readout_head") and p.grad is not None
                    ]
                )

            g1 = _take(base_y)
            for scale in (2.0, 10.0):
                g_sc = _take(base_y * scale)
                rel = ((g_sc - g1).norm() / g1.norm().clamp(min=1e-12)).item()
                self.assertLess(rel, 1e-7, msg=f"use_do={use_do} scale={scale} post-clip rel={rel}")

    @unittest.skipUnless(TORCH_AVAILABLE, "Requires PyTorch")
    def test_causal_no_history_shuffle_exact_zero_diff(self) -> None:
        from pde_wm.envs.spectral_control_envs import build_env
        from scripts.run_experiment import build_method, evaluate_closed_loop_control, evaluate_filter_field_audit

        torch.manual_seed(77)
        env = build_env("ks1d_burnin")
        meta = {
            "spatial_dim": 1,
            "spatial_shape": [128],
            "action_dim": env.action_dim,
            "observable_dim": 3,
            "channels": 1,
            "num_sensors": 8,
        }
        model = build_method("ph_wm_no_history", meta, torch.device("cpu"))
        model.eval()
        u0 = env.sample_initial_state(4, torch.device("cpu"))
        res_norm = evaluate_closed_loop_control(
            env, model, "ph_wm_no_history", u0, horizon=6, num_sensors=8, noise_std=0.0, shuffle_history=False, cem_seed=11
        )
        res_shuf = evaluate_closed_loop_control(
            env, model, "ph_wm_no_history", u0, horizon=6, num_sensors=8, noise_std=0.0, shuffle_history=True, cem_seed=11
        )
        self.assertEqual(res_norm["paired_gain_pct"], res_shuf["paired_gain_pct"])
        fa = evaluate_filter_field_audit(env, model, u0, steps=6, num_sensors=8, noise_std=0.0)
        self.assertAlmostEqual(fa["clean_post_rel_l2"], fa["clean_shuffled_rel_l2"], places=6)
        self.assertAlmostEqual(fa["drop50_post_rel_l2"], fa["drop50_shuffled_rel_l2"], places=6)

    @unittest.skipUnless(TORCH_AVAILABLE, "Requires PyTorch")
    def test_switch_env_chunked_goal_phys_p0_cg_pdebench_p4_smoke(self) -> None:
        from pde_wm.envs.spectral_control_envs import build_env
        from scripts.generate_datasets import collect_trajectories
        from scripts.run_candidate_regret_audit import eval_d5_end_to_end_curve, eval_finite_set_regret_and_grad
        from scripts.run_controlgym_v2_benchmark import (
            evaluate_classical_controlgym_baselines,
            load_or_build_v2_dataset,
        )
        from scripts.run_experiment import build_method, evaluate_closed_loop_control
        from scripts.run_p0_replay_audit import eval_dmdc_kf_lqr, run_check_ref500
        from scripts.run_pdebench_eval import eval_non_ckpt_baselines

        dev = torch.device("cpu")
        env2d = build_env("ns2d_jets_switch", resolution=16).to(dev)
        fp_jump, sw = env2d.sample_forcing_schedule(4, 10, dev, mode="jump")
        fp_drift, _ = env2d.sample_forcing_schedule(4, 10, dev, mode="drift")
        self.assertEqual(fp_jump.shape, (4, 10, 3))
        self.assertEqual(sw.shape, (4,))
        self.assertGreater((fp_drift[:, -1] - fp_drift[:, 0]).abs().sum().item(), 0.0)

        meta2d = {
            "env": "ns2d_jets_switch",
            "spatial_dim": 2,
            "spatial_shape": [16, 16],
            "action_dim": 8,
            "observable_dim": 3,
            "channels": 1,
            "num_sensors": 16,
            "horizon": 4,
            "noise_std": 0.02,
            "ood_param": 250.0,
        }
        m_do = build_method("ph_wm_cayley_do", meta2d, dev)
        m_do.eval()
        u0_2d = env2d.sample_initial_state(4, dev)
        tgt_2d = env2d.sample_initial_state(4, dev)
        gp_res = evaluate_closed_loop_control(
            env2d, m_do, "ph_wm_cayley_do", u0_2d, horizon=4, num_sensors=16, noise_std=0.02, objective="goal_phys", target_states=tgt_2d, cem_seed=5
        )
        self.assertIn("delta_j_abs", gp_res)
        self.assertIn("worst_10pct_gain_pct", gp_res)

        env1d = build_env("ks1d_burnin")
        tr = collect_trajectories(env1d, 24, 8, dev, num_sensors=8, noise_std=0.02, burnin_steps=10)
        te = collect_trajectories(env1d, 6, 8, dev, num_sensors=8, noise_std=0.02, include_eval_masks=True, burnin_steps=10)
        data1d = {
            "meta": {"env": "ks1d_burnin", "horizon": 8, "num_sensors": 8, "noise_std": 0.02, "ood_param": 0.121},
            "train_100": tr,
            "val_id": te,
            "test_id": te,
            "test_ood": te,
        }
        p0_rows = eval_dmdc_kf_lqr(env1d, "ks1d_burnin", data1d, [])
        self.assertTrue(any(r["condition"] == "Blackout" for r in p0_rows))
        self.assertTrue(any(r["condition"] == "ZSG_phys" for r in p0_rows))
        self.assertTrue(any("DMDc_KF_LQR_H6" in r["baseline"] for r in p0_rows))
        ref500 = run_check_ref500()
        self.assertIn("dt0.01_sub5", ref500["fresh_seed1485"])
        self.assertIn("dt0.005_sub10", ref500["fresh_seed1485"])
        self.assertLessEqual(ref500["fresh_seed1485"]["dt0.005_sub10"]["num_nonfinite"], 8)

        with tempfile.TemporaryDirectory() as td:
            env_cg, data_cg = load_or_build_v2_dataset(
                "kuramoto_sivashinsky", Path(td) / "cg_ks.pt", horizon=6, noise_std=0.05, sensor_mode="partial4", device=dev, smoke=True, synthetic_fallback=True
            )
            cg_rows = evaluate_classical_controlgym_baselines(env_cg, "kuramoto_sivashinsky", data_cg)
            self.assertEqual({r["method"] for r in cg_rows}, {"fixed_const", "train_fitted_const", "DMDc_KF_LQR"})
            self.assertEqual(env_cg.num_sensors, 4)

        u_pb = tr["u"][:4, :9]
        s_idx = torch.linspace(0, 127, 8).long()
        y_pb = u_pb.index_select(-1, s_idx).reshape(4, 9, 8)
        m_pb = torch.ones_like(y_pb)
        pb_rows, _ = eval_non_ckpt_baselines(u_pb, y_pb, m_pb, s_idx, noise_std=0.02)
        self.assertEqual({r["method"] for r in pb_rows}, {"zero_field", "persistence", "frame_interp", "POD_DMDc_KF"})

        meta1d = {
            "spatial_dim": 1,
            "spatial_shape": [128],
            "action_dim": env1d.action_dim,
            "observable_dim": 3,
            "channels": 1,
            "num_sensors": 8,
        }
        m1d = build_method("ph_wm_cayley_do", meta1d, dev)
        m1d.eval()
        reg = eval_finite_set_regret_and_grad(env1d, m1d, "ph_wm_cayley_do", data1d, dev, smoke=True)
        self.assertIn("early__deployed", reg["by_regime_and_belief"])
        self.assertIn("goal_phys__deployed", reg["by_regime_and_belief"])
        d5 = eval_d5_end_to_end_curve(env1d, m1d, "ph_wm_cayley_do", data1d, dev, n_iters=5, smoke=True)
        self.assertEqual(len(d5), 4)


if __name__ == "__main__":
    unittest.main()
