"""Pure-stdlib sanity checks for Wave-4 hardened modules, CLI contracts, and launcher."""

from __future__ import annotations

import ast
import py_compile
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE4_PY_FILES = [
    "pde_wm/envs/spectral_control_envs.py",
    "pde_wm/models/route_a_act_jepa.py",
    "pde_wm/models/route_b_ph_wm.py",
    "pde_wm/planners/latent_mpc.py",
    "scripts/generate_datasets.py",
    "scripts/run_experiment.py",
    "scripts/run_pdebench_eval.py",
    "scripts/run_controlgym_benchmark.py",
    "scripts/run_wave4_diagnostics.py",
]


class Wave4SanityTests(unittest.TestCase):
    def test_wave4_python_compile_and_ast(self) -> None:
        for rel in WAVE4_PY_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            py_compile.compile(str(p), doraise=True)
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)

    def test_wave4_shell_syntax_and_jobs(self) -> None:
        sh = REPO_ROOT / "scripts/run_pro5000_wave4.sh"
        self.assertTrue(sh.exists())
        proc = subprocess.run([shutil.which("bash") or "bash", "-n", str(sh)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        txt = sh.read_text(encoding="utf-8")
        for token in (
            "burgers1d_dataset.pt",
            "ks1d_dataset.pt",
            "ns2d_phase_dataset.pt",
            "act_jepa_endpoints_only",
            "ph_wm_fixed_gain",
            "ph_wm_no_history",
            "assert len(jobs) == 90",
            "--noise-std 0.05",
            "--noise-std 0.5",
            "run_wave4_diagnostics.py",
            "run_pdebench_eval.py",
        ):
            self.assertIn(token, txt)

    def test_wave4_api_contracts_present(self) -> None:
        envs_src = (REPO_ROOT / "pde_wm/envs/spectral_control_envs.py").read_text(encoding="utf-8")
        self.assertIn("class ControlledNS2DPhaseForced", envs_src)
        self.assertIn("noise_override", envs_src)
        self.assertIn("ns2d_phase", envs_src)

        ra_src = (REPO_ROOT / "pde_wm/models/route_a_act_jepa.py").read_text(encoding="utf-8")
        self.assertIn("sens_mode", ra_src)
        self.assertIn("endpoints_only", ra_src)

        rb_src = (REPO_ROOT / "pde_wm/models/route_b_ph_wm.py").read_text(encoding="utf-8")
        for tok in ("filter_mode", "fixed_gain", "no_history", "return_priors", "fenv_reg_weight"):
            self.assertIn(tok, rb_src)

        exp_src = (REPO_ROOT / "scripts/run_experiment.py").read_text(encoding="utf-8")
        for tok in (
            "act_jepa_endpoints_only",
            "ph_wm_fixed_gain",
            "ph_wm_no_history",
            "evaluate_filter_field_audit",
            "measure_batch1_latency",
            "action_gradient_audit_deployed",
            "shuffled_history_control",
            "sensor_idx",
        ):
            self.assertIn(tok, exp_src)

        pb_src = (REPO_ROOT / "scripts/run_pdebench_eval.py").read_text(encoding="utf-8")
        self.assertIn("eval_protocol_openloop", pb_src)
        self.assertIn("eval_protocol_matched_sparse_8", pb_src)

        cg_src = (REPO_ROOT / "scripts/run_controlgym_benchmark.py").read_text(encoding="utf-8")
        self.assertIn("torch.argmax(self._obs_c, dim=1)", cg_src)
        self.assertIn("--noise-std", cg_src)
        self.assertIn("test_id", cg_src)

        diag_src = (REPO_ROOT / "scripts/run_wave4_diagnostics.py").read_text(encoding="utf-8")
        for tok in (
            "run_analytic_feedback_proof",
            "run_500step_rollout_audit",
            "run_frozen_stiffness_scaling",
            "run_same_ckpt_barrier_toggle",
            "run_latency_cost_pareto",
            "run_superres_128",
            "--smoke",
        ):
            self.assertIn(tok, diag_src)


if __name__ == "__main__":
    unittest.main()
