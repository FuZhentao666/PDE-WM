"""Pure-stdlib sanity checks for Wave-5 upgrades, shell orchestration, and dynamic GPU scheduler."""

from __future__ import annotations

import ast
import py_compile
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.remote import gpu_scheduler as gs  # noqa: E402

WAVE5_PY_FILES = [
    "pde_wm/envs/spectral_control_envs.py",
    "pde_wm/models/fno_baseline.py",
    "pde_wm/models/route_b_ph_wm.py",
    "scripts/generate_datasets.py",
    "scripts/summarize_results.py",
    "scripts/run_experiment.py",
    "scripts/run_controlgym_benchmark.py",
    "scripts/run_pdebench_eval.py",
    "scripts/run_wave4_diagnostics.py",
    "scripts/remote/gpu_scheduler.py",
]


class Wave5SanityTests(unittest.TestCase):
    def test_wave5_python_compile_and_ast(self) -> None:
        for rel in WAVE5_PY_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            py_compile.compile(str(p), doraise=True)
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)

    def test_wave5_shell_syntax_and_contracts(self) -> None:
        sh = REPO_ROOT / "scripts/run_pro5000_wave5.sh"
        self.assertTrue(sh.exists())
        proc = subprocess.run([shutil.which("bash") or "bash", "-n", str(sh)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        txt = sh.read_text(encoding="utf-8")
        for token in (
            "${MINIFORGE_DIR:-$HOME/miniforge3}",
            "wave5_route_b_1d",
            "assert len(jobs) == 30",
            "--seeds 42 43 44",
            "wave5_controlgym_n005",
            "wave5_controlgym_n050",
            "wave5_pdebench",
            "--env ns2d_jets",
            "--out-dir data/generated_v5",
            "wave5_ns2d_phase_ext",
            "wave5_ns2d_jets",
            "fno_hist_mpc",
            "act_jepa_no_bands",
            "act_jepa_no_idm",
            "assert len(jobs) == 52",
            "wave5_diagnostics_jets",
            "wave5_diagnostics_1d",
        ):
            self.assertIn(token, txt)

    def test_wave5_api_contracts_present(self) -> None:
        envs_src = (REPO_ROOT / "pde_wm/envs/spectral_control_envs.py").read_text(encoding="utf-8")
        self.assertIn("class ControlledNS2DPhaseJets", envs_src)
        self.assertIn('"ns2d_jets"', envs_src)

        fno_src = (REPO_ROOT / "pde_wm/models/fno_baseline.py").read_text(encoding="utf-8")
        for tok in ("history_len", "u_prev", "a_prev"):
            self.assertIn(tok, fno_src)

        rb_src = (REPO_ROOT / "pde_wm/models/route_b_ph_wm.py").read_text(encoding="utf-8")
        for tok in ("filter_v2", "obs_pred_head", "y_prior_hat", "val_loss_clean"):
            self.assertIn(tok, rb_src)

        exp_src = (REPO_ROOT / "scripts/run_experiment.py").read_text(encoding="utf-8")
        for tok in ("fno_hist_mpc", "ns2d_jets", "y_prior_hat", "val_loss_clean", "aggregate_gain_pct", "median_gain_pct"):
            self.assertIn(tok, exp_src)

        sum_src = (REPO_ROOT / "scripts/summarize_results.py").read_text(encoding="utf-8")
        for tok in ("agg_id_pct", "zs_energy_agg_pct"):
            self.assertIn(tok, sum_src)

        cg_src = (REPO_ROOT / "scripts/run_controlgym_benchmark.py").read_text(encoding="utf-8")
        for tok in ("val_loss_clean", "agg_id_gain_mean_pct", "agg_drop50_gain_mean_pct"):
            self.assertIn(tok, cg_src)

        diag_src = (REPO_ROOT / "scripts/run_wave4_diagnostics.py").read_text(encoding="utf-8")
        for tok in ("ns2d_jets", "fno_hist_mpc", "physical_energy_violation_rate", "obs_pred_head.0.weight"):
            self.assertIn(tok, diag_src)

        pb_src = (REPO_ROOT / "scripts/run_pdebench_eval.py").read_text(encoding="utf-8")
        for tok in ("obs_pred_head.0.weight", "history_len"):
            self.assertIn(tok, pb_src)

    def test_gpu_scheduler_dynamic_rescan_never_touches_foreign_busy_gpus(self) -> None:
        gpu0 = gs.GPUInfo(0, "GPU-0", "RTX PRO 5000", 72000, 200, 71800, 0)
        gpu1_busy = gs.GPUInfo(1, "GPU-1", "RTX PRO 5000", 72000, 42000, 30000, 92)
        gpu2_busy = gs.GPUInfo(2, "GPU-2", "RTX PRO 5000", 72000, 38000, 34000, 80)
        gpu2_idle = gs.GPUInfo(2, "GPU-2", "RTX PRO 5000", 72000, 200, 71800, 0)
        gpu3_shared = gs.GPUInfo(3, "GPU-3", "RTX PRO 5000", 72000, 12000, 60000, 10)

        app1 = gs.ComputeApp("GPU-1", 1001, "python3", 40000)
        app2 = gs.ComputeApp("GPU-2", 1002, "python3", 36000)
        app3 = gs.ComputeApp("GPU-3", 1003, "python3", 11000)

        call_count = 0

        def _fake_nvidia_smi():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [gpu0, gpu1_busy, gpu2_busy, gpu3_shared], [app1, app2, app3]
            # GPU 2 finishes and becomes exclusively idle; GPU 1 stays busy; GPU 3 remains foreign-shared.
            return [gpu0, gpu1_busy, gpu2_idle, gpu3_shared], [app1, app3]

        init_slots, skipped = gs.plan_gpu_slots(
            [gpu0, gpu1_busy, gpu2_busy],
            [app1, app2],
            job_vram_mb=16384,
            safety_reserve_mb=14336,
            max_shared_util=40,
            max_jobs_per_idle_gpu=1,
            allow_shared=True,
        )
        self.assertEqual([s.gpu_index for s in init_slots], [0])
        self.assertTrue(any(d["gpu_index"] == 1 for d in skipped))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rec_dir = td_path / "rec"
            log_dir = td_path / "logs"
            rec_dir.mkdir(parents=True, exist_ok=True)
            def record_command(name: str) -> str:
                program = (
                    "import os, sys, time, pathlib; "
                    "pathlib.Path(sys.argv[1]).write_text(os.environ.get('CUDA_VISIBLE_DEVICES', '')); "
                    "time.sleep(0.22)"
                )
                return shlex.join([Path(sys.executable).as_posix(), "-c", program,
                                   (rec_dir / f"{name}.gpu").as_posix()])

            jobs = [{"name": name, "cmd": record_command(name)} for name in ("j1", "j2", "j3")]

            with mock.patch.object(gs, "query_live_nvidia_smi", side_effect=_fake_nvidia_smi):
                rc = gs.run_job_queue(
                    jobs,
                    init_slots,
                    log_dir=log_dir,
                    poll_seconds=0.04,
                    rescan_seconds=0.04,
                    job_vram_mb=16384,
                    safety_reserve_mb=14336,
                    max_shared_util=40,
                    max_jobs_per_idle_gpu=1,
                )

            self.assertEqual(rc, 0)
            observed_gpus = {p.read_text().strip() for p in rec_dir.glob("*.gpu")}
            self.assertGreaterEqual(call_count, 2)
            self.assertIn("2", observed_gpus)
            self.assertNotIn("1", observed_gpus)
            self.assertNotIn("3", observed_gpus)
            self.assertTrue(observed_gpus.issubset({"0", "2"}), f"Unexpected GPUs used: {observed_gpus}")


if __name__ == "__main__":
    unittest.main()
