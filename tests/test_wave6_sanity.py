"""Pure-stdlib sanity checks for Wave-6 Route B v3 upgrades and launcher contracts."""

from __future__ import annotations

import ast
import py_compile
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE6_PY_FILES = [
    "pde_wm/models/route_b_ph_wm.py",
    "scripts/run_experiment.py",
    "scripts/run_pdebench_eval.py",
    "scripts/run_wave4_diagnostics.py",
]


class Wave6SanityTests(unittest.TestCase):
    def test_wave6_python_compile_and_ast(self) -> None:
        for rel in WAVE6_PY_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing {rel}")
            py_compile.compile(str(p), doraise=True)
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)

    def test_wave6_shell_syntax_and_contracts(self) -> None:
        sh = REPO_ROOT / "scripts/run_pro5000_wave6.sh"
        self.assertTrue(sh.exists())
        proc = subprocess.run([shutil.which("bash") or "bash", "-n", str(sh)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        txt = sh.read_text(encoding="utf-8")
        for token in (
            "${MINIFORGE_DIR:-$HOME/miniforge3}",
            "conda activate pde_wm",
            "wave6_route_b_1d",
            "assert len(jobs) == 30",
            "wave6_controlgym_n005",
            "wave6_controlgym_n050",
            "wave6_pdebench",
            "data/generated_v6",
            "--total-trajs 1000",
            "wave6_ns2d_jets",
            "assert len(jobs) == 39",
            "wave6_diagnostics_jets",
            "wave6_diagnostics_1d",
        ):
            self.assertIn(token, txt)

    def test_wave6_route_b_v3_api_contracts(self) -> None:
        rb_src = (REPO_ROOT / "pde_wm/models/route_b_ph_wm.py").read_text(encoding="utf-8")
        for tok in ("route_b_v3", "huber_innov", "detach_dynamics_params", "smooth_l1_loss", "softplus"):
            self.assertIn(tok, rb_src)

        exp_src = (REPO_ROOT / "scripts/run_experiment.py").read_text(encoding="utf-8")
        for tok in ("route_b_v3", "route_b_version"):
            self.assertIn(tok, exp_src)

        diag_src = (REPO_ROOT / "scripts/run_wave4_diagnostics.py").read_text(encoding="utf-8")
        self.assertIn("route_b_version", diag_src)

        pb_src = (REPO_ROOT / "scripts/run_pdebench_eval.py").read_text(encoding="utf-8")
        self.assertIn("route_b_version", pb_src)


if __name__ == "__main__":
    unittest.main()
