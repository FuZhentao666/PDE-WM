"""Pure-stdlib local sanity tests (syntax compilation, shared-GPU scheduler, SSH normalization)."""

from __future__ import annotations

import base64
import py_compile
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "remote"))

from gpu_scheduler import parse_app_query, parse_gpu_query, plan_gpu_slots  # noqa: E402
from ssh_connect import normalize_openssh_key  # noqa: E402


class TestCodebaseSyntax(unittest.TestCase):
    def test_all_python_files_compile(self) -> None:
        py_files = sorted(
            [
                p
                for p in REPO_ROOT.rglob("*.py")
                if ".git" not in p.parts and "external" not in p.parts
            ]
        )
        self.assertGreaterEqual(len(py_files), 12)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)


class TestSharedGPUScheduler(unittest.TestCase):
    def test_shared_and_busy_gpu_safety(self) -> None:
        gpu_csv = "\n".join(
            [
                # GPU 0: totally idle 72GB PRO 5000 -> 2 slots allowed
                "0, GPU-AAA, NVIDIA RTX PRO 5000, 73728, 200, 73528, 0",
                # GPU 1: busy peer job (85% util) -> MUST SKIP
                "1, GPU-BBB, NVIDIA RTX PRO 5000, 73728, 45000, 28728, 85",
                # GPU 2: light peer job (15% util, 50GB free) -> shared 1 slot reserving >= 14GB
                "2, GPU-CCC, NVIDIA RTX PRO 5000, 73728, 23728, 50000, 15",
                # GPU 3: low util (10%) but only 20GB free -> after 14GB reserve only 6GB < 16GB -> SKIP
                "3, GPU-DDD, NVIDIA RTX PRO 5000, 73728, 53728, 20000, 10",
            ]
        )
        app_csv = "\n".join(
            [
                "GPU-BBB, 10001, python3, 44500",
                "GPU-CCC, 10002, python3, 23200",
                "GPU-DDD, 10003, python3, 53200",
            ]
        )
        gpus = parse_gpu_query(gpu_csv)
        apps = parse_app_query(app_csv)

        slots, skipped = plan_gpu_slots(
            gpus=gpus,
            apps=apps,
            job_vram_mb=16384,
            safety_reserve_mb=14336,
            max_shared_util=40,
            max_jobs_per_idle_gpu=2,
            allow_shared=True,
        )

        # Expect 2 exclusive slots on GPU 0 + 1 shared slot on GPU 2 = 3 slots
        self.assertEqual(len(slots), 3)
        gpu0_slots = [s for s in slots if s.gpu_index == 0]
        gpu2_slots = [s for s in slots if s.gpu_index == 2]
        self.assertEqual(len(gpu0_slots), 2)
        self.assertTrue(all(s.mode == "exclusive" for s in gpu0_slots))
        self.assertLessEqual(sum(s.allocated_vram_mb for s in gpu0_slots), 73528 - 2048)

        self.assertEqual(len(gpu2_slots), 1)
        self.assertEqual(gpu2_slots[0].mode, "shared")
        self.assertEqual(gpu2_slots[0].foreign_pids, (10002,))
        # Must preserve >= 14336 MB safety headroom on GPU 2
        self.assertLessEqual(gpu2_slots[0].allocated_vram_mb, 50000 - 14336)

        skipped_idxs = {item["gpu_index"] for item in skipped}
        self.assertEqual(skipped_idxs, {1, 3})

    def test_mps_daemon_does_not_block_exclusive_idle_gpu(self) -> None:
        gpu_csv = "0, GPU-mps-only, NVIDIA RTX PRO 5000 Blackwell, 73728, 600, 73128, 0"
        app_csv = "GPU-mps-only, 9999, /usr/bin/nvidia-cuda-mps-server, 56"
        gpus = parse_gpu_query(gpu_csv)
        apps = parse_app_query(app_csv)
        slots, skipped = plan_gpu_slots(
            gpus=gpus,
            apps=apps,
            job_vram_mb=16384,
            safety_reserve_mb=14336,
            max_shared_util=40,
            max_jobs_per_idle_gpu=2,
            allow_shared=True,
        )
        self.assertEqual(skipped, [])
        self.assertEqual(len(slots), 2)
        self.assertTrue(all(s.mode == "exclusive" for s in slots))
        self.assertTrue(all(s.foreign_pids == () for s in slots))


class TestSSHKeyNormalization(unittest.TestCase):
    def test_wraps_raw_base64_body(self) -> None:
        dummy_b64 = base64.b64encode(b"openssh-key-v1\x00dummy-test-payload" * 4).decode("ascii")
        # Split into 5 irregular lines without header/footer
        chunked = "\r\n".join(dummy_b64[i : i + 32] for i in range(0, len(dummy_b64), 32))
        out = normalize_openssh_key(chunked)
        self.assertTrue(out.startswith("-----BEGIN OPENSSH PRIVATE KEY-----\n"))
        self.assertTrue(out.endswith("\n-----END OPENSSH PRIVATE KEY-----\n"))
        body = "".join(out.splitlines()[1:-1])
        self.assertEqual(body, dummy_b64)

    def test_reconstructs_single_line_pem(self) -> None:
        dummy_b64 = base64.b64encode(b"synthetic-key-bytes" * 6).decode("ascii")
        single = f"-----BEGIN OPENSSH PRIVATE KEY----- {dummy_b64} -----END OPENSSH PRIVATE KEY-----"
        out = normalize_openssh_key(single)
        lines = out.splitlines()
        self.assertEqual(lines[0], "-----BEGIN OPENSSH PRIVATE KEY-----")
        self.assertEqual(lines[-1], "-----END OPENSSH PRIVATE KEY-----")
        self.assertEqual("".join(lines[1:-1]), dummy_b64)


if __name__ == "__main__":
    unittest.main()
