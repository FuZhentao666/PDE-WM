#!/usr/bin/env python3
"""Cooperative shared-GPU scanner and job dispatcher (pure Python stdlib).

Designed for shared multi-user GPU nodes such as 4-8x RTX PRO 5000 (72 GB):
- Never kills, interrupts, or signals any foreign process.
- Idle GPUs (0 foreign compute apps and <= 1500 MiB used) can run up to
  `max_jobs_per_gpu` jobs concurrently within safe VRAM budget.
- Shared GPUs (foreign compute apps present) are only used if foreign GPU
  utilization <= `max_shared_util` (default 40%) AND free memory remains above
  `job_vram_mb + safety_reserve_mb` (default 14336 MiB = 14 GB reserve), taking
  at most 1 polite slot and enforcing `PDE_WM_CUDA_MEM_FRACTION`.
- Busy GPUs are skipped cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class GPUInfo:
    index: int
    uuid: str
    name: str
    mem_total_mb: int
    mem_used_mb: int
    mem_free_mb: int
    util_pct: int


@dataclass(frozen=True)
class ComputeApp:
    gpu_uuid: str
    pid: int
    process_name: str
    used_mem_mb: int


@dataclass(frozen=True)
class GPUSlot:
    gpu_index: int
    gpu_name: str
    mode: str  # "exclusive" | "shared"
    slot_id: int
    allocated_vram_mb: int
    mem_fraction: float
    mem_free_mb: int
    util_pct: int
    foreign_pids: tuple[int, ...]


def parse_gpu_query(csv_text: str) -> list[GPUInfo]:
    gpus: list[GPUInfo] = []
    for raw in csv_text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        gpus.append(
            GPUInfo(
                index=int(parts[0]),
                uuid=parts[1],
                name=parts[2],
                mem_total_mb=int(float(parts[3])),
                mem_used_mb=int(float(parts[4])),
                mem_free_mb=int(float(parts[5])),
                util_pct=int(float(parts[6])),
            )
        )
    return gpus


def parse_app_query(csv_text: str) -> list[ComputeApp]:
    apps: list[ComputeApp] = []
    for raw in csv_text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        used_raw = parts[3]
        used_mb = 0 if used_raw in {"[N/A]", "N/A", ""} else int(float(used_raw))
        apps.append(
            ComputeApp(
                gpu_uuid=parts[0],
                pid=int(parts[1]),
                process_name=parts[2],
                used_mem_mb=used_mb,
            )
        )
    return apps


IGNORED_DAEMON_NAMES = ("nvidia-cuda-mps-server",)


def plan_gpu_slots(
    gpus: Sequence[GPUInfo],
    apps: Sequence[ComputeApp],
    job_vram_mb: int = 16384,
    idle_used_threshold_mb: int = 1500,
    idle_reserve_mb: int = 2048,
    safety_reserve_mb: int = 14336,
    max_shared_util: int = 40,
    max_jobs_per_idle_gpu: int = 2,
    allow_shared: bool = True,
    max_slots_per_idle_shared_gpu: int = 1,
) -> tuple[list[GPUSlot], list[dict[str, object]]]:
    """Compute safe, non-disruptive execution slots across available GPUs."""
    apps_by_uuid: dict[str, list[ComputeApp]] = {}
    for app in apps:
        apps_by_uuid.setdefault(app.gpu_uuid, []).append(app)

    slots: list[GPUSlot] = []
    skipped: list[dict[str, object]] = []

    for gpu in sorted(gpus, key=lambda g: g.index):
        gpu_apps = apps_by_uuid.get(gpu.uuid, [])
        real_apps = [
            a for a in gpu_apps if not any(d in a.process_name for d in IGNORED_DAEMON_NAMES)
        ]
        foreign_pids = tuple(a.pid for a in real_apps)
        is_idle = (len(real_apps) == 0) and (gpu.mem_used_mb <= idle_used_threshold_mb)

        if is_idle:
            usable_mb = max(0, gpu.mem_free_mb - idle_reserve_mb)
            if usable_mb < job_vram_mb:
                skipped.append(
                    {
                        "gpu_index": gpu.index,
                        "reason": f"idle_insufficient_vram (usable={usable_mb}MB < {job_vram_mb}MB)",
                    }
                )
                continue
            n_slots = min(max_jobs_per_idle_gpu, usable_mb // job_vram_mb)
            per_slot_mb = min(usable_mb // n_slots, max(job_vram_mb, usable_mb // n_slots))
            mem_frac = round(min(0.95, per_slot_mb / max(1, gpu.mem_total_mb)), 3)
            for s in range(n_slots):
                slots.append(
                    GPUSlot(
                        gpu_index=gpu.index,
                        gpu_name=gpu.name,
                        mode="exclusive",
                        slot_id=s,
                        allocated_vram_mb=per_slot_mb,
                        mem_fraction=mem_frac,
                        mem_free_mb=gpu.mem_free_mb,
                        util_pct=gpu.util_pct,
                        foreign_pids=(),
                    )
                )
            continue

        # Shared GPU check
        if not allow_shared:
            skipped.append({"gpu_index": gpu.index, "reason": "shared_disabled", "foreign_pids": list(foreign_pids)})
            continue

        if gpu.util_pct > max_shared_util:
            skipped.append(
                {
                    "gpu_index": gpu.index,
                    "reason": f"util_too_high ({gpu.util_pct}% > {max_shared_util}%)",
                    "foreign_pids": list(foreign_pids),
                }
            )
            continue

        usable_mb = gpu.mem_free_mb - safety_reserve_mb
        if usable_mb < job_vram_mb:
            skipped.append(
                {
                    "gpu_index": gpu.index,
                    "reason": (
                        f"insufficient_free_after_14GB_reserve "
                        f"(free={gpu.mem_free_mb}MB, reserve={safety_reserve_mb}MB, need={job_vram_mb}MB)"
                    ),
                    "foreign_pids": list(foreign_pids),
                }
            )
            continue

        # Polite mode: at most 1 slot on a shared GPU (or up to max_slots_per_idle_shared_gpu when util <= 5%), capped strictly below safety reserve
        n_shared = (
            min(int(max_slots_per_idle_shared_gpu), usable_mb // job_vram_mb)
            if (gpu.util_pct <= 5 and max_slots_per_idle_shared_gpu > 1)
            else 1
        )
        alloc_mb = job_vram_mb if n_shared > 1 else min(job_vram_mb, usable_mb)
        mem_frac = round(min(0.85, alloc_mb / max(1, gpu.mem_total_mb)), 3)
        for s_idx in range(n_shared):
            slots.append(
                GPUSlot(
                    gpu_index=gpu.index,
                    gpu_name=gpu.name,
                    mode="shared",
                    slot_id=s_idx,
                    allocated_vram_mb=alloc_mb,
                    mem_fraction=mem_frac,
                    mem_free_mb=gpu.mem_free_mb,
                    util_pct=gpu.util_pct,
                    foreign_pids=foreign_pids,
                )
            )

    # Prioritize exclusive idle GPUs before shared GPUs
    slots.sort(key=lambda s: (0 if s.mode == "exclusive" else 1, s.gpu_index, s.slot_id))
    return slots, skipped


def query_live_nvidia_smi() -> tuple[list[GPUInfo], list[ComputeApp]]:
    gpu_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    app_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return parse_gpu_query(gpu_out), parse_app_query(app_out)


def run_job_queue(
    jobs: list[dict[str, str]],
    slots: list[GPUSlot],
    log_dir: Path,
    poll_seconds: float = 2.0,
    rescan_seconds: float = 60.0,
    job_vram_mb: int | None = None,
    safety_reserve_mb: int = 14336,
    max_shared_util: int = 40,
    max_jobs_per_idle_gpu: int = 2,
    max_slots: int = 16,
    max_slots_per_idle_shared_gpu: int = 1,
) -> int:
    """Dispatch queued commands onto discovered GPU slots without harming other jobs."""
    if not slots:
        print("No safe GPU slots available right now; aborting queue without touching foreign jobs.", file=sys.stderr)
        return 2

    log_dir.mkdir(parents=True, exist_ok=True)
    # Windows CreateProcess can pick the System32 WSL launcher ahead of
    # the Git Bash selected on PATH. Resolve the shell before dispatch.
    shell = shutil.which("bash") or "bash"
    pending = list(jobs)
    active: list[tuple[GPUSlot, dict[str, str], subprocess.Popen[bytes], object]] = []
    free_slots = list(slots)
    failures = 0
    last_scan = time.monotonic()

    try:
        while pending or active:
            while pending and free_slots:
                slot = free_slots.pop(0)
                job = pending.pop(0)
                name = job.get("name", f"job_gpu{slot.gpu_index}_s{slot.slot_id}")
                cmd = job["cmd"]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(slot.gpu_index)
                env["PDE_WM_CUDA_MEM_FRACTION"] = str(slot.mem_fraction)
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
                env.setdefault("OPENBLAS_NUM_THREADS", "4")
                env.setdefault("NUMEXPR_NUM_THREADS", "4")
                env.setdefault("PYTHONUNBUFFERED", "1")
                log_path = log_dir / f"{name}.log"
                fh = open(log_path, "wb")
                proc = subprocess.Popen(
                    [shell, "-c", cmd],
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                )
                print(
                    f"[DISPATCH] {name} -> GPU {slot.gpu_index} ({slot.mode}, "
                    f"mem_frac={slot.mem_fraction}) | log={log_path}",
                    flush=True,
                )
                active.append((slot, job, proc, fh))

            time.sleep(poll_seconds)
            still_active = []
            for slot, job, proc, fh in active:
                rc = proc.poll()
                if rc is None:
                    still_active.append((slot, job, proc, fh))
                else:
                    fh.close()
                    name = job.get("name", "unnamed")
                    if rc != 0:
                        failures += 1
                        print(f"[FAILED rc={rc}] {name} on GPU {slot.gpu_index}", file=sys.stderr, flush=True)
                    else:
                        print(f"[DONE rc=0] {name} on GPU {slot.gpu_index}", flush=True)
                    free_slots.append(slot)
            active = still_active

            # Periodically scan for newly freed completely idle (exclusive) GPUs
            now = time.monotonic()
            if pending and job_vram_mb is not None and (now - last_scan) >= rescan_seconds:
                last_scan = now
                try:
                    gpus_live, apps_live = query_live_nvidia_smi()
                    known_gpu_ids = {s.gpu_index for s, _, _, _ in active} | {s.gpu_index for s in free_slots}
                    total_slots_owned = len(active) + len(free_slots)
                    new_slots, _ = plan_gpu_slots(
                        gpus=gpus_live,
                        apps=apps_live,
                        job_vram_mb=job_vram_mb,
                        safety_reserve_mb=safety_reserve_mb,
                        max_shared_util=max_shared_util,
                        max_jobs_per_idle_gpu=max_jobs_per_idle_gpu,
                        allow_shared=False,
                        max_slots_per_idle_shared_gpu=max_slots_per_idle_shared_gpu,
                    )
                    for ns in new_slots:
                        if total_slots_owned >= max_slots:
                            break
                        if ns.gpu_index not in known_gpu_ids and ns.mode == "exclusive":
                            free_slots.append(ns)
                            total_slots_owned += 1
                            print(
                                f"[DYNAMIC-SLOT] Acquired newly idle exclusive GPU {ns.gpu_index} "
                                f"slot {ns.slot_id} (mem_frac={ns.mem_fraction})",
                                flush=True,
                            )
                except Exception as exc:
                    print(f"[DYNAMIC-SLOT WARN] rescan skipped: {exc}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        for _, _, proc, fh in active:
            proc.terminate()
            fh.close()
        return 130

    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shared-GPU safe scheduler for pro5000.")
    parser.add_argument("--plan-only", action="store_true", help="Print detected GPU slots and exit.")
    parser.add_argument("--jobs-file", type=Path, help="JSON list of {name, cmd} jobs to execute.")
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/scheduler_logs"))
    parser.add_argument("--job-vram-mb", type=int, default=16384)
    parser.add_argument("--safety-reserve-mb", type=int, default=14336)
    parser.add_argument("--max-shared-util", type=int, default=40)
    parser.add_argument("--max-jobs-per-idle-gpu", type=int, default=2)
    parser.add_argument("--no-shared", action="store_true", help="Only use completely idle GPUs.")
    parser.add_argument("--max-slots", type=int, default=16)
    parser.add_argument("--max-slots-per-idle-shared-gpu", type=int, default=1)
    args = parser.parse_args(argv)

    gpus, apps = query_live_nvidia_smi()
    slots, skipped = plan_gpu_slots(
        gpus=gpus,
        apps=apps,
        job_vram_mb=args.job_vram_mb,
        safety_reserve_mb=args.safety_reserve_mb,
        max_shared_util=args.max_shared_util,
        max_jobs_per_idle_gpu=args.max_jobs_per_idle_gpu,
        allow_shared=not args.no_shared,
        max_slots_per_idle_shared_gpu=args.max_slots_per_idle_shared_gpu,
    )
    slots = slots[: args.max_slots]

    report = {
        "gpus_detected": len(gpus),
        "usable_slots": [asdict(s) for s in slots],
        "skipped_gpus": skipped,
    }
    print(json.dumps(report, indent=2))

    if args.plan_only:
        return 0 if slots else 2

    if not args.jobs_file:
        print("Either --plan-only or --jobs-file is required.", file=sys.stderr)
        return 1

    jobs = json.loads(args.jobs_file.read_text(encoding="utf-8"))
    return run_job_queue(
        jobs=jobs,
        slots=slots,
        log_dir=args.log_dir,
        job_vram_mb=args.job_vram_mb,
        safety_reserve_mb=args.safety_reserve_mb,
        max_shared_util=args.max_shared_util,
        max_jobs_per_idle_gpu=args.max_jobs_per_idle_gpu,
        max_slots=args.max_slots,
        max_slots_per_idle_shared_gpu=args.max_slots_per_idle_shared_gpu,
    )


if __name__ == "__main__":
    raise SystemExit(main())
