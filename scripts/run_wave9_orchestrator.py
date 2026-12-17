#!/usr/bin/env python3
"""Wave-9 End-to-End Orchestrator for P0 & P1 ICML-2027 Experiments.

Strict protocol:
- Dispatches GPU workloads via scripts/remote/gpu_scheduler.py using `--no-shared`
  to avoid touching any foreign-user GPU while maximizing idle GPU utilization.
- Phase 9-B (`--phase p0`): e5_datagen, p0_attrib (E1/E2/E3), e5_blind, e4_long, e6_regret, e12_latency.
- Phase 9-C (`--phase p1`): e7_sensor, e8_e9_risk, e10_e13_sweeps, e14_legacy, e11_controlgym.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAIN_ENVS: List[Tuple[str, str]] = [
    ("ns2d_turb_switch", "data/generated_v8/ns2d_turb_switch_dataset.pt"),
    ("ns2d_jets_switch", "data/generated_v7/ns2d_jets_switch_dataset.pt"),
    ("ks1d_burnin", "data/generated_v7/ks1d_burnin_dataset.pt"),
]

# Complete 2x2x2 factorial + anchors + baselines without duplicating res_ph_cayley == res_ph_exp_sat
P0_NEURAL_METHODS: List[str] = [
    "res_ph_cayley",
    "res_ph_cayley_do",
    "res_ph_exp_nosat",
    "res_ph_imp_nosat",
    "res_ph_imp_sat",
    "res_free_exp_sat",
    "res_free_exp_nosat",
    "res_free_imp_sat",
    "res_free_lowrank",
    "res_ph_no_history",
    "res_gru_rssm",
]

P0_ZERO_EPOCH_ANCHORS: List[str] = [
    "res_linear_exact",
    "res_zero_exp_sat",
    "res_zero_imp_nosat",
]

BLIND_RETRAIN_METHODS: List[str] = [
    "res_ph_cayley",
    "res_free_exp_sat",
    "res_free_lowrank",
    "res_gru_rssm",
]

E9_TRAIN_METHODS: List[str] = [
    "res_ph_diag_r",
    "res_ph_fixed_gain",
    "res_ph_lmmse_alltime",
]

P0_STAGES = ["e5_datagen", "p0_attrib", "e5_blind", "e4_long", "e6_regret", "e12_latency"]
P1_STAGES = ["e7_sensor", "e8_e9_risk", "e10_e13_sweeps", "e14_legacy", "e11_controlgym"]
ALL_STAGES = P0_STAGES + P1_STAGES


def _q(v: object) -> str:
    return shlex.quote(str(v))


def _dispatch_gpu_jobs(
    py_exe: str,
    jobs: List[Dict[str, str]],
    jobs_file: Path,
    log_dir: Path,
    *,
    job_vram_mb: int = 8192,
    safety_reserve_mb: int = 14336,
    max_jobs_per_idle_gpu: int = 3,
    max_slots: int = 21,
    allow_shared: bool = False,
    max_shared_util: int = 20,
    max_slots_per_idle_shared_gpu: int = 1,
) -> int:
    if not jobs:
        return 0
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    jobs_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    cmd = [
        py_exe,
        "-u",
        str(REPO_ROOT / "scripts/remote/gpu_scheduler.py"),
        "--jobs-file",
        str(jobs_file),
        "--log-dir",
        str(log_dir),
        "--job-vram-mb",
        str(job_vram_mb),
        "--safety-reserve-mb",
        str(safety_reserve_mb),
        "--max-jobs-per-idle-gpu",
        str(max_jobs_per_idle_gpu),
        "--max-slots",
        str(max_slots),
        "--max-shared-util",
        str(max_shared_util),
        "--max-slots-per-idle-shared-gpu",
        str(max_slots_per_idle_shared_gpu),
    ]
    if not allow_shared:
        cmd.append("--no-shared")
    proc_env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
    }
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=proc_env)
    return int(proc.returncode)


def _run_cpu_cmd(cmd: List[str], step_name: str) -> int:
    print(f"[CPU] Starting {step_name}: {' '.join(cmd)}", flush=True)
    proc_env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
    }
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=proc_env)
    return int(proc.returncode)


def _worker_eval_blind(env_key: str, dataset_path: Path, ckpt_dir: Path, out_dir: Path, seed: int, device_str: str) -> int:
    import torch

    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything
    from scripts.run_experiment import evaluate_closed_loop_control
    from scripts.run_pdebench_eval import _load_ckpt

    seed_everything(seed)
    device = resolve_device(device_str)
    apply_cuda_memory_cap(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = torch.load(dataset_path, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = env_key in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    env = build_env(env_key, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    horizon = int(meta["horizon"])
    num_sensors = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    ood_param = float(meta["ood_param"])

    test_id = data["test_id"]
    test_ood = data["test_ood"]
    test_drift = data.get("test_drift")
    n_id = min(64, int(test_id["u"].shape[0]))
    n_ood = min(64, int(test_ood["u"].shape[0]))

    id_u0 = test_id["u"][:n_id, 0].to(device)
    id_fp = test_id["forcing_params"][:n_id].to(device) if test_id.get("forcing_params") is not None else None
    id_noise = test_id.get("eval_noise")
    id_drop50 = test_id.get("eval_drop50_mask")
    id_blk = test_id.get("eval_block_drop_mask")

    ood_u0 = test_ood["u"][:n_ood, 0].to(device)
    ood_fp = test_ood["forcing_params"][:n_ood].to(device) if test_ood.get("forcing_params") is not None else None
    ood_noise = test_ood.get("eval_noise")

    eval_methods = [
        "res_ph_cayley",
        "res_linear_exact",
        "res_ph_exp_nosat",
        "res_free_exp_sat",
        "res_free_lowrank",
        "res_ph_no_history",
        "res_gru_rssm",
    ]

    records: List[Dict[str, Any]] = []
    for method in eval_methods:
        use_seed = 42 if method == "res_linear_exact" else seed
        cp = ckpt_dir / f"{env_key}__{method}__seed{use_seed}/checkpoint.pt"
        if not cp.exists():
            print(f"[WARN] Missing checkpoint {cp}, skipping {method}", flush=True)
            continue
        model, _, _ = _load_ckpt(cp, device)
        id_res = evaluate_closed_loop_control(
            env, model, method, id_u0, horizon, num_sensors, noise_std,
            objective="stabilize", forcing_params=id_fp, eval_noise=id_noise,
            cem_seed=seed * 100 + 1, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        d50_res = evaluate_closed_loop_control(
            env, model, method, id_u0, horizon, num_sensors, noise_std,
            objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=id_noise,
            eval_drop50_mask=id_drop50, cem_seed=seed * 100 + 4, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        blk_res = evaluate_closed_loop_control(
            env, model, method, id_u0, horizon, num_sensors, noise_std,
            objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=id_noise,
            eval_drop50_mask=id_blk, cem_seed=seed * 100 + 7, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        ood_res = evaluate_closed_loop_control(
            env, model, method, ood_u0, horizon, num_sensors, noise_std,
            objective="stabilize", param_override=ood_param, forcing_params=ood_fp, eval_noise=ood_noise,
            cem_seed=seed * 100 + 5, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        drift_res = {}
        if test_drift is not None:
            n_dr = min(64, int(test_drift["u"].shape[0]))
            dr_u0 = test_drift["u"][:n_dr, 0].to(device)
            dr_fp = test_drift["forcing_params"][:n_dr].to(device) if test_drift.get("forcing_params") is not None else None
            drift_res = evaluate_closed_loop_control(
                env, model, method, dr_u0, horizon, num_sensors, noise_std,
                objective="stabilize", forcing_params=dr_fp, eval_noise=test_drift.get("eval_noise"),
                cem_seed=seed * 100 + 6, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
            )
        rec = {
            "env": env_key,
            "method": method,
            "ckpt_seed": use_seed,
            "eval_seed": seed,
            "id_control": id_res,
            "sensor_dropout_50pct": d50_res,
            "block_blackout_control": blk_res,
            "ood_control": ood_res,
            "drift_control": drift_res,
        }
        records.append(rec)
        print(
            f"[E5-Blind-Eval {env_key} seed={seed}] {method:18s} | ID={id_res['paired_gain_pct']:6.2f}% | "
            f"OOD={ood_res['paired_gain_pct']:6.2f}% | Blk={blk_res['paired_gain_pct']:6.2f}%",
            flush=True,
        )

    out_json = out_dir / "e5_blind_eval_summary.json"
    out_json.write_text(json.dumps({"env": env_key, "seed": seed, "records": records}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}", flush=True)
    return 0


def _merge_controlgym_runs(split_paths: List[Path], out_dir: Path, label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_runs: List[Dict[str, Any]] = []
    meta_hdr: Dict[str, Any] = {}
    for sp in split_paths:
        if not sp.exists():
            continue
        raw = json.loads(sp.read_text(encoding="utf-8"))
        if not meta_hdr:
            meta_hdr = {k: v for k, v in raw.items() if k not in ("summary", "runs")}
        all_runs.extend(raw.get("runs", []))

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_runs:
        grouped.setdefault(str(r["method"]), []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for method, recs in grouped.items():
        id_g = [float(r["id_control"]["paired_gain_pct"]) for r in recs]
        d50_g = [float(r["dropout_50pct"]["paired_gain_pct"]) for r in recs]
        blk_g = [float(r["block_blackout_control"]["paired_gain_pct"]) for r in recs]
        dj_id = [float(r["id_control"]["delta_j_abs"]) for r in recs]
        w10_id = [float(r["id_control"]["worst_10pct_gain_pct"]) for r in recs]
        summary_rows.append(
            {
                **{k: meta_hdr.get(k) for k in ("env", "horizon", "plan_horizon", "noise_std", "sensor_mode")},
                "method": method,
                "seeds": len(recs),
                "id_gain_mean_pct": statistics.mean(id_g),
                "id_gain_std_pct": statistics.stdev(id_g) if len(id_g) > 1 else 0.0,
                "id_delta_j_abs": statistics.mean(dj_id),
                "id_worst10_pct": statistics.mean(w10_id),
                "drop50_gain_mean_pct": statistics.mean(d50_g),
                "blackout_gain_mean_pct": statistics.mean(blk_g),
            }
        )

    out_json = out_dir / "controlgym_v2_summary.json"
    out_json.write_text(json.dumps({**meta_hdr, "summary": summary_rows, "runs": all_runs}, indent=2), encoding="utf-8")
    if summary_rows:
        headers = list(summary_rows[0].keys())
        md_lines = [
            f"# {label}",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in summary_rows:
            vals = [f"{r[h]:.4f}" if isinstance(r[h], float) else str(r[h]) for h in headers]
            md_lines.append("| " + " | ".join(vals) + " |")
        (out_dir / "controlgym_v2_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-9 P0 & P1 End-to-End Orchestrator.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--tag", default="wave9")
    parser.add_argument("--phase", default="all", choices=["p0", "p1", "all"])
    parser.add_argument("--stages", nargs="+", default=None, choices=ALL_STAGES)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--job-vram-mb", type=int, default=8192)
    parser.add_argument("--safety-reserve-mb", type=int, default=14336)
    parser.add_argument("--max-jobs-per-idle-gpu", type=int, default=3)
    parser.add_argument("--max-slots", type=int, default=21)
    parser.add_argument("--allow-shared", action="store_true")
    parser.add_argument("--max-shared-util", type=int, default=20)
    parser.add_argument("--max-slots-per-idle-shared-gpu", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    # Internal worker mode
    parser.add_argument("--worker", default=None, choices=["eval_blind"])
    parser.add_argument("--env", default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.worker == "eval_blind":
        assert args.env and args.dataset and args.ckpt_dir and args.out_dir
        return _worker_eval_blind(args.env, args.dataset, args.ckpt_dir, args.out_dir, args.seed, args.device)

    stages = list(args.stages) if args.stages is not None else list(P0_STAGES if args.phase == "p0" else (P1_STAGES if args.phase == "p1" else ALL_STAGES))
    epochs = 2 if args.smoke else int(args.epochs)
    seeds = [args.seeds[0]] if args.smoke else [int(s) for s in args.seeds]
    py = _q(args.python)
    tag = str(args.tag)
    logs_root = REPO_ROOT / f"outputs/{tag}_logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    sched_kw = dict(
        job_vram_mb=int(args.job_vram_mb),
        safety_reserve_mb=int(args.safety_reserve_mb),
        max_jobs_per_idle_gpu=int(args.max_jobs_per_idle_gpu),
        max_slots=int(args.max_slots),
        allow_shared=bool(args.allow_shared),
        max_shared_util=int(args.max_shared_util),
        max_slots_per_idle_shared_gpu=int(args.max_slots_per_idle_shared_gpu),
    )

    p0_out = f"outputs/{tag}_p0_attrib"
    ep0_out = f"outputs/{tag}_p0_ep0"
    blind_dir = Path("data/generated_v9_blind")

    # =========================================================================
    # Phase 9-B: P0 Decisive Experiments
    # =========================================================================
    if "e5_datagen" in stages:
        print("=== Wave-9 Stage [e5_datagen]: Blind Seed-202709 Datasets ===", flush=True)
        specs = [
            ("ns2d_turb_switch", 400, 16, 0, 16, 0.03, 64, 64),
            ("ns2d_jets_switch", 256, 16, 0, 36, 0.02, 32, 64),
            ("ks1d_burnin", 400, 20, 40, 8, 0.02, 32, 64),
        ]
        jobs = []
        for env_key, tot_t, h_ep, bi, n_s, n_std, n_v, n_te in specs:
            out_pt = REPO_ROOT / blind_dir / f"{env_key}_dataset.pt"
            if args.skip_existing and out_pt.exists():
                continue
            cmd = (
                f"{py} scripts/generate_datasets.py --env {env_key} --out-dir {_q(blind_dir)} "
                f"--total-trajs {tot_t} --horizon {h_ep} --burnin-steps {bi} "
                f"--num-sensors {n_s} --noise-std {n_std} --val-trajs {n_v} --test-trajs {n_te} "
                f"--audit-states 64 --seed 202709 --device cuda"
            )
            jobs.append({"name": f"datagen_v9_{env_key}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e5_datagen.json", logs_root / "e5_datagen", **sched_kw)
        if rc != 0:
            return rc

    if "p0_attrib" in stages:
        print("=== Wave-9 Stage [p0_attrib]: E1 / E2 (2x2x2 Factorial) / E3 ===", flush=True)
        jobs = []
        for env_key, ds_rel in MAIN_ENVS:
            for method in P0_NEURAL_METHODS:
                for seed in seeds:
                    sum_p = REPO_ROOT / p0_out / f"{env_key}__{method}__seed{seed}/summary.json"
                    ckpt_p = REPO_ROOT / p0_out / f"{env_key}__{method}__seed{seed}/checkpoint.pt"
                    if args.skip_existing and sum_p.exists() and ckpt_p.exists():
                        continue
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method {method} "
                        f"--out-dir {_q(p0_out)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed {seed} --device cuda"
                    )
                    jobs.append({"name": f"p0_{env_key}_{method}_s{seed}", "cmd": cmd})

            for method in P0_ZERO_EPOCH_ANCHORS:
                sum_p = REPO_ROOT / p0_out / f"{env_key}__{method}__seed42/summary.json"
                ckpt_p = REPO_ROOT / p0_out / f"{env_key}__{method}__seed42/checkpoint.pt"
                if not (args.skip_existing and sum_p.exists() and ckpt_p.exists()):
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method {method} "
                        f"--out-dir {_q(p0_out)} --epochs 0 --batch-size 32 "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed 42 --device cuda"
                    )
                    jobs.append({"name": f"p0z_{env_key}_{method}_s42", "cmd": cmd})

            ep0_sum = REPO_ROOT / ep0_out / f"{env_key}__res_ph_cayley__seed42/summary.json"
            if not (args.skip_existing and ep0_sum.exists()):
                cmd = (
                    f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method res_ph_cayley "
                    f"--out-dir {_q(ep0_out)} --epochs 0 --batch-size 32 "
                    f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                    f"--seed 42 --device cuda"
                )
                jobs.append({"name": f"p0ep0_{env_key}_s42", "cmd": cmd})

        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_p0_attrib.json", logs_root / "p0_attrib", **sched_kw)
        if rc != 0:
            return rc

        dmdc_out = REPO_ROOT / f"outputs/{tag}_p0_dmdc"
        if not (args.skip_existing and (dmdc_out / "p0_replay_summary.json").exists()):
            rc = _run_cpu_cmd(
                [args.python, "-u", "scripts/run_p0_replay_audit.py", "--datasets", *[d for _, d in MAIN_ENVS], "--out-dir", str(dmdc_out), "--skip-best-const"],
                "p0_dmdc",
            )
            if rc != 0:
                return rc
        _run_cpu_cmd([args.python, "scripts/summarize_results.py", "--root", p0_out, "--out-dir", p0_out], "summarize_p0")

    if "e5_blind" in stages:
        print("=== Wave-9 Stage [e5_blind]: Blind-Seed Evaluation & Fresh Blind Retrain ===", flush=True)
        jobs = []
        blind_eval_out = f"outputs/{tag}_e5_blind_eval"
        blind_ret_out = f"outputs/{tag}_e5_blind_retrain"
        blind_envs = [(env_key, str(blind_dir / f"{env_key}_dataset.pt")) for env_key, _ in MAIN_ENVS]
        for env_key, bds_rel in blind_envs:
            for seed in seeds:
                out_dir_e = f"{blind_eval_out}/{env_key}__seed{seed}"
                if not (args.skip_existing and (REPO_ROOT / out_dir_e / "e5_blind_eval_summary.json").exists()):
                    cmd = (
                        f"{py} scripts/run_wave9_orchestrator.py --worker eval_blind --env {env_key} "
                        f"--dataset {_q(bds_rel)} --ckpt-dir {_q(p0_out)} --out-dir {_q(out_dir_e)} "
                        f"--seed {seed} --device cuda"
                    )
                    jobs.append({"name": f"e5eval_{env_key}_s{seed}", "cmd": cmd})

            for method in BLIND_RETRAIN_METHODS:
                for seed in seeds:
                    sum_p = REPO_ROOT / blind_ret_out / f"{env_key}__{method}__seed{seed}/summary.json"
                    if args.skip_existing and sum_p.exists():
                        continue
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(bds_rel)} --method {method} "
                        f"--out-dir {_q(blind_ret_out)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed {seed} --device cuda"
                    )
                    jobs.append({"name": f"e5ret_{env_key}_{method}_s{seed}", "cmd": cmd})

            sum_lin = REPO_ROOT / blind_ret_out / f"{env_key}__res_linear_exact__seed42/summary.json"
            if not (args.skip_existing and sum_lin.exists()):
                cmd = (
                    f"{py} scripts/run_experiment.py --dataset {_q(bds_rel)} --method res_linear_exact "
                    f"--out-dir {_q(blind_ret_out)} --epochs 0 --batch-size 32 "
                    f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                    f"--seed 42 --device cuda"
                )
                jobs.append({"name": f"e5lin_{env_key}_s42", "cmd": cmd})

        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e5_blind.json", logs_root / "e5_blind", **sched_kw)
        if rc != 0:
            return rc

        bdmdc_out = REPO_ROOT / f"outputs/{tag}_e5_blind_dmdc"
        if not (args.skip_existing and (bdmdc_out / "p0_replay_summary.json").exists()):
            rc = _run_cpu_cmd(
                [args.python, "-u", "scripts/run_p0_replay_audit.py", "--datasets", *[d for _, d in blind_envs], "--out-dir", str(bdmdc_out), "--skip-best-const"],
                "e5_blind_dmdc",
            )
            if rc != 0:
                return rc

    if "e4_long" in stages:
        print("=== Wave-9 Stage [e4_long]: 100/500-step Long Closed-Loop + Theorem 1 + Figs 1-2 ===", flush=True)
        jobs = []
        e4_out = f"outputs/{tag}_e4_long"
        smoke_flag = " --smoke" if args.smoke else ""
        for env_key, ds_rel in MAIN_ENVS:
            for seed in seeds:
                od = f"{e4_out}/{env_key}__seed{seed}"
                if args.skip_existing and (REPO_ROOT / od / "e4_long_summary.json").exists():
                    continue
                cmd = (
                    f"{py} scripts/run_wave9_long_closed_loop.py --env {env_key} --dataset {_q(ds_rel)} "
                    f"--ckpt-dir {_q(p0_out)} --out-dir {_q(od)} --seed {seed} "
                    f"--horizons 100 500 --schedules multi_jump drift --n-h100 64 --n-h500 32 --device cuda{smoke_flag}"
                )
                jobs.append({"name": f"e4_{env_key}_s{seed}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e4_long.json", logs_root / "e4_long", **sched_kw)
        if rc != 0:
            return rc

    if "e6_regret" in stages:
        print("=== Wave-9 Stage [e6_regret]: Planner Regret + Gradient Audit + Fig 3 ===", flush=True)
        jobs = []
        e6_out = f"outputs/{tag}_e6_regret"
        smoke_flag = " --smoke" if args.smoke else ""
        for env_key, ds_rel in MAIN_ENVS:
            for seed in seeds:
                od = f"{e6_out}/{env_key}__seed{seed}"
                if args.skip_existing and (REPO_ROOT / od / "e6_regret_summary.json").exists():
                    continue
                cmd = (
                    f"{py} scripts/run_wave9_decision_efficiency_audit.py --mode regret --env {env_key} "
                    f"--dataset {_q(ds_rel)} --ckpt-dir {_q(p0_out)} --out-dir {_q(od)} --seed {seed} --device cuda{smoke_flag}"
                )
                jobs.append({"name": f"e6_{env_key}_s{seed}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e6_regret.json", logs_root / "e6_regret", **sched_kw)
        if rc != 0:
            return rc

    if "e12_latency" in stages:
        print("=== Wave-9 Stage [e12_latency]: Exclusive-GPU Batch=1 Pareto Timing ===", flush=True)
        jobs = []
        e12_out = f"outputs/{tag}_e12_latency"
        smoke_flag = " --smoke" if args.smoke else ""
        for env_key, ds_rel in MAIN_ENVS:
            od = f"{e12_out}/{env_key}__seed42"
            if args.skip_existing and (REPO_ROOT / od / "e12_latency_pareto.json").exists():
                continue
            cmd = (
                f"{py} scripts/run_wave9_decision_efficiency_audit.py --mode latency --env {env_key} "
                f"--dataset {_q(ds_rel)} --ckpt-dir {_q(p0_out)} --out-dir {_q(od)} --seed 42 --device cuda{smoke_flag}"
            )
            jobs.append({"name": f"e12_{env_key}_s42", "cmd": cmd})
        rc = _dispatch_gpu_jobs(
            args.python, jobs, logs_root / "jobs_e12_latency.json", logs_root / "e12_latency",
            job_vram_mb=int(args.job_vram_mb), safety_reserve_mb=int(args.safety_reserve_mb),
            max_jobs_per_idle_gpu=1, max_slots=1,
            allow_shared=bool(args.allow_shared), max_shared_util=min(10, int(args.max_shared_util)),
            max_slots_per_idle_shared_gpu=1,
        )
        if rc != 0:
            return rc

    # =========================================================================
    # Phase 9-C: P1 Deep Studies & External Validation
    # =========================================================================
    if "e7_sensor" in stages:
        print("=== Wave-9 Stage [e7_sensor]: Sensor Placement & Sparsity Curve ===", flush=True)
        jobs = []
        e7_out = f"outputs/{tag}_e7_sensor"
        smoke_flag = " --smoke" if args.smoke else ""
        for env_key, ds_rel in MAIN_ENVS:
            for seed in seeds:
                od = f"{e7_out}/{env_key}__seed{seed}"
                if args.skip_existing and (REPO_ROOT / od / "e7_sensor_summary.json").exists():
                    continue
                cmd = (
                    f"{py} scripts/run_wave9_sensor_study.py --env {env_key} --dataset {_q(ds_rel)} "
                    f"--ckpt-dir {_q(p0_out)} --out-dir {_q(od)} --epochs {epochs} --seed {seed} --device cuda{smoke_flag}"
                )
                jobs.append({"name": f"e7_{env_key}_s{seed}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e7_sensor.json", logs_root / "e7_sensor", **sched_kw)
        if rc != 0:
            return rc

    if "e8_e9_risk" in stages:
        print("=== Wave-9 Stage [e8_e9_risk]: Nonstationary + E9 Filter + Risk-MPC ===", flush=True)
        e9_ckpt_out = f"outputs/{tag}_e9_ckpts"
        train_jobs = []
        for env_key, ds_rel in MAIN_ENVS:
            for method in E9_TRAIN_METHODS:
                for seed in seeds:
                    sum_p = REPO_ROOT / e9_ckpt_out / f"{env_key}__{method}__seed{seed}/summary.json"
                    ckpt_p = REPO_ROOT / e9_ckpt_out / f"{env_key}__{method}__seed{seed}/checkpoint.pt"
                    if args.skip_existing and sum_p.exists() and ckpt_p.exists():
                        continue
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method {method} "
                        f"--out-dir {_q(e9_ckpt_out)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed {seed} --device cuda"
                    )
                    train_jobs.append({"name": f"e9train_{env_key}_{method}_s{seed}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, train_jobs, logs_root / "jobs_e9_train.json", logs_root / "e9_train", **sched_kw)
        if rc != 0:
            return rc

        audit_jobs = []
        smoke_flag = " --smoke" if args.smoke else ""
        for env_key, ds_rel in MAIN_ENVS:
            for seed in seeds:
                od_ns = f"outputs/{tag}_e8_nonstationary/{env_key}__seed{seed}"
                if not (args.skip_existing and (REPO_ROOT / od_ns / "e8_nonstationary_summary.json").exists()):
                    audit_jobs.append({
                        "name": f"e8ns_{env_key}_s{seed}",
                        "cmd": (
                            f"{py} scripts/run_wave9_nonstationary_and_filter_audit.py --mode nonstationary "
                            f"--env {env_key} --dataset {_q(ds_rel)} --ckpt-dir {_q(p0_out)} "
                            f"--out-dir {_q(od_ns)} --seed {seed} --device cuda{smoke_flag}"
                        ),
                    })
                od_fl = f"outputs/{tag}_e9_filter/{env_key}__seed{seed}"
                if not (args.skip_existing and (REPO_ROOT / od_fl / "e9_filter_summary.json").exists()):
                    audit_jobs.append({
                        "name": f"e9flt_{env_key}_s{seed}",
                        "cmd": (
                            f"{py} scripts/run_wave9_nonstationary_and_filter_audit.py --mode filter "
                            f"--env {env_key} --dataset {_q(ds_rel)} --ckpt-dir {_q(p0_out)} --e9-ckpt-dir {_q(e9_ckpt_out)} "
                            f"--out-dir {_q(od_fl)} --seed {seed} --device cuda{smoke_flag}"
                        ),
                    })
                od_rm = f"outputs/{tag}_e8_risk_mpc/{env_key}__seed{seed}"
                if not (args.skip_existing and (REPO_ROOT / od_rm / "e8_risk_mpc_summary.json").exists()):
                    audit_jobs.append({
                        "name": f"e8rm_{env_key}_s{seed}",
                        "cmd": (
                            f"{py} scripts/run_wave9_nonstationary_and_filter_audit.py --mode risk_mpc "
                            f"--env {env_key} --dataset {_q(ds_rel)} --ckpt-dir {_q(p0_out)} "
                            f"--out-dir {_q(od_rm)} --seed {seed} --device cuda{smoke_flag}"
                        ),
                    })
        rc = _dispatch_gpu_jobs(args.python, audit_jobs, logs_root / "jobs_e8_e9_audits.json", logs_root / "e8_e9_audits", **sched_kw)
        if rc != 0:
            return rc

    if "e10_e13_sweeps" in stages:
        print("=== Wave-9 Stage [e10_e13_sweeps]: Sample Efficiency & Capacity/Rank ===", flush=True)
        e10_out = f"outputs/{tag}_e10_sample_eff"
        e13_out = f"outputs/{tag}_e13_capacity"
        jobs = []
        # E10 sample efficiency (N in {50, 100, 200}; N_max already in p0_attrib)
        for env_key, ds_rel in MAIN_ENVS:
            for sub_n in (50, 100, 200):
                for method in ["res_ph_cayley", "res_free_exp_nosat", "res_gru_rssm"]:
                    for seed in seeds:
                        od = f"{e10_out}/N{sub_n}"
                        if args.skip_existing and (REPO_ROOT / od / f"{env_key}__{method}__seed{seed}/summary.json").exists():
                            continue
                        cmd = (
                            f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method {method} "
                            f"--out-dir {_q(od)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                            f"--train-subsize {sub_n} --planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                            f"--seed {seed} --device cuda"
                        )
                        jobs.append({"name": f"e10_{env_key}_N{sub_n}_{method}_s{seed}", "cmd": cmd})
                od = f"{e10_out}/N{sub_n}"
                if not (args.skip_existing and (REPO_ROOT / od / f"{env_key}__res_linear_exact__seed42/summary.json").exists()):
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method res_linear_exact "
                        f"--out-dir {_q(od)} --epochs 0 --batch-size 32 --train-subsize {sub_n} "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed 42 --device cuda"
                    )
                    jobs.append({"name": f"e10_{env_key}_N{sub_n}_res_linear_exact_s42", "cmd": cmd})

        # E13 capacity (d in {32, 128}; d=64 in p0_attrib) + Galerkin rank sweep
        for env_key, ds_rel in [m for m in MAIN_ENVS if m[0] in ("ns2d_turb_switch", "ks1d_burnin")]:
            for lat_d in (32, 128):
                for method in ["res_ph_cayley", "res_free_exp_nosat"]:
                    for seed in seeds:
                        od = f"{e13_out}/d{lat_d}"
                        if args.skip_existing and (REPO_ROOT / od / f"{env_key}__{method}__seed{seed}/summary.json").exists():
                            continue
                        cmd = (
                            f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method {method} "
                            f"--out-dir {_q(od)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                            f"--latent-dim {lat_d} --planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                            f"--seed {seed} --device cuda"
                        )
                        jobs.append({"name": f"e13_d{lat_d}_{env_key}_{method}_s{seed}", "cmd": cmd})
                od = f"{e13_out}/d{lat_d}"
                if not (args.skip_existing and (REPO_ROOT / od / f"{env_key}__res_linear_exact__seed42/summary.json").exists()):
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method res_linear_exact "
                        f"--out-dir {_q(od)} --epochs 0 --batch-size 32 --latent-dim {lat_d} "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed 42 --device cuda"
                    )
                    jobs.append({"name": f"e13_d{lat_d}_{env_key}_lin_s42", "cmd": cmd})

            for kj, kr in [(32, 8), (96, 24), (128, 32)]:
                for seed in seeds:
                    od = f"{e13_out}/gal_kj{kj}_kr{kr}"
                    if args.skip_existing and (REPO_ROOT / od / f"{env_key}__res_ph_cayley__seed{seed}/summary.json").exists():
                        continue
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method res_ph_cayley "
                        f"--out-dir {_q(od)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                        f"--gal-kj {kj} --gal-kr {kr} --planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed {seed} --device cuda"
                    )
                    jobs.append({"name": f"e13_gal{kj}_{kr}_{env_key}_s{seed}", "cmd": cmd})

        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e10_e13.json", logs_root / "e10_e13", **sched_kw)
        if rc != 0:
            return rc

    if "e14_legacy" in stages:
        print("=== Wave-9 Stage [e14_legacy]: Burgers1D & NS2D-Jets Legacy Audits ===", flush=True)
        e14_out = f"outputs/{tag}_e14_legacy"
        legacy_envs = [
            ("burgers1d", "data/generated_v4/burgers1d_dataset.pt"),
            ("ns2d_jets", "data/generated_v6/ns2d_jets_dataset.pt"),
        ]
        jobs = []
        avail_legacy = []
        for env_key, ds_rel in legacy_envs:
            if not (REPO_ROOT / ds_rel).exists():
                print(f"[WARN] Missing legacy dataset {ds_rel}, skipping {env_key}", flush=True)
                continue
            avail_legacy.append((env_key, ds_rel))
            for method in ["res_ph_cayley", "res_free_lowrank", "res_gru_rssm"]:
                for seed in seeds:
                    if args.skip_existing and (REPO_ROOT / e14_out / f"{env_key}__{method}__seed{seed}/summary.json").exists():
                        continue
                    cmd = (
                        f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method {method} "
                        f"--out-dir {_q(e14_out)} --epochs {epochs} --warmup-epochs 5 --batch-size 32 "
                        f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                        f"--seed {seed} --device cuda"
                    )
                    jobs.append({"name": f"e14_{env_key}_{method}_s{seed}", "cmd": cmd})
            if not (args.skip_existing and (REPO_ROOT / e14_out / f"{env_key}__res_linear_exact__seed42/summary.json").exists()):
                cmd = (
                    f"{py} scripts/run_experiment.py --dataset {_q(ds_rel)} --method res_linear_exact "
                    f"--out-dir {_q(e14_out)} --epochs 0 --batch-size 32 "
                    f"--planner-cost decode --mpc-mode grad --plan-horizon 6 --grad-steps 20 "
                    f"--seed 42 --device cuda"
                )
                jobs.append({"name": f"e14_{env_key}_lin_s42", "cmd": cmd})

        rc = _dispatch_gpu_jobs(args.python, jobs, logs_root / "jobs_e14_legacy.json", logs_root / "e14_legacy", **sched_kw)
        if rc != 0:
            return rc

        if avail_legacy:
            ld_out = REPO_ROOT / f"outputs/{tag}_e14_legacy_dmdc"
            if not (args.skip_existing and (ld_out / "p0_replay_summary.json").exists()):
                rc = _run_cpu_cmd(
                    [args.python, "-u", "scripts/run_p0_replay_audit.py", "--datasets", *[d for _, d in avail_legacy], "--out-dir", str(ld_out), "--skip-best-const"],
                    "e14_legacy_dmdc",
                )
                if rc != 0:
                    return rc
            if (REPO_ROOT / "data/generated_v4/burgers1d_dataset.pt").exists() and (REPO_ROOT / "data/pdebench_cache").exists():
                pdb_out = REPO_ROOT / f"outputs/{tag}_e14_pdebench"
                if not (args.skip_existing and (pdb_out / "pdebench_matched_summary.json").exists()):
                    pdb_job = [{
                        "name": "e14_pdebench",
                        "cmd": (
                            f"{py} scripts/run_pdebench_eval.py --runs-dir {_q(e14_out)} "
                            f"--fit-dataset data/generated_v4/burgers1d_dataset.pt "
                            f"--out-dir {_q(pdb_out)} --cache-dir data/pdebench_cache --device cuda"
                        ),
                    }]
                    rc_p = _dispatch_gpu_jobs(
                        args.python, pdb_job, logs_root / "jobs_e14_pdebench.json", logs_root / "e14_pdebench",
                        job_vram_mb=int(args.job_vram_mb), safety_reserve_mb=int(args.safety_reserve_mb),
                        max_jobs_per_idle_gpu=1, max_slots=1,
                        allow_shared=bool(args.allow_shared), max_shared_util=min(10, int(args.max_shared_util)),
                        max_slots_per_idle_shared_gpu=1,
                    )
                    if rc_p != 0:
                        print(f"[WARN] e14_pdebench returned rc={rc_p}, continuing.", flush=True)

    if "e11_controlgym" in stages:
        print("=== Wave-9 Stage [e11_controlgym]: ControlGym v2 (H=20 & H=100) ===", flush=True)
        cg_specs = [
            # (slug, env, horizon, sensor_mode, cache_path)
            ("ac_h20_full", "allen_cahn", 20, "full", "data/generated_v8/controlgym_ac_h20_n050.pt"),
            ("acsym_h20_full", "allen_cahn_sym", 20, "full", "data/generated_v8/controlgym_acsym_h20_n050.pt"),
            ("burgers_h20_full", "burgers", 20, "full", "data/generated_v8/controlgym_burgers_h20_n050.pt"),
            ("ks_h20_full", "kuramoto_sivashinsky", 20, "full", "data/generated_v9/controlgym_ks_h20_full_n050.pt"),
            ("ks_h20_partial4", "kuramoto_sivashinsky", 20, "partial4", "data/generated_v9/controlgym_ks_h20_partial4_n050.pt"),
            ("ac_h100_partial4", "allen_cahn", 100, "partial4", "data/generated_v9/controlgym_ac_h100_partial4_n050.pt"),
            ("ks_h100_partial4", "kuramoto_sivashinsky", 100, "partial4", "data/generated_v9/controlgym_ks_h100_partial4_n050.pt"),
            ("burgers_h100_full", "burgers", 100, "full", "data/generated_v9/controlgym_burgers_h100_full_n050.pt"),
        ]
        cg_methods = [
            "res_ph_cayley",
            "res_linear_exact",
            "res_ph_exp_nosat",
            "res_free_exp_sat",
            "res_free_lowrank",
            "res_gru_rssm",
            "fno_mpc",
        ]
        # 1. Pre-populate caches + run classical baseline sequentially/cleanly per slug to prevent cache-write races
        pre_jobs = []
        split_map: Dict[str, List[Path]] = {s[0]: [] for s in cg_specs}
        smoke_flag = " --smoke" if args.smoke else ""
        fallback_flag = " --synthetic-fallback" if args.smoke else ""
        for slug, cenv, ch, sm, cpath in cg_specs:
            cls_dir = REPO_ROOT / f"outputs/{tag}_e11_controlgym/splits/{slug}/classical"
            cls_json = cls_dir / "controlgym_v2_summary.json"
            split_map[slug].append(cls_json)
            if not (args.skip_existing and cls_json.exists() and (REPO_ROOT / cpath).exists()):
                cmd = (
                    f"{py} scripts/run_controlgym_v2_benchmark.py --env {cenv} --cache-path {_q(cpath)} "
                    f"--out-dir {_q(cls_dir)} --epochs 0 --horizon {ch} --noise-std 0.5 --sensor-mode {sm} "
                    f"--plan-horizon {min(ch, 16)} --planner-cost decode --mpc-mode grad --seeds 42 --methods res_linear_exact "
                    f"--device cuda{fallback_flag}{smoke_flag}"
                )
                pre_jobs.append({"name": f"cg_pre_{slug}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, pre_jobs, logs_root / "jobs_e11_pre.json", logs_root / "e11_pre", **sched_kw)
        if rc != 0:
            return rc

        # 2. Fan out every (slug, method, seed) into parallel GPU slots!
        cg_jobs = []
        for slug, cenv, ch, sm, cpath in cg_specs:
            for method in [m for m in cg_methods if m != "res_linear_exact"]:
                for seed in seeds:
                    sp_dir = REPO_ROOT / f"outputs/{tag}_e11_controlgym/splits/{slug}/{method}__seed{seed}"
                    sp_json = sp_dir / "controlgym_v2_summary.json"
                    split_map[slug].append(sp_json)
                    if args.skip_existing and sp_json.exists():
                        continue
                    cmd = (
                        f"{py} scripts/run_controlgym_v2_benchmark.py --env {cenv} --cache-path {_q(cpath)} "
                        f"--out-dir {_q(sp_dir)} --epochs {epochs} --batch-size 24 --horizon {ch} --noise-std 0.5 --sensor-mode {sm} "
                        f"--plan-horizon {min(ch, 16)} --planner-cost decode --mpc-mode grad --seeds {seed} --methods {method} "
                        f"--skip-classical --device cuda{fallback_flag}{smoke_flag}"
                    )
                    cg_jobs.append({"name": f"cg_{slug}_{method}_s{seed}", "cmd": cmd})
        rc = _dispatch_gpu_jobs(args.python, cg_jobs, logs_root / "jobs_e11_main.json", logs_root / "e11_main", **sched_kw)
        if rc != 0:
            return rc

        for slug, cenv, ch, sm, _ in cg_specs:
            _merge_controlgym_runs(
                split_map[slug],
                REPO_ROOT / f"outputs/{tag}_e11_controlgym/{slug}",
                f"Wave-9 ControlGym v2 ({cenv}, H={ch}, sensor={sm}, noise=0.5)",
            )

    print(f"=== Wave-9 orchestrator completed stages: {stages} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
