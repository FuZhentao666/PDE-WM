#!/usr/bin/env python3
"""Wave-8a Verification Gate Orchestrator (Checks 8a-1 through 8a-4).

Executes on pro5000 (or any CUDA/CPU host) without touching outputs/wave1..7_*
or data/generated_v4..v7/*. GPU workloads are strictly dispatched through
scripts/remote/gpu_scheduler.py respecting foreign processes and the 14 GB reserve.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _q(val: object) -> str:
    return shlex.quote(str(val))


def _run_ks_reval(device_str: str) -> int:
    import torch

    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything
    from scripts.run_experiment import evaluate_closed_loop_control
    from scripts.run_p0_replay_audit import eval_dmdc_kf_lqr
    from scripts.run_pdebench_eval import _load_ckpt

    device = resolve_device(device_str)
    apply_cuda_memory_cap(device)

    ds_path = REPO_ROOT / "data/generated_v7/ks1d_burnin_dataset.pt"
    runs_dir = REPO_ROOT / "outputs/wave7_main"
    out_dir = REPO_ROOT / "outputs/wave8_ks_reval"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = torch.load(ds_path, map_location="cpu", weights_only=False)
    meta = data["meta"]
    env = build_env("ks1d_burnin").to(device)

    test_id = data["test_id"]
    test_ood = data["test_ood"]
    n_id = min(64, int(test_id["u"].shape[0]))
    n_ood = min(64, int(test_ood["u"].shape[0]))
    horizon = int(meta["horizon"])
    n_sens = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])

    id_u0 = test_id["u"][:n_id, 0].to(device)
    id_fp = test_id["forcing_params"][:n_id].to(device) if test_id.get("forcing_params") is not None else None
    id_noise = test_id.get("eval_noise")
    id_drop50 = test_id.get("eval_drop50_mask")
    id_blk = test_id.get("eval_block_drop_mask")
    raw_dec = test_id.get("eval_goal_decorr_u")
    id_goal_dec = (
        (raw_dec[:n_id, -1] if raw_dec.ndim == test_id["u"].ndim else raw_dec[:n_id]).to(device)
        if raw_dec is not None
        else None
    )
    ood_u0 = test_ood["u"][:n_ood, 0].to(device)
    ood_fp = test_ood["forcing_params"][:n_ood].to(device) if test_ood.get("forcing_params") is not None else None
    ood_noise = test_ood.get("eval_noise")

    methods = ["ph_wm_cayley", "ph_wm_cayley_do", "ph_wm_free_lowrank", "unconstrained_rssm"]
    seeds = [42, 43, 44]
    per_run: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for method in methods:
        for seed in seeds:
            ckpt_path = runs_dir / f"ks1d_burnin__{method}__seed{seed}/checkpoint.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing Wave-7 checkpoint: {ckpt_path}")
            seed_everything(seed)
            model, _, _ = _load_ckpt(ckpt_path, device)
            id_res = evaluate_closed_loop_control(
                env, model, method, id_u0, horizon, n_sens, noise_std,
                objective="stabilize", forcing_params=id_fp, eval_noise=id_noise,
                cem_seed=seed * 100 + 1, planner_cost="decode", mpc_mode="grad", plan_horizon=6,
            )
            d50_res = evaluate_closed_loop_control(
                env, model, method, id_u0, horizon, n_sens, noise_std,
                objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=id_noise,
                eval_drop50_mask=id_drop50, cem_seed=seed * 100 + 4, planner_cost="decode", mpc_mode="grad", plan_horizon=6,
            )
            blk_res = evaluate_closed_loop_control(
                env, model, method, id_u0, horizon, n_sens, noise_std,
                objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=id_noise,
                eval_drop50_mask=id_blk, cem_seed=seed * 100 + 7, planner_cost="decode", mpc_mode="grad", plan_horizon=6,
            )
            ood_res = evaluate_closed_loop_control(
                env, model, method, ood_u0, horizon, n_sens, noise_std,
                objective="stabilize", param_override=float(meta["ood_param"]), forcing_params=ood_fp,
                eval_noise=ood_noise, cem_seed=seed * 100 + 5, planner_cost="decode", mpc_mode="grad", plan_horizon=6,
            )
            zsg_res = (
                evaluate_closed_loop_control(
                    env, model, method, id_u0, horizon, n_sens, noise_std,
                    objective="goal_phys", target_states=id_goal_dec, forcing_params=id_fp,
                    eval_noise=id_noise, cem_seed=seed * 100 + 6, planner_cost="decode", mpc_mode="grad", plan_horizon=6,
                )
                if id_goal_dec is not None
                else {}
            )
            rec = {
                "method": method,
                "seed": seed,
                "ID": id_res["paired_gain_pct"],
                "ID_w10": id_res["worst_10pct_gain_pct"],
                "D50": d50_res["paired_gain_pct"],
                "Blackout": blk_res["paired_gain_pct"],
                "OOD": ood_res["paired_gain_pct"],
                "OOD_w10": ood_res["worst_10pct_gain_pct"],
                "ZSG_phys": zsg_res.get("paired_gain_pct"),
            }
            per_run.append(rec)
            grouped[method].append(rec)
            print(
                f"[8a-1 KS Reval] {method} seed={seed} | ID={rec['ID']:.2f}% (w10={rec['ID_w10']:.2f}%) | "
                f"D50={rec['D50']:.2f}% | BLK={rec['Blackout']:.2f}% | OOD={rec['OOD']:.2f}% | ZSG_phys={rec['ZSG_phys']:.2f}%",
                flush=True,
            )

    # Fit canonical DMDc_KF_LQR on identical ks1d_burnin dataset for paired comparison
    dmdc_rows = eval_dmdc_kf_lqr(build_env("ks1d_burnin"), "ks1d_burnin", data, [])
    dmdc_by_name: Dict[str, Dict[str, Any]] = {}
    for dr in dmdc_rows:
        dmdc_by_name.setdefault(dr["baseline"], {})[dr["condition"]] = dr

    summary_rows: List[Dict[str, Any]] = []
    for method in methods:
        recs = grouped[method]
        row = {
            "method": f"{method}__DecodePureGrad",
            "seeds": len(recs),
            "ID_mean": statistics.mean(r["ID"] for r in recs),
            "ID_std": statistics.stdev(r["ID"] for r in recs),
            "ID_w10": statistics.mean(r["ID_w10"] for r in recs),
            "D50_mean": statistics.mean(r["D50"] for r in recs),
            "Blackout_mean": statistics.mean(r["Blackout"] for r in recs),
            "OOD_mean": statistics.mean(r["OOD"] for r in recs),
            "OOD_w10": statistics.mean(r["OOD_w10"] for r in recs),
            "ZSG_phys_mean": statistics.mean(r["ZSG_phys"] for r in recs if r["ZSG_phys"] is not None),
        }
        summary_rows.append(row)

    for bname, conds in sorted(dmdc_by_name.items()):
        if not bname.endswith("_drift0"):
            continue
        summary_rows.append(
            {
                "method": bname,
                "seeds": 1,
                "ID_mean": conds["ID"]["paired_gain_pct"] if "ID" in conds else None,
                "ID_std": 0.0,
                "ID_w10": conds["ID"]["worst_10pct_gain_pct"] if "ID" in conds else None,
                "D50_mean": conds["D50"]["paired_gain_pct"] if "D50" in conds else None,
                "Blackout_mean": conds["Blackout"]["paired_gain_pct"] if "Blackout" in conds else None,
                "OOD_mean": conds["OOD"]["paired_gain_pct"] if "OOD" in conds else None,
                "OOD_w10": conds["OOD"]["worst_10pct_gain_pct"] if "OOD" in conds else None,
                "ZSG_phys_mean": conds["ZSG_phys"]["paired_gain_pct"] if "ZSG_phys" in conds else None,
            }
        )

    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps({"summary": summary_rows, "runs": per_run}, indent=2), encoding="utf-8")

    headers = list(summary_rows[0].keys())
    lines = [
        "# Wave-8 Check 8a-1: ks1d_burnin DecodeCost + PureGrad (g20, lr=0.15) 3-Seed Re-evaluation",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        vals = [f"{r[h]:.2f}" if isinstance(r[h], float) else ("N/A" if r[h] is None else str(r[h])) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_md = out_dir / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved -> {out_json} and {out_md}", flush=True)
    return 0


def _run_d5_fast(device_str: str) -> int:
    import torch

    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.utils.runtime import resolve_device
    from scripts.run_experiment import measure_batch1_latency
    from scripts.run_pdebench_eval import _load_ckpt

    device = resolve_device(device_str)
    out_dir = REPO_ROOT / "outputs/wave8_d5_fast"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = REPO_ROOT / "outputs/wave7_main"

    specs = [
        ("ks1d_burnin", "ph_wm_cayley", REPO_ROOT / "data/generated_v7/ks1d_burnin_dataset.pt"),
        ("ks1d_burnin", "ph_wm_cayley_do", REPO_ROOT / "data/generated_v7/ks1d_burnin_dataset.pt"),
        ("ns2d_jets_switch", "ph_wm_cayley", REPO_ROOT / "data/generated_v7/ns2d_jets_switch_dataset.pt"),
        ("ns2d_jets_switch", "ph_wm_cayley_do", REPO_ROOT / "data/generated_v7/ns2d_jets_switch_dataset.pt"),
    ]

    rows: List[Dict[str, Any]] = []
    for env_key, method, ds_path in specs:
        ckpt_path = runs_dir / f"{env_key}__{method}__seed42/checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing Wave-7 checkpoint: {ckpt_path}")
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        is_2d = env_key in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
        env = build_env(env_key, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
        model, _, _ = _load_ckpt(ckpt_path, device)
        sample_u = data["test_id"]["u"][:1, 0].to(device)
        n_sens = int(meta["num_sensors"])
        noise_std = float(meta["noise_std"])

        model.dynamics.track_cond = True
        lat_cond_on = measure_batch1_latency(
            env, model, method, sample_u, n_sens, noise_std,
            n_warmup=15, n_iters=200, planner_cost="readout", mpc_mode="hybrid", plan_horizon=6,
        )
        model.dynamics.track_cond = False
        lat_cond_off_hybrid = measure_batch1_latency(
            env, model, method, sample_u, n_sens, noise_std,
            n_warmup=15, n_iters=200, planner_cost="readout", mpc_mode="hybrid", plan_horizon=6,
        )
        lat_cond_off_puregrad = measure_batch1_latency(
            env, model, method, sample_u, n_sens, noise_std,
            n_warmup=15, n_iters=200, planner_cost="decode", mpc_mode="grad", plan_horizon=6,
        )
        rec = {
            "env": env_key,
            "method": method,
            "hybrid_track_cond_true_p50_ms": lat_cond_on["p50_ms"],
            "hybrid_track_cond_false_p50_ms": lat_cond_off_hybrid["p50_ms"],
            "track_cond_off_speedup_x": lat_cond_on["p50_ms"] / max(1e-6, lat_cond_off_hybrid["p50_ms"]),
            "puregrad_decode_track_cond_false_p50_ms": lat_cond_off_puregrad["p50_ms"],
            "puregrad_decode_track_cond_false_p95_ms": lat_cond_off_puregrad["p95_ms"],
            "n_iters": 200,
        }
        rows.append(rec)
        print(
            f"[8a-1 D5] {env_key} {method} | track_cond=True p50={rec['hybrid_track_cond_true_p50_ms']:.3f}ms | "
            f"track_cond=False hybrid p50={rec['hybrid_track_cond_false_p50_ms']:.3f}ms ({rec['track_cond_off_speedup_x']:.2f}x) | "
            f"PureGrad+Decode p50={rec['puregrad_decode_track_cond_false_p50_ms']:.3f}ms",
            flush=True,
        )

    out_json = out_dir / "d5_summary.json"
    out_json.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    headers = list(rows[0].keys())
    lines = [
        "# Wave-8 Check 8a-1: Batch=1 Exclusive-GPU Latency (track_cond=False & PureGrad+Decode, 200 iters)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        vals = [f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h]) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_md = out_dir / "d5_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved -> {out_json} and {out_md}", flush=True)
    return 0


def _run_d5_res_fast(device_str: str, tag: str = "wave8_v2") -> int:
    import torch

    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.utils.runtime import resolve_device
    from scripts.run_experiment import build_method, measure_batch1_latency

    device = resolve_device(device_str)
    out_dir = REPO_ROOT / f"outputs/{tag}_d5_fast"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("ks1d_burnin", "res_ph_cayley", REPO_ROOT / "data/generated_v7/ks1d_burnin_dataset.pt"),
        ("ks1d_burnin", "res_ph_cayley_do", REPO_ROOT / "data/generated_v7/ks1d_burnin_dataset.pt"),
        ("ns2d_jets_switch", "res_ph_cayley", REPO_ROOT / "data/generated_v7/ns2d_jets_switch_dataset.pt"),
        ("ns2d_jets_switch", "res_ph_cayley_do", REPO_ROOT / "data/generated_v7/ns2d_jets_switch_dataset.pt"),
    ]
    rows: List[Dict[str, Any]] = []
    for env_key, method, ds_path in specs:
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        is_2d = env_key in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
        env = build_env(env_key, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
        model = build_method(method, meta, device, dt=0.2)
        tr = data["train_100"]
        n_sens = int(meta["num_sensors"])
        noise_std = float(meta["noise_std"])
        model.init_pod_anchor(
            tr["u"],
            tr["a"],
            lambda u_in: env.observe_sparse(u_in.to(device), num_sensors=n_sens, noise_std=0.0)[0].cpu(),
            noise_std=noise_std,
        )
        model.eval()
        sample_u = data["test_id"]["u"][:1, 0].to(device)
        lat_puregrad = measure_batch1_latency(
            env,
            model,
            method,
            sample_u,
            n_sens,
            noise_std,
            n_warmup=15,
            n_iters=200,
            planner_cost="decode",
            mpc_mode="grad",
            plan_horizon=6,
        )
        rec = {
            "env": env_key,
            "method": method,
            "puregrad_parseval_p50_ms": lat_puregrad["p50_ms"],
            "puregrad_parseval_p95_ms": lat_puregrad["p95_ms"],
            "puregrad_parseval_mean_ms": lat_puregrad["mean_ms"],
            "n_iters": 200,
        }
        rows.append(rec)
        print(
            f"[D5 res] {env_key} {method} | PureGrad+ParsevalPOD p50={rec['puregrad_parseval_p50_ms']:.3f}ms p95={rec['puregrad_parseval_p95_ms']:.3f}ms",
            flush=True,
        )
    out_json = out_dir / "d5_res_summary.json"
    out_json.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    headers = list(rows[0].keys())
    lines = [
        f"# {tag}: Batch=1 Exclusive-GPU Latency (res_ph_cayley PureGrad+ParsevalPOD, 200 iters)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        vals = [f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h]) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_md = out_dir / "d5_res_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved -> {out_json} and {out_md}", flush=True)
    return 0


def _merge_controlgym_split_seeds(out_dir: Path, per_seed_dirs: List[Path]) -> None:
    all_runs: List[Dict[str, Any]] = []
    first_payload: Dict[str, Any] | None = None
    for sdir in per_seed_dirs:
        js_path = sdir / "controlgym_v2_summary.json"
        if not js_path.exists():
            raise FileNotFoundError(f"Missing ControlGym split-seed summary: {js_path}")
        payload = json.loads(js_path.read_text(encoding="utf-8"))
        if first_payload is None:
            first_payload = payload
        all_runs.extend(payload.get("runs", []))

    assert first_payload is not None and all_runs, f"No runs found when merging {out_dir}"
    env_name = str(first_payload["env"])
    horizon = int(first_payload["horizon"])
    eff_plan_h = int(first_payload["plan_horizon"])
    noise_std = float(first_payload["noise_std"])
    sensor_mode = str(first_payload["sensor_mode"])

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in all_runs:
        grouped.setdefault(str(rec["method"]), []).append(rec)

    summary_rows = []
    for method, recs in grouped.items():
        id_g = [r["id_control"]["paired_gain_pct"] for r in recs]
        d50_g = [r["dropout_50pct"]["paired_gain_pct"] for r in recs]
        blk_g = [r["block_blackout_control"]["paired_gain_pct"] for r in recs]
        dj_id = [r["id_control"]["delta_j_abs"] for r in recs]
        w10_id = [r["id_control"]["worst_10pct_gain_pct"] for r in recs]
        summary_rows.append(
            {
                "env": env_name,
                "horizon": horizon,
                "plan_horizon": eff_plan_h,
                "noise_std": noise_std,
                "sensor_mode": sensor_mode,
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

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "controlgym_v2_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "env": env_name,
                "horizon": horizon,
                "plan_horizon": eff_plan_h,
                "planner_cost": first_payload.get("planner_cost", "decode"),
                "mpc_mode": first_payload.get("mpc_mode", "grad"),
                "noise_std": noise_std,
                "sensor_mode": sensor_mode,
                "summary": summary_rows,
                "runs": all_runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    headers = list(summary_rows[0].keys())
    md_lines = [
        f"# ControlGym v2 Benchmark ({env_name}, H={horizon}, Hp={eff_plan_h}, noise_std={noise_std}, sensor={sensor_mode})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        vals = [f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h]) for h in headers]
        md_lines.append("| " + " | ".join(vals) + " |")
    out_md = out_dir / "controlgym_v2_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Merged -> {out_json} and {out_md}", flush=True)


def _dispatch_gpu_jobs(
    py_exe: str,
    jobs: List[Dict[str, str]],
    jobs_file: Path,
    log_dir: Path,
    job_vram_mb: int = 12288,
    safety_reserve_mb: int = 14336,
    max_shared_util: int = 20,
    max_jobs_per_idle_gpu: int = 2,
    max_slots: int = 12,
    no_shared: bool = False,
    max_slots_per_idle_shared_gpu: int = 1,
) -> int:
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
        "--max-shared-util",
        str(max_shared_util),
        "--max-jobs-per-idle-gpu",
        str(max_jobs_per_idle_gpu),
        "--max-slots",
        str(max_slots),
        "--max-slots-per-idle-shared-gpu",
        str(max_slots_per_idle_shared_gpu),
    ]
    if no_shared:
        cmd.append("--no-shared")
    proc_env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=proc_env)
    return int(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-8a Verification Gate Orchestrator.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--stages", nargs="+", default=["8a1", "8a2", "8a3", "8a4"])
    parser.add_argument("--tag", default="wave8_v2")
    parser.add_argument("--epochs-main", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--job-vram-mb", type=int, default=12288)
    parser.add_argument("--safety-reserve-mb", type=int, default=14336)
    parser.add_argument("--max-shared-util", type=int, default=20)
    parser.add_argument("--max-slots", type=int, default=12)
    parser.add_argument("--max-slots-per-idle-shared-gpu", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--worker", choices=["ks_reval", "d5_fast", "d5_res_fast"], default=None)
    args = parser.parse_args()

    if args.worker == "ks_reval":
        return _run_ks_reval(args.device)
    if args.worker == "d5_fast":
        return _run_d5_fast(args.device)
    if args.worker == "d5_res_fast":
        return _run_d5_res_fast(args.device, tag=args.tag)

    py = _q(args.python)
    tag = str(args.tag)
    gate_logs = REPO_ROOT / f"outputs/{tag}_gate_logs"
    gate_logs.mkdir(parents=True, exist_ok=True)
    main_out_rel = f"outputs/{tag}_gate_main"
    ep0_out_rel = f"outputs/{tag}_ep0_ablation"
    stages = set(args.stages)

    # Stage 8a-1 + 8a-2 datagen can run cleanly via gpu_scheduler
    if "8a1" in stages:
        print("=== Wave-8a Stage 8a-1 (KS re-eval) + Exclusive D5 Latency ===", flush=True)
        jobs_8a1_reval = [
            {
                "name": "wave8_8a1_ks_reval",
                "cmd": f"{py} {_q(Path(__file__).resolve())} --worker ks_reval --device cuda",
            }
        ]
        rc = _dispatch_gpu_jobs(
            args.python,
            jobs_8a1_reval,
            gate_logs / "jobs_8a1_reval.json",
            gate_logs / "8a1",
            job_vram_mb=10240,
            max_shared_util=20,
            max_jobs_per_idle_gpu=1,
            max_slots=1,
        )
        if rc != 0:
            return rc

        jobs_8a1_d5 = [
            {
                "name": "wave8_8a1_d5_fast",
                "cmd": f"{py} {_q(Path(__file__).resolve())} --worker d5_fast --device cuda",
            }
        ]
        rc = _dispatch_gpu_jobs(
            args.python,
            jobs_8a1_d5,
            gate_logs / "jobs_8a1_d5.json",
            gate_logs / "8a1",
            job_vram_mb=10240,
            max_shared_util=20,
            max_jobs_per_idle_gpu=1,
            max_slots=1,
            no_shared=True,
        )
        if rc == 2:
            print("[WARN] No exclusive idle GPU available for D5; retrying with shared util <= 10%.", flush=True)
            rc = _dispatch_gpu_jobs(
                args.python,
                jobs_8a1_d5,
                gate_logs / "jobs_8a1_d5.json",
                gate_logs / "8a1",
                job_vram_mb=10240,
                max_shared_util=10,
                max_jobs_per_idle_gpu=1,
                max_slots=1,
            )
        if rc != 0:
            return rc

    if "d5_res" in stages:
        jobs_d5_res = [
            {
                "name": f"{tag}_d5_res_fast",
                "cmd": f"{py} {_q(Path(__file__).resolve())} --worker d5_res_fast --tag {_q(tag)} --device cuda",
            }
        ]
        rc = _dispatch_gpu_jobs(
            args.python,
            jobs_d5_res,
            gate_logs / "jobs_d5_res.json",
            gate_logs / "d5_res",
            job_vram_mb=10240,
            max_shared_util=10,
            max_jobs_per_idle_gpu=1,
            max_slots=1,
            no_shared=True,
        )
        if rc == 2:
            rc = _dispatch_gpu_jobs(
                args.python,
                jobs_d5_res,
                gate_logs / "jobs_d5_res.json",
                gate_logs / "d5_res",
                job_vram_mb=10240,
                max_shared_util=10,
                max_jobs_per_idle_gpu=1,
                max_slots=1,
            )
        if rc != 0:
            return rc

    if "8a2" in stages:
        print("=== Wave-8a Stage 8a-2 (ns2d_turb_switch Datagen + ref500 + P0) ===", flush=True)
        jobs_8a2 = [
            {
                "name": "wave8_8a2_turb_datagen",
                "cmd": (
                    f"{py} {_q(REPO_ROOT / 'scripts/generate_datasets.py')} "
                    f"--env ns2d_turb_switch --out-dir data/generated_v8 "
                    f"--total-trajs 400 --val-trajs 64 --test-trajs 64 "
                    f"--horizon 16 --num-sensors 16 --noise-std 0.03 --seed 42"
                ),
            }
        ]
        rc = _dispatch_gpu_jobs(
            args.python,
            jobs_8a2,
            gate_logs / "jobs_8a2_datagen.json",
            gate_logs / "8a2",
            job_vram_mb=8192,
            max_shared_util=20,
            max_jobs_per_idle_gpu=1,
            max_slots=1,
        )
        if rc != 0:
            return rc

        p0_proc = subprocess.run(
            [
                args.python,
                str(REPO_ROOT / "scripts/run_p0_replay_audit.py"),
                "--datasets",
                "data/generated_v8/ns2d_turb_switch_dataset.pt",
                "--run-ref500",
                "--out-dir",
                "outputs/wave8_p0_turb",
            ],
            cwd=REPO_ROOT,
        )
        if p0_proc.returncode != 0:
            return int(p0_proc.returncode)

        p0_json = json.loads((REPO_ROOT / "outputs/wave8_p0_turb/p0_replay_summary.json").read_text(encoding="utf-8"))
        ref500 = p0_json.get("ref500", {})
        for split_k, pairs in ref500.items():
            for dt_k, rec in pairs.items():
                if int(rec.get("num_nonfinite", 0)) > 0:
                    print(
                        f"[ERROR] ref500 non-finite in {split_k}/{dt_k}: {rec}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 3

    combined_jobs: List[Dict[str, str]] = []
    env_datasets = [
        ("ns2d_jets_switch", "data/generated_v7/ns2d_jets_switch_dataset.pt"),
        ("ns2d_turb_switch", "data/generated_v8/ns2d_turb_switch_dataset.pt"),
        ("ks1d_burnin", "data/generated_v7/ks1d_burnin_dataset.pt"),
    ]
    skipped_existing = 0
    if "ep0" in stages:
        for env_name, ds_rel in env_datasets:
            expected_ep0 = REPO_ROOT / ep0_out_rel / f"{env_name}__res_ph_cayley__seed42/summary.json"
            if args.skip_existing and expected_ep0.exists():
                skipped_existing += 1
                continue
            combined_jobs.append(
                {
                    "name": f"{tag}_ep0_{env_name}_res_ph_cayley_s42",
                    "cmd": (
                        f"{py} {_q(REPO_ROOT / 'scripts/run_experiment.py')} "
                        f"--dataset {_q(ds_rel)} --method res_ph_cayley "
                        f"--out-dir {_q(ep0_out_rel)} --epochs 0 --batch-size 32 --lr 1e-3 "
                        f"--dt 0.2 --precision bf16 --planner-cost decode --mpc-mode grad "
                        f"--plan-horizon 6 --seed 42"
                    ),
                }
            )

    run_cg_h20 = ("8a4" in stages) or ("8a4_h20" in stages)
    run_cg_h100 = ("8a4" in stages) or ("8a4_h100" in stages)
    cg_merge_targets: List[tuple[Path, List[Path]]] = []
    if run_cg_h20 or run_cg_h100:
        cg_cfgs: List[tuple[str, str, int, int, str, str]] = []
        if run_cg_h20:
            cg_cfgs.extend(
                [
                    ("ac_h20", "allen_cahn", 20, 16, "data/generated_v8/controlgym_ac_h20_n050.pt", f"outputs/{tag}_gate_cg_ac_h20"),
                    ("acsym_h20", "allen_cahn_sym", 20, 16, "data/generated_v8/controlgym_acsym_h20_n050.pt", f"outputs/{tag}_gate_cg_acsym_h20"),
                    ("burgers_h20", "burgers", 20, 16, "data/generated_v8/controlgym_burgers_h20_n050.pt", f"outputs/{tag}_gate_cg_burgers_h20"),
                ]
            )
        if run_cg_h100:
            cg_cfgs.extend(
                [
                    ("ac_h100", "allen_cahn", 100, 16, "data/generated_v8/controlgym_ac_h100_n050.pt", f"outputs/{tag}_gate_cg_ac_h100"),
                    ("acsym_h100", "allen_cahn_sym", 100, 16, "data/generated_v8/controlgym_acsym_h100_n050.pt", f"outputs/{tag}_gate_cg_acsym_h100"),
                ]
            )
        methods_8a4 = "res_ph_cayley res_ph_cayley_do res_free_lowrank res_ph_no_history res_gru_rssm fno_mpc"
        for ctag, cg_env, h_val, hp_val, cache_rel, out_rel in cg_cfgs:
            if len(args.seeds) > 1:
                per_seed_dirs: List[Path] = []
                for s_idx, seed in enumerate(args.seeds):
                    seed_out_rel = f"{out_rel}_s{int(seed)}"
                    per_seed_dirs.append(REPO_ROOT / seed_out_rel)
                    expected_cg = REPO_ROOT / seed_out_rel / "controlgym_v2_summary.json"
                    if args.skip_existing and expected_cg.exists():
                        skipped_existing += 1
                        continue
                    skip_cls_flag = " --skip-classical" if s_idx > 0 else ""
                    combined_jobs.append(
                        {
                            "name": f"{tag}_8a4_{ctag}_s{int(seed)}",
                            "cmd": (
                                f"{py} {_q(REPO_ROOT / 'scripts/run_controlgym_v2_benchmark.py')} "
                                f"--env {cg_env} --cache-path {_q(cache_rel)} --out-dir {_q(seed_out_rel)} "
                                f"--epochs 60 --batch-size 24 --horizon {h_val} --plan-horizon {hp_val} "
                                f"--noise-std 0.5 --sensor-mode full --planner-cost decode --mpc-mode grad "
                                f"--seeds {int(seed)}{skip_cls_flag} --methods {methods_8a4}"
                            ),
                        }
                    )
                cg_merge_targets.append((REPO_ROOT / out_rel, per_seed_dirs))
            else:
                expected_cg = REPO_ROOT / out_rel / "controlgym_v2_summary.json"
                if args.skip_existing and expected_cg.exists():
                    skipped_existing += 1
                    continue
                seed_arg = int(args.seeds[0])
                combined_jobs.append(
                    {
                        "name": f"{tag}_8a4_{ctag}",
                        "cmd": (
                            f"{py} {_q(REPO_ROOT / 'scripts/run_controlgym_v2_benchmark.py')} "
                            f"--env {cg_env} --cache-path {_q(cache_rel)} --out-dir {_q(out_rel)} "
                            f"--epochs 60 --batch-size 24 --horizon {h_val} --plan-horizon {hp_val} "
                            f"--noise-std 0.5 --sensor-mode full --planner-cost decode --mpc-mode grad "
                            f"--seeds {seed_arg} --methods {methods_8a4}"
                        ),
                    }
                )

    if "8a3" in stages:
        methods_8a3 = [
            "res_ph_cayley",
            "res_ph_cayley_do",
            "res_free_lowrank",
            "res_free_lowrank_do",
            "res_ph_no_history",
            "res_gru_rssm",
        ]
        for seed in args.seeds:
            for env_name, ds_rel in env_datasets:
                for method in methods_8a3:
                    expected_8a3 = REPO_ROOT / main_out_rel / f"{env_name}__{method}__seed{int(seed)}/summary.json"
                    if args.skip_existing and expected_8a3.exists():
                        skipped_existing += 1
                        continue
                    combined_jobs.append(
                        {
                            "name": f"{tag}_8a3_{env_name}_{method}_s{int(seed)}",
                            "cmd": (
                                f"{py} {_q(REPO_ROOT / 'scripts/run_experiment.py')} "
                                f"--dataset {_q(ds_rel)} --method {method} "
                                f"--out-dir {_q(main_out_rel)} --epochs {int(args.epochs_main)} --batch-size 32 --lr 1e-3 "
                                f"--dt 0.2 --precision bf16 --planner-cost decode --mpc-mode grad "
                                f"--plan-horizon 6 --seed {int(seed)}"
                            ),
                        }
                    )

    stage_label = "+".join(sorted(stages))
    if combined_jobs:
        print(
            f"=== {tag} Parallel Queue ({len(combined_jobs)} GPU jobs queued, {skipped_existing} skipped existing: {stage_label}) ===",
            flush=True,
        )
        t0 = time.monotonic()
        rc = _dispatch_gpu_jobs(
            args.python,
            combined_jobs,
            gate_logs / f"jobs_{tag}_{'_'.join(sorted(stages))}.json",
            gate_logs / "8a3_8a4",
            job_vram_mb=int(args.job_vram_mb),
            safety_reserve_mb=int(args.safety_reserve_mb),
            max_shared_util=int(args.max_shared_util),
            max_jobs_per_idle_gpu=2,
            max_slots=int(args.max_slots),
            max_slots_per_idle_shared_gpu=int(args.max_slots_per_idle_shared_gpu),
        )
        print(f"{tag} parallel queue finished in {time.monotonic() - t0:.1f}s (rc={rc})", flush=True)
        if rc != 0:
            return rc
    elif skipped_existing > 0:
        print(
            f"=== {tag} Parallel Queue: 0 jobs needed ({skipped_existing} already complete: {stage_label}) ===",
            flush=True,
        )

    for merged_dir, split_dirs in cg_merge_targets:
        _merge_controlgym_split_seeds(merged_dir, split_dirs)

    if "ep0" in stages:
        ep0_proc = subprocess.run(
            [args.python, str(REPO_ROOT / "scripts/summarize_results.py"), ep0_out_rel],
            cwd=REPO_ROOT,
        )
        if ep0_proc.returncode != 0:
            return int(ep0_proc.returncode)

    if "8a3" in stages:
        sum_proc = subprocess.run(
            [
                args.python,
                str(REPO_ROOT / "scripts/summarize_results.py"),
                main_out_rel,
            ],
            cwd=REPO_ROOT,
        )
        if sum_proc.returncode != 0:
            return int(sum_proc.returncode)

    print(f"=== {tag.upper()} VERIFICATION GATE COMPLETED CLEANLY ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
