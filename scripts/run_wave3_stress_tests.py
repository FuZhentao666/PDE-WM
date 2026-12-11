#!/usr/bin/env python3
"""Wave-3 stress tests:
Part A: 500-step (dt=0.2) and stiff dt in [0.2, 0.5, 1.0, 2.0, 4.0] (100-step) rollouts.
Part B: Zero-shot 64x64 -> 128x128 NS2D super-resolution control and stability transfer.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.models.fno_baseline import ActionFNO
from pde_wm.models.route_a_act_jepa import ActPDEJEPA
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.planners.latent_mpc import audit_action_gradients
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything, spectral_log_error
from scripts.run_experiment import build_method, evaluate_closed_loop_control


def _safe_float(val: float | torch.Tensor) -> float | None:
    v = float(val.item() if isinstance(val, torch.Tensor) else val)
    return v if math.isfinite(v) else None


def _safe_mean(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return float(statistics.mean(clean)) if clean else None


def _safe_std(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    return float(statistics.pstdev(clean)) if len(clean) == 1 else float(statistics.stdev(clean))


def _load_checkpoint(ckpt_path: Path, device: torch.device, dt_override: float | None = None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    summary = ckpt.get("summary", {})
    method = summary.get("method")
    if method is None:
        # Parse from <env>__<method>__seed<seed>
        parts = ckpt_path.parent.name.split("__")
        method = parts[1]
    dt_val = float(dt_override if dt_override is not None else summary.get("dt", 0.2))
    model = build_method(method, meta, device, dt=dt_val)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, meta, summary, method, dt_val


@torch.no_grad()
def _eval_open_loop_rollout(env, model, method: str, init_states: torch.Tensor, steps: int, dt_val: float) -> Dict[str, Any]:
    b = init_states.shape[0]
    device = init_states.device
    zero_a = torch.zeros(b, steps, env.action_dim, device=device)

    u_true = [init_states]
    u = init_states.clone()
    for k in range(steps):
        u = env.step(u, zero_a[:, k])
        u_true.append(u)
    u_true_seq = torch.stack(u_true[1:], dim=1)

    if isinstance(model, ActionFNO):
        pred_seq = model.rollout_field(init_states, zero_a)
        pred_flat = pred_seq.reshape(b, steps, -1)
        true_flat = u_true_seq.reshape(b, steps, -1)
        finite_mask = torch.isfinite(pred_flat)
        blown = (~finite_mask) | (pred_flat.abs() > 100.0)
        blowup_rate = float(blown.any(dim=-1).any(dim=-1).float().mean().item())
        max_abs = _safe_float(pred_flat.abs().amax()) if finite_mask.all() else None
        spec_err = _safe_float(spectral_log_error(pred_seq[:, -1], u_true_seq[:, -1])) if torch.isfinite(pred_seq[:, -1]).all() else None
        rel_l2 = _safe_float(((pred_flat - true_flat).norm(dim=-1) / true_flat.norm(dim=-1).clamp(min=1e-6)).mean()) if finite_mask.all() else None
        return {
            "steps": steps,
            "dt": dt_val,
            "blowup_rate": blowup_rate,
            "max_abs": max_abs,
            "max_hamiltonian": None,
            "final_hamiltonian": None,
            "mean_step_h_ratio": None,
            "rel_l2": rel_l2,
            "spectral_log_err": spec_err,
        }

    if isinstance(model, PortHamiltonianPDEWorldModel):
        z0 = model.encode_privileged(init_states)
        z = z0
        zs = []
        hs = [model.hamiltonian(z0)]
        blown_any = torch.zeros(b, dtype=torch.bool, device=device)
        for k in range(steps):
            z, _ = model.dynamics.forward_step(z, zero_a[:, k], dt=dt_val)
            # Clamp inside diagnostic check only? No, let exact trajectory run and flag blowup cleanly
            step_blown = (~torch.isfinite(z)).any(dim=-1) | (z.abs().amax(dim=-1) > 100.0)
            blown_any = blown_any | step_blown
            zs.append(z)
            hs.append(model.hamiltonian(z))
            if blown_any.all() and not torch.isfinite(z).all():
                # Fill remainder with nan to avoid pointless compute after total NaN blowup
                for _ in range(k + 1, steps):
                    zs.append(z)
                    hs.append(model.hamiltonian(z))
                break

        z_roll = torch.stack(zs, dim=1)
        h_seq = torch.stack(hs, dim=1)  # [B, steps+1]
        blowup_rate = float(blown_any.float().mean().item())
        z_finite = torch.isfinite(z_roll).all()
        h_finite = torch.isfinite(h_seq).all()
        max_h = _safe_float(h_seq.amax()) if h_finite else None
        fin_h = _safe_float(h_seq[:, -1].mean()) if torch.isfinite(h_seq[:, -1]).all() else None
        h_ratio = _safe_float((h_seq[:, 1:] / h_seq[:, :-1].clamp(min=1e-6)).mean()) if h_finite else None
        max_abs = _safe_float(z_roll.abs().amax()) if z_finite else None

        spec_err = None
        rel_l2 = None
        if z_finite and (max_abs is not None and max_abs < 1e4):
            u_dec = model.decode(z_roll.reshape(b * steps, -1)).view_as(u_true_seq)
            if torch.isfinite(u_dec).all():
                spec_err = _safe_float(spectral_log_error(u_dec[:, -1], u_true_seq[:, -1]))
                rel_l2 = _safe_float(
                    ((u_dec - u_true_seq).reshape(b, steps, -1).norm(dim=-1)
                     / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)).mean()
                )

        return {
            "steps": steps,
            "dt": dt_val,
            "blowup_rate": blowup_rate,
            "max_abs": max_abs,
            "max_hamiltonian": max_h,
            "final_hamiltonian": fin_h,
            "mean_step_h_ratio": h_ratio,
            "rel_l2": rel_l2,
            "spectral_log_err": spec_err,
        }

    raise TypeError(f"Unsupported model type for open-loop stress test: {type(model)}")


@torch.no_grad()
def _eval_superres_128_rollout(env_128, model, init_states: torch.Tensor, steps: int, num_sensors: int, noise_std: float) -> Dict[str, Any]:
    b = init_states.shape[0]
    device = init_states.device
    zero_a = torch.zeros(b, steps, env_128.action_dim, device=device)

    u_true = [init_states]
    u = init_states.clone()
    for k in range(steps):
        u = env_128.step(u, zero_a[:, k])
        u_true.append(u)
    u_true_seq = torch.stack(u_true[1:], dim=1)

    if isinstance(model, ActionFNO):
        pred_seq = model.rollout_field(init_states, zero_a)
        pred_flat = pred_seq.reshape(b, steps, -1)
        true_flat = u_true_seq.reshape(b, steps, -1)
        rel_l2 = _safe_float(((pred_flat - true_flat).norm(dim=-1) / true_flat.norm(dim=-1).clamp(min=1e-6)).mean())
        spec_err = _safe_float(spectral_log_error(pred_seq[:, -1], u_true_seq[:, -1])) if torch.isfinite(pred_seq[:, -1]).all() else None
        blowup = float((~torch.isfinite(pred_flat) | (pred_flat.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        return {"long_rel_l2": rel_l2, "spectral_log_err": spec_err, "blowup_rate": blowup}

    if isinstance(model, PortHamiltonianPDEWorldModel):
        y_all, m_all = [], []
        for k in range(steps + 1):
            st = init_states if k == 0 else u_true_seq[:, k - 1]
            yk, mk = env_128.observe_sparse(st, num_sensors=num_sensors, noise_std=noise_std)
            y_all.append(yk)
            m_all.append(mk)
        y_seq = torch.stack(y_all, dim=1)
        m_seq = torch.stack(m_all, dim=1)
        z_seq, _ = model.filter_sparse_sequence(y_seq, m_seq, zero_a)
        z_roll = z_seq[:, 1:]

        z_true = model.encode_privileged(u_true_seq.reshape(b * steps, *u_true_seq.shape[2:])).view(b, steps, -1)
        lat_rel = _safe_float(((z_roll - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean())

        # Decoder produces 64x64; upsample cleanly to 128x128 for spectral fidelity comparison
        u_dec_low = model.decode(z_roll.reshape(b * steps, -1))
        u_dec_128 = F.interpolate(u_dec_low, size=u_true_seq.shape[-2:], mode="bilinear", align_corners=False).view_as(u_true_seq)
        rel_l2 = _safe_float(((u_dec_128 - u_true_seq).reshape(b, steps, -1).norm(dim=-1) / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)).mean())
        spec_err = _safe_float(spectral_log_error(u_dec_128[:, -1], u_true_seq[:, -1])) if torch.isfinite(u_dec_128[:, -1]).all() else None
        h_max = _safe_float(model.hamiltonian(z_roll).amax())
        blowup = float((~torch.isfinite(z_roll) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        return {
            "long_latent_rel_l2": lat_rel,
            "long_rel_l2_upsampled": rel_l2,
            "spectral_log_err": spec_err,
            "max_hamiltonian": h_max,
            "blowup_rate": blowup,
        }

    z0, _, _ = model.encode(init_states)
    z_roll = model.rollout_latent(z0, zero_a)
    z_true, _, _ = model.encode(u_true_seq.reshape(b * steps, *u_true_seq.shape[2:]))
    z_true = z_true.view(b, steps, -1)
    lat_rel = _safe_float(((z_roll - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean())
    blowup = float((~torch.isfinite(z_roll) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
    return {"long_latent_rel_l2": lat_rel, "blowup_rate": blowup}


def run_part_a_stiff_tests(args, device: torch.device) -> Dict[str, Any]:
    methods = ["ph_wm_cayley", "ph_dreamer_rk4", "unconstrained_rssm", "fno_mpc"]
    stiff_dts = [0.2, 0.5, 1.0] if args.smoke else [0.2, 0.5, 1.0, 2.0, 4.0]
    horizon_500 = 60 if args.smoke else 500
    horizon_stiff = 25 if args.smoke else 100

    records: List[Dict[str, Any]] = []
    for env_name in args.envs:
        ds_path = args.data_dir / f"{env_name}_dataset.pt"
        if not ds_path.exists():
            continue
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name == "ns2d_turb" else {}
        env = build_env(env_name, **env_kwargs).to(device)
        init_states = data["val_id"]["u"][: args.max_init, 0].to(device)

        for method in methods:
            for seed in args.seeds:
                ckpt_path = args.runs_dir / f"{env_name}__{method}__seed{seed}" / "checkpoint.pt"
                if not ckpt_path.exists():
                    continue
                model, _, _, _, trained_dt = _load_checkpoint(ckpt_path, device)
                # 1. Ultra-long rollout at nominal dt=0.2
                res_500 = _eval_open_loop_rollout(env, model, method, init_states, horizon_500, trained_dt)
                records.append({
                    "suite": "standard_ckpt",
                    "regime": f"long_{horizon_500}",
                    "env": env_name,
                    "method": method,
                    "seed": seed,
                    **res_500,
                })
                # 2. Stiff dt sweep (100 steps)
                dts_for_method = [trained_dt] if method == "fno_mpc" else stiff_dts
                for dt_val in dts_for_method:
                    res_stiff = _eval_open_loop_rollout(env, model, method, init_states, horizon_stiff, dt_val)
                    records.append({
                        "suite": "standard_ckpt",
                        "regime": f"stiff_{horizon_stiff}",
                        "env": env_name,
                        "method": method,
                        "seed": seed,
                        **res_stiff,
                    })

    # Optional stiff-trained checkpoints (e.g., trained natively at dt=2.0)
    if args.stiff_runs_dir is not None and args.stiff_runs_dir.exists():
        for ckpt_path in sorted(args.stiff_runs_dir.glob("*/checkpoint.pt")):
            model, meta, _, method, trained_dt = _load_checkpoint(ckpt_path, device)
            env_name = meta["env"]
            ds_path = args.data_dir / f"{env_name}_dataset.pt"
            if not ds_path.exists():
                continue
            data = torch.load(ds_path, map_location="cpu", weights_only=False)
            env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name == "ns2d_turb" else {}
            env = build_env(env_name, **env_kwargs).to(device)
            init_states = data["val_id"]["u"][: args.max_init, 0].to(device)
            for dt_val in ([2.0] if args.smoke else [2.0, 4.0]):
                res = _eval_open_loop_rollout(env, model, method, init_states, horizon_stiff, dt_val)
                records.append({
                    "suite": "stiff_trained_dt2",
                    "regime": f"stiff_{horizon_stiff}",
                    "env": env_name,
                    "method": method,
                    "seed": int(ckpt_path.parent.name.split("__seed")[-1]),
                    **res,
                })

    # Aggregate
    grouped: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in records:
        key = (r["suite"], r["regime"], r["env"], r["method"], r["dt"])
        grouped.setdefault(key, []).append(r)

    aggregated: List[Dict[str, Any]] = []
    for (suite, regime, env_name, method, dt_val), items in sorted(grouped.items()):
        aggregated.append({
            "suite": suite,
            "regime": regime,
            "env": env_name,
            "method": method,
            "dt": dt_val,
            "n_seeds": len(items),
            "blowup_rate_mean": _safe_mean([x["blowup_rate"] for x in items]),
            "max_hamiltonian_mean": _safe_mean([x["max_hamiltonian"] for x in items]),
            "final_hamiltonian_mean": _safe_mean([x["final_hamiltonian"] for x in items]),
            "spec_err_mean": _safe_mean([x["spectral_log_err"] for x in items]),
            "rel_l2_mean": _safe_mean([x["rel_l2"] for x in items]),
        })

    out = {"records": records, "aggregated": aggregated}
    (args.out_dir / "stiff_dt_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# Wave-3 Stiff-Step & Ultra-Long Open-Loop Rollout Summary",
        "",
        "| Suite | Regime | Env | Method | dt | Seeds | Blowup Rate | Max H(z) | Final H(z) | Spec Log Err |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregated:
        bu = f"{row['blowup_rate_mean']:.3f}" if row["blowup_rate_mean"] is not None else "N/A"
        mh = f"{row['max_hamiltonian_mean']:.2f}" if row["max_hamiltonian_mean"] is not None else "INF/N/A"
        fh = f"{row['final_hamiltonian_mean']:.2f}" if row["final_hamiltonian_mean"] is not None else "INF/N/A"
        se = f"{row['spec_err_mean']:.3f}" if row["spec_err_mean"] is not None else "INF/N/A"
        lines.append(
            f"| {row['suite']} | {row['regime']} | {row['env']} | {row['method']} | "
            f"{row['dt']:.2f} | {row['n_seeds']} | {bu} | {mh} | {fh} | {se} |"
        )
    (args.out_dir / "stiff_dt_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_part_b_superres_128(args, device: torch.device) -> Dict[str, Any]:
    if "ns2d_turb" not in args.envs:
        return {"records": [], "aggregated": []}

    ds_path = args.data_dir / "ns2d_turb_dataset.pt"
    if not ds_path.exists():
        return {"records": [], "aggregated": []}

    train_u = torch.load(ds_path, map_location="cpu", weights_only=False)["train_100"]["u"][:64]
    env_128 = build_env("ns2d_turb", resolution=128).to(device)

    seed_everything(12345)
    n_ep = min(4 if args.smoke else args.max_init, 8)
    u0_128 = env_128.sample_initial_state(n_ep, device=device)
    horizon_eval = 8 if args.smoke else 16

    # Deterministic trajectory for zero-shot goal and action-gradient audit
    with torch.no_grad():
        u_cur = u0_128.clone()
        for _ in range(horizon_eval):
            u_cur = env_128.step(u_cur, torch.zeros(n_ep, env_128.action_dim, device=device))
        target_goal_128 = u_cur.clone()
        audit_u_128 = u0_128[: min(8, n_ep)].clone()
        audit_a_128 = (torch.rand(audit_u_128.shape[0], env_128.action_dim, device=device) * 2.0 - 1.0) * 0.6

    all_methods = [
        "act_jepa",
        "lewm_pde",
        "pdejepa_act",
        "ph_wm_cayley",
        "ph_dreamer_rk4",
        "unconstrained_rssm",
        "platent_reactive",
        "fno_mpc",
    ]
    records: List[Dict[str, Any]] = []
    for method in all_methods:
        for seed in args.seeds:
            ckpt_path = args.runs_dir / f"ns2d_turb__{method}__seed{seed}" / "checkpoint.pt"
            if not ckpt_path.exists():
                continue
            model, meta, _, _, _ = _load_checkpoint(ckpt_path, device)
            n_sensors = int(meta["num_sensors"])
            noise_std = float(meta["noise_std"])
            h = 8 if args.smoke else int(meta["horizon"])

            energy_limit = None
            if method == "ph_wm_cayley" and isinstance(model, PortHamiltonianPDEWorldModel):
                with torch.no_grad():
                    z_samp = model.encode_privileged(train_u.reshape(-1, *train_u.shape[2:]).to(device))
                    energy_limit = float(1.25 * torch.quantile(model.hamiltonian(z_samp).float(), 0.99).item())

            id_ctrl = evaluate_closed_loop_control(
                env_128, model, method, u0_128, h, n_sensors, noise_std, objective="stabilize", energy_limit=energy_limit
            )
            zs_energy = evaluate_closed_loop_control(
                env_128, model, method, u0_128, h, n_sensors, noise_std, objective="target_energy", energy_limit=energy_limit
            )
            drop50 = evaluate_closed_loop_control(
                env_128, model, method, u0_128, h, n_sensors, noise_std, objective="stabilize", sensor_dropout_prob=0.5, energy_limit=energy_limit
            )

            def _model_step_cost(s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
                if isinstance(model, ActPDEJEPA):
                    z, _, _ = model.encode(s)
                    zn = model.predictor.forward_step(z, a)
                    return model.predict_observables(zn)[:, 0] + 0.01 * a.square().mean(dim=-1)
                if isinstance(model, PortHamiltonianPDEWorldModel):
                    z = model.encode_privileged(s)
                    zn, _ = model.dynamics.forward_step(z, a)
                    return model.predict_observables(zn)[:, 0] + 0.01 * a.square().mean(dim=-1)
                un = model.step_field(s, a)
                return env_128.compute_functionals(un)[:, 0] + 0.01 * a.square().mean(dim=-1)

            grad_audit = audit_action_gradients(env_128, audit_u_128, audit_a_128, _model_step_cost, horizon=1, objective="stabilize")
            long_roll = _eval_superres_128_rollout(
                env_128, model, u0_128[: min(4, n_ep)], steps=(20 if args.smoke else 100), num_sensors=n_sensors, noise_std=noise_std
            )

            records.append({
                "method": method,
                "seed": seed,
                "resolution": 128,
                "id_gain_pct": _safe_float(id_ctrl["paired_gain_pct"]),
                "zs_energy_gain_pct": _safe_float(zs_energy["paired_gain_pct"]),
                "drop50_gain_pct": _safe_float(drop50["paired_gain_pct"]),
                "grad_cosine": _safe_float(grad_audit["per_state_cosine"]),
                "long_blowup_rate": _safe_float(long_roll["blowup_rate"]),
                "long_spec_log_err": _safe_float(long_roll.get("spectral_log_err")) if long_roll.get("spectral_log_err") is not None else None,
                "long_latent_rel_l2": _safe_float(long_roll.get("long_latent_rel_l2")) if long_roll.get("long_latent_rel_l2") is not None else None,
            })

    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_method.setdefault(r["method"], []).append(r)

    aggregated = []
    for method, items in sorted(by_method.items()):
        aggregated.append({
            "method": method,
            "n_seeds": len(items),
            "id_gain_mean": _safe_mean([x["id_gain_pct"] for x in items]),
            "id_gain_std": _safe_std([x["id_gain_pct"] for x in items]),
            "zs_energy_gain_mean": _safe_mean([x["zs_energy_gain_pct"] for x in items]),
            "drop50_gain_mean": _safe_mean([x["drop50_gain_pct"] for x in items]),
            "grad_cosine_mean": _safe_mean([x["grad_cosine"] for x in items]),
            "long_blowup_mean": _safe_mean([x["long_blowup_rate"] for x in items]),
            "long_spec_err_mean": _safe_mean([x["long_spec_log_err"] for x in items]),
        })

    out = {"records": records, "aggregated": aggregated}
    (args.out_dir / "superres_128_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# Wave-3 Zero-Shot NS2D Resolution Transfer (64x64 -> 128x128)",
        "",
        "| Method | Seeds | ID Gain % | ZS Energy % | Drop 50% | Grad Cos | 100-Step Blowup | Spec Log Err |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregated:
        id_s = f"{row['id_gain_mean']:.2f}+/-{row['id_gain_std']:.2f}" if row["id_gain_mean"] is not None else "N/A"
        zs_s = f"{row['zs_energy_gain_mean']:.2f}" if row["zs_energy_gain_mean"] is not None else "N/A"
        dp_s = f"{row['drop50_gain_mean']:.2f}" if row["drop50_gain_mean"] is not None else "N/A"
        gc_s = f"{row['grad_cosine_mean']:.3f}" if row["grad_cosine_mean"] is not None else "N/A"
        bu_s = f"{row['long_blowup_mean']:.3f}" if row["long_blowup_mean"] is not None else "N/A"
        se_s = f"{row['long_spec_err_mean']:.3f}" if row["long_spec_err_mean"] is not None else "N/A"
        lines.append(f"| {row['method']} | {row['n_seeds']} | {id_s} | {zs_s} | {dp_s} | {gc_s} | {bu_s} | {se_s} |")
    (args.out_dir / "superres_128_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-3 Stiff-dt, 500-step, and 64->128 Super-Res Stress Tests")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/wave3_main"))
    parser.add_argument("--stiff-runs-dir", type=Path, default=Path("outputs/wave3_stiff_train"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated_v2"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave3_stress"))
    parser.add_argument("--envs", nargs="+", default=["burgers1d", "ks1d", "ns2d_turb"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-init", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)

    print(f"[STRESS] Running Part A (stiff dt + 500-step) on device={device} ...")
    part_a = run_part_a_stiff_tests(args, device)
    print(f"[STRESS] Part A completed: {len(part_a['records'])} records -> {args.out_dir / 'stiff_dt_summary.md'}")

    print(f"[STRESS] Running Part B (64->128 zero-shot NS2D transfer) on device={device} ...")
    part_b = run_part_b_superres_128(args, device)
    print(f"[STRESS] Part B completed: {len(part_b['records'])} records -> {args.out_dir / 'superres_128_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
