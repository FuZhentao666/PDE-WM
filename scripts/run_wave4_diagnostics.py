#!/usr/bin/env python3
"""Unified Wave-4 Post-Training Diagnostics (6 Critical Reviewer Audits).

1. Analytic Feedback-Proof Baselines (zero_action, best_constant_action, proportional_modal_feedback) on test_id / test_ood.
2. Unified Physical-Space 500-Step Rollout across ALL Route B / RSSM / FNO / Route A checkpoints.
3. Frozen-Vector-Field Cayley vs RK4 Stiffness Scaling (s in {1,4,8,16}, dt in [0.05..2.0], T=4.0).
4. Same-Checkpoint Barrier Toggle (ON vs OFF) on normal (1.0x) and high-energy OOD (1.8x) states.
5. Synchronized batch=1 p50 / p95 Latency-vs-Control-Gain Curves across MPC budgets + reactive policy.
6. Corrected 64x64 -> 128x128 NS2D Super-Resolution Zero-Shot Transfer (with CFL auto-scaling).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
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
from pde_wm.planners.latent_mpc import GradientHybridLatentMPC
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything, spectral_log_error
from scripts.run_experiment import build_method, evaluate_closed_loop_control


def _safe_float(v: float | torch.Tensor) -> float | None:
    x = float(v.item() if isinstance(v, torch.Tensor) else v)
    return x if math.isfinite(x) else None


def _safe_mean(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return float(statistics.mean(clean)) if clean else None


def _safe_std(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    return float(statistics.pstdev(clean)) if len(clean) == 1 else float(statistics.stdev(clean))


def _load_ckpt(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    meta = ckpt["meta"]
    summary = ckpt.get("summary", {})
    method = summary.get("method") or ckpt_path.parent.name.split("__")[1]
    dt_val = float(summary.get("dt", 0.2))
    filter_v2 = "obs_pred_head.0.weight" in sd
    route_b_v3 = int(summary.get("route_b_version", 1)) >= 3
    rank = 8
    if "dynamics.op_net.5.weight" in sd:
        probe = build_method(
            method, meta, torch.device("cpu"), dt=dt_val, rank=8, filter_v2=filter_v2, route_b_v3=route_b_v3
        )
        d = int(getattr(probe, "latent_dim", 64))
        adim = int(meta["action_dim"])
        out_dim = int(sd["dynamics.op_net.5.weight"].shape[0])
        if out_dim > d * adim + d and (out_dim - d * adim - d) % (3 * d) == 0:
            rank = (out_dim - d * adim - d) // (3 * d)
    model = build_method(method, meta, device, dt=dt_val, rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, meta, summary, method, dt_val


# -----------------------------------------------------------------------------
# Diagnostic 1: Analytic Feedback-Proof Baselines
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_analytic_feedback_proof(data_dir: Path, device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for env_name in ("burgers1d", "ks1d", "ns2d_phase", "ns2d_jets"):
        ds_path = data_dir / f"{env_name}_dataset.pt"
        if not ds_path.exists():
            continue
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name in ("ns2d_turb", "ns2d_phase", "ns2d_jets") else {}
        env = build_env(env_name, **env_kwargs).to(device)
        horizon = int(meta["horizon"])

        val_sp = data["val_id"]
        test_id = data["test_id"] if "test_id" in data else data["val_id"]
        test_ood = data["test_ood"] if "test_ood" in data else data["val_ood"]
        n_eval = 8 if smoke else min(64, int(test_id["u"].shape[0]))
        n_val = min(16, int(val_sp["u"].shape[0]))

        def _eval_const(u0: torch.Tensor, fp: torch.Tensor | None, a_const: torch.Tensor, param_ovr=None) -> float:
            b = u0.shape[0]
            a_b = a_const.view(1, env.action_dim).expand(b, env.action_dim)
            a_0 = torch.zeros_like(a_b)
            u_unc, u_ctl = u0.clone(), u0.clone()
            j_unc, j_ctl = torch.zeros(b, device=device), torch.zeros(b, device=device)
            for _ in range(horizon):
                u_unc = env.step(u_unc, a_0, param_override=param_ovr, forcing_params=fp)
                u_ctl = env.step(u_ctl, a_b, param_override=param_ovr, forcing_params=fp)
                j_unc = j_unc + env.compute_step_cost(u_unc, a_0, objective="stabilize")
                j_ctl = j_ctl + env.compute_step_cost(u_ctl, a_b, objective="stabilize")
            return float(((j_unc - j_ctl) / j_unc.clamp(min=1e-6) * 100.0).mean().item())

        # Fit best constant action on val_id only
        val_u0 = val_sp["u"][:n_val, 0].to(device)
        val_fp = val_sp["forcing_params"][:n_val].to(device) if val_sp.get("forcing_params") is not None else None
        cand_actions = [torch.zeros(env.action_dim, device=device)]
        rng = torch.Generator(device=device).manual_seed(99)
        for _ in range(16 if smoke else 64):
            cand_actions.append((torch.rand(env.action_dim, device=device, generator=rng) * 2.0 - 1.0) * 1.2)
        for j in range(env.action_dim):
            for sign in (-1.0, 1.0):
                v = torch.zeros(env.action_dim, device=device)
                v[j] = sign * 1.0
                cand_actions.append(v)

        best_a = cand_actions[0]
        best_val_gain = -1e9
        for ca in cand_actions:
            g_val = _eval_const(val_u0, val_fp, ca)
            if g_val > best_val_gain:
                best_val_gain = g_val
                best_a = ca

        # Analytic proportional modal feedback controller
        def _modal_action(u_cur: torch.Tensor) -> torch.Tensor:
            b = u_cur.shape[0]
            if env_name in ("burgers1d", "ks1d"):
                # Project state u onto actuator_basis [A, N] and apply negative damping
                basis = env.actuator_basis.to(u_cur.device)  # [A, N]
                b_norm = basis.square().sum(dim=-1).clamp(min=1e-6)
                proj = torch.einsum("bn,an->ba", u_cur.reshape(b, -1), basis) / b_norm.unsqueeze(0)
                return (-0.8 * proj).clamp(-1.2, 1.2)
            # ns2d_phase: project vorticity onto quadrature ctrl_curls [A, H, W]
            curls = env.ctrl_curls.to(u_cur.device)  # [A, H, W]
            c_norm = curls.square().sum(dim=(-2, -1)).clamp(min=1e-6)
            proj = torch.einsum("bhw,ahw->ba", u_cur.squeeze(1), curls) / c_norm.unsqueeze(0)
            return (-2.5 * proj).clamp(-1.5, 1.5)

        def _eval_feedback(u0: torch.Tensor, fp: torch.Tensor | None, param_ovr=None) -> float:
            b = u0.shape[0]
            a_0 = torch.zeros(b, env.action_dim, device=device)
            u_unc, u_ctl = u0.clone(), u0.clone()
            j_unc, j_ctl = torch.zeros(b, device=device), torch.zeros(b, device=device)
            for _ in range(horizon):
                act = _modal_action(u_ctl)
                u_unc = env.step(u_unc, a_0, param_override=param_ovr, forcing_params=fp)
                u_ctl = env.step(u_ctl, act, param_override=param_ovr, forcing_params=fp)
                j_unc = j_unc + env.compute_step_cost(u_unc, a_0, objective="stabilize")
                j_ctl = j_ctl + env.compute_step_cost(u_ctl, act, objective="stabilize")
            return float(((j_unc - j_ctl) / j_unc.clamp(min=1e-6) * 100.0).mean().item())

        id_u0 = test_id["u"][:n_eval, 0].to(device)
        id_fp = test_id["forcing_params"][:n_eval].to(device) if test_id.get("forcing_params") is not None else None
        ood_u0 = test_ood["u"][:n_eval, 0].to(device)
        ood_fp = test_ood["forcing_params"][:n_eval].to(device) if test_ood.get("forcing_params") is not None else None

        out[env_name] = {
            "num_eval_trajs": int(n_eval),
            "best_const_action_val": [float(v) for v in best_a.detach().cpu().tolist()],
            "id": {
                "zero_action_pct": 0.0,
                "best_constant_action_pct": _eval_const(id_u0, id_fp, best_a),
                "proportional_modal_feedback_pct": _eval_feedback(id_u0, id_fp),
            },
            "ood": {
                "zero_action_pct": 0.0,
                "best_constant_action_pct": _eval_const(ood_u0, ood_fp, best_a, param_ovr=float(meta["ood_param"])),
                "proportional_modal_feedback_pct": _eval_feedback(ood_u0, ood_fp, param_ovr=float(meta["ood_param"])),
            },
        }
    return out


# -----------------------------------------------------------------------------
# Diagnostic 2: Unified Physical-Space 500-Step Rollout
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_500step_rollout_audit(
    runs_dir: Path, data_dir: Path, seeds: List[int], device: torch.device, smoke: bool = False
) -> List[Dict[str, Any]]:
    steps = 100 if smoke else 500
    rows: List[Dict[str, Any]] = []
    for env_name in ("burgers1d", "ks1d", "ns2d_phase", "ns2d_jets"):
        ds_path = data_dir / f"{env_name}_dataset.pt"
        if not ds_path.exists():
            continue
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        test_id = data["test_id"] if "test_id" in data else data["val_id"]
        n_traj = 2 if smoke else min(8, int(test_id["u"].shape[0]))
        u0 = test_id["u"][:n_traj, 0].to(device)
        fp = test_id["forcing_params"][:n_traj].to(device) if test_id.get("forcing_params") is not None else None

        env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name in ("ns2d_turb", "ns2d_phase", "ns2d_jets") else {}
        env = build_env(env_name, **env_kwargs).to(device)
        zero_a = torch.zeros(n_traj, steps, env.action_dim, device=device)

        u_true = [u0]
        cur = u0.clone()
        for k in range(steps):
            cur = env.step(cur, zero_a[:, k], forcing_params=fp)
            u_true.append(cur)
        u_true_seq = torch.stack(u_true[1:], dim=1)
        true_flat = u_true_seq.reshape(n_traj, steps, -1)
        true_norm = true_flat.norm(dim=-1).clamp(min=1e-6)

        ckpts = sorted(runs_dir.glob(f"{env_name}__*/checkpoint.pt"))
        by_method: Dict[str, List[Dict[str, Any]]] = {}
        for cp in ckpts:
            model, _, _, method, dt_val = _load_ckpt(cp, device)
            if isinstance(model, PortHamiltonianPDEWorldModel):
                z0 = model.encode_privileged(u0)
                z = z0
                zs, hs = [], [model.hamiltonian(z0)]
                blown = torch.zeros(n_traj, dtype=torch.bool, device=device)
                for k in range(steps):
                    z, _ = model.dynamics.forward_step(z, zero_a[:, k], dt=dt_val)
                    blown = blown | (~torch.isfinite(z)).any(dim=-1) | (z.abs().amax(dim=-1) > 100.0)
                    zs.append(z)
                    hs.append(model.hamiltonian(z))
                z_roll = torch.stack(zs, dim=1)
                h_seq = torch.stack(hs, dim=1)
                fin = torch.isfinite(z_roll).all()
                u_dec = model.decode(z_roll.reshape(n_traj * steps, -1)).view_as(u_true_seq) if fin else None
                rec = {
                    "blowup_rate": float(blown.float().mean().item()),
                    "physical_rel_l2": _safe_float(((u_dec.reshape(n_traj, steps, -1) - true_flat).norm(dim=-1) / true_norm).mean()) if (u_dec is not None and torch.isfinite(u_dec).all()) else None,
                    "spectral_log_err": _safe_float(spectral_log_error(u_dec[:, -1], u_true_seq[:, -1])) if (u_dec is not None and torch.isfinite(u_dec[:, -1]).all()) else None,
                    "max_hamiltonian": _safe_float(h_seq.amax()) if torch.isfinite(h_seq).all() else None,
                    "mean_step_h_ratio": _safe_float((h_seq[:, 1:] / h_seq[:, :-1].clamp(min=1e-6)).mean()) if torch.isfinite(h_seq).all() else None,
                }
            elif isinstance(model, ActionFNO):
                u_pred = model.rollout_field(u0, zero_a)
                pf = u_pred.reshape(n_traj, steps, -1)
                fin = torch.isfinite(pf).all()
                blown = ((~torch.isfinite(pf)) | (pf.abs() > 100.0)).any(dim=-1).any(dim=-1)
                rec = {
                    "blowup_rate": float(blown.float().mean().item()),
                    "physical_rel_l2": _safe_float(((pf - true_flat).norm(dim=-1) / true_norm).mean()) if fin else None,
                    "spectral_log_err": _safe_float(spectral_log_error(u_pred[:, -1], u_true_seq[:, -1])) if torch.isfinite(u_pred[:, -1]).all() else None,
                    "max_hamiltonian": None,
                    "mean_step_h_ratio": None,
                }
            else:
                z0, _, _ = model.encode(u0)
                z_roll = model.rollout_latent(z0, zero_a)
                z_true, _, _ = model.encode(u_true_seq.reshape(n_traj * steps, *u_true_seq.shape[2:]))
                z_true = z_true.view(n_traj, steps, -1)
                blown = ((~torch.isfinite(z_roll)) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1)
                rec = {
                    "blowup_rate": float(blown.float().mean().item()),
                    "physical_rel_l2": None,
                    "latent_rel_l2": _safe_float(((z_roll - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean()) if torch.isfinite(z_roll).all() else None,
                    "spectral_log_err": None,
                    "max_hamiltonian": None,
                    "mean_step_h_ratio": None,
                }
            by_method.setdefault(method, []).append(rec)

        for method, recs in sorted(by_method.items()):
            rows.append(
                {
                    "env": env_name,
                    "method": method,
                    "steps": steps,
                    "seeds": len(recs),
                    "blowup_rate_mean": _safe_mean([r["blowup_rate"] for r in recs]),
                    "physical_rel_l2_mean": _safe_mean([r.get("physical_rel_l2") for r in recs]),
                    "latent_rel_l2_mean": _safe_mean([r.get("latent_rel_l2") for r in recs]),
                    "spectral_log_err_mean": _safe_mean([r.get("spectral_log_err") for r in recs]),
                    "max_hamiltonian_mean": _safe_mean([r.get("max_hamiltonian") for r in recs]),
                }
            )
    return rows


# -----------------------------------------------------------------------------
# Diagnostic 3: Frozen-Vector-Field Cayley vs RK4 Stiffness Scaling (T = 4.0)
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_frozen_stiffness_scaling(
    runs_dir: Path, data_dir: Path, device: torch.device, smoke: bool = False
) -> List[Dict[str, Any]]:
    stiffness_list = [1.0, 8.0] if smoke else [1.0, 4.0, 8.0, 16.0]
    dt_list = [0.2, 1.0, 2.0] if smoke else [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    T_horizon = 4.0
    rows: List[Dict[str, Any]] = []

    for env_name in ("ks1d", "ns2d_phase", "ns2d_jets"):
        ds_path = data_dir / f"{env_name}_dataset.pt"
        ckpts = sorted(runs_dir.glob(f"{env_name}__ph_wm_cayley__seed*/checkpoint.pt"))
        if not ds_path.exists() or not ckpts:
            continue
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        test_id = data["test_id"] if "test_id" in data else data["val_id"]
        u0 = test_id["u"][: (2 if smoke else 8), 0].to(device)
        model_cayley, meta, _, _, _ = _load_ckpt(ckpts[0], device)
        model_rk4 = copy.deepcopy(model_cayley)
        model_rk4.dynamics.integrator = "rk4"

        z0 = model_cayley.encode_privileged(u0)
        b = z0.shape[0]
        adim = int(meta["action_dim"])

        for s in stiffness_list:
            for dt_val in dt_list:
                n_steps = max(1, int(round(T_horizon / dt_val)))
                zero_a = torch.zeros(b, adim, device=device)
                for integ_name, mod in (("cayley_frozen", model_cayley), ("rk4_frozen", model_rk4)):
                    z = z0.clone()
                    h_list = [mod.hamiltonian(z)]
                    blown = torch.zeros(b, dtype=torch.bool, device=device)
                    for _ in range(n_steps):
                        # Integrating scaled vector field s * F(z, 0) with step dt == F(z, 0) with dt_eff = s * dt
                        z, _ = mod.dynamics.forward_step(z, zero_a, dt=float(s * dt_val))
                        blown = blown | (~torch.isfinite(z)).any(dim=-1) | (z.abs().amax(dim=-1) > 100.0)
                        h_list.append(mod.hamiltonian(z))
                    h_seq = torch.stack(h_list, dim=1)
                    rows.append(
                        {
                            "env": env_name,
                            "integrator": integ_name,
                            "stiffness_s": float(s),
                            "dt": float(dt_val),
                            "effective_dt": float(s * dt_val),
                            "steps": int(n_steps),
                            "blowup_rate": float(blown.float().mean().item()),
                            "max_hamiltonian": _safe_float(h_seq.amax()) if torch.isfinite(h_seq).all() else None,
                            "final_hamiltonian": _safe_float(h_seq[:, -1].mean()) if torch.isfinite(h_seq[:, -1]).all() else None,
                        }
                    )
    return rows


# -----------------------------------------------------------------------------
# Diagnostic 4: Same-Checkpoint Barrier Toggle (ON/OFF) + 1.8x High-Energy OOD
# -----------------------------------------------------------------------------
def run_same_ckpt_barrier_toggle(
    runs_dir: Path, data_dir: Path, device: torch.device, smoke: bool = False
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for env_name in ("burgers1d", "ks1d", "ns2d_phase", "ns2d_jets"):
        ds_path = data_dir / f"{env_name}_dataset.pt"
        ckpts = sorted(runs_dir.glob(f"{env_name}__ph_wm_cayley__seed*/checkpoint.pt"))
        if not ds_path.exists() or not ckpts:
            continue
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name in ("ns2d_turb", "ns2d_phase", "ns2d_jets") else {}
        env = build_env(env_name, **env_kwargs).to(device)
        test_id = data["test_id"] if "test_id" in data else data["val_id"]
        n_traj = 4 if smoke else min(16, int(test_id["u"].shape[0]))
        u0_base = test_id["u"][:n_traj, 0].to(device)
        fp = test_id["forcing_params"][:n_traj].to(device) if test_id.get("forcing_params") is not None else None
        eval_noise = test_id.get("eval_noise")
        horizon = int(meta["horizon"])
        num_sensors = int(meta["num_sensors"])
        noise_std = float(meta["noise_std"])

        def _noise_at(step_i: int):
            if eval_noise is None or eval_noise.shape[0] < n_traj:
                return None
            if eval_noise.ndim == 3 and step_i < eval_noise.shape[1]:
                return eval_noise[:n_traj, step_i].to(device)
            if eval_noise.ndim == 2:
                return eval_noise[:n_traj].to(device)
            return None

        e_safe = 0.85 * float(env.compute_functionals(u0_base * 1.8)[:, 0].mean().item())

        for cp in (ckpts[:1] if smoke else ckpts):
            model, _, _, method, _ = _load_ckpt(cp, device)
            with torch.no_grad():
                u_samp = data["train_100"]["u"][:64].reshape(-1, *data["train_100"]["u"].shape[2:]).to(device)
                e_samp = env.compute_functionals(u_samp)[:, 0]
                h_samp = model.hamiltonian(model.encode_privileged(u_samp))
                safe_mask = e_samp <= e_safe
                h_pool = h_samp[safe_mask] if bool(safe_mask.any().item()) else h_samp
                h_safe_train = float(torch.quantile(h_pool.float(), 0.90).item())
                h_18_med = float(torch.median(model.hamiltonian(model.encode_privileged(u0_base * 1.8)).float()).item())
                h_safe = min(h_safe_train, 1.05 * h_18_med)

            for scale in (1.0, 1.8):
                u0_scaled = u0_base * scale
                zero_a = torch.zeros(n_traj, env.action_dim, device=device)
                with torch.no_grad():
                    u_unc = u0_scaled.clone()
                    j_unc = torch.zeros(n_traj, device=device)
                    for _ in range(horizon):
                        u_unc = env.step(u_unc, zero_a, forcing_params=fp)
                        j_unc = j_unc + env.compute_step_cost(u_unc, zero_a, objective="stabilize")
                init_e = env.compute_functionals(u0_scaled)[:, 0]

                for barrier_on in (True, False):
                    mpc = GradientHybridLatentMPC(
                        action_dim=env.action_dim,
                        horizon=min(8, horizon),
                        cem_samples=64,
                        cem_iters=3,
                        cem_elites=12,
                        grad_steps=5,
                        grad_lr=0.06,
                        action_bound=1.2,
                        energy_limit=(h_safe if barrier_on else None),
                        energy_penalty=5.0,
                    )
                    cem_rng = torch.Generator(device=device).manual_seed(int(scale * 1000))
                    u_ctrl = u0_scaled.clone()
                    j_ctrl = torch.zeros(n_traj, device=device)
                    barrier_rates = []
                    e_steps = []
                    y0, m0 = env.observe_sparse(
                        u_ctrl, num_sensors=num_sensors, noise_std=noise_std, noise_override=_noise_at(0)
                    )
                    with torch.no_grad():
                        mu_b, logvar_b = model.belief_filter.init_belief(y0, m0)
                    prev_act = zero_a
                    for step_idx in range(horizon):
                        if step_idx > 0:
                            yk, mk = env.observe_sparse(
                                u_ctrl,
                                num_sensors=num_sensors,
                                noise_std=noise_std,
                                noise_override=_noise_at(step_idx),
                            )
                            with torch.no_grad():
                                mu_prior, _ = model.dynamics.forward_step(mu_b, prev_act)
                                y_pri = (
                                    model.obs_pred_head(mu_prior)
                                    if getattr(model, "obs_pred_head", None) is not None
                                    else None
                                )
                                mu_b, logvar_b = model.belief_filter.assimilate_step(
                                    mu_prior, logvar_b, prev_act, yk, mk, y_prior_hat=y_pri
                                )
                        act, _ = mpc.plan_step(
                            mu_b,
                            rollout_fn=model.rollout_latent,
                            readout_fn=model.predict_observables,
                            objective="stabilize",
                            rng=cem_rng,
                        )
                        barrier_rates.append(float(getattr(mpc, "last_barrier_trigger_rate", 0.0)))
                        prev_act = act
                        with torch.no_grad():
                            u_ctrl = env.step(u_ctrl, act, forcing_params=fp)
                            j_ctrl = j_ctrl + env.compute_step_cost(u_ctrl, act, objective="stabilize")
                            e_steps.append(env.compute_functionals(u_ctrl)[:, 0])

                    e_mat = torch.stack(e_steps, dim=1)
                    final_e = e_mat[:, -1]
                    diverged = (
                        (~torch.isfinite(u_ctrl.reshape(n_traj, -1)).all(dim=-1))
                        | (~torch.isfinite(j_ctrl))
                        | (final_e > 100.0 * init_e.clamp(min=1.0))
                    )
                    per_traj_gain = (j_unc - j_ctrl) / j_unc.clamp(min=1e-6) * 100.0
                    rows.append(
                        {
                            "env": env_name,
                            "checkpoint": cp.parent.name,
                            "energy_scale": scale,
                            "barrier_enabled": barrier_on,
                            "energy_limit": h_safe,
                            "e_safe": e_safe,
                            "paired_gain_pct": float(per_traj_gain.mean().item()),
                            "j_controlled": float(j_ctrl.mean().item()),
                            "barrier_trigger_rate": float(sum(barrier_rates) / max(1, len(barrier_rates))),
                            "physical_energy_violation_rate": float((e_mat > e_safe).float().mean().item()),
                            "final_physical_violation_rate": float((final_e > e_safe).float().mean().item()),
                            "failure_rate": float(diverged.float().mean().item()),
                        }
                    )
    return rows


# -----------------------------------------------------------------------------
# Diagnostic 5: Synchronized Batch=1 Latency-vs-Gain Pareto Curve
# -----------------------------------------------------------------------------
def run_latency_cost_pareto(
    runs_dir: Path, data_dir: Path, device: torch.device, smoke: bool = False
) -> List[Dict[str, Any]]:
    budgets = [
        ("fast", 16, 1, 2),
        ("standard", 48, 2, 4),
    ]
    if not smoke:
        budgets.append(("heavy", 96, 3, 8))

    rows: List[Dict[str, Any]] = []
    for env_name in ("ks1d", "ns2d_phase", "ns2d_jets"):
        ds_path = data_dir / f"{env_name}_dataset.pt"
        if not ds_path.exists():
            continue
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name in ("ns2d_turb", "ns2d_phase", "ns2d_jets") else {}
        env = build_env(env_name, **env_kwargs).to(device)
        test_id = data["test_id"] if "test_id" in data else data["val_id"]
        n_traj = 4 if smoke else 16
        u0 = test_id["u"][:n_traj, 0].to(device)
        fp = test_id["forcing_params"][:n_traj].to(device) if test_id.get("forcing_params") is not None else None
        horizon = int(meta["horizon"])
        n_sens = int(meta["num_sensors"])
        n_std = float(meta["noise_std"])

        for method in ("act_jepa", "ph_wm_cayley", "fno_mpc", "fno_hist_mpc"):
            ckpts = sorted(runs_dir.glob(f"{env_name}__{method}__seed*/checkpoint.pt"))
            if not ckpts:
                continue
            model, _, _, _, _ = _load_ckpt(ckpts[0], device)
            is_a = isinstance(model, ActPDEJEPA)
            is_b = isinstance(model, PortHamiltonianPDEWorldModel)
            use_hist_fno = isinstance(model, ActionFNO) and getattr(model, "history_len", 1) == 2
            fno_cost_fn = lambda traj: (
                env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1])
            ).mean(dim=-1)

            for b_name, cem_s, cem_i, grad_s in budgets:
                mpc = GradientHybridLatentMPC(
                    action_dim=env.action_dim,
                    horizon=6,
                    cem_samples=cem_s,
                    cem_iters=cem_i,
                    cem_elites=min(8, max(2, cem_s // 4)),
                    grad_steps=grad_s,
                    grad_lr=0.06,
                    action_bound=1.2,
                )
                # Synchronized batch=1 timing
                s1 = u0[:1]
                if is_b:
                    y0, m0 = env.observe_sparse(s1, num_sensors=n_sens, noise_std=n_std)
                    with torch.no_grad():
                        z1, _ = model.belief_filter.init_belief(y0, m0)
                elif is_a:
                    with torch.no_grad():
                        z1, _, _ = model.encode(s1)

                a_zero_1 = torch.zeros(1, env.action_dim, device=device, dtype=s1.dtype)

                def _wrap_fno_rollout(u_prev_ref: torch.Tensor, a_prev_ref: torch.Tensor):
                    def _roll(s: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
                        if u_prev_ref.shape[0] != s.shape[0]:
                            rep = s.shape[0] // u_prev_ref.shape[0]
                            up = u_prev_ref.unsqueeze(1).expand(-1, rep, *u_prev_ref.shape[1:]).reshape(-1, *u_prev_ref.shape[1:])
                            ap = a_prev_ref.unsqueeze(1).expand(-1, rep, *a_prev_ref.shape[1:]).reshape(-1, *a_prev_ref.shape[1:])
                            return model.rollout_field(s, a_seq, u_prev=up, a_prev=ap)
                        return model.rollout_field(s, a_seq, u_prev=u_prev_ref, a_prev=a_prev_ref)

                    return _roll

                latencies = []
                roll_fno_1 = _wrap_fno_rollout(s1, a_zero_1) if use_hist_fno else (model.rollout_field if not (is_a or is_b) else None)
                for it in range(13):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    if is_a or is_b:
                        mpc.plan_step(z1, rollout_fn=model.rollout_latent, readout_fn=model.predict_observables, objective="stabilize")
                    else:
                        mpc.plan_step(s1, rollout_fn=roll_fno_1, field_cost_fn=fno_cost_fn, objective="stabilize")
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ms = (time.perf_counter() - t0) * 1000.0
                    if it >= 3:
                        latencies.append(ms)
                lat_t = torch.tensor(latencies, dtype=torch.float64)

                # Closed-loop gain under exact budget
                u_unc, u_ctl = u0.clone(), u0.clone()
                j_unc, j_ctl = torch.zeros(n_traj, device=device), torch.zeros(n_traj, device=device)
                zero_a = torch.zeros(n_traj, env.action_dim, device=device)
                with torch.no_grad():
                    for _ in range(horizon):
                        u_unc = env.step(u_unc, zero_a, forcing_params=fp)
                        j_unc = j_unc + env.compute_step_cost(u_unc, zero_a, objective="stabilize")

                if is_b:
                    y0, m0 = env.observe_sparse(u_ctl, num_sensors=n_sens, noise_std=n_std)
                    with torch.no_grad():
                        mu_b, logvar_b = model.belief_filter.init_belief(y0, m0)
                prev_a = zero_a
                u_prev_ctl = u_ctl.clone()
                a_prev_ctl = zero_a.clone()
                rng_b = torch.Generator(device=device).manual_seed(77)
                for step_idx in range(horizon):
                    if is_a:
                        with torch.no_grad():
                            z0, _, _ = model.encode(u_ctl)
                        act, _ = mpc.plan_step(z0, rollout_fn=model.rollout_latent, readout_fn=model.predict_observables, objective="stabilize", rng=rng_b)
                    elif is_b:
                        if step_idx > 0:
                            yk, mk = env.observe_sparse(u_ctl, num_sensors=n_sens, noise_std=n_std)
                            with torch.no_grad():
                                mp, _ = model.dynamics.forward_step(mu_b, prev_a)
                                y_pri = (
                                    model.obs_pred_head(mp)
                                    if getattr(model, "obs_pred_head", None) is not None
                                    else None
                                )
                                mu_b, logvar_b = model.belief_filter.assimilate_step(
                                    mp, logvar_b, prev_a, yk, mk, y_prior_hat=y_pri
                                )
                        act, _ = mpc.plan_step(mu_b, rollout_fn=model.rollout_latent, readout_fn=model.predict_observables, objective="stabilize", rng=rng_b)
                        prev_a = act
                    else:
                        r_fn = _wrap_fno_rollout(u_prev_ctl, a_prev_ctl) if use_hist_fno else model.rollout_field
                        act, _ = mpc.plan_step(u_ctl, rollout_fn=r_fn, field_cost_fn=fno_cost_fn, objective="stabilize", rng=rng_b)
                        u_prev_ctl = u_ctl.detach().clone()
                        a_prev_ctl = act.detach().clone()
                    with torch.no_grad():
                        u_ctl = env.step(u_ctl, act, forcing_params=fp)
                        j_ctl = j_ctl + env.compute_step_cost(u_ctl, act, objective="stabilize")

                gain_pct = float(((j_unc - j_ctl) / j_unc.clamp(min=1e-6) * 100.0).mean().item())
                rows.append(
                    {
                        "env": env_name,
                        "method": method,
                        "budget": b_name,
                        "p50_ms": float(torch.quantile(lat_t, 0.50).item()),
                        "p95_ms": float(torch.quantile(lat_t, 0.95).item()),
                        "paired_gain_pct": gain_pct,
                    }
                )
    return rows


# -----------------------------------------------------------------------------
# Diagnostic 6: Corrected 64x64 -> 128x128 NS2D Super-Res Zero-Shot Transfer
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_superres_128(runs_dir: Path, device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    env_key = "ns2d_jets"
    ckpts_any = sorted(runs_dir.glob("ns2d_jets__*/checkpoint.pt"))
    if not ckpts_any:
        env_key = "ns2d_phase"
        ckpts_any = sorted(runs_dir.glob("ns2d_phase__*/checkpoint.pt"))
    if not ckpts_any:
        env_key = "ns2d_turb"
        ckpts_any = sorted(runs_dir.glob("ns2d_turb__*/checkpoint.pt"))
    if not ckpts_any:
        return {}

    env_128 = build_env(env_key, resolution=128).to(device)
    n_traj = 4 if smoke else 16
    roll_steps = 20 if smoke else 100
    u0_128 = env_128.sample_initial_state(n_traj, device)
    fp_128 = env_128.sample_forcing_params(n_traj, device) if hasattr(env_128, "sample_forcing_params") else None

    # Verify CFL-scaled 128x128 true solver trajectory is 100% finite
    zero_a = torch.zeros(n_traj, roll_steps, env_128.action_dim, device=device)
    cur = u0_128.clone()
    u_true = [u0_128]
    for k in range(roll_steps):
        cur = env_128.step(cur, zero_a[:, k], forcing_params=fp_128)
        u_true.append(cur)
    u_true_seq = torch.stack(u_true[1:], dim=1)
    ref_blowup = float((~torch.isfinite(u_true_seq)).any(dim=1).any(dim=-1).any(dim=-1).any(dim=-1).float().mean().item())

    rows: List[Dict[str, Any]] = []
    for method in ("act_jepa", "ph_wm_cayley", "ph_dreamer_rk4", "unconstrained_rssm", "fno_mpc", "fno_hist_mpc"):
        ckpts = sorted(runs_dir.glob(f"{env_key}__{method}__seed*/checkpoint.pt"))
        if not ckpts:
            continue
        model, meta, _, _, _ = _load_ckpt(ckpts[0], device)
        energy_limit = None
        if isinstance(model, PortHamiltonianPDEWorldModel):
            # Evaluate 100-step passive sparse-assimilated rollout at 128x128
            y_all, m_all = [], []
            for k in range(roll_steps + 1):
                st = u0_128 if k == 0 else u_true_seq[:, k - 1]
                yk, mk = env_128.observe_sparse(st, num_sensors=int(meta["num_sensors"]), noise_std=float(meta["noise_std"]))
                y_all.append(yk)
                m_all.append(mk)
            z_seq, _ = model.filter_sparse_sequence(torch.stack(y_all, dim=1), torch.stack(m_all, dim=1), zero_a)
            z_roll = z_seq[:, 1:]
            u_dec_low = model.decode(z_roll.reshape(n_traj * roll_steps, -1))
            u_dec_128 = F.interpolate(u_dec_low, size=(128, 128), mode="bilinear", align_corners=False).view_as(u_true_seq)
            rel_l2 = _safe_float(((u_dec_128 - u_true_seq).reshape(n_traj, roll_steps, -1).norm(dim=-1) / u_true_seq.reshape(n_traj, roll_steps, -1).norm(dim=-1).clamp(min=1e-6)).mean())
            spec_err = _safe_float(spectral_log_error(u_dec_128[:, -1], u_true_seq[:, -1]))
            blowup = float((~torch.isfinite(z_roll) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        elif isinstance(model, ActionFNO):
            u_pred = model.rollout_field(u0_128, zero_a)
            pf = u_pred.reshape(n_traj, roll_steps, -1)
            tf = u_true_seq.reshape(n_traj, roll_steps, -1)
            rel_l2 = _safe_float(((pf - tf).norm(dim=-1) / tf.norm(dim=-1).clamp(min=1e-6)).mean())
            spec_err = _safe_float(spectral_log_error(u_pred[:, -1], u_true_seq[:, -1]))
            blowup = float((~torch.isfinite(pf) | (pf.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        else:
            z0, _, _ = model.encode(u0_128)
            z_roll = model.rollout_latent(z0, zero_a)
            z_true, _, _ = model.encode(u_true_seq.reshape(n_traj * roll_steps, 1, 128, 128))
            z_true = z_true.view(n_traj, roll_steps, -1)
            rel_l2 = _safe_float(((z_roll - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean())
            spec_err = None
            blowup = float((~torch.isfinite(z_roll) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())

        with torch.enable_grad():
            ctrl_res = evaluate_closed_loop_control(
                env_128,
                model,
                method,
                u0_128,
                horizon=min(16, int(meta["horizon"])),
                num_sensors=int(meta["num_sensors"]),
                noise_std=float(meta["noise_std"]),
                objective="stabilize",
                energy_limit=energy_limit,
                forcing_params=fp_128,
                cem_seed=555,
            )
        rows.append(
            {
                "method": method,
                "rollout_steps": roll_steps,
                "rel_or_lat_l2": rel_l2,
                "spec_log_err": spec_err,
                "rollout_blowup_rate": blowup,
                "ctrl_128_gain_pct": ctrl_res["paired_gain_pct"],
                "ctrl_128_failure_rate": ctrl_res["failure_rate"],
            }
        )
    return {"env": env_key, "ref_solver_128_blowup_rate": ref_blowup, "results": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-4 Unified Post-Training Diagnostics.")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/wave4_main"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated_v4"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave4_diagnostics"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seeds[0])
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d1 = run_analytic_feedback_proof(args.data_dir, device, smoke=args.smoke)
    d2 = run_500step_rollout_audit(args.runs_dir, args.data_dir, args.seeds, device, smoke=args.smoke)
    d3 = run_frozen_stiffness_scaling(args.runs_dir, args.data_dir, device, smoke=args.smoke)
    d4 = run_same_ckpt_barrier_toggle(args.runs_dir, args.data_dir, device, smoke=args.smoke)
    d5 = run_latency_cost_pareto(args.runs_dir, args.data_dir, device, smoke=args.smoke)
    d6 = run_superres_128(args.runs_dir, device, smoke=args.smoke)

    report = {
        "analytic_feedback_proof": d1,
        "rollout_500step": d2,
        "frozen_stiffness_scaling": d3,
        "same_ckpt_barrier_toggle": d4,
        "latency_cost_pareto": d5,
        "superres_128": d6,
    }
    json_path = args.out_dir / "wave4_diagnostics.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Wave-4 Post-Training Diagnostic Suite",
        "",
        "## 1. Analytic Feedback-Proof Baselines",
        "```json",
        json.dumps(d1, indent=2),
        "```",
        "",
        "## 2. Unified Physical-Space Long Rollout",
        "```json",
        json.dumps(d2, indent=2),
        "```",
        "",
        "## 3. Frozen-Vector-Field Cayley vs RK4 Stiffness Scaling",
        f"Total configs evaluated: {len(d3)}",
        "",
        "## 4. Same-Checkpoint Barrier Toggle (1.0x vs 1.8x High-Energy)",
        "```json",
        json.dumps(d4, indent=2),
        "```",
        "",
        "## 5. Synchronized Batch=1 Latency vs Gain Pareto",
        "```json",
        json.dumps(d5, indent=2),
        "```",
        "",
        "## 6. Corrected 64x64 -> 128x128 NS2D Super-Resolution Transfer",
        "```json",
        json.dumps(d6, indent=2),
        "```",
    ]
    md_path = args.out_dir / "wave4_diagnostics.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DIAGNOSTICS COMPLETE] Saved -> {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
