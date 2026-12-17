#!/usr/bin/env python3
"""Unified training & strict multi-axis evaluation script for Route A, Route B, and baselines.

Supported methods:
  Route A family : act_jepa, lewm_pde, pdejepa_act
  Route B family : ph_wm_cayley, ph_dreamer_rk4, unconstrained_rssm, platent_reactive
  Neural Operator: fno_mpc
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pde_wm.envs.external_wrappers import create_sparse_sensor_mask, load_pdebench_2d_trajectories
from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.models.fno_baseline import ActionFNO
from pde_wm.models.route_a_act_jepa import ActPDEJEPA
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.planners.latent_mpc import GradientHybridLatentMPC, audit_action_gradients
from pde_wm.utils.runtime import (
    JSONLLogger,
    apply_cuda_memory_cap,
    autocast_context,
    resolve_device,
    seed_everything,
    spectral_log_error,
)


def build_method(
    method: str,
    meta: dict,
    device: torch.device,
    dt: float = 0.2,
    rank: int = 8,
    filter_v2: bool = True,
    route_b_v3: bool = True,
    latent_dim: int | None = None,
    gal_kj: int | None = None,
    gal_kr: int | None = None,
):
    sdim = int(meta["spatial_dim"])
    sshape = tuple(meta["spatial_shape"])
    adim = int(meta["action_dim"])
    qdim = int(meta["observable_dim"])
    ch = int(meta["channels"])
    obs_dim = int(meta["num_sensors"]) * ch

    if method == "act_jepa":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=True, use_idm=True, sens_mode="tangent"
        ).to(device)
    if method == "act_jepa_endpoints_only":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=True, use_idm=True, sens_mode="endpoints_only"
        ).to(device)
    if method == "act_jepa_no_sens":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=False, use_idm=True, sens_mode="none"
        ).to(device)
    if method == "act_jepa_no_idm":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=True, use_idm=False, sens_mode="tangent"
        ).to(device)
    if method == "act_jepa_no_bands":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=1, band_dim=128, use_sens=True, use_idm=True, sens_mode="tangent"
        ).to(device)
    if method == "lewm_pde":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=1, band_dim=128, use_sens=False, use_idm=False, sens_mode="none"
        ).to(device)
    if method == "pdejepa_act":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_geometry_proj=True, use_sens=False, use_idm=False, sens_mode="none"
        ).to(device)

    if method in ("ph_wm_cayley", "ph_wm_no_barrier"):
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", dt_default=dt, filter_mode="kalman", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)
    if method == "ph_wm_cayley_do":
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            integrator="cayley",
            dt_default=dt,
            filter_mode="kalman",
            rank=rank,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            dynamics_structure="ph",
            grad_isolation=True,
            use_disturbance_port=True,
            disturbance_dim=8,
            delta_max=2.0,
        ).to(device)
    if method == "ph_wm_free_lowrank":
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            integrator="cayley",
            dt_default=dt,
            filter_mode="kalman",
            rank=rank,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            dynamics_structure="free_lowrank",
            grad_isolation=True,
            use_disturbance_port=False,
        ).to(device)
    if method == "ph_wm_free_lowrank_do":
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            integrator="cayley",
            dt_default=dt,
            filter_mode="kalman",
            rank=rank,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            dynamics_structure="free_lowrank",
            grad_isolation=True,
            use_disturbance_port=True,
            disturbance_dim=8,
            delta_max=2.0,
        ).to(device)
    if method == "ph_wm_cayley_no_iso":
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            integrator="cayley",
            dt_default=dt,
            filter_mode="kalman",
            rank=rank,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            dynamics_structure="ph",
            grad_isolation=False,
            use_disturbance_port=False,
        ).to(device)
    if method == "ph_wm_free_lowrank_no_iso":
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            integrator="cayley",
            dt_default=dt,
            filter_mode="kalman",
            rank=rank,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            dynamics_structure="free_lowrank",
            grad_isolation=False,
            use_disturbance_port=False,
        ).to(device)
    if method == "ph_wm_rk4_free_lowrank":
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            integrator="rk4",
            dt_default=dt,
            filter_mode="kalman",
            rank=rank,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            dynamics_structure="free_lowrank",
            grad_isolation=True,
            use_disturbance_port=False,
        ).to(device)
    if method == "ph_wm_no_fenv":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", m_env=0.0, dt_default=dt, filter_mode="kalman", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)
    if method == "ph_wm_fixed_gain":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", dt_default=dt, filter_mode="fixed_gain", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)
    if method in ("ph_wm_no_history", "ph_wm_no_kalman"):
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", dt_default=dt, use_kalman=False, filter_mode="no_history", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)
    if method == "ph_dreamer_rk4":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="rk4", dt_default=dt, filter_mode="kalman", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)
    if method == "unconstrained_rssm":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="unconstrained_gru", dt_default=dt, filter_mode="kalman", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)
    if method == "platent_reactive":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="unconstrained_gru", reactive_policy=True, dt_default=dt, filter_mode="kalman", rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3
        ).to(device)

    latent_res = int(latent_dim) if latent_dim is not None else (48 if sdim == 2 else 32)
    rank_res = 8

    def _build_res_ph(
        *,
        integrator: str = "cayley",
        filter_mode: str = "kalman",
        dynamics_structure: str = "ph",
        grad_isolation: bool = True,
        use_disturbance_port: bool = False,
        disturbance_dim: int = 0,
        delta_max: float | None = None,
        s_pos_saturate: bool | None = None,
        s_pos_placement: str | None = None,
        zero_residual: bool = False,
    ) -> PortHamiltonianPDEWorldModel:
        return PortHamiltonianPDEWorldModel(
            sdim,
            sshape,
            adim,
            obs_dim,
            qdim,
            ch,
            latent_dim=latent_res,
            integrator=integrator,
            dt_default=dt,
            use_kalman=(filter_mode not in {"no_history", "lmmse_alltime"}),
            filter_mode=filter_mode,
            rank=rank_res,
            filter_v2=True,
            route_b_v3=True,
            dynamics_structure=dynamics_structure,
            grad_isolation=grad_isolation,
            use_disturbance_port=use_disturbance_port,
            disturbance_dim=disturbance_dim,
            delta_max=delta_max,
            pod_anchored=True,
            track_cond=False,
            s_pos_saturate=s_pos_saturate,
            s_pos_placement=s_pos_placement,
            zero_residual=zero_residual,
            gal_kj=gal_kj,
            gal_kr=gal_kr,
        ).to(device)

    if method in ("res_ph_cayley", "res_ph_exp_sat"):
        return _build_res_ph(dynamics_structure="ph", s_pos_saturate=True, s_pos_placement="explicit")
    if method == "res_ph_cayley_do":
        return _build_res_ph(
            dynamics_structure="ph",
            use_disturbance_port=True,
            disturbance_dim=8,
            delta_max=2.0,
            s_pos_saturate=True,
            s_pos_placement="explicit",
        )
    if method == "res_free_lowrank":
        return _build_res_ph(dynamics_structure="free_lowrank", s_pos_saturate=False, s_pos_placement="implicit")
    if method == "res_free_lowrank_do":
        return _build_res_ph(
            dynamics_structure="free_lowrank",
            use_disturbance_port=True,
            disturbance_dim=8,
            delta_max=2.0,
            s_pos_saturate=False,
            s_pos_placement="implicit",
        )
    if method == "res_linear_exact":
        return _build_res_ph(
            integrator="linear_exact",
            dynamics_structure="ph",
            s_pos_saturate=False,
            s_pos_placement="implicit",
            zero_residual=True,
        )
    if method == "res_zero_exp_sat":
        return _build_res_ph(
            integrator="cayley",
            dynamics_structure="ph",
            s_pos_saturate=True,
            s_pos_placement="explicit",
            zero_residual=True,
        )
    if method == "res_zero_imp_nosat":
        return _build_res_ph(
            integrator="cayley",
            dynamics_structure="ph",
            s_pos_saturate=False,
            s_pos_placement="implicit",
            zero_residual=True,
        )
    if method == "res_free_exp_nosat":
        return _build_res_ph(dynamics_structure="free_lowrank", s_pos_saturate=False, s_pos_placement="explicit")
    if method == "res_free_exp_sat":
        return _build_res_ph(dynamics_structure="free_lowrank", s_pos_saturate=True, s_pos_placement="explicit")
    if method == "res_ph_exp_nosat":
        return _build_res_ph(dynamics_structure="ph", s_pos_saturate=False, s_pos_placement="explicit")
    if method == "res_free_imp_sat":
        return _build_res_ph(dynamics_structure="free_lowrank", s_pos_saturate=True, s_pos_placement="implicit")
    if method == "res_ph_imp_nosat":
        return _build_res_ph(dynamics_structure="ph", s_pos_saturate=False, s_pos_placement="implicit")
    if method == "res_ph_imp_sat":
        return _build_res_ph(dynamics_structure="ph", s_pos_saturate=True, s_pos_placement="implicit")
    if method == "res_ph_diag_r":
        return _build_res_ph(
            filter_mode="diag_r_kalman",
            dynamics_structure="ph",
            s_pos_saturate=True,
            s_pos_placement="explicit",
        )
    if method == "res_ph_fixed_gain":
        return _build_res_ph(
            filter_mode="fixed_gain_anchored",
            dynamics_structure="ph",
            s_pos_saturate=True,
            s_pos_placement="explicit",
        )
    if method == "res_ph_lmmse_alltime":
        return _build_res_ph(
            filter_mode="lmmse_alltime",
            dynamics_structure="ph",
            s_pos_saturate=True,
            s_pos_placement="explicit",
        )
    if method == "res_ph_no_iso":
        return _build_res_ph(dynamics_structure="ph", grad_isolation=False, s_pos_saturate=True, s_pos_placement="explicit")
    if method == "res_ph_no_history":
        return _build_res_ph(
            filter_mode="no_history",
            dynamics_structure="ph",
            s_pos_saturate=True,
            s_pos_placement="explicit",
        )
    if method == "res_gru_rssm":
        return _build_res_ph(
            integrator="unconstrained_gru",
            dynamics_structure="ph",
            s_pos_saturate=True,
            s_pos_placement="explicit",
        )

    if method == "fno_mpc":
        width = 64 if sdim == 1 else 32
        modes = 20 if sdim == 1 else 16
        return ActionFNO(sdim, adim, ch, width=width, modes=modes, n_layers=4, history_len=1).to(device)
    if method == "fno_hist_mpc":
        width = 64 if sdim == 1 else 32
        modes = 20 if sdim == 1 else 16
        return ActionFNO(sdim, adim, ch, width=width, modes=modes, n_layers=4, history_len=2).to(device)

    raise ValueError(f"Unknown method: {method}")


def _reconstruct_grid_from_sparse(
    u_ref: torch.Tensor,
    y_sparse: torch.Tensor,
    mask: torch.Tensor,
    sensor_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Interpolate full physical field from sparse noisy (and dropped) sensor probes."""
    b, c = u_ref.shape[0], u_ref.shape[1]
    device, dtype = u_ref.device, u_ref.dtype
    s_per_ch = max(1, y_sparse.shape[1] // c)
    vals = (y_sparse * mask).view(b, c, s_per_ch).float()
    m = mask.view(b, c, s_per_ch).float()

    if u_ref.ndim == 3:
        n = u_ref.shape[-1]
        if sensor_idx is not None:
            idx = sensor_idx.to(device=device, dtype=torch.long).reshape(-1)[:s_per_ch]
        else:
            idx = torch.linspace(0, n - 1, s_per_ch, device=device).long()
        xg = torch.arange(n, device=device, dtype=torch.float32).view(n, 1)
        xs = idx.float().view(1, s_per_ch)
        diff = ((xg - xs + 0.5 * n) % n) - 0.5 * n
        sigma = max(1.0, float(n) / float(s_per_ch))
        w = torch.exp(-0.5 * (diff / sigma).square())  # [N, S]
        num = vals @ w.T
        den = (m @ w.T).clamp(min=1e-6)
        return (num / den).to(dtype)

    h, w_dim = u_ref.shape[-2], u_ref.shape[-1]
    g = max(1, int(round(math.sqrt(s_per_ch))))
    if sensor_idx is not None and sensor_idx.ndim == 2 and sensor_idx.shape[-1] == 2:
        pts_s = sensor_idx.to(device=device, dtype=torch.float32)[:s_per_ch]
    else:
        iy = torch.linspace(0, h - 1, g, device=device).long()
        ix = torch.linspace(0, w_dim - 1, g, device=device).long()
        gy_s, gx_s = torch.meshgrid(iy.float(), ix.float(), indexing="ij")
        pts_s = torch.stack([gy_s.reshape(-1), gx_s.reshape(-1)], dim=-1)[:s_per_ch]  # [S, 2]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w_dim, device=device, dtype=torch.float32),
        indexing="ij",
    )
    pts_g = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # [H*W, 2]
    dy = ((pts_g[:, 0:1] - pts_s[:, 0:1].T + 0.5 * h) % h) - 0.5 * h
    dx = ((pts_g[:, 1:2] - pts_s[:, 1:2].T + 0.5 * w_dim) % w_dim) - 0.5 * w_dim
    sig_y = max(1.0, float(h) / float(g))
    sig_x = max(1.0, float(w_dim) / float(g))
    kern = torch.exp(-0.5 * ((dy / sig_y).square() + (dx / sig_x).square()))  # [H*W, S]
    num = (vals @ kern.T).view(b, c, h, w_dim)
    den = (m @ kern.T).view(b, c, h, w_dim).clamp(min=1e-6)
    return (num / den).to(dtype)


def evaluate_closed_loop_control(
    env,
    model,
    method: str,
    init_states: torch.Tensor,
    horizon: int,
    num_sensors: int,
    noise_std: float,
    objective: str = "stabilize",
    target_states: torch.Tensor | None = None,
    sensor_dropout_prob: float = 0.0,
    param_override: float | None = None,
    energy_limit: float | None = None,
    forcing_params: torch.Tensor | None = None,
    eval_noise: torch.Tensor | None = None,
    eval_drop50_mask: torch.Tensor | None = None,
    shuffle_history: bool = False,
    cem_seed: int = 0,
    sensor_idx: torch.Tensor | None = None,
    sensor_coords: torch.Tensor | None = None,
    collect_trajs: bool = False,
    planner_cost: str = "decode",
    mpc_mode: str = "grad",
    plan_horizon: int = 6,
    grad_steps: int = 20,
) -> Dict[str, object]:
    """Run closed-loop control evaluation and compare paired gain against uncontrolled rollout."""
    b = init_states.shape[0]
    device = init_states.device
    fp_dev = forcing_params[:b].to(device) if forcing_params is not None else None
    obs_kw = {"sensor_coords": sensor_coords} if sensor_coords is not None else {}
    recon_idx = sensor_coords if sensor_coords is not None else sensor_idx

    def _fp_at(k: int) -> torch.Tensor | None:
        if fp_dev is None:
            return None
        if fp_dev.ndim == 3:
            return fp_dev[:, min(k, fp_dev.shape[1] - 1)]
        return fp_dev

    if mpc_mode == "grad":
        mpc = GradientHybridLatentMPC(
            action_dim=env.action_dim,
            horizon=int(plan_horizon),
            cem_samples=0,
            cem_iters=0,
            cem_elites=1,
            grad_steps=int(grad_steps),
            grad_lr=0.15,
            action_bound=1.2,
            energy_limit=energy_limit,
        )
    else:
        mpc = GradientHybridLatentMPC(
            action_dim=env.action_dim,
            horizon=int(plan_horizon),
            cem_samples=48,
            cem_iters=2,
            cem_elites=8,
            grad_steps=4,
            grad_lr=0.06,
            action_bound=1.2,
            energy_limit=energy_limit,
        )
    cem_rng = torch.Generator(device=device)
    cem_rng.manual_seed(int(cem_seed))
    shuf_rng = torch.Generator(device="cpu")
    shuf_rng.manual_seed(int(cem_seed) + 997)

    def _noise_at(k: int) -> torch.Tensor | None:
        if eval_noise is None:
            return None
        if eval_noise.ndim == 3:
            return eval_noise[:b, min(k, eval_noise.shape[1] - 1)].to(device)
        return eval_noise[:b].to(device)

    def _drop_at(k: int) -> torch.Tensor | None:
        if eval_drop50_mask is not None:
            if eval_drop50_mask.ndim == 3:
                return eval_drop50_mask[:b, min(k, eval_drop50_mask.shape[1] - 1)].to(device)
            return eval_drop50_mask[:b].to(device)
        if sensor_dropout_prob > 0:
            return (torch.rand(b, num_sensors * init_states.shape[1], device=device) > sensor_dropout_prob).float()
        return None

    # Uncontrolled baseline rollout
    u_unc = init_states.clone()
    j_unc = torch.zeros(b, device=device)
    zero_a = torch.zeros(b, env.action_dim, device=device)
    with torch.no_grad():
        for k_step in range(horizon):
            u_unc = env.step(u_unc, zero_a, param_override=param_override, forcing_params=_fp_at(k_step))
            j_unc = j_unc + env.compute_step_cost(
                u_unc, zero_a, objective=objective, target_state=target_states
            )

    # Controlled rollout
    u_ctrl = init_states.clone()
    j_ctrl = torch.zeros(b, device=device)
    latencies = []
    barrier_rates = []
    collect_steps = sorted({0, max(1, horizon // 4), max(1, horizon // 2), max(1, (3 * horizon) // 4), max(0, horizon - 1)})
    collected_states, collected_actions, collected_action_seqs, collected_mus, collected_ws, collected_fps, collected_fp_seqs, collected_steps = [], [], [], [], [], [], [], []

    is_route_a = isinstance(model, ActPDEJEPA)
    is_route_b = isinstance(model, PortHamiltonianPDEWorldModel) or hasattr(model, "belief_init_online")

    z_goal = None
    if objective == "goal" and target_states is not None:
        with torch.no_grad():
            if is_route_a:
                z_goal, _, _ = model.encode(target_states)
            elif is_route_b:
                z_goal = model.encode_privileged(target_states)
            else:
                z_goal = target_states

    goal_field_cost_fn = None
    if objective == "goal_phys" and target_states is not None:
        tgt_flat = target_states.reshape(b, 1, -1)
        if is_route_b:
            def _b_goal_phys_cost(z_traj: torch.Tensor) -> torch.Tensor:
                n_tot, h_len = z_traj.shape[0], z_traj.shape[1]
                t_exp = tgt_flat
                if t_exp.shape[0] != n_tot:
                    rep = n_tot // t_exp.shape[0]
                    t_exp = t_exp.unsqueeze(1).expand(-1, rep, -1, -1).reshape(n_tot, 1, -1)
                chunk_n = max(1, 512 // max(1, h_len))
                if n_tot <= chunk_n:
                    u_dec = model.decode(z_traj.reshape(n_tot * h_len, -1)).reshape(n_tot, h_len, -1)
                    return (u_dec - t_exp).square().mean(dim=(-2, -1))
                mse_chunks = []
                for i0 in range(0, n_tot, chunk_n):
                    i1 = min(n_tot, i0 + chunk_n)
                    zc = z_traj[i0:i1]
                    u_dec = model.decode(zc.reshape((i1 - i0) * h_len, -1)).reshape(i1 - i0, h_len, -1)
                    mse_chunks.append((u_dec - t_exp[i0:i1]).square().mean(dim=(-2, -1)))
                return torch.cat(mse_chunks, dim=0)
            goal_field_cost_fn = _b_goal_phys_cost
        elif not is_route_a:
            def _fno_goal_phys_cost(u_traj: torch.Tensor) -> torch.Tensor:
                n_tot, h_len = u_traj.shape[0], u_traj.shape[1]
                u_flat = u_traj.reshape(n_tot, h_len, -1)
                t_exp = tgt_flat
                if t_exp.shape[0] != n_tot:
                    rep = n_tot // t_exp.shape[0]
                    t_exp = t_exp.unsqueeze(1).expand(-1, rep, -1, -1).reshape(n_tot, 1, -1)
                return (u_flat - t_exp).square().mean(dim=(-2, -1))
            goal_field_cost_fn = _fno_goal_phys_cost
    elif is_route_b and planner_cost == "decode" and objective in ("stabilize", "target_energy"):
        energy_scale = 0.5 if int(getattr(env, "spatial_dim", 1)) == 2 else 1.0

        def _b_decode_energy_cost(z_traj: torch.Tensor) -> torch.Tensor:
            if getattr(model, "pod_anchored", False) and getattr(model, "decoder", None) is None:
                e_step = energy_scale * z_traj.square().sum(dim=-1)
                if objective == "target_energy":
                    return (e_step - 0.25).square().mean(dim=-1)
                return e_step.mean(dim=-1)
            n_tot, h_len = z_traj.shape[0], z_traj.shape[1]
            chunk_n = max(1, 512 // max(1, h_len))
            if n_tot <= chunk_n:
                u_dec = model.decode(z_traj.reshape(n_tot * h_len, -1)).reshape(n_tot, h_len, -1)
                e_step = energy_scale * u_dec.square().mean(dim=-1)
                if objective == "target_energy":
                    return (e_step - 0.25).square().mean(dim=-1)
                return e_step.mean(dim=-1)
            cost_chunks = []
            for i0 in range(0, n_tot, chunk_n):
                i1 = min(n_tot, i0 + chunk_n)
                zc = z_traj[i0:i1]
                u_dec = model.decode(zc.reshape((i1 - i0) * h_len, -1)).reshape(i1 - i0, h_len, -1)
                e_step = energy_scale * u_dec.square().mean(dim=-1)
                if objective == "target_energy":
                    cost_chunks.append((e_step - 0.25).square().mean(dim=-1))
                else:
                    cost_chunks.append(e_step.mean(dim=-1))
            return torch.cat(cost_chunks, dim=0)

        goal_field_cost_fn = _b_decode_energy_cost

    history_y = []
    history_m = []
    history_a = []
    w_b = None
    state_b = None
    if is_route_b:
        y0, m0 = env.observe_sparse(
            u_ctrl,
            num_sensors=num_sensors,
            noise_std=noise_std,
            dropout_mask=_drop_at(0),
            noise_override=_noise_at(0),
            **obs_kw,
        )
        with torch.no_grad():
            mu_b, state_b, w_b = model.belief_init_online(y0, m0)
        if shuffle_history:
            history_y.append(y0)
            history_m.append(m0)

    prev_act = torch.zeros(b, env.action_dim, device=device)
    u_prev_in = None
    a_prev_in = None
    warm_seq: torch.Tensor | None = None
    for step_idx in range(horizon):
        if is_route_a:
            if sensor_dropout_prob > 0 or eval_drop50_mask is not None or recon_idx is not None:
                yk, mk = env.observe_sparse(
                    u_ctrl,
                    num_sensors=num_sensors,
                    noise_std=noise_std,
                    dropout_mask=_drop_at(step_idx),
                    noise_override=_noise_at(step_idx),
                    **obs_kw,
                )
                u_in = _reconstruct_grid_from_sparse(u_ctrl, yk, mk, sensor_idx=recon_idx)
            else:
                u_in = u_ctrl
            with torch.no_grad():
                z0, _, _ = model.encode(u_in)
            act, ms, a_opt_seq = mpc.plan_step(
                z0,
                rollout_fn=model.rollout_latent,
                readout_fn=model.predict_observables,
                objective=objective,
                z_goal=z_goal,
                rng=cem_rng,
                return_seq=True,
                warm_start=warm_seq,
            )
            warm_seq = torch.cat([a_opt_seq[:, 1:], a_opt_seq.new_zeros((b, 1, env.action_dim))], dim=1)
        elif is_route_b:
            if step_idx > 0:
                yk, mk = env.observe_sparse(
                    u_ctrl,
                    num_sensors=num_sensors,
                    noise_std=noise_std,
                    dropout_mask=_drop_at(step_idx),
                    noise_override=_noise_at(step_idx),
                    **obs_kw,
                )
                if shuffle_history:
                    history_y.append(yk)
                    history_m.append(mk)
                    history_a.append(prev_act)
                    y_hist = torch.stack(history_y, dim=1)
                    m_hist = torch.stack(history_m, dim=1)
                    a_hist = torch.stack(history_a, dim=1)
                    n_past = y_hist.shape[1] - 1
                    perm_past = torch.randperm(n_past, generator=shuf_rng)
                    y_shuf = torch.cat([y_hist[:, perm_past], y_hist[:, -1:]], dim=1)
                    m_shuf = torch.cat([m_hist[:, perm_past], m_hist[:, -1:]], dim=1)
                    a_shuf = a_hist[:, perm_past]
                    with torch.no_grad():
                        if getattr(model, "use_disturbance_port", False):
                            mu_shuf, _, w_shuf = model.filter_sparse_sequence(
                                y_shuf, m_shuf, a_shuf, return_disturbance=True
                            )
                            mu_b = mu_shuf[:, -1]
                            w_b = w_shuf[:, -1]
                        else:
                            mu_shuf, _ = model.filter_sparse_sequence(y_shuf, m_shuf, a_shuf)
                            mu_b = mu_shuf[:, -1]
                else:
                    with torch.no_grad():
                        # Online belief_step_online computes prior observation y_prior_hat and assimilates (yk, mk)
                        mu_b, state_b, w_b = model.belief_step_online(
                            mu_b, state_b, prev_act, yk, mk, w_prev=w_b
                        )
            if method == "platent_reactive" and model.reactive_policy is not None:
                t0 = time.perf_counter()
                with torch.no_grad():
                    act = model.reactive_policy(mu_b) * 1.2
                a_opt_seq = act.unsqueeze(1).expand(-1, int(plan_horizon), -1).detach().clone()
                ms = (time.perf_counter() - t0) * 1000.0
                mpc.last_barrier_trigger_rate = 0.0
            else:
                if getattr(model, "use_disturbance_port", False) and w_b is not None:
                    w_fixed = w_b.detach()
                    rollout_fn_b = lambda z_in, a_in, _w=w_fixed: model.rollout_latent(z_in, a_in, w_dist=_w)
                else:
                    rollout_fn_b = model.rollout_latent
                act, ms, a_opt_seq = mpc.plan_step(
                    mu_b,
                    rollout_fn=rollout_fn_b,
                    readout_fn=model.predict_observables,
                    field_cost_fn=goal_field_cost_fn,
                    objective=objective,
                    z_goal=z_goal,
                    rng=cem_rng,
                    return_seq=True,
                    warm_start=warm_seq,
                )
                warm_seq = torch.cat([a_opt_seq[:, 1:], a_opt_seq.new_zeros((b, 1, env.action_dim))], dim=1)
            prev_act = act
        else:
            if sensor_dropout_prob > 0 or eval_drop50_mask is not None or recon_idx is not None:
                yk, mk = env.observe_sparse(
                    u_ctrl,
                    num_sensors=num_sensors,
                    noise_std=noise_std,
                    dropout_mask=_drop_at(step_idx),
                    noise_override=_noise_at(step_idx),
                    **obs_kw,
                )
                u_in = _reconstruct_grid_from_sparse(u_ctrl, yk, mk, sensor_idx=recon_idx)
            else:
                u_in = u_ctrl
            if goal_field_cost_fn is not None:
                fno_cost_fn = goal_field_cost_fn
            elif objective == "target_energy":
                fno_cost_fn = lambda traj: (
                    env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1]) - 0.25
                ).square().mean(dim=-1)
            elif objective == "stabilize":
                fno_cost_fn = lambda traj: (
                    env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1])
                ).mean(dim=-1)
            else:
                fno_cost_fn = None

            if getattr(model, "history_len", 1) == 2:
                u_p_cur = u_prev_in if u_prev_in is not None else u_in
                a_p_cur = a_prev_in if a_prev_in is not None else torch.zeros(b, env.action_dim, device=device, dtype=u_in.dtype)

                def _fno_rollout(
                    s: torch.Tensor,
                    a_seq: torch.Tensor,
                    _up: torch.Tensor = u_p_cur,
                    _ap: torch.Tensor = a_p_cur,
                ) -> torch.Tensor:
                    if _up.shape[0] != s.shape[0]:
                        rep = s.shape[0] // _up.shape[0]
                        _up_exp = _up.unsqueeze(1).expand(-1, rep, *_up.shape[1:]).reshape(-1, *_up.shape[1:])
                        _ap_exp = _ap.unsqueeze(1).expand(-1, rep, *_ap.shape[1:]).reshape(-1, *_ap.shape[1:])
                        return model.rollout_field(s, a_seq, u_prev=_up_exp, a_prev=_ap_exp)
                    return model.rollout_field(s, a_seq, u_prev=_up, a_prev=_ap)

                fno_rollout_fn = _fno_rollout
            else:
                fno_rollout_fn = model.rollout_field

            act, ms, a_opt_seq = mpc.plan_step(
                u_in,
                rollout_fn=fno_rollout_fn,
                field_cost_fn=fno_cost_fn,
                objective=objective,
                z_goal=z_goal,
                rng=cem_rng,
                return_seq=True,
                warm_start=warm_seq,
            )
            warm_seq = torch.cat([a_opt_seq[:, 1:], a_opt_seq.new_zeros((b, 1, env.action_dim))], dim=1)
            u_prev_in = u_in.detach().clone()
            a_prev_in = act.detach().clone()

        if collect_trajs and step_idx in collect_steps:
            collected_states.append(u_ctrl.detach().clone())
            collected_actions.append(act.detach().clone())
            collected_action_seqs.append(a_opt_seq.detach().clone())
            collected_steps.append(torch.full((b,), int(step_idx), dtype=torch.long))
            if is_route_b:
                collected_mus.append(mu_b.detach().clone())
                if w_b is not None:
                    collected_ws.append(w_b.detach().clone())
            fp_cur = _fp_at(step_idx)
            if fp_cur is not None:
                collected_fps.append(fp_cur.detach().clone())
            if fp_dev is not None and fp_dev.ndim == 3:
                end_k = min(fp_dev.shape[1], step_idx + int(plan_horizon))
                fp_seq_h = fp_dev[:, step_idx:end_k]
                if fp_seq_h.shape[1] < int(plan_horizon):
                    pad_k = int(plan_horizon) - fp_seq_h.shape[1]
                    fp_seq_h = torch.cat([fp_seq_h, fp_dev[:, -1:].expand(-1, pad_k, -1)], dim=1)
                collected_fp_seqs.append(fp_seq_h.detach().clone())
            elif fp_dev is not None:
                collected_fp_seqs.append(fp_dev.unsqueeze(1).expand(-1, int(plan_horizon), -1).detach().clone())

        latencies.append(ms)
        barrier_rates.append(float(getattr(mpc, "last_barrier_trigger_rate", 0.0)))
        with torch.no_grad():
            u_ctrl = env.step(u_ctrl, act, param_override=param_override, forcing_params=_fp_at(step_idx))
            j_ctrl = j_ctrl + env.compute_step_cost(
                u_ctrl, act, objective=objective, target_state=target_states
            )

    init_e = env.compute_functionals(init_states)[:, 0]
    final_e = env.compute_functionals(u_ctrl)[:, 0]
    diverged = (
        (~torch.isfinite(u_ctrl.reshape(b, -1)).all(dim=-1))
        | (~torch.isfinite(j_ctrl))
        | (final_e > 100.0 * init_e.clamp(min=1.0))
    )
    delta_j = j_unc - j_ctrl
    per_traj_gain = delta_j / j_unc.clamp(min=1e-6) * 100.0
    q25, q75 = torch.quantile(per_traj_gain.float(), torch.tensor([0.25, 0.75], device=device))
    k_worst = max(1, int(math.ceil(0.1 * b)))
    worst_10_gain = per_traj_gain.sort().values[:k_worst].mean()

    result: Dict[str, object] = {
        "j_uncontrolled": float(j_unc.mean().item()),
        "j_controlled": float(j_ctrl.mean().item()),
        "delta_j_abs": float(delta_j.mean().item()),
        "paired_gain_pct": float(per_traj_gain.mean().item()),
        "aggregate_gain_pct": float(((j_unc.mean() - j_ctrl.mean()) / j_unc.mean().clamp(min=1e-6) * 100.0).item()),
        "median_gain_pct": float(per_traj_gain.median().item()),
        "worst_10pct_gain_pct": float(worst_10_gain.item()),
        "gain_std_across_trajs": float(per_traj_gain.std(unbiased=True).item()) if b > 1 else 0.0,
        "gain_iqr_across_trajs": float((q75 - q25).item()),
        "failure_rate": float(diverged.float().mean().item()),
        "negative_gain_rate": float((j_ctrl > j_unc).float().mean().item()),
        "barrier_trigger_rate": float(sum(barrier_rates) / max(1, len(barrier_rates))),
        "plan_ms_per_step": float(sum(latencies) / max(1, len(latencies))),
        "num_trajs": int(b),
        "per_traj_j_unc": [float(v) for v in j_unc.detach().cpu().tolist()],
        "per_traj_j_ctrl": [float(v) for v in j_ctrl.detach().cpu().tolist()],
        "per_traj_gain_pct": [float(v) for v in per_traj_gain.detach().cpu().tolist()],
    }
    if collect_trajs and collected_states:
        result["_collected"] = {
            "states": torch.cat(collected_states, dim=0),
            "actions": torch.cat(collected_actions, dim=0),
            "action_seqs": torch.cat(collected_action_seqs, dim=0) if collected_action_seqs else None,
            "mus": torch.cat(collected_mus, dim=0) if collected_mus else None,
            "ws": torch.cat(collected_ws, dim=0) if collected_ws else None,
            "forcing_params": torch.cat(collected_fps, dim=0) if collected_fps else None,
            "fp_seqs": torch.cat(collected_fp_seqs, dim=0) if collected_fp_seqs else None,
            "steps": torch.cat(collected_steps, dim=0) if collected_steps else None,
        }
    return result


@torch.no_grad()
def evaluate_passive_long_rollout(
    env,
    model,
    init_states: torch.Tensor,
    steps: int = 100,
    num_sensors: int = 8,
    noise_std: float = 0.02,
    sparse_assimilate: bool = False,
    forcing_params: torch.Tensor | None = None,
    sensor_coords: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Evaluate 100-step unforced stability, energy blow-up rate, and spectral fidelity."""
    b = init_states.shape[0]
    device = init_states.device
    fp_dev = forcing_params[:b].to(device) if forcing_params is not None else None
    obs_kw = {"sensor_coords": sensor_coords} if sensor_coords is not None else {}
    zero_a = torch.zeros(b, steps, env.action_dim, device=device)

    u_true = [init_states]
    u = init_states.clone()
    for k in range(steps):
        fp_k = fp_dev[:, min(k, fp_dev.shape[1] - 1)] if (fp_dev is not None and fp_dev.ndim == 3) else fp_dev
        u = env.step(u, zero_a[:, k], forcing_params=fp_k)
        u_true.append(u)
    u_true_seq = torch.stack(u_true[1:], dim=1)  # [B, steps, ...]

    if isinstance(model, ActionFNO):
        pred_seq = model.rollout_field(init_states, zero_a)
        pred_flat = pred_seq.reshape(b, steps, -1)
        true_flat = u_true_seq.reshape(b, steps, -1)
        rel_l2 = (pred_flat - true_flat).norm(dim=-1) / true_flat.norm(dim=-1).clamp(min=1e-6)
        spec_err = spectral_log_error(pred_seq[:, -1], u_true_seq[:, -1]).item()
        blowup = float((~torch.isfinite(pred_flat) | (pred_flat.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        return {"long_rel_l2": float(rel_l2.mean().item()), "spectral_log_err": float(spec_err), "blowup_rate": blowup}

    if isinstance(model, PortHamiltonianPDEWorldModel):
        z0_ol = model.encode_privileged(init_states)
        z_ol = model.rollout_latent(z0_ol, zero_a)
        ol_h_max = model.hamiltonian(z_ol).amax().item()
        ol_blowup = float((~torch.isfinite(z_ol) | (z_ol.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())

        if sparse_assimilate:
            y_all, m_all = [], []
            for k in range(steps + 1):
                st = init_states if k == 0 else u_true_seq[:, k - 1]
                yk, mk = env.observe_sparse(st, num_sensors=num_sensors, noise_std=noise_std, **obs_kw)
                y_all.append(yk)
                m_all.append(mk)
            y_seq = torch.stack(y_all, dim=1)
            m_seq = torch.stack(m_all, dim=1)
            z_seq, _ = model.filter_sparse_sequence(y_seq, m_seq, zero_a)
            z_roll = z_seq[:, 1:]
        else:
            z_roll = z_ol
        pred_seq = model.decode(z_roll.reshape(b * steps, -1)).view_as(u_true_seq)
        rel_l2 = (pred_seq - u_true_seq).reshape(b, steps, -1).norm(dim=-1) / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)
        spec_err = spectral_log_error(pred_seq[:, -1], u_true_seq[:, -1]).item()
        h_max = model.hamiltonian(z_roll).amax().item()
        blowup = float((~torch.isfinite(z_roll) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        return {
            "long_rel_l2": float(rel_l2.mean().item()),
            "spectral_log_err": float(spec_err),
            "blowup_rate": blowup,
            "max_hamiltonian": float(h_max),
            "open_loop_blowup_rate": ol_blowup,
            "open_loop_max_hamiltonian": float(ol_h_max),
        }

    # ActPDEJEPA (decoder-free latent consistency)
    z0, _, _ = model.encode(init_states)
    z_roll = model.rollout_latent(z0, zero_a)
    z_true, _, _ = model.encode(u_true_seq.reshape(b * steps, *u_true_seq.shape[2:]))
    z_true = z_true.view(b, steps, -1)
    lat_rel = (z_roll - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)
    blowup = float((~torch.isfinite(z_roll) | (z_roll.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
    return {"long_latent_rel_l2": float(lat_rel.mean().item()), "blowup_rate": blowup}


@torch.no_grad()
def evaluate_filter_field_audit(
    env,
    model: PortHamiltonianPDEWorldModel,
    init_states: torch.Tensor,
    steps: int = 20,
    num_sensors: int = 8,
    noise_std: float = 0.02,
    forcing_params: torch.Tensor | None = None,
    eval_noise: torch.Tensor | None = None,
    eval_drop50_mask: torch.Tensor | None = None,
    eval_block_drop_mask: torch.Tensor | None = None,
    sensor_coords: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Compare Route B pre-update prior vs post-update vs causally past-shuffled posterior."""
    b = init_states.shape[0]
    device = init_states.device
    fp_dev = forcing_params[:b].to(device) if forcing_params is not None else None
    obs_kw = {"sensor_coords": sensor_coords} if sensor_coords is not None else {}
    zero_a = torch.zeros(b, steps, env.action_dim, device=device)

    u_true = [init_states]
    u = init_states.clone()
    for k in range(steps):
        fp_k = fp_dev[:, min(k, fp_dev.shape[1] - 1)] if (fp_dev is not None and fp_dev.ndim == 3) else fp_dev
        u = env.step(u, zero_a[:, k], forcing_params=fp_k)
        u_true.append(u)
    u_true_seq = torch.stack(u_true[1:], dim=1)  # [B, steps, ...]
    true_flat = u_true_seq.reshape(b, steps, -1)
    true_norm = true_flat.norm(dim=-1).clamp(min=1e-6)

    y_clean, m_clean, y_drop, m_drop, y_blk, m_blk = [], [], [], [], [], []
    rng = torch.Generator(device=device)
    rng.manual_seed(2027)
    for k in range(steps + 1):
        st = init_states if k == 0 else u_true_seq[:, k - 1]
        n_k = (
            eval_noise[:b, min(k, eval_noise.shape[1] - 1)].to(device)
            if (eval_noise is not None and eval_noise.ndim == 3)
            else (eval_noise[:b].to(device) if eval_noise is not None else None)
        )
        yc, mc = env.observe_sparse(st, num_sensors=num_sensors, noise_std=noise_std, noise_override=n_k, **obs_kw)
        if eval_drop50_mask is not None:
            dm = (
                eval_drop50_mask[:b, min(k, eval_drop50_mask.shape[1] - 1)].to(device)
                if eval_drop50_mask.ndim == 3
                else eval_drop50_mask[:b].to(device)
            )
        else:
            dm = (torch.rand(mc.shape, device=device, generator=rng) > 0.5).float()
        yd, md = env.observe_sparse(
            st, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=dm, noise_override=n_k, **obs_kw
        )
        y_clean.append(yc)
        m_clean.append(mc)
        y_drop.append(yd)
        m_drop.append(md)
        if eval_block_drop_mask is not None:
            bm = (
                eval_block_drop_mask[:b, min(k, eval_block_drop_mask.shape[1] - 1)].to(device)
                if eval_block_drop_mask.ndim == 3
                else eval_block_drop_mask[:b].to(device)
            )
            yb, mb = env.observe_sparse(
                st, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=bm, noise_override=n_k, **obs_kw
            )
            y_blk.append(yb)
            m_blk.append(mb)

    y_c = torch.stack(y_clean, dim=1)
    m_c = torch.stack(m_clean, dim=1)
    y_d = torch.stack(y_drop, dim=1)
    m_d = torch.stack(m_drop, dim=1)

    def _rel_l2(z_sub: torch.Tensor) -> float:
        u_rec = model.decode(z_sub.reshape(b * steps, -1)).reshape(b, steps, -1)
        return float(((u_rec - true_flat).norm(dim=-1) / true_norm).mean().item())

    def _causal_past_shuffled_post(y_s: torch.Tensor, m_s: torch.Tensor) -> torch.Tensor:
        shuf_gen = torch.Generator(device="cpu")
        shuf_gen.manual_seed(77)
        posts = []
        for k in range(1, steps + 1):
            perm_past = torch.randperm(k, generator=shuf_gen)
            y_in = torch.cat([y_s[:, perm_past], y_s[:, k : k + 1]], dim=1)
            m_in = torch.cat([m_s[:, perm_past], m_s[:, k : k + 1]], dim=1)
            a_in = zero_a[:, perm_past]
            mu_s, _ = model.filter_sparse_sequence(y_in, m_in, a_in)
            posts.append(mu_s[:, -1])
        return torch.stack(posts, dim=1)

    post_c, _, prior_c = model.filter_sparse_sequence(y_c, m_c, zero_a, return_priors=True)
    post_d, _, prior_d = model.filter_sparse_sequence(y_d, m_d, zero_a, return_priors=True)
    post_shuf_c = _causal_past_shuffled_post(y_c, m_c)
    post_shuf_d = _causal_past_shuffled_post(y_d, m_d)

    out: Dict[str, float] = {
        "clean_prior_rel_l2": _rel_l2(prior_c[:, 1:]),
        "clean_post_rel_l2": _rel_l2(post_c[:, 1:]),
        "clean_shuffled_rel_l2": _rel_l2(post_shuf_c),
        "drop50_prior_rel_l2": _rel_l2(prior_d[:, 1:]),
        "drop50_post_rel_l2": _rel_l2(post_d[:, 1:]),
        "drop50_shuffled_rel_l2": _rel_l2(post_shuf_d),
    }
    if y_blk:
        y_b = torch.stack(y_blk, dim=1)
        m_b = torch.stack(m_blk, dim=1)
        post_blk, _, prior_blk = model.filter_sparse_sequence(y_b, m_b, zero_a, return_priors=True)
        post_shuf_blk = _causal_past_shuffled_post(y_b, m_b)
        out["block_prior_rel_l2"] = _rel_l2(prior_blk[:, 1:])
        out["block_post_rel_l2"] = _rel_l2(post_blk[:, 1:])
        out["block_shuffled_rel_l2"] = _rel_l2(post_shuf_blk)
    return out


def measure_batch1_latency(
    env,
    model,
    method: str,
    sample_state: torch.Tensor,
    num_sensors: int,
    noise_std: float,
    energy_limit: float | None = None,
    n_warmup: int = 3,
    n_iters: int = 20,
    planner_cost: str = "decode",
    mpc_mode: str = "grad",
    plan_horizon: int = 6,
    grad_steps: int = 20,
    sensor_coords: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Measure synchronized batch=1 planning latency (p50 and p95 in milliseconds)."""
    device = sample_state.device
    s1 = sample_state[:1]
    obs_kw = {"sensor_coords": sensor_coords} if sensor_coords is not None else {}
    if mpc_mode == "grad":
        mpc = GradientHybridLatentMPC(
            action_dim=env.action_dim,
            horizon=int(plan_horizon),
            cem_samples=0,
            cem_iters=0,
            cem_elites=1,
            grad_steps=int(grad_steps),
            grad_lr=0.15,
            action_bound=1.2,
            energy_limit=energy_limit,
        )
    else:
        mpc = GradientHybridLatentMPC(
            action_dim=env.action_dim,
            horizon=int(plan_horizon),
            cem_samples=48,
            cem_iters=2,
            cem_elites=8,
            grad_steps=4,
            grad_lr=0.06,
            action_bound=1.2,
            energy_limit=energy_limit,
        )
    is_route_a = isinstance(model, ActPDEJEPA)
    is_route_b = isinstance(model, PortHamiltonianPDEWorldModel)
    w0 = None
    b_decode_cost_fn = None
    if is_route_b:
        y0, m0 = env.observe_sparse(s1, num_sensors=num_sensors, noise_std=noise_std, **obs_kw)
        with torch.no_grad():
            z0, _, w0 = model.belief_init_online(y0, m0)
        if planner_cost == "decode":
            energy_scale = 0.5 if int(getattr(env, "spatial_dim", 1)) == 2 else 1.0

            def _b_decode_cost(z_traj: torch.Tensor) -> torch.Tensor:
                if getattr(model, "pod_anchored", False) and getattr(model, "decoder", None) is None:
                    return (energy_scale * z_traj.square().sum(dim=-1)).mean(dim=-1)
                n_tot, h_len = z_traj.shape[0], z_traj.shape[1]
                u_dec = model.decode(z_traj.reshape(n_tot * h_len, -1)).reshape(n_tot, h_len, -1)
                return (energy_scale * u_dec.square().mean(dim=-1)).mean(dim=-1)

            b_decode_cost_fn = _b_decode_cost
    elif is_route_a:
        with torch.no_grad():
            z0, _, _ = model.encode(s1)
    else:
        fno_cost_fn = lambda traj: (
            env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1])
        ).mean(dim=-1)

    times = []
    for it in range(n_warmup + n_iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if is_route_b and method == "platent_reactive" and model.reactive_policy is not None:
            with torch.no_grad():
                _ = model.reactive_policy(z0) * 1.2
        elif is_route_b:
            rfn = (lambda z_in, a_in: model.rollout_latent(z_in, a_in, w_dist=w0)) if w0 is not None else model.rollout_latent
            _, _ = mpc.plan_step(
                z0,
                rollout_fn=rfn,
                readout_fn=model.predict_observables,
                field_cost_fn=b_decode_cost_fn,
                objective="stabilize",
            )
        elif is_route_a:
            _, _ = mpc.plan_step(z0, rollout_fn=model.rollout_latent, readout_fn=model.predict_observables, objective="stabilize")
        else:
            _, _ = mpc.plan_step(s1, rollout_fn=model.rollout_field, field_cost_fn=fno_cost_fn, objective="stabilize")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if it >= n_warmup:
            times.append(dt_ms)

    times_t = torch.tensor(times, dtype=torch.float64)
    return {
        "p50_ms": float(torch.quantile(times_t, 0.50).item()),
        "p95_ms": float(torch.quantile(times_t, 0.95).item()),
        "mean_ms": float(times_t.mean().item()),
        "n_iters": int(n_iters),
    }


def _make_horizon_cost_fn(
    env,
    model,
    horizon: int,
    latent_override: torch.Tensor | None = None,
    w_dist_override: torch.Tensor | None = None,
    include_action_penalty: bool = True,
    planner_cost: str = "decode",
):
    aw = 0.01 if include_action_penalty else 0.0
    energy_scale = 0.5 if int(getattr(env, "spatial_dim", 1)) == 2 else 1.0

    def _cost(s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        is_seq = a.ndim == 3
        h_eff = a.shape[1] if is_seq else horizon
        cost = torch.zeros(s.shape[0], device=s.device)
        if isinstance(model, ActPDEJEPA):
            z, _, _ = model.encode(s)
            for k in range(h_eff):
                ak = a[:, k] if is_seq else a
                z = model.predictor.forward_step(z, ak)
                cost = cost + model.predict_observables(z)[:, 0] + aw * ak.square().mean(dim=-1)
            return cost
        if isinstance(model, PortHamiltonianPDEWorldModel):
            z = latent_override if latent_override is not None else model.encode_privileged(s)
            w_lat0 = (
                model.belief_filter.project_disturbance(w_dist_override)
                if (w_dist_override is not None and getattr(model, "use_disturbance_port", False))
                else None
            )
            use_parseval = bool(
                planner_cost == "decode"
                and getattr(model, "pod_anchored", False)
                and getattr(model, "decoder", None) is None
            )
            for k in range(h_eff):
                ak = a[:, k] if is_seq else a
                wk = ((0.98 ** k) * w_lat0) if w_lat0 is not None else None
                z, _ = model.dynamics.forward_step(z, ak, w_dist=wk)
                if use_parseval:
                    q0_k = energy_scale * z.square().sum(dim=-1)
                elif planner_cost == "decode":
                    q0_k = energy_scale * model.decode(z).reshape(s.shape[0], -1).square().mean(dim=-1)
                else:
                    q0_k = model.predict_observables(z)[:, 0]
                cost = cost + q0_k + aw * ak.square().mean(dim=-1)
            return cost
        cur = s
        u_p = s
        a_p = torch.zeros(s.shape[0], a.shape[-1], device=s.device, dtype=a.dtype)
        use_hist = getattr(model, "history_len", 1) == 2
        for k in range(h_eff):
            ak = a[:, k] if is_seq else a
            nxt = model.step_field(cur, ak, u_prev=u_p, a_prev=a_p) if use_hist else model.step_field(cur, ak)
            u_p = cur
            a_p = ak
            cur = nxt
            cost = cost + env.compute_functionals(cur)[:, 0] + aw * ak.square().mean(dim=-1)
        return cost

    return _cost


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate PDE-WM Route A / B / Baselines.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "act_jepa",
            "act_jepa_endpoints_only",
            "act_jepa_no_sens",
            "act_jepa_no_idm",
            "act_jepa_no_bands",
            "lewm_pde",
            "pdejepa_act",
            "ph_wm_cayley",
            "ph_wm_cayley_do",
            "ph_wm_free_lowrank",
            "ph_wm_free_lowrank_do",
            "ph_wm_cayley_no_iso",
            "ph_wm_free_lowrank_no_iso",
            "ph_wm_rk4_free_lowrank",
            "ph_wm_no_fenv",
            "ph_wm_no_barrier",
            "ph_wm_no_kalman",
            "ph_wm_fixed_gain",
            "ph_wm_no_history",
            "ph_dreamer_rk4",
            "unconstrained_rssm",
            "platent_reactive",
            "res_ph_cayley",
            "res_ph_cayley_do",
            "res_free_lowrank",
            "res_free_lowrank_do",
            "res_linear_exact",
            "res_zero_exp_sat",
            "res_zero_imp_nosat",
            "res_free_exp_nosat",
            "res_free_exp_sat",
            "res_ph_exp_nosat",
            "res_ph_exp_sat",
            "res_free_imp_sat",
            "res_ph_imp_nosat",
            "res_ph_imp_sat",
            "res_ph_diag_r",
            "res_ph_fixed_gain",
            "res_ph_lmmse_alltime",
            "res_ph_no_iso",
            "res_ph_no_history",
            "res_gru_rssm",
            "fno_mpc",
            "fno_hist_mpc",
        ],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--use-barrier", action="store_true", help="Enable MPC energy safety barrier (default OFF in Wave-7).")
    parser.add_argument("--pdebench-h5", type=Path, default=None, help="Optional PDEBench 2D HDF5 for passive audit.")
    parser.add_argument("--no-best-ckpt", action="store_true", help="Disable best validation checkpoint restoration.")
    parser.add_argument("--planner-cost", default="decode", choices=["decode", "readout"])
    parser.add_argument("--mpc-mode", default="grad", choices=["grad", "hybrid"])
    parser.add_argument("--plan-horizon", type=int, default=6)
    parser.add_argument("--grad-steps", type=int, default=20)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--gal-kj", type=int, default=None)
    parser.add_argument("--gal-kr", type=int, default=None)
    parser.add_argument("--train-subsize", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    mem_cap = apply_cuda_memory_cap(device)

    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    env_name = meta["env"]
    env_kwargs = (
        {"resolution": meta["spatial_shape"][0]}
        if env_name in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
        else {}
    )
    env = build_env(env_name, **env_kwargs).to(device)
    raw_sc = meta.get("sensor_coords")
    sensor_coords = torch.as_tensor(raw_sc, dtype=torch.long, device=device) if raw_sc is not None else None
    obs_kw = {"sensor_coords": sensor_coords} if sensor_coords is not None else {}

    eff_epochs = 0 if args.method in ("res_linear_exact", "res_zero_exp_sat", "res_zero_imp_nosat") else int(args.epochs)
    model = build_method(
        args.method,
        meta,
        device,
        dt=args.dt,
        latent_dim=args.latent_dim,
        gal_kj=args.gal_kj,
        gal_kr=args.gal_kr,
    )

    def _lr_lambda(ep: int) -> float:
        if args.warmup_epochs > 0 and ep < args.warmup_epochs:
            return float(ep + 1) / float(args.warmup_epochs)
        progress = float(ep - args.warmup_epochs) / float(max(1, eff_epochs - args.warmup_epochs))
        progress = min(1.0, max(0.0, progress))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    policy_optimizer = None
    policy_scheduler = None
    scheduler = None
    if args.method == "platent_reactive" and isinstance(model, PortHamiltonianPDEWorldModel):
        wm_params = [p for n, p in model.named_parameters() if not n.startswith("reactive_policy.") and p.requires_grad]
        pol_params = [p for n, p in model.named_parameters() if n.startswith("reactive_policy.") and p.requires_grad]
        optimizer = torch.optim.AdamW(wm_params, lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        policy_optimizer = torch.optim.AdamW(pol_params, lr=args.lr, weight_decay=1e-4)
        policy_scheduler = torch.optim.lr_scheduler.LambdaLR(policy_optimizer, lr_lambda=_lr_lambda)
    elif isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "pod_anchored", False):
        gal_params = [p for n, p in model.named_parameters() if n.startswith("dynamics.gal_") and p.requires_grad]
        other_params = [
            p for n, p in model.named_parameters() if (not n.startswith("dynamics.gal_")) and p.requires_grad
        ]
        param_groups = []
        if gal_params:
            param_groups.append({"params": gal_params, "lr": 3.0 * args.lr, "weight_decay": 1e-2})
        if other_params:
            param_groups.append({"params": other_params, "lr": args.lr, "weight_decay": 1e-2})
        if param_groups:
            optimizer = torch.optim.AdamW(param_groups)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        else:
            optimizer = None
    else:
        req_params = [p for p in model.parameters() if p.requires_grad]
        if req_params:
            optimizer = torch.optim.AdamW(req_params, lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        else:
            optimizer = None

    use_95_split = args.method in ("act_jepa", "act_jepa_endpoints_only", "act_jepa_no_idm", "act_jepa_no_bands")
    train_split = data["train_95"] if use_95_split else data["train_100"]
    if args.train_subsize is not None and int(args.train_subsize) > 0:
        n_sub = min(int(args.train_subsize), int(train_split["u"].shape[0]))
        train_split = {k: (v[:n_sub] if isinstance(v, torch.Tensor) else v) for k, v in train_split.items()}
    pert_split = data["pert_5"] if use_95_split else None

    if isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "pod_anchored", False):
        n_sens_meta = int(meta["num_sensors"])
        model.init_pod_anchor(
            train_split["u"],
            train_split["a"],
            lambda u_in: env.observe_sparse(u_in.to(device), num_sensors=n_sens_meta, noise_std=0.0, **obs_kw)[0].cpu(),
            noise_std=float(meta["noise_std"]),
        )

    train_ds = TensorDataset(
        train_split["u"],
        train_split["a"],
        train_split["q"],
        train_split["y_sparse"],
        train_split["mask"],
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    # Strict validation split (used ONLY for checkpoint selection)
    val_split = data["val_id"]
    n_val = min(32, int(val_split["u"].shape[0]))
    val_ds = TensorDataset(
        val_split["u"][:n_val],
        val_split["a"][:n_val],
        val_split["q"][:n_val],
        val_split["y_sparse"][:n_val],
        val_split["mask"][:n_val],
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    run_dir = args.out_dir / f"{env_name}__{args.method}__seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLLogger(run_dir / "train_log.jsonl")

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"[RUN] env={env_name} method={args.method} seed={args.seed} "
        f"device={device} mem_cap={mem_cap} train_trajs={len(train_ds)} params={num_params} dt={args.dt} eff_epochs={eff_epochs}"
    )

    best_val_loss = float("inf")
    best_epoch = eff_epochs
    best_state = None

    if isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "pod_anchored", False):
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for u_v, a_v, q_v, y_v, m_v in val_loader:
                u_v = u_v.to(device)
                a_v = a_v.to(device)
                q_v = q_v.to(device)
                y_v = y_v.to(device)
                m_v = m_v.to(device)
                with autocast_context(device, args.precision):
                    v_loss, v_stats = model.compute_training_loss(u_v, a_v, y_v, m_v, q_v)
                val_loss_sum += float(v_stats.get("val_loss_clean", v_loss.item()))
                val_batches += 1
        val_loss_0 = val_loss_sum / max(1, val_batches)
        if math.isfinite(val_loss_0):
            best_val_loss = val_loss_0
            best_epoch = 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        logger.log({"epoch": 0, "val_loss": val_loss_0})
        print(f"  Epoch 000/{eff_epochs} | val_loss={val_loss_0:.5f}", flush=True)
        model.train()

    for epoch in range(1, eff_epochs + 1):
        model.train()
        epoch_stats: Dict[str, float] = {}
        n_batches = 0
        for u_b, a_b, q_b, y_b, m_b in train_loader:
            u_b = u_b.to(device)
            a_b = a_b.to(device)
            q_b = q_b.to(device)
            y_b = y_b.to(device)
            m_b = m_b.to(device)

            pert_b = None
            if pert_split is not None:
                p_idx = torch.randint(0, pert_split["u_t"].shape[0], (min(args.batch_size, pert_split["u_t"].shape[0]),))
                pert_b = {
                    "u_t": pert_split["u_t"][p_idx].to(device),
                    "a_t": pert_split["a_t"][p_idx].to(device),
                    "v_dir": pert_split["v_dir"][p_idx].to(device),
                    "u_next_plus": pert_split["u_next_plus"][p_idx].to(device),
                    "u_next_minus": pert_split["u_next_minus"][p_idx].to(device),
                    "eps": pert_split["eps"],
                }
                if "forcing_params" in pert_split and pert_split["forcing_params"] is not None:
                    pert_b["forcing_params"] = pert_split["forcing_params"][p_idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                if isinstance(model, ActPDEJEPA):
                    loss, stats = model.compute_training_loss(u_b, a_b, q_b, pert_batch=pert_b)
                elif isinstance(model, PortHamiltonianPDEWorldModel):
                    loss, stats = model.compute_training_loss(u_b, a_b, y_b, m_b, q_b)
                else:
                    loss, stats = model.compute_training_loss(u_b, a_b)
            loss.backward()
            if isinstance(model, PortHamiltonianPDEWorldModel) and model.grad_isolation:
                core_params = [p for p in model.core_parameters() if p.requires_grad]
                assim_params = [p for p in model.assimilation_parameters() if p.requires_grad]
                core_norm = float(torch.nn.utils.clip_grad_norm_(core_params, 1.0)) if core_params else 0.0
                assim_norm = float(torch.nn.utils.clip_grad_norm_(assim_params, 1.0)) if assim_params else 0.0
                epoch_stats["core_clip_rate"] = epoch_stats.get("core_clip_rate", 0.0) + float(core_norm > 1.0)
                epoch_stats["assim_clip_rate"] = epoch_stats.get("assim_clip_rate", 0.0) + float(assim_norm > 1.0)
            else:
                glob_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                epoch_stats["global_clip_rate"] = epoch_stats.get("global_clip_rate", 0.0) + float(glob_norm > 1.0)
            optimizer.step()

            if policy_optimizer is not None and isinstance(model, PortHamiltonianPDEWorldModel) and epoch > args.warmup_epochs:
                with torch.no_grad(), autocast_context(device, args.precision):
                    mu_seq, _ = model.filter_sparse_sequence(y_b, m_b, a_b)
                    mu_start = mu_seq.reshape(-1, model.latent_dim)
                policy_optimizer.zero_grad(set_to_none=True)
                wm_param_refs = [
                    p for n, p in model.named_parameters() if not n.startswith("reactive_policy.") and p.requires_grad
                ]
                try:
                    for p in wm_param_refs:
                        p.requires_grad_(False)
                    with autocast_context(device, args.precision):
                        pol_loss = model.compute_imagination_policy_loss(mu_start, horizon=4, action_bound=1.2)
                    pol_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.reactive_policy.parameters(), 1.0)
                    policy_optimizer.step()
                finally:
                    for p in wm_param_refs:
                        p.requires_grad_(True)
                epoch_stats["policy_loss"] = epoch_stats.get("policy_loss", 0.0) + float(pol_loss.item())

            for k, v in stats.items():
                epoch_stats[k] = epoch_stats.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        if policy_scheduler is not None and epoch > args.warmup_epochs:
            policy_scheduler.step()

        avg_stats = {k: v / max(1, n_batches) for k, v in epoch_stats.items()}
        avg_stats["epoch"] = epoch

        if epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for u_v, a_v, q_v, y_v, m_v in val_loader:
                    u_v = u_v.to(device)
                    a_v = a_v.to(device)
                    q_v = q_v.to(device)
                    y_v = y_v.to(device)
                    m_v = m_v.to(device)
                    with autocast_context(device, args.precision):
                        if isinstance(model, ActPDEJEPA):
                            v_loss, v_stats = model.compute_training_loss(u_v, a_v, q_v, pert_batch=None)
                        elif isinstance(model, PortHamiltonianPDEWorldModel):
                            v_loss, v_stats = model.compute_training_loss(u_v, a_v, y_v, m_v, q_v)
                        else:
                            v_loss, v_stats = model.compute_training_loss(u_v, a_v)
                    val_loss_sum += float(v_stats.get("val_loss_clean", v_loss.item()))
                    val_batches += 1
            val_loss_avg = val_loss_sum / max(1, val_batches)
            avg_stats["val_loss"] = val_loss_avg
            if math.isfinite(val_loss_avg) and val_loss_avg < best_val_loss:
                best_val_loss = val_loss_avg
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            model.train()

        logger.log(avg_stats)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:03d}/{args.epochs} | " + " ".join(f"{k}={v:.4f}" for k, v in avg_stats.items() if k != "epoch"))

    if not args.no_best_ckpt and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"[BEST-CKPT] Restored epoch {best_epoch} (val_loss={best_val_loss:.5f})")

    # Comprehensive Multi-Axis Evaluation on strictly disjoint test_id & test_ood
    model.eval()
    energy_limit: float | None = None
    use_barrier = bool(args.use_barrier)
    if use_barrier and isinstance(model, PortHamiltonianPDEWorldModel):
        with torch.no_grad():
            u_samp = train_split["u"][:64]
            u_samp_flat = u_samp.reshape(-1, *u_samp.shape[2:]).to(device)
            z_samp = model.encode_privileged(u_samp_flat)
            h_vals = model.hamiltonian(z_samp)
            energy_limit = float(1.25 * torch.quantile(h_vals.float(), 0.99).item())

    test_id_split = data["test_id"] if "test_id" in data else data["val_id"]
    test_ood_split = data["test_ood"] if "test_ood" in data else data["val_ood"]
    n_test_id = min(64, int(test_id_split["u"].shape[0]))
    n_test_ood = min(64, int(test_ood_split["u"].shape[0]))

    id_u0 = test_id_split["u"][:n_test_id, 0].to(device)
    raw_goal = test_id_split.get("eval_goal_u")
    if raw_goal is not None:
        id_goal = (raw_goal[:n_test_id, -1] if raw_goal.ndim == test_id_split["u"].ndim else raw_goal[:n_test_id]).to(device)
    else:
        id_goal = test_id_split["u"][:n_test_id, -1].to(device)
    raw_decorr_goal = test_id_split.get("eval_goal_decorr_u")
    id_goal_decorr = (
        (
            raw_decorr_goal[:n_test_id, -1]
            if raw_decorr_goal.ndim == test_id_split["u"].ndim
            else raw_decorr_goal[:n_test_id]
        ).to(device)
        if raw_decorr_goal is not None
        else None
    )
    id_fp = test_id_split["forcing_params"][:n_test_id].to(device) if test_id_split.get("forcing_params") is not None else None
    id_noise = test_id_split.get("eval_noise")
    id_drop50 = test_id_split.get("eval_drop50_mask")
    id_block_drop = test_id_split.get("eval_block_drop_mask")

    ood_u0 = test_ood_split["u"][:n_test_ood, 0].to(device)
    ood_fp = test_ood_split["forcing_params"][:n_test_ood].to(device) if test_ood_split.get("forcing_params") is not None else None
    ood_noise = test_ood_split.get("eval_noise")

    horizon = int(meta["horizon"])
    n_sensors = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])

    # 1. ID Closed-Loop Control (paired noise + paired CEM RNG + collect deployed states)
    id_ctrl = evaluate_closed_loop_control(
        env,
        model,
        args.method,
        id_u0,
        horizon,
        n_sensors,
        noise_std,
        objective="stabilize",
        energy_limit=energy_limit,
        forcing_params=id_fp,
        eval_noise=id_noise,
        cem_seed=args.seed * 100 + 1,
        sensor_coords=sensor_coords,
        collect_trajs=True,
        planner_cost=args.planner_cost,
        mpc_mode=args.mpc_mode,
        plan_horizon=args.plan_horizon,
        grad_steps=args.grad_steps,
    )
    deployed_pack = id_ctrl.pop("_collected", None)

    # 2. Zero-Shot Target-Energy Switch
    zs_energy_ctrl = evaluate_closed_loop_control(
        env,
        model,
        args.method,
        id_u0,
        horizon,
        n_sensors,
        noise_std,
        objective="target_energy",
        energy_limit=energy_limit,
        forcing_params=id_fp,
        eval_noise=id_noise,
        cem_seed=args.seed * 100 + 2,
        sensor_coords=sensor_coords,
        planner_cost=args.planner_cost,
        mpc_mode=args.mpc_mode,
        plan_horizon=args.plan_horizon,
        grad_steps=args.grad_steps,
    )
    # 3. Zero-Shot Goal-Field Tracking
    zs_goal_ctrl = evaluate_closed_loop_control(
        env,
        model,
        args.method,
        id_u0,
        horizon,
        n_sensors,
        noise_std,
        objective="goal",
        target_states=id_goal,
        energy_limit=energy_limit,
        forcing_params=id_fp,
        eval_noise=id_noise,
        cem_seed=args.seed * 100 + 3,
        sensor_coords=sensor_coords,
        planner_cost=args.planner_cost,
        mpc_mode=args.mpc_mode,
        plan_horizon=args.plan_horizon,
        grad_steps=args.grad_steps,
    )
    # 3b. Zero-Shot Decorrelated Physical-Space Goal Tracking (decoder MSE against independent goal)
    zs_goal_phys_ctrl: Dict[str, object] = {}
    if id_goal_decorr is not None:
        zs_goal_phys_ctrl = evaluate_closed_loop_control(
            env,
            model,
            args.method,
            id_u0,
            horizon,
            n_sensors,
            noise_std,
            objective="goal_phys",
            target_states=id_goal_decorr,
            energy_limit=energy_limit,
            forcing_params=id_fp,
            eval_noise=id_noise,
            cem_seed=args.seed * 100 + 6,
            sensor_coords=sensor_coords,
            planner_cost=args.planner_cost,
            mpc_mode=args.mpc_mode,
            plan_horizon=args.plan_horizon,
            grad_steps=args.grad_steps,
        )
    # 4. 50% Runtime Sensor Dropout Stress Test (paired dropout masks + noise)
    dropout_ctrl = evaluate_closed_loop_control(
        env,
        model,
        args.method,
        id_u0,
        horizon,
        n_sensors,
        noise_std,
        objective="stabilize",
        sensor_dropout_prob=0.5,
        energy_limit=energy_limit,
        forcing_params=id_fp,
        eval_noise=id_noise,
        eval_drop50_mask=id_drop50,
        cem_seed=args.seed * 100 + 4,
        sensor_coords=sensor_coords,
        planner_cost=args.planner_cost,
        mpc_mode=args.mpc_mode,
        plan_horizon=args.plan_horizon,
        grad_steps=args.grad_steps,
    )
    # 4b. Consecutive Blackout Sensor Outage Stress Test
    block_blackout_ctrl: Dict[str, object] = {}
    if id_block_drop is not None:
        block_blackout_ctrl = evaluate_closed_loop_control(
            env,
            model,
            args.method,
            id_u0,
            horizon,
            n_sensors,
            noise_std,
            objective="stabilize",
            sensor_dropout_prob=0.5,
            energy_limit=energy_limit,
            forcing_params=id_fp,
            eval_noise=id_noise,
            eval_drop50_mask=id_block_drop,
            cem_seed=args.seed * 100 + 7,
            sensor_coords=sensor_coords,
            planner_cost=args.planner_cost,
            mpc_mode=args.mpc_mode,
            plan_horizon=args.plan_horizon,
            grad_steps=args.grad_steps,
        )
    # 5. OOD Physical Parameter Transfer
    ood_ctrl = evaluate_closed_loop_control(
        env,
        model,
        args.method,
        ood_u0,
        horizon,
        n_sensors,
        noise_std,
        objective="stabilize",
        param_override=float(meta["ood_param"]),
        energy_limit=energy_limit,
        forcing_params=ood_fp,
        eval_noise=ood_noise,
        cem_seed=args.seed * 100 + 5,
        sensor_coords=sensor_coords,
        planner_cost=args.planner_cost,
        mpc_mode=args.mpc_mode,
        plan_horizon=args.plan_horizon,
        grad_steps=args.grad_steps,
    )
    # 5c. Non-Stationary Continuous Forcing Drift Split (ns2d_jets_switch)
    drift_ctrl: Dict[str, object] = {}
    if data.get("test_drift") is not None:
        drift_split = data["test_drift"]
        n_drift = min(64, int(drift_split["u"].shape[0]))
        drift_u0 = drift_split["u"][:n_drift, 0].to(device)
        drift_fp = drift_split["forcing_params"][:n_drift].to(device) if drift_split.get("forcing_params") is not None else None
        drift_noise = drift_split.get("eval_noise")
        drift_ctrl = evaluate_closed_loop_control(
            env,
            model,
            args.method,
            drift_u0,
            horizon,
            n_sensors,
            noise_std,
            objective="stabilize",
            energy_limit=energy_limit,
            forcing_params=drift_fp,
            eval_noise=drift_noise,
            cem_seed=args.seed * 100 + 8,
            sensor_coords=sensor_coords,
            planner_cost=args.planner_cost,
            mpc_mode=args.mpc_mode,
            plan_horizon=args.plan_horizon,
            grad_steps=args.grad_steps,
        )

    # 5b. Route B Causal History-Shuffle Control & Pre/Post Update Field Audit
    shuffled_history_ctrl: Dict[str, object] = {}
    filter_audit: Dict[str, float] = {}
    if isinstance(model, PortHamiltonianPDEWorldModel):
        shuffled_history_ctrl = evaluate_closed_loop_control(
            env,
            model,
            args.method,
            id_u0,
            horizon,
            n_sensors,
            noise_std,
            objective="stabilize",
            energy_limit=energy_limit,
            forcing_params=id_fp,
            eval_noise=id_noise,
            shuffle_history=True,
            cem_seed=args.seed * 100 + 1,
            sensor_coords=sensor_coords,
            planner_cost=args.planner_cost,
            mpc_mode=args.mpc_mode,
            plan_horizon=args.plan_horizon,
            grad_steps=args.grad_steps,
        )
        n_fa = min(16, n_test_id)
        filter_audit = evaluate_filter_field_audit(
            env,
            model,
            id_u0[:n_fa],
            steps=min(20, horizon),
            num_sensors=n_sensors,
            noise_std=noise_std,
            forcing_params=id_fp[:n_fa] if id_fp is not None else None,
            eval_noise=id_noise[:n_fa] if id_noise is not None else None,
            eval_drop50_mask=id_drop50[:n_fa] if id_drop50 is not None else None,
            eval_block_drop_mask=id_block_drop[:n_fa] if id_block_drop is not None else None,
            sensor_coords=sensor_coords,
        )

    # 6. Held-out Multi-Horizon Action-Gradient Audit (full [B, H, A] sequences, with & without action penalty)
    audit_split = data["audit"]
    n_audit = min(32, int(audit_split["u"].shape[0]))
    audit_u = audit_split["u"][:n_audit].to(device)
    audit_a = audit_split["a"][:n_audit].to(device)
    audit_fp = audit_split["forcing_params"][:n_audit].to(device) if audit_split.get("forcing_params") is not None else None

    grad_audit_multi: Dict[str, Dict[str, float]] = {}
    for h_audit in (1, 3, 6):
        if h_audit == 1:
            audit_seq = audit_a.unsqueeze(1)
        else:
            aud_gen = torch.Generator(device="cpu").manual_seed(2027 + h_audit)
            tail = (torch.rand(n_audit, h_audit - 1, env.action_dim, generator=aud_gen) * 2.0 - 1.0) * 0.8
            audit_seq = torch.cat([audit_a.unsqueeze(1), tail.to(device)], dim=1)
        grad_audit_multi[f"h{h_audit}"] = audit_action_gradients(
            env,
            audit_u,
            audit_seq,
            _make_horizon_cost_fn(
                env, model, h_audit, include_action_penalty=True, planner_cost=args.planner_cost
            ),
            horizon=h_audit,
            objective="stabilize",
            forcing_params=audit_fp,
            include_action_penalty=True,
        )
        grad_audit_multi[f"h{h_audit}_no_pen"] = audit_action_gradients(
            env,
            audit_u,
            audit_seq,
            _make_horizon_cost_fn(
                env, model, h_audit, include_action_penalty=False, planner_cost=args.planner_cost
            ),
            horizon=h_audit,
            objective="stabilize",
            forcing_params=audit_fp,
            include_action_penalty=False,
        )
    grad_audit = grad_audit_multi["h1"]

    # 6b. Deployed Multi-Horizon Action-Gradient Audit stratified uniformly across early/mid/late rollout steps
    grad_audit_deployed: Dict[str, Dict[str, float]] = {}
    if isinstance(deployed_pack, dict):
        n_total_dep = deployed_pack["states"].shape[0]
        n_take = min(36, n_total_dep)
        dep_idx = torch.linspace(0, n_total_dep - 1, n_take, dtype=torch.long)
        dep_s = deployed_pack["states"][dep_idx]
        dep_a0 = deployed_pack["actions"][dep_idx]
        dep_aseq = deployed_pack["action_seqs"][dep_idx] if deployed_pack.get("action_seqs") is not None else None
        dep_mu = deployed_pack["mus"][dep_idx] if deployed_pack.get("mus") is not None else None
        dep_w = deployed_pack["ws"][dep_idx] if deployed_pack.get("ws") is not None else None
        dep_fp = deployed_pack["forcing_params"][dep_idx] if deployed_pack.get("forcing_params") is not None else None
        dep_fp_seq = deployed_pack["fp_seqs"][dep_idx] if deployed_pack.get("fp_seqs") is not None else None
        for h_audit in (1, 3, 6):
            if dep_aseq is not None and dep_aseq.shape[1] >= h_audit:
                dep_seq = dep_aseq[:, :h_audit]
            elif h_audit == 1:
                dep_seq = dep_a0.unsqueeze(1)
            else:
                dep_gen = torch.Generator(device="cpu").manual_seed(3027 + h_audit)
                tail = (torch.rand(n_take, h_audit - 1, env.action_dim, generator=dep_gen) * 2.0 - 1.0) * 0.8
                dep_seq = torch.cat([dep_a0.unsqueeze(1), tail.to(device)], dim=1)
            fp_audit = (
                dep_fp_seq[:, :h_audit]
                if (dep_fp_seq is not None and dep_fp_seq.shape[1] >= h_audit)
                else dep_fp
            )
            grad_audit_deployed[f"h{h_audit}"] = audit_action_gradients(
                env,
                dep_s,
                dep_seq,
                _make_horizon_cost_fn(
                    env,
                    model,
                    h_audit,
                    latent_override=dep_mu,
                    w_dist_override=dep_w,
                    include_action_penalty=True,
                    planner_cost=args.planner_cost,
                ),
                horizon=h_audit,
                objective="stabilize",
                forcing_params=fp_audit,
                include_action_penalty=True,
            )
            grad_audit_deployed[f"h{h_audit}_no_pen"] = audit_action_gradients(
                env,
                dep_s,
                dep_seq,
                _make_horizon_cost_fn(
                    env,
                    model,
                    h_audit,
                    latent_override=dep_mu,
                    w_dist_override=dep_w,
                    include_action_penalty=False,
                    planner_cost=args.planner_cost,
                ),
                horizon=h_audit,
                objective="stabilize",
                forcing_params=fp_audit,
                include_action_penalty=False,
            )

    # 7. 100-Step Long Rollout & Sparse Assimilation Stability
    n_long = min(8, n_test_id)
    long_rollout = evaluate_passive_long_rollout(
        env,
        model,
        id_u0[:n_long],
        steps=100,
        num_sensors=n_sensors,
        noise_std=noise_std,
        sparse_assimilate=isinstance(model, PortHamiltonianPDEWorldModel),
        forcing_params=id_fp[:n_long] if id_fp is not None else None,
        sensor_coords=sensor_coords,
    )

    # 8. Synchronized Batch=1 Latency Benchmark (p50 / p95)
    latency_b1 = measure_batch1_latency(
        env,
        model,
        args.method,
        id_u0,
        n_sensors,
        noise_std,
        energy_limit=energy_limit,
        planner_cost=args.planner_cost,
        mpc_mode=args.mpc_mode,
        plan_horizon=args.plan_horizon,
        grad_steps=args.grad_steps,
        sensor_coords=sensor_coords,
    )

    # 9. Optional PDEBench 2D passive spectral benchmark
    pdebench_metrics = {}
    if args.pdebench_h5 is not None and args.pdebench_h5.exists() and env_name in ("ns2d_turb", "ns2d_phase"):
        pb_trajs = load_pdebench_2d_trajectories(args.pdebench_h5, max_trajectories=16, max_steps=51, downsample=2).to(device)
        if pb_trajs.shape[2] >= 1:
            pb_u = pb_trajs[:, :, :1]
            with torch.no_grad():
                if isinstance(model, ActPDEJEPA):
                    z0_pb, _, _ = model.encode(pb_u[:, 0])
                    z_pred_pb = model.rollout_latent(z0_pb, torch.zeros(pb_u.shape[0], pb_u.shape[1] - 1, env.action_dim, device=device))
                    z_tgt_pb, _, _ = model.encode(pb_u[:, 1:].reshape(-1, *pb_u.shape[2:]))
                    z_tgt_pb = z_tgt_pb.view_as(z_pred_pb)
                    pdebench_metrics["pb_latent_rel_l2"] = float(((z_pred_pb - z_tgt_pb).norm(dim=-1) / z_tgt_pb.norm(dim=-1).clamp(min=1e-6)).mean().item())
                elif isinstance(model, PortHamiltonianPDEWorldModel):
                    z0_pb = model.encode_privileged(pb_u[:, 0])
                    mask_pb = create_sparse_sensor_mask(pb_u[:, 0].shape[1:], keep_ratio=0.1, device=device)
                    _ = mask_pb
                    z_pred_pb = model.rollout_latent(z0_pb, torch.zeros(pb_u.shape[0], pb_u.shape[1] - 1, env.action_dim, device=device))
                    u_pred_pb = model.decode(z_pred_pb.reshape(-1, model.latent_dim)).view_as(pb_u[:, 1:])
                    pdebench_metrics["pb_spec_log_err"] = float(spectral_log_error(u_pred_pb[:, -1], pb_u[:, -1]).item())

    summary = {
        "env": env_name,
        "method": args.method,
        "seed": args.seed,
        "dt": args.dt,
        "warmup_epochs": args.warmup_epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "route_b_version": 3 if (isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "route_b_v3", False)) else (2 if getattr(model, "filter_v2", False) else 1),
        "pod_anchored": bool(getattr(model, "pod_anchored", False)),
        "latent_dim": int(getattr(model, "latent_dim", 0)),
        "gal_kj": getattr(model, "gal_kj", None),
        "gal_kr": getattr(model, "gal_kr", None),
        "s_pos_saturate": getattr(model, "s_pos_saturate", None),
        "s_pos_placement": getattr(model, "s_pos_placement", None),
        "zero_residual": getattr(model, "zero_residual", None),
        "filter_mode": getattr(model, "filter_mode", None),
        "train_subsize": args.train_subsize,
        "rank": getattr(model, "rank", None),
        "planner_cost": args.planner_cost,
        "mpc_mode": args.mpc_mode,
        "plan_horizon": int(args.plan_horizon),
        "grad_steps": int(args.grad_steps),
        "dynamics_structure": getattr(model, "dynamics_structure", None),
        "grad_isolation": getattr(model, "grad_isolation", None),
        "use_disturbance_port": getattr(model, "use_disturbance_port", None),
        "disturbance_dim": getattr(model, "disturbance_dim", None),
        "delta_max": getattr(model, "delta_max", None),
        "use_barrier": bool(use_barrier),
        "energy_limit": energy_limit,
        "dataset_sha256": meta.get("dataset_sha256"),
        "sensor_layout": meta.get("sensor_layout"),
        "num_params": num_params,
        "eval_split": "test_id/test_ood" if "test_id" in data else "val_id/val_ood",
        "id_control": id_ctrl,
        "zero_shot_energy_control": zs_energy_ctrl,
        "zero_shot_goal_control": zs_goal_ctrl,
        "zero_shot_goal_phys_control": zs_goal_phys_ctrl,
        "sensor_dropout_50pct": dropout_ctrl,
        "block_blackout_control": block_blackout_ctrl,
        "ood_control": ood_ctrl,
        "drift_control": drift_ctrl,
        "shuffled_history_control": shuffled_history_ctrl,
        "filter_field_audit": filter_audit,
        "action_gradient_audit": grad_audit,
        "action_gradient_audit_multi_horizon": grad_audit_multi,
        "action_gradient_audit_deployed": grad_audit_deployed,
        "long_rollout_100step": long_rollout,
        "latency_batch1": latency_b1,
        "pdebench": pdebench_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "meta": meta, "summary": summary}, run_dir / "checkpoint.pt")
    print(f"[FINISHED] {args.method} on {env_name} -> {run_dir / 'summary.json'}")
    compact = {
        k: (
            {nk: nv for nk, nv in v.items() if not nk.startswith("per_traj_")}
            if isinstance(v, dict)
            else v
        )
        for k, v in summary.items()
        if k not in ("action_gradient_audit_multi_horizon", "action_gradient_audit_deployed")
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
