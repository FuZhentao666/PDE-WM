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


def build_method(method: str, meta: dict, device: torch.device, dt: float = 0.2):
    sdim = int(meta["spatial_dim"])
    sshape = tuple(meta["spatial_shape"])
    adim = int(meta["action_dim"])
    qdim = int(meta["observable_dim"])
    ch = int(meta["channels"])
    obs_dim = int(meta["num_sensors"]) * ch

    if method == "act_jepa":
        return ActPDEJEPA(sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=True, use_idm=True).to(device)
    if method == "act_jepa_no_sens":
        return ActPDEJEPA(sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=False, use_idm=True).to(device)
    if method == "act_jepa_no_idm":
        return ActPDEJEPA(sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_sens=True, use_idm=False).to(device)
    if method == "act_jepa_no_bands":
        return ActPDEJEPA(sdim, adim, qdim, ch, num_bands=1, band_dim=128, use_sens=True, use_idm=True).to(device)
    if method == "lewm_pde":
        return ActPDEJEPA(sdim, adim, qdim, ch, num_bands=1, band_dim=128, use_sens=False, use_idm=False).to(device)
    if method == "pdejepa_act":
        return ActPDEJEPA(
            sdim, adim, qdim, ch, num_bands=4, band_dim=32, use_geometry_proj=True, use_sens=False, use_idm=False
        ).to(device)

    if method in ("ph_wm_cayley", "ph_wm_no_barrier"):
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", dt_default=dt
        ).to(device)
    if method == "ph_wm_no_fenv":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", m_env=0.0, dt_default=dt
        ).to(device)
    if method == "ph_wm_no_kalman":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="cayley", dt_default=dt, use_kalman=False
        ).to(device)
    if method == "ph_dreamer_rk4":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="rk4", dt_default=dt
        ).to(device)
    if method == "unconstrained_rssm":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="unconstrained_gru", dt_default=dt
        ).to(device)
    if method == "platent_reactive":
        return PortHamiltonianPDEWorldModel(
            sdim, sshape, adim, obs_dim, qdim, ch, integrator="unconstrained_gru", reactive_policy=True, dt_default=dt
        ).to(device)

    if method == "fno_mpc":
        width = 64 if sdim == 1 else 32
        modes = 20 if sdim == 1 else 16
        return ActionFNO(sdim, adim, ch, width=width, modes=modes, n_layers=4).to(device)

    raise ValueError(f"Unknown method: {method}")


def _reconstruct_grid_from_sparse(
    u_ref: torch.Tensor, y_sparse: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Interpolate full physical field from sparse noisy (and dropped) sensor probes."""
    b, c = u_ref.shape[0], u_ref.shape[1]
    device, dtype = u_ref.device, u_ref.dtype
    s_per_ch = max(1, y_sparse.shape[1] // c)
    vals = (y_sparse * mask).view(b, c, s_per_ch).float()
    m = mask.view(b, c, s_per_ch).float()

    if u_ref.ndim == 3:
        n = u_ref.shape[-1]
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
) -> Dict[str, float]:
    """Run closed-loop control evaluation and compare paired gain against uncontrolled rollout."""
    b = init_states.shape[0]
    device = init_states.device
    mpc = GradientHybridLatentMPC(
        action_dim=env.action_dim,
        horizon=6,
        cem_samples=48,
        cem_iters=2,
        cem_elites=8,
        grad_steps=4,
        grad_lr=0.06,
        action_bound=1.2,
        energy_limit=energy_limit,
    )

    # Uncontrolled baseline rollout
    u_unc = init_states.clone()
    j_unc = torch.zeros(b, device=device)
    zero_a = torch.zeros(b, env.action_dim, device=device)
    with torch.no_grad():
        for _ in range(horizon):
            u_unc = env.step(u_unc, zero_a, param_override=param_override)
            j_unc = j_unc + env.compute_step_cost(
                u_unc, zero_a, objective=objective, target_state=target_states
            )

    # Controlled rollout
    u_ctrl = init_states.clone()
    j_ctrl = torch.zeros(b, device=device)
    latencies = []

    is_route_a = isinstance(model, ActPDEJEPA)
    is_route_b = isinstance(model, PortHamiltonianPDEWorldModel)

    z_goal = None
    if objective == "goal" and target_states is not None:
        with torch.no_grad():
            if is_route_a:
                z_goal, _, _ = model.encode(target_states)
            elif is_route_b:
                z_goal = model.encode_privileged(target_states)
            else:
                z_goal = target_states

    # Route B belief state initialization from first sparse observation
    if is_route_b:
        y0, m0 = env.observe_sparse(u_ctrl, num_sensors=num_sensors, noise_std=noise_std)
        if sensor_dropout_prob > 0:
            drop0 = (torch.rand_like(m0) > sensor_dropout_prob).float()
            y0, m0 = y0 * drop0, m0 * drop0
        with torch.no_grad():
            mu_b, logvar_b = model.belief_filter.init_belief(y0, m0)

    for step_idx in range(horizon):
        if is_route_a:
            if sensor_dropout_prob > 0:
                drop_mask = (torch.rand(b, num_sensors * u_ctrl.shape[1], device=device) > sensor_dropout_prob).float()
                yk, mk = env.observe_sparse(u_ctrl, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=drop_mask)
                u_in = _reconstruct_grid_from_sparse(u_ctrl, yk, mk)
            else:
                u_in = u_ctrl
            with torch.no_grad():
                z0, _, _ = model.encode(u_in)
            act, ms = mpc.plan_step(
                z0,
                rollout_fn=model.rollout_latent,
                readout_fn=model.predict_observables,
                objective=objective,
                z_goal=z_goal,
            )
        elif is_route_b:
            if step_idx > 0:
                drop_mask = None
                if sensor_dropout_prob > 0:
                    drop_mask = (torch.rand(b, num_sensors * u_ctrl.shape[1], device=device) > sensor_dropout_prob).float()
                yk, mk = env.observe_sparse(u_ctrl, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=drop_mask)
                with torch.no_grad():
                    mu_prior, _ = model.dynamics.forward_step(mu_b, prev_act)
                    mu_b, logvar_b = model.belief_filter.assimilate_step(mu_prior, logvar_b, prev_act, yk, mk)
            if method == "platent_reactive" and model.reactive_policy is not None:
                t0 = time.perf_counter()
                with torch.no_grad():
                    act = model.reactive_policy(mu_b) * 1.2
                ms = (time.perf_counter() - t0) * 1000.0
            else:
                act, ms = mpc.plan_step(
                    mu_b,
                    rollout_fn=model.rollout_latent,
                    readout_fn=model.predict_observables,
                    objective=objective,
                    z_goal=z_goal,
                )
            prev_act = act
        else:
            # FNO-MPC using exact environment physical functionals on both 1D and 2D fields
            if sensor_dropout_prob > 0:
                drop_mask = (torch.rand(b, num_sensors * u_ctrl.shape[1], device=device) > sensor_dropout_prob).float()
                yk, mk = env.observe_sparse(u_ctrl, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=drop_mask)
                u_in = _reconstruct_grid_from_sparse(u_ctrl, yk, mk)
            else:
                u_in = u_ctrl
            if objective == "target_energy":
                fno_cost_fn = lambda traj: (
                    env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1]) - 0.25
                ).square().mean(dim=-1)
            elif objective == "stabilize":
                fno_cost_fn = lambda traj: (
                    env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1])
                ).mean(dim=-1)
            else:
                fno_cost_fn = None

            act, ms = mpc.plan_step(
                u_in,
                rollout_fn=model.rollout_field,
                field_cost_fn=fno_cost_fn,
                objective=objective,
                z_goal=z_goal,
            )

        latencies.append(ms)
        with torch.no_grad():
            u_ctrl = env.step(u_ctrl, act, param_override=param_override)
            j_ctrl = j_ctrl + env.compute_step_cost(
                u_ctrl, act, objective=objective, target_state=target_states
            )

    paired_gain_pct = ((j_unc - j_ctrl) / j_unc.clamp(min=1e-6) * 100.0).mean().item()
    return {
        "j_uncontrolled": float(j_unc.mean().item()),
        "j_controlled": float(j_ctrl.mean().item()),
        "paired_gain_pct": float(paired_gain_pct),
        "plan_ms_per_step": float(sum(latencies) / max(1, len(latencies))),
    }


@torch.no_grad()
def evaluate_passive_long_rollout(
    env,
    model,
    init_states: torch.Tensor,
    steps: int = 100,
    num_sensors: int = 8,
    noise_std: float = 0.02,
    sparse_assimilate: bool = False,
) -> Dict[str, float]:
    """Evaluate 100-step unforced stability, energy blow-up rate, and spectral fidelity."""
    b = init_states.shape[0]
    device = init_states.device
    zero_a = torch.zeros(b, steps, env.action_dim, device=device)

    # True trajectory
    u_true = [init_states]
    u = init_states.clone()
    for k in range(steps):
        u = env.step(u, zero_a[:, k])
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
                yk, mk = env.observe_sparse(st, num_sensors=num_sensors, noise_std=noise_std)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate PDE-WM Route A / B / Baselines.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "act_jepa",
            "act_jepa_no_sens",
            "act_jepa_no_idm",
            "act_jepa_no_bands",
            "lewm_pde",
            "pdejepa_act",
            "ph_wm_cayley",
            "ph_wm_no_fenv",
            "ph_wm_no_barrier",
            "ph_wm_no_kalman",
            "ph_dreamer_rk4",
            "unconstrained_rssm",
            "platent_reactive",
            "fno_mpc",
        ],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--pdebench-h5", type=Path, default=None, help="Optional PDEBench 2D HDF5 for passive audit.")
    parser.add_argument("--no-best-ckpt", action="store_true", help="Disable best validation checkpoint restoration.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    mem_cap = apply_cuda_memory_cap(device)

    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    env_name = meta["env"]
    env_kwargs = {"resolution": meta["spatial_shape"][0]} if env_name == "ns2d_turb" else {}
    env = build_env(env_name, **env_kwargs).to(device)

    model = build_method(args.method, meta, device, dt=args.dt)

    def _lr_lambda(ep: int) -> float:
        if args.warmup_epochs > 0 and ep < args.warmup_epochs:
            return float(ep + 1) / float(args.warmup_epochs)
        progress = float(ep - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        progress = min(1.0, max(0.0, progress))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    policy_optimizer = None
    policy_scheduler = None
    if args.method == "platent_reactive" and isinstance(model, PortHamiltonianPDEWorldModel):
        wm_params = [p for n, p in model.named_parameters() if not n.startswith("reactive_policy.") and p.requires_grad]
        pol_params = [p for n, p in model.named_parameters() if n.startswith("reactive_policy.") and p.requires_grad]
        optimizer = torch.optim.AdamW(wm_params, lr=args.lr, weight_decay=1e-4)
        policy_optimizer = torch.optim.AdamW(pol_params, lr=args.lr, weight_decay=1e-4)
        policy_scheduler = torch.optim.lr_scheduler.LambdaLR(policy_optimizer, lr_lambda=_lr_lambda)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_95_split = args.method in ("act_jepa", "act_jepa_no_idm", "act_jepa_no_bands")
    train_split = data["train_95"] if use_95_split else data["train_100"]
    pert_split = data["pert_5"] if use_95_split else None

    train_ds = TensorDataset(
        train_split["u"],
        train_split["a"],
        train_split["q"],
        train_split["y_sparse"],
        train_split["mask"],
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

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
        f"device={device} mem_cap={mem_cap} train_trajs={len(train_ds)} params={num_params} dt={args.dt}"
    )

    best_val_loss = float("inf")
    best_epoch = args.epochs
    best_state = None

    # Training loop
    for epoch in range(1, args.epochs + 1):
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

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                if isinstance(model, ActPDEJEPA):
                    loss, stats = model.compute_training_loss(u_b, a_b, q_b, pert_batch=pert_b)
                elif isinstance(model, PortHamiltonianPDEWorldModel):
                    loss, stats = model.compute_training_loss(u_b, a_b, y_b, m_b, q_b)
                else:
                    loss, stats = model.compute_training_loss(u_b, a_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
                            v_loss, _ = model.compute_training_loss(u_v, a_v, q_v, pert_batch=None)
                        elif isinstance(model, PortHamiltonianPDEWorldModel):
                            v_loss, _ = model.compute_training_loss(u_v, a_v, y_v, m_v, q_v)
                        else:
                            v_loss, _ = model.compute_training_loss(u_v, a_v)
                    val_loss_sum += float(v_loss.item())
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

    # Comprehensive Multi-Axis Evaluation
    model.eval()
    energy_limit: float | None = None
    use_barrier = args.method in ("ph_wm_cayley", "ph_wm_no_fenv", "ph_wm_no_kalman")
    if use_barrier and isinstance(model, PortHamiltonianPDEWorldModel):
        with torch.no_grad():
            u_samp = train_split["u"][:64]
            u_samp_flat = u_samp.reshape(-1, *u_samp.shape[2:]).to(device)
            z_samp = model.encode_privileged(u_samp_flat)
            h_vals = model.hamiltonian(z_samp)
            energy_limit = float(1.25 * torch.quantile(h_vals.float(), 0.99).item())

    val_id_u0 = data["val_id"]["u"][:16, 0].to(device)
    val_id_goal = data["val_id"]["u"][:16, -1].to(device)
    val_ood_u0 = data["val_ood"]["u"][:16, 0].to(device)
    horizon = int(meta["horizon"])
    n_sensors = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])

    # 1. ID Closed-Loop Control
    id_ctrl = evaluate_closed_loop_control(
        env, model, args.method, val_id_u0, horizon, n_sensors, noise_std, objective="stabilize", energy_limit=energy_limit
    )
    # 2. Zero-Shot Target-Energy Switch (unseen objective at test time)
    zs_energy_ctrl = evaluate_closed_loop_control(
        env, model, args.method, val_id_u0, horizon, n_sensors, noise_std, objective="target_energy", energy_limit=energy_limit
    )
    # 3. Zero-Shot Goal-Field Tracking
    zs_goal_ctrl = evaluate_closed_loop_control(
        env, model, args.method, val_id_u0, horizon, n_sensors, noise_std, objective="goal", target_states=val_id_goal, energy_limit=energy_limit
    )
    # 4. 50% Runtime Sensor Dropout Stress Test
    dropout_ctrl = evaluate_closed_loop_control(
        env, model, args.method, val_id_u0, horizon, n_sensors, noise_std, objective="stabilize", sensor_dropout_prob=0.5, energy_limit=energy_limit
    )
    # 5. OOD Physical Parameter Transfer
    ood_ctrl = evaluate_closed_loop_control(
        env,
        model,
        args.method,
        val_ood_u0,
        horizon,
        n_sensors,
        noise_std,
        objective="stabilize",
        param_override=float(meta["ood_param"]),
        energy_limit=energy_limit,
    )
    # 6. Action Gradient Audit (Kong & Fresca 2026)
    audit_u = data["audit"]["u"][:32].to(device)
    audit_a = data["audit"]["a"][:32].to(device)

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
        return env.compute_functionals(un)[:, 0] + 0.01 * a.square().mean(dim=-1)

    grad_audit = audit_action_gradients(env, audit_u, audit_a, _model_step_cost, horizon=1, objective="stabilize")

    # 7. 100-Step Long Rollout & Sparse Assimilation Stability
    long_rollout = evaluate_passive_long_rollout(
        env,
        model,
        val_id_u0[:8],
        steps=100,
        num_sensors=n_sensors,
        noise_std=noise_std,
        sparse_assimilate=isinstance(model, PortHamiltonianPDEWorldModel),
    )

    # 8. Optional PDEBench 2D passive spectral / sparse assimilation benchmark
    pdebench_metrics = {}
    if args.pdebench_h5 is not None and args.pdebench_h5.exists() and env_name == "ns2d_turb":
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
                    _ = mask_pb  # reserved for custom sparse mask probing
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
        "num_params": num_params,
        "id_control": id_ctrl,
        "zero_shot_energy_control": zs_energy_ctrl,
        "zero_shot_goal_control": zs_goal_ctrl,
        "sensor_dropout_50pct": dropout_ctrl,
        "ood_control": ood_ctrl,
        "action_gradient_audit": grad_audit,
        "long_rollout_100step": long_rollout,
        "pdebench": pdebench_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "meta": meta, "summary": summary}, run_dir / "checkpoint.pt")
    print(f"[FINISHED] {args.method} on {env_name} -> {run_dir / 'summary.json'}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
