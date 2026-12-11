#!/usr/bin/env python3
"""Generate strictly matched-solver-budget datasets for Route A, Route B, and baselines.

Crucial fairness design (Reviewer #2 protection):
- Standard offline baselines receive 100% of the solver step budget as trajectories.
- ActPDE-JEPA receives 95% trajectory budget + 5% O(2) Rademacher directional
  perturbation pairs, so TOTAL high-fidelity solver calls are strictly equal.
- Every trajectory simultaneously logs privileged full fields u_t, physical
  observables q_t, and sparse noisy sensor packets y_t (4/8/16 probes) for Route B.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything


def _sample_exploratory_actions(
    batch_size: int,
    steps: int,
    action_dim: int,
    device: torch.device,
    bound: float = 1.2,
) -> torch.Tensor:
    """Mix smooth sinusoidal sweeps and Ornstein-Uhlenbeck perturbations for rich coverage."""
    t = torch.linspace(0.0, 2.0 * math.pi, steps, device=device).view(1, steps, 1)
    freq = torch.randint(1, 5, (batch_size, 1, action_dim), device=device).float()
    phase = torch.rand(batch_size, 1, action_dim, device=device) * (2.0 * math.pi)
    amp = (torch.rand(batch_size, 1, action_dim, device=device) * 0.8 + 0.2) * bound
    smooth = amp * torch.sin(freq * t + phase)
    noise = 0.25 * bound * torch.randn(batch_size, steps, action_dim, device=device)
    return (smooth + noise).clamp(-bound, bound)


@torch.no_grad()
def collect_trajectories(
    env,
    num_trajs: int,
    horizon: int,
    device: torch.device,
    num_sensors: int = 8,
    noise_std: float = 0.02,
    param_override: float | None = None,
    batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    u_chunks, a_chunks, q_chunks, y_chunks, m_chunks = [], [], [], [], []
    for start in range(0, num_trajs, batch_size):
        bs = min(batch_size, num_trajs - start)
        u = env.sample_initial_state(bs, device=device)
        a_seq = _sample_exploratory_actions(bs, horizon, env.action_dim, device=device)

        u_list = [u.cpu()]
        q_list = [env.compute_functionals(u).cpu()]
        y0, m0 = env.observe_sparse(u, num_sensors=num_sensors, noise_std=noise_std)
        y_list = [y0.cpu()]
        m_list = [m0.cpu()]

        for k in range(horizon):
            u = env.step(u, a_seq[:, k], param_override=param_override)
            u_list.append(u.cpu())
            q_list.append(env.compute_functionals(u).cpu())
            yk, mk = env.observe_sparse(u, num_sensors=num_sensors, noise_std=noise_std)
            y_list.append(yk.cpu())
            m_list.append(mk.cpu())

        u_chunks.append(torch.stack(u_list, dim=1))
        a_chunks.append(a_seq.cpu())
        q_chunks.append(torch.stack(q_list, dim=1))
        y_chunks.append(torch.stack(y_list, dim=1))
        m_chunks.append(torch.stack(m_list, dim=1))

    return {
        "u": torch.cat(u_chunks, dim=0),
        "a": torch.cat(a_chunks, dim=0),
        "q": torch.cat(q_chunks, dim=0),
        "y_sparse": torch.cat(y_chunks, dim=0),
        "mask": torch.cat(m_chunks, dim=0),
    }


@torch.no_grad()
def collect_rademacher_perturbations(
    env,
    u_pool: torch.Tensor,
    a_pool: torch.Tensor,
    num_pairs: int,
    device: torch.device,
    eps: float = 1e-3,
    batch_size: int = 64,
) -> Dict[str, torch.Tensor]:
    """Collect O(2)-per-state random unit/Rademacher action perturbation pairs."""
    n_avail, t_len = a_pool.shape[0], a_pool.shape[1]
    traj_idx = torch.randint(0, n_avail, (num_pairs,))
    step_idx = torch.randint(0, t_len, (num_pairs,))

    u_sel = u_pool[traj_idx, step_idx]
    a_sel = a_pool[traj_idx, step_idx]
    # Rademacher +/-1 scaled to unit sphere norm
    v_raw = (torch.randint(0, 2, a_sel.shape, dtype=torch.float32) * 2.0 - 1.0)
    v_dir = v_raw / v_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    u_plus_chunks, u_minus_chunks = [], []
    for start in range(0, num_pairs, batch_size):
        end = min(num_pairs, start + batch_size)
        u_b = u_sel[start:end].to(device)
        a_b = a_sel[start:end].to(device)
        v_b = v_dir[start:end].to(device)
        up, um, _ = env.directional_action_perturbation(u_b, a_b, v_b, eps=eps)
        u_plus_chunks.append(up.cpu())
        u_minus_chunks.append(um.cpu())

    return {
        "u_t": u_sel,
        "a_t": a_sel,
        "v_dir": v_dir,
        "u_next_plus": torch.cat(u_plus_chunks, dim=0),
        "u_next_minus": torch.cat(u_minus_chunks, dim=0),
        "eps": torch.tensor(eps),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate matched-budget PDE-WM datasets.")
    parser.add_argument("--env", required=True, choices=["burgers1d", "ks1d", "ns2d_turb"])
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--total-trajs", type=int, default=400)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--pert-budget-frac", type=float, default=0.05)
    parser.add_argument("--pert-eps", type=float, default=0.05, help="Central FD step size for Rademacher action pairs.")
    parser.add_argument("--num-sensors", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--val-trajs", type=int, default=32)
    parser.add_argument("--audit-states", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=64, help="Grid size for ns2d_turb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)

    env_kwargs = {"resolution": args.resolution} if args.env == "ns2d_turb" else {}
    env = build_env(args.env, **env_kwargs).to(device)

    # Budget accounting:
    # Total solver step calls for baseline = total_trajs * horizon
    # For ActPDE-JEPA: 95% trajectory steps + 5% directional pairs (2 calls per pair)
    total_solver_steps = args.total_trajs * args.horizon
    pert_steps = int(round(total_solver_steps * args.pert_budget_frac))
    num_pert_pairs = max(1, pert_steps // 2)
    num_95_trajs = max(1, (total_solver_steps - 2 * num_pert_pairs) // args.horizon)

    ood_param = {"burgers1d": 0.004, "ks1d": 0.121, "ns2d_turb": 250.0}[args.env]

    print(
        f"[{args.env}] device={device} | 100% trajs={args.total_trajs} ({total_solver_steps} steps) | "
        f"Matched-Budget 95% trajs={num_95_trajs} + {num_pert_pairs} Rademacher pairs "
        f"({num_95_trajs*args.horizon + 2*num_pert_pairs} total steps)"
    )

    train_100 = collect_trajectories(
        env, args.total_trajs, args.horizon, device, num_sensors=args.num_sensors, noise_std=args.noise_std
    )
    train_95 = {k: v[:num_95_trajs].clone() for k, v in train_100.items()}
    pert_5 = collect_rademacher_perturbations(
        env, train_95["u"], train_95["a"], num_pert_pairs, device, eps=args.pert_eps
    )

    val_id = collect_trajectories(
        env, args.val_trajs, args.horizon, device, num_sensors=args.num_sensors, noise_std=args.noise_std
    )
    val_ood = collect_trajectories(
        env,
        args.val_trajs,
        args.horizon,
        device,
        num_sensors=args.num_sensors,
        noise_std=args.noise_std,
        param_override=ood_param,
    )

    evolved_pool = val_id["u"][:, ::4].reshape(-1, *val_id["u"].shape[2:])
    perm = torch.randperm(evolved_pool.shape[0])[: args.audit_states]
    audit_u = evolved_pool[perm]
    audit_a = torch.zeros(audit_u.shape[0], env.action_dim)

    out_path = args.out_dir / f"{args.env}_dataset.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "env": args.env,
            "horizon": args.horizon,
            "total_solver_steps": total_solver_steps,
            "num_100_trajs": args.total_trajs,
            "num_95_trajs": num_95_trajs,
            "num_pert_pairs": num_pert_pairs,
            "pert_eps": args.pert_eps,
            "num_sensors": args.num_sensors,
            "noise_std": args.noise_std,
            "ood_param": ood_param,
            "action_dim": env.action_dim,
            "observable_dim": env.observable_dim,
            "spatial_dim": env.spatial_dim,
            "spatial_shape": tuple(train_100["u"].shape[3:]),
            "channels": int(train_100["u"].shape[2]),
        },
        "train_100": train_100,
        "train_95": train_95,
        "pert_5": pert_5,
        "val_id": val_id,
        "val_ood": val_ood,
        "audit": {"u": audit_u, "a": audit_a},
    }
    torch.save(payload, out_path)
    meta_path = args.out_dir / f"{args.env}_meta.json"
    meta_path.write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")
    print(f"Saved dataset -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
