#!/usr/bin/env python3
"""Generate strictly matched-solver-budget, leak-free datasets for Wave-4.

Key guarantees:
- Strict split separation:
  - `train_100` (400 trajs) and `train_95` (380 trajs) + `pert_5` (strictly matched solver calls)
  - `val_id` (32 trajs): used ONLY for checkpoint selection / hyperparameter validation
  - `test_id` (64 trajs): strictly held-out test trajectories with pre-sampled paired eval_noise & eval_drop50_mask
  - `test_ood` (64 trajs): strictly held-out OOD-parameter test trajectories with pre-sampled eval_noise
  - `audit` (64 evolved states + non-zero actions): drawn strictly from `test_id`
- Supports `ns2d_phase` per-episode randomized forcing phase/amplitude stored as `forcing_params`.
"""

from __future__ import annotations

import argparse
import hashlib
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


def _step_with_forcing(env, u: torch.Tensor, a: torch.Tensor, k: int, fp: torch.Tensor | None, param_override: float | None):
    fp_k = fp[:, k] if (fp is not None and fp.ndim == 3) else fp
    return env.step(u, a, param_override=param_override, forcing_params=fp_k)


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
    include_eval_masks: bool = False,
    burnin_steps: int = 0,
    forcing_mode: str = "jump",
) -> Dict[str, torch.Tensor]:
    u_chunks, a_chunks, q_chunks, y_chunks, m_chunks = [], [], [], [], []
    fp_chunks, sw_chunks = [], []
    has_sched = hasattr(env, "sample_forcing_schedule")
    has_fp = hasattr(env, "sample_forcing_params")
    for start in range(0, num_trajs, batch_size):
        bs = min(batch_size, num_trajs - start)
        u = env.sample_initial_state(bs, device=device)
        a_seq = _sample_exploratory_actions(bs, horizon, env.action_dim, device=device)
        if has_sched:
            fp, sw = env.sample_forcing_schedule(bs, horizon, device=device, mode=forcing_mode)
        elif has_fp:
            fp, sw = env.sample_forcing_params(bs, device=device), None
        else:
            fp, sw = None, None

        if burnin_steps > 0:
            zero_a = torch.zeros(bs, env.action_dim, device=device)
            for _ in range(burnin_steps):
                u = _step_with_forcing(env, u, zero_a, 0, fp, param_override)

        u_list = [u.cpu()]
        q_list = [env.compute_functionals(u).cpu()]
        y0, m0 = env.observe_sparse(u, num_sensors=num_sensors, noise_std=noise_std)
        y_list = [y0.cpu()]
        m_list = [m0.cpu()]

        for k in range(horizon):
            u = _step_with_forcing(env, u, a_seq[:, k], k, fp, param_override)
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
        if fp is not None:
            fp_chunks.append(fp.cpu())
        if sw is not None:
            sw_chunks.append(sw.cpu())

    out: Dict[str, torch.Tensor] = {
        "u": torch.cat(u_chunks, dim=0),
        "a": torch.cat(a_chunks, dim=0),
        "q": torch.cat(q_chunks, dim=0),
        "y_sparse": torch.cat(y_chunks, dim=0),
        "mask": torch.cat(m_chunks, dim=0),
    }
    if fp_chunks:
        out["forcing_params"] = torch.cat(fp_chunks, dim=0)
    if sw_chunks:
        out["switch_step"] = torch.cat(sw_chunks, dim=0)

    if include_eval_masks:
        obs_dim = out["y_sparse"].shape[-1]
        out["eval_noise"] = torch.randn(num_trajs, horizon + 1, obs_dim) * float(noise_std)
        out["eval_drop50_mask"] = (torch.rand(num_trajs, horizon + 1, obs_dim) > 0.5).float()

        # Consecutive sensor blackout block matching ~50% total missingness across horizon
        blk_len = max(1, horizon // 2)
        blk_mask = torch.ones(num_trajs, horizon + 1, obs_dim)
        low_t = min(max(2, horizon // 4), max(2, horizon + 1 - blk_len))
        high_excl = max(low_t + 1, horizon + 2 - blk_len)
        t_starts = torch.randint(low_t, high_excl, (num_trajs,))
        for idx in range(num_trajs):
            ts = int(t_starts[idx].item())
            blk_mask[idx, ts : min(horizon + 1, ts + blk_len)] = 0.0
        out["eval_block_drop_mask"] = blk_mask

        # Legacy trajectory-coupled goal (kept for reference only) and strictly decorrelated reachable goal
        out["eval_goal_u"] = out["u"][:, -1].clone()
        decorr_chunks = []
        for start in range(0, num_trajs, batch_size):
            bs = min(batch_size, num_trajs - start)
            ug = env.sample_initial_state(bs, device=device)
            ag = _sample_exploratory_actions(bs, horizon, env.action_dim, device=device) * 0.6
            if has_sched:
                fpg, _ = env.sample_forcing_schedule(bs, horizon, device=device, mode=forcing_mode)
            elif has_fp:
                fpg = env.sample_forcing_params(bs, device=device)
            else:
                fpg = None
            if burnin_steps > 0:
                zero_ag = torch.zeros(bs, env.action_dim, device=device)
                for _ in range(burnin_steps):
                    ug = _step_with_forcing(env, ug, zero_ag, 0, fpg, param_override)
            for k in range(horizon):
                ug = _step_with_forcing(env, ug, ag[:, k], k, fpg, param_override)
            decorr_chunks.append(ug.cpu())
        out["eval_goal_decorr_u"] = torch.cat(decorr_chunks, dim=0)
    return out


@torch.no_grad()
def collect_rademacher_perturbations(
    env,
    u_pool: torch.Tensor,
    a_pool: torch.Tensor,
    num_pairs: int,
    device: torch.device,
    eps: float = 0.05,
    forcing_params_pool: torch.Tensor | None = None,
    batch_size: int = 64,
) -> Dict[str, torch.Tensor]:
    """Collect O(2)-per-state random unit/Rademacher action perturbation pairs."""
    n_avail, t_len = a_pool.shape[0], a_pool.shape[1]
    traj_idx = torch.randint(0, n_avail, (num_pairs,))
    step_idx = torch.randint(0, t_len, (num_pairs,))

    u_sel = u_pool[traj_idx, step_idx]
    a_sel = a_pool[traj_idx, step_idx]
    if forcing_params_pool is None:
        fp_sel = None
    elif forcing_params_pool.ndim == 3:
        fp_sel = forcing_params_pool[traj_idx, step_idx]
    else:
        fp_sel = forcing_params_pool[traj_idx]

    v_raw = torch.randint(0, 2, a_sel.shape, dtype=torch.float32) * 2.0 - 1.0
    v_dir = v_raw / v_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    u_plus_chunks, u_minus_chunks = [], []
    for start in range(0, num_pairs, batch_size):
        end = min(num_pairs, start + batch_size)
        u_b = u_sel[start:end].to(device)
        a_b = a_sel[start:end].to(device)
        v_b = v_dir[start:end].to(device)
        fp_b = fp_sel[start:end].to(device) if fp_sel is not None else None
        up, um, _ = env.directional_action_perturbation(u_b, a_b, v_b, eps=eps, forcing_params=fp_b)
        u_plus_chunks.append(up.cpu())
        u_minus_chunks.append(um.cpu())

    out: Dict[str, torch.Tensor] = {
        "u_t": u_sel,
        "a_t": a_sel,
        "v_dir": v_dir,
        "u_next_plus": torch.cat(u_plus_chunks, dim=0),
        "u_next_minus": torch.cat(u_minus_chunks, dim=0),
        "eps": torch.tensor(eps),
    }
    if fp_sel is not None:
        out["forcing_params"] = fp_sel
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate strictly matched-solver-budget, leak-free datasets.")
    parser.add_argument(
        "--env",
        required=True,
        choices=[
            "burgers1d",
            "ks1d",
            "ks1d_burnin",
            "ns2d_turb",
            "ns2d_phase",
            "ns2d_jets",
            "ns2d_jets_switch",
            "ns2d_turb_switch",
        ],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated_v4"))
    parser.add_argument("--total-trajs", type=int, default=400)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--burnin-steps", type=int, default=0)
    parser.add_argument("--pert-budget-frac", type=float, default=0.05)
    parser.add_argument("--pert-eps", type=float, default=0.05, help="Central FD step size for Rademacher action pairs.")
    parser.add_argument("--num-sensors", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--val-trajs", type=int, default=32)
    parser.add_argument("--test-trajs", type=int, default=64)
    parser.add_argument("--audit-states", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=64, help="Grid size for ns2d_turb / ns2d_phase / ns2d_jets*")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)

    eff_burnin = max(args.burnin_steps, 40) if args.env == "ks1d_burnin" else int(args.burnin_steps)
    is_2d = args.env in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    env_kwargs = {"resolution": args.resolution} if is_2d else {}
    env = build_env(args.env, **env_kwargs).to(device)

    total_solver_steps = args.total_trajs * args.horizon
    pert_steps = int(round(total_solver_steps * args.pert_budget_frac))
    num_pert_pairs = max(1, pert_steps // 2)
    num_95_trajs = max(1, (total_solver_steps - 2 * num_pert_pairs) // args.horizon)

    ood_param = {
        "burgers1d": 0.004,
        "ks1d": 0.121,
        "ks1d_burnin": 0.121,
        "ns2d_turb": 250.0,
        "ns2d_phase": 250.0,
        "ns2d_jets": 250.0,
        "ns2d_jets_switch": 250.0,
        "ns2d_turb_switch": 2000.0,
    }[args.env]

    print(
        f"[{args.env}] device={device} | 100% trajs={args.total_trajs} ({total_solver_steps} steps) | "
        f"burnin={eff_burnin} | val={args.val_trajs} test={args.test_trajs}"
    )

    train_100 = collect_trajectories(
        env, args.total_trajs, args.horizon, device, num_sensors=args.num_sensors, noise_std=args.noise_std, burnin_steps=eff_burnin
    )
    train_95 = {k: v[:num_95_trajs].clone() for k, v in train_100.items()}
    pert_5 = collect_rademacher_perturbations(
        env,
        train_95["u"],
        train_95["a"],
        num_pert_pairs,
        device,
        eps=args.pert_eps,
        forcing_params_pool=train_95.get("forcing_params"),
    )

    # Disjoint val (model selection ONLY) vs held-out paired test_id / test_ood / test_drift
    val_id = collect_trajectories(
        env, args.val_trajs, args.horizon, device, num_sensors=args.num_sensors, noise_std=args.noise_std, burnin_steps=eff_burnin
    )
    test_id = collect_trajectories(
        env,
        args.test_trajs,
        args.horizon,
        device,
        num_sensors=args.num_sensors,
        noise_std=args.noise_std,
        include_eval_masks=True,
        burnin_steps=eff_burnin,
        forcing_mode="jump",
    )
    test_ood = collect_trajectories(
        env,
        args.test_trajs,
        args.horizon,
        device,
        num_sensors=args.num_sensors,
        noise_std=args.noise_std,
        param_override=ood_param,
        include_eval_masks=True,
        burnin_steps=eff_burnin,
        forcing_mode="jump",
    )

    test_drift = None
    if args.env in ("ns2d_jets_switch", "ns2d_turb_switch"):
        test_drift = collect_trajectories(
            env,
            args.test_trajs,
            args.horizon,
            device,
            num_sensors=args.num_sensors,
            noise_std=args.noise_std,
            include_eval_masks=True,
            burnin_steps=eff_burnin,
            forcing_mode="drift",
        )

    # Held-out audit states drawn strictly from test_id (never val_id) with non-zero actions
    step_stride = max(1, args.horizon // 4)
    sub_steps = test_id["u"][:, ::step_stride]
    n_t, n_s = sub_steps.shape[0], sub_steps.shape[1]
    evolved_pool = sub_steps.reshape(n_t * n_s, *sub_steps.shape[2:])
    perm = torch.randperm(evolved_pool.shape[0])[: args.audit_states]
    audit_u = evolved_pool[perm]
    audit_a = (torch.rand(audit_u.shape[0], env.action_dim) * 2.0 - 1.0) * 0.8
    audit_dict: Dict[str, torch.Tensor] = {"u": audit_u, "a": audit_a}
    if "forcing_params" in test_id:
        fp_src = test_id["forcing_params"]
        if fp_src.ndim == 3:
            # Slice forcing step aligned with step_stride frames (clamped to H-1)
            idx_steps = torch.arange(0, test_id["u"].shape[1], step_stride).clamp(max=fp_src.shape[1] - 1)
            fp_sub = fp_src[:, idx_steps]  # [N_test, S, 3]
            audit_dict["forcing_params"] = fp_sub.reshape(n_t * n_s, -1)[perm]
        else:
            fp_exp = fp_src.unsqueeze(1).expand(n_t, n_s, -1).reshape(n_t * n_s, -1)
            audit_dict["forcing_params"] = fp_exp[perm]

    out_path = args.out_dir / f"{args.env}_dataset.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "env": args.env,
            "horizon": args.horizon,
            "burnin_steps": eff_burnin,
            "total_solver_steps": total_solver_steps,
            "num_100_trajs": args.total_trajs,
            "num_95_trajs": num_95_trajs,
            "num_pert_pairs": num_pert_pairs,
            "pert_eps": args.pert_eps,
            "num_sensors": args.num_sensors,
            "noise_std": args.noise_std,
            "num_val_trajs": args.val_trajs,
            "num_test_trajs": args.test_trajs,
            "ood_param": ood_param,
            "action_dim": env.action_dim,
            "observable_dim": env.observable_dim,
            "spatial_dim": env.spatial_dim,
            "spatial_shape": tuple(train_100["u"].shape[3:]),
            "channels": int(train_100["u"].shape[2]),
            "has_forcing_params": "forcing_params" in train_100,
        },
        "train_100": train_100,
        "train_95": train_95,
        "pert_5": pert_5,
        "val_id": val_id,
        "test_id": test_id,
        "test_ood": test_ood,
        "audit": audit_dict,
    }
    if test_drift is not None:
        payload["test_drift"] = test_drift
    torch.save(payload, out_path)
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    payload["meta"]["dataset_sha256"] = sha256
    torch.save(payload, out_path)
    meta_path = args.out_dir / f"{args.env}_meta.json"
    meta_path.write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")
    print(f"Saved dataset -> {out_path} (sha256={sha256[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
