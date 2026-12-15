#!/usr/bin/env python3
"""External ControlGym Allen-Cahn Benchmark with exact C sensor coordinates and noise-std sweep.

Hardened fixes for Wave-4:
1. Exact sensor coordinate extraction: sensor_idx = torch.argmax(C, dim=1) passed into
   _reconstruct_grid_from_sparse so interpolated baselines use true [0, 25, 50, ..., 225] probe sites.
2. Strictly disjoint val_id (24 trajs, checkpoint selection only) vs test_id (32 trajs, reporting).
3. Configurable --noise-std (default=0.5 matching ControlGym sensor_noise_cov=0.25, also tested at 0.05).
4. Supports Route B filter ablations (ph_wm_fixed_gain, ph_wm_no_history) alongside core methods.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from pde_wm.envs.external_wrappers import make_external_gym_env
from pde_wm.models.route_a_act_jepa import ActPDEJEPA
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.utils.runtime import (
    apply_cuda_memory_cap,
    autocast_context,
    resolve_device,
    seed_everything,
)
from scripts.run_experiment import build_method, evaluate_closed_loop_control


class ControlGymAllenCahnAdapter:
    """Unified batched adapter around ControlGym's allen_cahn PDE control environment."""

    def __init__(
        self,
        horizon: int = 20,
        noise_std: float = 0.5,
        device: torch.device | str = "cpu",
        synthetic_fallback: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.noise_std = float(noise_std)
        self.horizon = int(horizon)
        self.name = "controlgym_allen_cahn"
        self.spatial_dim = 1
        self.channels = 1
        self.observable_dim = 3

        if not synthetic_fallback:
            self.raw_env = make_external_gym_env("controlgym", "allen_cahn")
            self.raw_env.reset(seed=0)
            self.n_grid = int(getattr(self.raw_env, "n_state", len(self.raw_env.state)))
            self.action_dim = int(getattr(self.raw_env, "n_action", self.raw_env.action_space.shape[0]))
            c_mat = torch.from_numpy(np.array(self.raw_env.C, dtype=np.float32, copy=True)).to(self.device)
            self.register_c(c_mat)
            q_mat = getattr(self.raw_env, "Q", None)
            r_mat = getattr(self.raw_env, "R", None)
            self.q_diag = (
                torch.from_numpy(np.array(np.diag(q_mat), dtype=np.float32, copy=True)).to(self.device)
                if q_mat is not None
                else None
            )
            self.r_diag = (
                torch.from_numpy(np.array(np.diag(r_mat), dtype=np.float32, copy=True)).to(self.device)
                if r_mat is not None
                else None
            )
            self.synthetic_fallback = False
        else:
            self.raw_env = None
            self.n_grid = 256
            self.action_dim = 3
            idx = torch.arange(0, 250, 25, dtype=torch.long)
            c_mat = torch.zeros(len(idx), self.n_grid, dtype=torch.float32, device=self.device)
            c_mat[torch.arange(len(idx)), idx] = 1.0
            self.register_c(c_mat)
            self.q_diag = None
            self.r_diag = None
            self.synthetic_fallback = True

        self.num_sensors = int(self._obs_c.shape[0])

    def register_c(self, c_mat: torch.Tensor) -> None:
        self._obs_c = c_mat.to(self.device)
        self.sensor_idx = torch.argmax(self._obs_c, dim=1).long().to(self.device)

    def to(self, device: torch.device | str):
        self.device = torch.device(device)
        self._obs_c = self._obs_c.to(self.device)
        self.sensor_idx = self.sensor_idx.to(self.device)
        if self.q_diag is not None:
            self.q_diag = self.q_diag.to(self.device)
        if self.r_diag is not None:
            self.r_diag = self.r_diag.to(self.device)
        return self

    def sample_initial_state(self, batch_size: int, device: torch.device, seed_base: int = 0) -> torch.Tensor:
        out = []
        if self.synthetic_fallback:
            x = torch.linspace(0.0, 2.0 * math.pi, self.n_grid, device=device)
            for i in range(batch_size):
                g = torch.Generator(device="cpu").manual_seed(seed_base + i)
                ph = float(torch.rand((), generator=g).item()) * 2.0 * math.pi
                u = 0.5 * torch.cos(x + ph) + 0.25 * torch.sin(2.0 * x - ph)
                out.append(u.view(1, -1))
            return torch.stack(out, dim=0)

        rng = np.random.default_rng(seed_base)
        x = np.linspace(0.0, 2.0 * math.pi, self.n_grid, endpoint=False)
        for i in range(batch_size):
            s_seed = int(rng.integers(0, 100000))
            self.raw_env.reset(seed=s_seed)
            base = np.array(self.raw_env.state, dtype=np.float32, copy=True)
            if i % 2 == 1:
                c1, c2 = rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.25)
                p1, p2 = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, 2.0 * math.pi)
                base = np.clip(base + c1 * np.sin(2.0 * x + p1) + c2 * np.cos(3.0 * x + p2), -1.5, 1.5)
            out.append(torch.from_numpy(np.array(base, dtype=np.float32, copy=True).reshape(1, self.n_grid)))
        return torch.stack(out, dim=0).to(device)

    def _step_single_np(self, s_np: np.ndarray, a_np: np.ndarray) -> np.ndarray:
        if self.synthetic_fallback:
            # Lightweight Allen-Cahn proxy solely for local CPU smoke when controlgym isn't installed
            dt = 0.05
            lap = np.roll(s_np, -1) - 2.0 * s_np + np.roll(s_np, 1)
            x = np.linspace(0.0, 2.0 * math.pi, self.n_grid, endpoint=False)
            centers = np.linspace(0.5, 5.5, self.action_dim)
            act_f = sum(a_np[k] * np.exp(-0.5 * ((x - centers[k]) / 0.5) ** 2) for k in range(self.action_dim))
            return s_np + dt * (0.2 * lap + 0.5 * (s_np - s_np ** 3) + act_f)

        self.raw_env.state = np.array(s_np, dtype=np.float64, copy=True)
        if hasattr(self.raw_env, "step_count"):
            self.raw_env.step_count = 0
        self.raw_env.step(np.asarray(a_np, dtype=np.float64))
        return np.array(self.raw_env.state, dtype=np.float32, copy=True)

    @torch.no_grad()
    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = param_override, forcing_params
        b = state.shape[0]
        s_np = state.detach().cpu().numpy().reshape(b, self.n_grid)
        a_np = action.detach().cpu().clamp(-2.0, 2.0).numpy().reshape(b, self.action_dim)
        nxt = np.stack([self._step_single_np(s_np[i], a_np[i]) for i in range(b)], axis=0)
        return torch.from_numpy(np.array(nxt, dtype=np.float32, copy=True)).to(state.device).view(b, 1, self.n_grid)

    def compute_functionals(self, state: torch.Tensor) -> torch.Tensor:
        u = state.reshape(state.shape[0], self.n_grid)
        energy = u.square().mean(dim=-1)
        ux = torch.roll(u, -1, dims=-1) - u
        grad_energy = ux.square().mean(dim=-1)
        max_abs = u.abs().amax(dim=-1)
        return torch.stack([energy, grad_energy, max_abs], dim=-1)

    def observe_sparse(
        self,
        state: torch.Tensor,
        num_sensors: int | None = None,
        noise_std: float | None = None,
        dropout_mask: torch.Tensor | None = None,
        noise_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = num_sensors
        b = state.shape[0]
        u = state.reshape(b, self.n_grid)
        c_dev = self._obs_c.to(device=state.device, dtype=state.dtype)
        vals = u @ c_dev.T  # exact C u_t at [0, 25, 50, ..., 225]
        std = self.noise_std if noise_std is None else float(noise_std)
        if noise_override is not None:
            vals = vals + noise_override.to(vals.device, dtype=vals.dtype)
        elif std > 0:
            vals = vals + std * torch.randn_like(vals)
        if dropout_mask is None:
            mask = torch.ones_like(vals)
        else:
            mask = dropout_mask.to(vals.device, dtype=vals.dtype)
            vals = vals * mask
        return vals, mask

    def compute_step_cost(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        objective: str = "stabilize",
        target_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u = state.reshape(state.shape[0], self.n_grid)
        act_pen = 0.01 * action.square().mean(dim=-1)
        if objective == "target_energy":
            e = u.square().mean(dim=-1)
            return (e - 0.25).square() + act_pen
        if objective == "goal" and target_state is not None:
            t_u = target_state.reshape(target_state.shape[0], self.n_grid)
            return (u - t_u).square().mean(dim=-1) + act_pen
        return u.square().mean(dim=-1) + act_pen


def _generate_split(
    env: ControlGymAllenCahnAdapter,
    n_trajs: int,
    horizon: int,
    seed_offset: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed_offset)
    u0 = env.sample_initial_state(n_trajs, device, seed_base=seed_offset)
    acts = (torch.rand(n_trajs, horizon, env.action_dim, generator=g) * 2.0 - 1.0) * 1.1
    acts = acts.to(device)

    u_list = [u0]
    q_list = [env.compute_functionals(u0)]
    y_clean_list = [(u0.reshape(n_trajs, env.n_grid) @ env._obs_c.T)]
    cur = u0
    for k in range(horizon):
        cur = env.step(cur, acts[:, k])
        u_list.append(cur)
        q_list.append(env.compute_functionals(cur))
        y_clean_list.append(cur.reshape(n_trajs, env.n_grid) @ env._obs_c.T)

    y_clean = torch.stack(y_clean_list, dim=1).cpu()
    eval_noise = env.noise_std * torch.randn(y_clean.shape, generator=g)
    y_sparse = y_clean + eval_noise
    mask = torch.ones_like(y_sparse)
    return {
        "u": torch.stack(u_list, dim=1).cpu(),
        "a": acts.cpu(),
        "q": torch.stack(q_list, dim=1).cpu(),
        "y_clean": y_clean,
        "y_sparse": y_sparse,
        "mask": mask,
        "eval_noise": eval_noise,
    }


def _build_pert_split(
    env: ControlGymAllenCahnAdapter,
    train_split: Dict[str, torch.Tensor],
    n_pairs: int,
    eps: float = 0.05,
    seed: int = 123,
) -> Dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    u_all = train_split["u"][:, :-1].reshape(-1, 1, env.n_grid)
    a_all = train_split["a"].reshape(-1, env.action_dim)
    idx = torch.randint(0, u_all.shape[0], (min(n_pairs, u_all.shape[0]),), generator=g)
    u_t = u_all[idx]
    a_t = a_all[idx]
    v_dir = torch.randn(a_t.shape, generator=g)
    v_dir = v_dir / v_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u_plus = env.step(u_t.to(env.device), (a_t + eps * v_dir).to(env.device)).cpu()
    u_minus = env.step(u_t.to(env.device), (a_t - eps * v_dir).to(env.device)).cpu()
    return {
        "u_t": u_t,
        "a_t": a_t,
        "v_dir": v_dir,
        "u_next_plus": u_plus,
        "u_next_minus": u_minus,
        "eps": eps,
    }


def _reapply_noise(split: Dict[str, torch.Tensor], noise_std: float, seed: int) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = dict(split)
    y_clean = split["y_clean"]
    noise = float(noise_std) * torch.randn(y_clean.shape, generator=g)
    out["y_sparse"] = y_clean + noise
    out["eval_noise"] = noise
    return out


def load_or_build_dataset(
    cache_path: Path,
    horizon: int,
    noise_std: float,
    device: torch.device,
    smoke: bool = False,
) -> tuple[ControlGymAllenCahnAdapter, Dict[str, Any]]:
    env = ControlGymAllenCahnAdapter(horizon=horizon, noise_std=noise_std, device=device, synthetic_fallback=False)

    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        env.register_c(data["meta"]["C_matrix"].to(device))
        if abs(float(data["meta"].get("noise_std", -1.0)) - float(noise_std)) > 1e-6:
            data["train_95"] = _reapply_noise(data["train_95"], noise_std, seed=101)
            data["train_100"] = _reapply_noise(data["train_100"], noise_std, seed=102)
            data["val_id"] = _reapply_noise(data["val_id"], noise_std, seed=103)
            data["test_id"] = _reapply_noise(data["test_id"], noise_std, seed=104)
            data["meta"]["noise_std"] = float(noise_std)
        return env, data

    n_train = 24 if smoke else 200
    n_val = 8 if smoke else 24
    n_test = 8 if smoke else 32

    train_full = _generate_split(env, n_train, horizon, seed_offset=1000, device=device)
    n_95 = max(4, int(round(0.95 * n_train)))
    num_pert_pairs = max(1, (n_train * horizon - n_95 * horizon) // 2)
    train_95 = {k: v[:n_95].clone() for k, v in train_full.items()}
    pert_5 = _build_pert_split(env, train_95, n_pairs=num_pert_pairs, eps=0.05, seed=2000)
    val_id = _generate_split(env, n_val, horizon, seed_offset=5000, device=device)
    test_id = _generate_split(env, n_test, horizon, seed_offset=8000, device=device)

    meta = {
        "env": "controlgym_allen_cahn",
        "spatial_dim": 1,
        "spatial_shape": [env.n_grid],
        "action_dim": env.action_dim,
        "observable_dim": env.observable_dim,
        "channels": 1,
        "num_sensors": env.num_sensors,
        "noise_std": float(noise_std),
        "horizon": horizon,
        "C_matrix": env._obs_c.cpu(),
        "sensor_idx": env.sensor_idx.cpu(),
    }
    data = {
        "meta": meta,
        "train_100": train_full,
        "train_95": train_95,
        "pert_5": pert_5,
        "val_id": val_id,
        "test_id": test_id,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    return env, data


def run_one(
    env: ControlGymAllenCahnAdapter,
    data: Dict[str, Any],
    method: str,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    seed_everything(seed)
    meta = data["meta"]
    model = build_method(method, meta, device, dt=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    warmup = min(5, max(1, epochs // 8))

    def _lr_lam(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        p = min(1.0, max(0.0, float(ep - warmup) / float(max(1, epochs - warmup))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lam)
    use_95 = method in ("act_jepa", "act_jepa_endpoints_only", "act_jepa_no_idm", "act_jepa_no_bands")
    train_sp = data["train_95"] if use_95 else data["train_100"]
    pert_sp = data["pert_5"] if use_95 else None
    val_sp = data["val_id"]
    test_sp = data["test_id"]

    train_loader = DataLoader(
        TensorDataset(train_sp["u"], train_sp["a"], train_sp["q"], train_sp["y_sparse"], train_sp["mask"]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_sp["u"], val_sp["a"], val_sp["q"], val_sp["y_sparse"], val_sp["mask"]),
        batch_size=batch_size,
        shuffle=False,
    )

    best_val = float("inf")
    best_ep = epochs
    best_state = None
    prec = "bf16" if device.type == "cuda" else "fp32"

    for ep in range(1, epochs + 1):
        model.train()
        for u_b, a_b, q_b, y_b, m_b in train_loader:
            u_b, a_b, q_b, y_b, m_b = u_b.to(device), a_b.to(device), q_b.to(device), y_b.to(device), m_b.to(device)
            y_clean = torch.matmul(u_b.squeeze(2), env._obs_c.to(device=u_b.device, dtype=u_b.dtype).T)
            y_b = (y_clean + float(meta["noise_std"]) * torch.randn_like(y_clean)) * m_b
            pert_b = None
            if pert_sp is not None:
                p_idx = torch.randint(0, pert_sp["u_t"].shape[0], (min(batch_size, pert_sp["u_t"].shape[0]),))
                pert_b = {
                    "u_t": pert_sp["u_t"][p_idx].to(device),
                    "a_t": pert_sp["a_t"][p_idx].to(device),
                    "v_dir": pert_sp["v_dir"][p_idx].to(device),
                    "u_next_plus": pert_sp["u_next_plus"][p_idx].to(device),
                    "u_next_minus": pert_sp["u_next_minus"][p_idx].to(device),
                    "eps": pert_sp["eps"],
                }
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, prec):
                if isinstance(model, ActPDEJEPA):
                    loss, _ = model.compute_training_loss(u_b, a_b, q_b, pert_batch=pert_b)
                elif isinstance(model, PortHamiltonianPDEWorldModel):
                    loss, _ = model.compute_training_loss(u_b, a_b, y_b, m_b, q_b)
                else:
                    loss, _ = model.compute_training_loss(u_b, a_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            vs, vn = 0.0, 0
            with torch.no_grad():
                for u_v, a_v, q_v, y_v, m_v in val_loader:
                    u_v, a_v, q_v, y_v, m_v = u_v.to(device), a_v.to(device), q_v.to(device), y_v.to(device), m_v.to(device)
                    with autocast_context(device, prec):
                        if isinstance(model, ActPDEJEPA):
                            vl, v_stats = model.compute_training_loss(u_v, a_v, q_v, pert_batch=None)
                        elif isinstance(model, PortHamiltonianPDEWorldModel):
                            vl, v_stats = model.compute_training_loss(u_v, a_v, y_v, m_v, q_v)
                        else:
                            vl, v_stats = model.compute_training_loss(u_v, a_v)
                    vs += float(v_stats.get("val_loss_clean", vl.item()))
                    vn += 1
            v_avg = vs / max(1, vn)
            if math.isfinite(v_avg) and v_avg < best_val:
                best_val = v_avg
                best_ep = ep
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    energy_limit = None
    if isinstance(model, PortHamiltonianPDEWorldModel) and method not in ("ph_wm_no_barrier", "ph_dreamer_rk4", "unconstrained_rssm"):
        with torch.no_grad():
            us = train_sp["u"][:32].reshape(-1, 1, env.n_grid).to(device)
            hs = model.hamiltonian(model.encode_privileged(us))
            energy_limit = float(1.25 * torch.quantile(hs.float(), 0.99).item())

    test_u0 = test_sp["u"][:, 0].to(device)
    test_noise = test_sp.get("eval_noise")
    horizon = int(meta["horizon"])
    sensor_idx = env.sensor_idx

    # Clean exact-C sparse control on test_id (32 trajs)
    id_res = evaluate_closed_loop_control(
        env,
        model,
        method,
        test_u0,
        horizon=horizon,
        num_sensors=env.num_sensors,
        noise_std=float(meta["noise_std"]),
        objective="stabilize",
        energy_limit=energy_limit,
        eval_noise=test_noise,
        cem_seed=seed * 100 + 1,
        sensor_idx=sensor_idx,
    )
    # 50% sensor dropout on exact-C sparse sites
    drop50_res = evaluate_closed_loop_control(
        env,
        model,
        method,
        test_u0,
        horizon=horizon,
        num_sensors=env.num_sensors,
        noise_std=float(meta["noise_std"]),
        objective="stabilize",
        sensor_dropout_prob=0.5,
        energy_limit=energy_limit,
        eval_noise=test_noise,
        cem_seed=seed * 100 + 4,
        sensor_idx=sensor_idx,
    )

    return {
        "method": method,
        "seed": seed,
        "noise_std": float(meta["noise_std"]),
        "best_epoch": best_ep,
        "best_val_loss": best_val,
        "sensor_idx": [int(v) for v in sensor_idx.detach().cpu().tolist()],
        "id_control": id_res,
        "dropout_50pct": drop50_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ControlGym Allen-Cahn Sparse PDE Control Benchmark.")
    parser.add_argument("--cache-path", type=Path, default=Path("data/generated_v4/controlgym_allen_cahn.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave4_controlgym"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--noise-std", type=float, default=0.5, help="ControlGym official sensor_noise_cov=0.25 => std=0.5")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "act_jepa",
            "ph_wm_cayley",
            "ph_wm_fixed_gain",
            "ph_wm_no_history",
            "ph_dreamer_rk4",
            "unconstrained_rssm",
            "fno_mpc",
        ],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    epochs = 5 if args.smoke else args.epochs
    seeds = [args.seeds[0]] if args.smoke else args.seeds
    horizon = 8 if args.smoke else args.horizon

    env, data = load_or_build_dataset(
        cache_path=args.cache_path,
        horizon=horizon,
        noise_std=args.noise_std,
        device=device,
        smoke=args.smoke,
    )

    runs: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for method in args.methods:
        for seed in seeds:
            rec = run_one(env, data, method, seed, epochs, args.batch_size, device)
            runs.append(rec)
            grouped.setdefault(method, []).append(rec)
            print(
                f"[ControlGym noise={args.noise_std}] {method} seed={seed} | "
                f"id_gain={rec['id_control']['paired_gain_pct']:.2f}% | "
                f"drop50_gain={rec['dropout_50pct']['paired_gain_pct']:.2f}%"
            )

    summary_rows = []
    for method, recs in grouped.items():
        id_g = [r["id_control"]["paired_gain_pct"] for r in recs]
        d50_g = [r["dropout_50pct"]["paired_gain_pct"] for r in recs]
        agg_id = [r["id_control"].get("aggregate_gain_pct", r["id_control"]["paired_gain_pct"]) for r in recs]
        agg_d50 = [r["dropout_50pct"].get("aggregate_gain_pct", r["dropout_50pct"]["paired_gain_pct"]) for r in recs]
        fail = [r["id_control"]["failure_rate"] for r in recs]
        summary_rows.append(
            {
                "method": method,
                "noise_std": float(args.noise_std),
                "seeds": len(recs),
                "test_trajs": len(recs[0]["id_control"]["per_traj_gain_pct"]),
                "id_gain_mean_pct": statistics.mean(id_g),
                "id_gain_std_pct": statistics.stdev(id_g) if len(id_g) > 1 else 0.0,
                "agg_id_gain_mean_pct": statistics.mean(agg_id),
                "drop50_gain_mean_pct": statistics.mean(d50_g),
                "drop50_gain_std_pct": statistics.stdev(d50_g) if len(d50_g) > 1 else 0.0,
                "agg_drop50_gain_mean_pct": statistics.mean(agg_d50),
                "failure_rate_mean": statistics.mean(fail),
            }
        )

    out_json = args.out_dir / "controlgym_summary.json"
    out_json.write_text(
        json.dumps({"noise_std": args.noise_std, "summary": summary_rows, "runs": runs}, indent=2),
        encoding="utf-8",
    )

    headers = list(summary_rows[0].keys())
    md_lines = [
        f"# ControlGym Allen-Cahn Benchmark (noise_std={args.noise_std})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        vals = [f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h]) for h in headers]
        md_lines.append("| " + " | ".join(vals) + " |")
    out_md = args.out_dir / "controlgym_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n".join(md_lines))
    print(f"\nSaved -> {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
