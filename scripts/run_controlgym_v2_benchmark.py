#!/usr/bin/env python3
"""Wave-7 External ControlGym v2 Benchmark: Allen-Cahn (H=20/100) & Kuramoto-Sivashinsky.

Improvements over Wave-4 ``run_controlgym_benchmark.py``:
1. Supports both ``allen_cahn`` (H=20 & H=100) and ``kuramoto_sivashinsky`` (official solver
   with random periodic shift, +/-1 sign flip, and burn-in so states break seed symmetry).
2. Supports ``sensor_mode in {"full", "partial4"}`` and noise sweep ``{0.05, 0.5}``.
3. Evaluates three unified conditions on deterministic paired masks/noises:
   - ID (all active sensors at noise_std)
   - D50 (IID 50% sensor dropout mask)
   - Blackout (contiguous middle-horizon sensor blackout mask)
4. Includes zero-shot & linear baselines evaluated on identical test trajectories:
   - ``fixed_const`` ([1.2, 1.2, 0, ..., 1.2, 1.2])
   - ``train_fitted_const`` (fitted strictly on ``train`` split)
   - ``DMDc_KF_LQR`` (POD d0=16 + DMDc + KF + finite-horizon LQR fitted strictly on ``train`` split)
5. Enforces per-group gradient clipping when ``model.grad_isolation`` is enabled and keeps
   ``--use-barrier`` OFF by default for clean architectural attribution.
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
from scripts.run_controlgym_benchmark import ControlGymAllenCahnAdapter
from scripts.run_experiment import build_method, evaluate_closed_loop_control


class ControlGymKSAdapter:
    """Batched adapter around ControlGym's 1D Kuramoto-Sivashinsky environment.

    ControlGym's KS ``reset(seed)`` returns a single deterministic initial condition across seeds.
    Here we apply random attractor burn-in (10..20 unforced official steps), periodic circular shift,
    and random +/-1 sign symmetry (all exact invariances of periodic 1D KS) to obtain diverse
    trajectory distributions where static open-loop constant actions cannot overfit a fixed bump.
    """

    def __init__(
        self,
        horizon: int = 20,
        noise_std: float = 0.5,
        device: torch.device | str = "cpu",
        sensor_mode: str = "full",
        synthetic_fallback: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.noise_std = float(noise_std)
        self.horizon = int(horizon)
        self.sensor_mode = str(sensor_mode)
        self.name = "controlgym_ks"
        self.spatial_dim = 1
        self.channels = 1
        self.observable_dim = 3

        if not synthetic_fallback:
            self.raw_env = make_external_gym_env("controlgym", "kuramoto_sivashinsky")
            self.raw_env.reset(seed=0)
            self.n_grid = int(getattr(self.raw_env, "n_state", len(self.raw_env.state)))
            self.action_dim = int(getattr(self.raw_env, "n_action", self.raw_env.action_space.shape[0]))
            c_mat = torch.from_numpy(np.array(self.raw_env.C, dtype=np.float32, copy=True)).to(self.device)
            self.synthetic_fallback = False
        else:
            self.raw_env = None
            self.n_grid = 256
            self.action_dim = 8
            idx = torch.linspace(0, 230, 10).long()
            c_mat = torch.zeros(len(idx), self.n_grid, dtype=torch.float32, device=self.device)
            c_mat[torch.arange(len(idx)), idx] = 1.0
            self.synthetic_fallback = True

        if self.sensor_mode == "partial4" and c_mat.shape[0] >= 4:
            keep = torch.linspace(0, c_mat.shape[0] - 1, 4).long()
            c_mat = c_mat[keep]
        self.register_c(c_mat)
        self.num_sensors = int(self._obs_c.shape[0])

    def register_c(self, c_mat: torch.Tensor) -> None:
        self._obs_c = c_mat.to(self.device)
        self.sensor_idx = torch.argmax(self._obs_c, dim=1).long().to(self.device)

    def to(self, device: torch.device | str):
        self.device = torch.device(device)
        self._obs_c = self._obs_c.to(self.device)
        self.sensor_idx = self.sensor_idx.to(self.device)
        return self

    def _step_single_np(self, s_np: np.ndarray, a_np: np.ndarray) -> np.ndarray:
        if self.synthetic_fallback:
            dt = 0.05
            u = s_np
            ux = 0.5 * (np.roll(u, -1) - np.roll(u, 1))
            uxx = np.roll(u, -1) - 2.0 * u + np.roll(u, 1)
            x = np.linspace(0.0, 2.0 * math.pi, self.n_grid, endpoint=False)
            centers = np.linspace(0.4, 5.8, self.action_dim)
            act_f = sum(a_np[k] * np.exp(-0.5 * ((x - centers[k]) / 0.4) ** 2) for k in range(self.action_dim))
            return np.clip(u + dt * (-u * ux - 0.1 * uxx + act_f), -10.0, 10.0)

        self.raw_env.state = np.array(s_np, dtype=np.float64, copy=True)
        if hasattr(self.raw_env, "step_count"):
            self.raw_env.step_count = 0
        self.raw_env.step(np.asarray(a_np, dtype=np.float64))
        return np.array(self.raw_env.state, dtype=np.float32, copy=True)

    @torch.no_grad()
    def sample_initial_state(self, batch_size: int, device: torch.device, seed_base: int = 0) -> torch.Tensor:
        rng = np.random.default_rng(seed_base)
        out = []
        if self.synthetic_fallback:
            x = np.linspace(0.0, 2.0 * math.pi, self.n_grid, endpoint=False)
            for _ in range(batch_size):
                ph1, ph2 = rng.uniform(0.0, 2.0 * math.pi, size=2)
                sgn = float(rng.choice([-1.0, 1.0]))
                u = sgn * (0.6 * np.sin(x + ph1) + 0.4 * np.cos(2.0 * x + ph2))
                out.append(torch.from_numpy(u.astype(np.float32).reshape(1, self.n_grid)))
            return torch.stack(out, dim=0).to(device)

        zero_a = np.zeros(self.action_dim, dtype=np.float64)
        for i in range(batch_size):
            self.raw_env.reset(seed=seed_base + i)
            st = np.array(self.raw_env.state, dtype=np.float32, copy=True)
            burn_k = int(rng.integers(10, 21))
            for _ in range(burn_k):
                st = self._step_single_np(st, zero_a)
            shift = int(rng.integers(0, self.n_grid))
            sgn = float(rng.choice([-1.0, 1.0]))
            st = sgn * np.roll(st, shift)
            out.append(torch.from_numpy(np.array(st, dtype=np.float32, copy=True).reshape(1, self.n_grid)))
        return torch.stack(out, dim=0).to(device)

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
        vals = u @ c_dev.T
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
        if objective in ("goal", "goal_phys") and target_state is not None:
            t_u = target_state.reshape(target_state.shape[0], self.n_grid)
            return (u - t_u).square().mean(dim=-1) + act_pen
        return u.square().mean(dim=-1) + act_pen


class ControlGymAllenCahnSymAdapter(ControlGymAllenCahnAdapter):
    """Odd-symmetric Allen-Cahn benchmark applying random +/-1 parity flips to test ICs."""

    def __init__(
        self,
        horizon: int = 20,
        noise_std: float = 0.5,
        device: torch.device | str = "cpu",
        synthetic_fallback: bool = False,
    ) -> None:
        super().__init__(
            horizon=horizon,
            noise_std=noise_std,
            device=device,
            synthetic_fallback=synthetic_fallback,
        )
        self.name = "controlgym_allen_cahn_sym"

    def sample_initial_state(self, batch_size: int, device: torch.device, seed_base: int = 0) -> torch.Tensor:
        u = super().sample_initial_state(batch_size, device, seed_base=seed_base)
        g = torch.Generator(device="cpu").manual_seed(seed_base + 7919)
        signs = (torch.randint(0, 2, (batch_size, 1, 1), generator=g) * 2 - 1).to(device=device, dtype=u.dtype)
        return u * signs


class ControlGymBurgersAdapter:
    """Batched adapter around ControlGym's 1D viscous Burgers environment with periodic shift + parity invariance."""

    def __init__(
        self,
        horizon: int = 20,
        noise_std: float = 0.5,
        device: torch.device | str = "cpu",
        sensor_mode: str = "full",
        synthetic_fallback: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.noise_std = float(noise_std)
        self.horizon = int(horizon)
        self.sensor_mode = str(sensor_mode)
        self.name = "controlgym_burgers"
        self.spatial_dim = 1
        self.channels = 1
        self.observable_dim = 3

        if not synthetic_fallback:
            self.raw_env = make_external_gym_env("controlgym", "burgers")
            self.raw_env.reset(seed=0)
            self.n_grid = int(getattr(self.raw_env, "n_state", len(self.raw_env.state)))
            self.action_dim = int(getattr(self.raw_env, "n_action", self.raw_env.action_space.shape[0]))
            c_mat = torch.from_numpy(np.array(self.raw_env.C, dtype=np.float32, copy=True)).to(self.device)
            self.synthetic_fallback = False
        else:
            self.raw_env = None
            self.n_grid = 256
            self.action_dim = 8
            idx = torch.linspace(0, 230, 10).long()
            c_mat = torch.zeros(len(idx), self.n_grid, dtype=torch.float32, device=self.device)
            c_mat[torch.arange(len(idx)), idx] = 1.0
            self.synthetic_fallback = True

        if self.sensor_mode == "partial4" and c_mat.shape[0] >= 4:
            keep = torch.linspace(0, c_mat.shape[0] - 1, 4).long()
            c_mat = c_mat[keep]
        self.register_c(c_mat)
        self.num_sensors = int(self._obs_c.shape[0])

    def register_c(self, c_mat: torch.Tensor) -> None:
        self._obs_c = c_mat.to(self.device)
        self.sensor_idx = torch.argmax(self._obs_c, dim=1).long().to(self.device)

    def to(self, device: torch.device | str):
        self.device = torch.device(device)
        self._obs_c = self._obs_c.to(self.device)
        self.sensor_idx = self.sensor_idx.to(self.device)
        return self

    def _step_single_np(self, s_np: np.ndarray, a_np: np.ndarray) -> np.ndarray:
        if self.synthetic_fallback:
            dt = 0.05
            u = s_np
            ux = 0.5 * (np.roll(u, -1) - np.roll(u, 1))
            uxx = np.roll(u, -1) - 2.0 * u + np.roll(u, 1)
            x = np.linspace(0.0, 2.0 * math.pi, self.n_grid, endpoint=False)
            centers = np.linspace(0.4, 5.8, self.action_dim)
            act_f = sum(a_np[k] * np.exp(-0.5 * ((x - centers[k]) / 0.4) ** 2) for k in range(self.action_dim))
            return np.clip(u + dt * (-u * ux + 0.1 * uxx + act_f), -10.0, 10.0)

        self.raw_env.state = np.array(s_np, dtype=np.float64, copy=True)
        if hasattr(self.raw_env, "step_count"):
            self.raw_env.step_count = 0
        self.raw_env.step(np.asarray(a_np, dtype=np.float64))
        return np.array(self.raw_env.state, dtype=np.float32, copy=True)

    @torch.no_grad()
    def sample_initial_state(self, batch_size: int, device: torch.device, seed_base: int = 0) -> torch.Tensor:
        rng = np.random.default_rng(seed_base)
        out = []
        if self.synthetic_fallback:
            x = np.linspace(0.0, 2.0 * math.pi, self.n_grid, endpoint=False)
            for _ in range(batch_size):
                ph1, ph2 = rng.uniform(0.0, 2.0 * math.pi, size=2)
                sgn = float(rng.choice([-1.0, 1.0]))
                u = sgn * (0.6 * np.sin(x + ph1) + 0.4 * np.cos(2.0 * x + ph2))
                out.append(torch.from_numpy(u.astype(np.float32).reshape(1, self.n_grid)))
            return torch.stack(out, dim=0).to(device)

        for i in range(batch_size):
            self.raw_env.reset(seed=seed_base + i)
            st = np.array(self.raw_env.state, dtype=np.float32, copy=True)
            shift = int(rng.integers(0, self.n_grid))
            st = np.roll(st, shift)
            if rng.random() < 0.5:
                st = -st[::-1].copy()
            out.append(torch.from_numpy(np.array(st, dtype=np.float32, copy=True).reshape(1, self.n_grid)))
        return torch.stack(out, dim=0).to(device)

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
        vals = u @ c_dev.T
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
        if objective in ("goal", "goal_phys") and target_state is not None:
            t_u = target_state.reshape(target_state.shape[0], self.n_grid)
            return (u - t_u).square().mean(dim=-1) + act_pen
        return u.square().mean(dim=-1) + act_pen


def _generate_split_v2(
    env,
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
    obs_dim = int(y_clean.shape[-1])
    eval_noise = env.noise_std * torch.randn(y_clean.shape, generator=g)
    y_sparse = y_clean + eval_noise
    mask = torch.ones_like(y_sparse)
    eval_drop50 = (torch.rand(y_clean.shape, generator=g) > 0.5).float()
    eval_block = torch.ones_like(y_sparse)
    t_start = max(1, (horizon + 1) // 3)
    t_end = max(t_start + 1, (2 * (horizon + 1)) // 3)
    eval_block[:, t_start:t_end, :] = 0.0
    # Ensure at least partial drop only in middle block while sensors work before/after
    _ = obs_dim

    return {
        "u": torch.stack(u_list, dim=1).cpu(),
        "a": acts.cpu(),
        "q": torch.stack(q_list, dim=1).cpu(),
        "y_clean": y_clean,
        "y_sparse": y_sparse,
        "mask": mask,
        "eval_noise": eval_noise,
        "eval_drop50_mask": eval_drop50,
        "eval_block_drop_mask": eval_block,
    }


def _build_pert_split(env, train_split: Dict[str, torch.Tensor], n_pairs: int, eps: float = 0.05, seed: int = 123) -> Dict[str, Any]:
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
    return {"u_t": u_t, "a_t": a_t, "v_dir": v_dir, "u_next_plus": u_plus, "u_next_minus": u_minus, "eps": eps}


def _reapply_noise(split: Dict[str, torch.Tensor], noise_std: float, seed: int) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = dict(split)
    y_clean = split["y_clean"]
    noise = float(noise_std) * torch.randn(y_clean.shape, generator=g)
    out["y_sparse"] = y_clean + noise
    out["eval_noise"] = noise
    return out


def _apply_sensor_mode(c_full: torch.Tensor, sensor_mode: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    if sensor_mode == "partial4" and c_full.shape[0] >= 4:
        keep = torch.linspace(0, c_full.shape[0] - 1, 4).long()
        return c_full[keep], keep
    return c_full, None


def load_or_build_v2_dataset(
    env_name: str,
    cache_path: Path,
    horizon: int,
    noise_std: float,
    sensor_mode: str,
    device: torch.device,
    smoke: bool = False,
    synthetic_fallback: bool = False,
    seed_offset: int = 0,
):
    if env_name in ("allen_cahn", "allen_cahn_sym"):
        adapter_cls = ControlGymAllenCahnSymAdapter if env_name == "allen_cahn_sym" else ControlGymAllenCahnAdapter
        env = adapter_cls(
            horizon=horizon, noise_std=noise_std, device=device, synthetic_fallback=synthetic_fallback
        )
        c_sub, keep_idx = _apply_sensor_mode(env._obs_c.cpu(), sensor_mode)
        if keep_idx is not None:
            env.register_c(c_sub.to(device))
            env.num_sensors = int(c_sub.shape[0])
    elif env_name == "burgers":
        env = ControlGymBurgersAdapter(
            horizon=horizon,
            noise_std=noise_std,
            device=device,
            sensor_mode=sensor_mode,
            synthetic_fallback=synthetic_fallback,
        )
    elif env_name == "kuramoto_sivashinsky":
        env = ControlGymKSAdapter(
            horizon=horizon,
            noise_std=noise_std,
            device=device,
            sensor_mode=sensor_mode,
            synthetic_fallback=synthetic_fallback,
        )
    else:
        raise ValueError(f"Unsupported controlgym env: {env_name}")

    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        env.register_c(data["meta"]["C_matrix"].to(device))
        env.num_sensors = int(data["meta"]["num_sensors"])
        if abs(float(data["meta"]["noise_std"]) - float(noise_std)) > 1e-8:
            data = copy.deepcopy(data)
            data["train"] = _reapply_noise(data["train"], noise_std, seed=11)
            data["val_id"] = _reapply_noise(data["val_id"], noise_std, seed=22)
            data["test_id"] = _reapply_noise(data["test_id"], noise_std, seed=33)
            data["meta"]["noise_std"] = float(noise_std)
        return env, data

    n_train = 16 if smoke else 160
    n_val = 6 if smoke else 24
    n_test = 8 if smoke else 32
    n_pert = 64 if smoke else 320

    off = int(seed_offset)
    train_sp = _generate_split_v2(env, n_train, horizon, seed_offset=off + 10000, device=device)
    val_sp = _generate_split_v2(env, n_val, horizon, seed_offset=off + 20000, device=device)
    test_sp = _generate_split_v2(env, n_test, horizon, seed_offset=off + 30000, device=device)
    pert_sp = _build_pert_split(env, train_sp, n_pairs=n_pert, eps=0.05, seed=off + 40000)

    meta = {
        "env": f"controlgym_{env_name}",
        "spatial_dim": 1,
        "spatial_shape": [env.n_grid],
        "action_dim": env.action_dim,
        "observable_dim": 3,
        "channels": 1,
        "num_sensors": env.num_sensors,
        "sensor_mode": sensor_mode,
        "sensor_idx": env.sensor_idx.detach().cpu().tolist(),
        "C_matrix": env._obs_c.detach().cpu(),
        "horizon": horizon,
        "noise_std": float(noise_std),
    }
    data = {"meta": meta, "train": train_sp, "val_id": val_sp, "test_id": test_sp, "pert_5": pert_sp}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    return env, data


def _summarize_costs(j_unc: torch.Tensor, j_ctrl: torch.Tensor) -> Dict[str, Any]:
    delta_j = j_unc - j_ctrl
    gain = 100.0 * delta_j / j_unc.clamp(min=1e-6)
    b = len(j_unc)
    k_worst = max(1, int(math.ceil(0.1 * b)))
    q25, q75 = torch.quantile(gain.float(), torch.tensor([0.25, 0.75], device=gain.device))
    return {
        "j_uncontrolled": float(j_unc.mean().item()),
        "j_controlled": float(j_ctrl.mean().item()),
        "delta_j_abs": float(delta_j.mean().item()),
        "paired_gain_pct": float(gain.mean().item()),
        "median_gain_pct": float(gain.median().item()),
        "worst_10pct_gain_pct": float(gain.sort().values[:k_worst].mean().item()),
        "gain_iqr_across_trajs": float((q75 - q25).item()),
        "failure_rate": float((~torch.isfinite(j_ctrl)).float().mean().item()),
        "negative_gain_rate": float((j_ctrl > j_unc).float().mean().item()),
        "per_traj_gain_pct": [float(v) for v in gain.detach().cpu().tolist()],
    }


@torch.no_grad()
def evaluate_classical_controlgym_baselines(
    env,
    env_name: str,
    data: Dict[str, Any],
    plan_horizon: int | None = None,
) -> List[Dict[str, Any]]:
    """Run fixed_const, train_fitted_const, and POD+DMDc+KF+LQR on identical ControlGym test splits."""
    meta = data["meta"]
    H = int(meta["horizon"])
    noise_std = float(meta["noise_std"])
    train = data["train"]
    test = data["test_id"]
    device = env.device
    adim = int(env.action_dim)
    u0 = test["u"][:, 0].to(device)
    b = len(u0)
    noise_t = test["eval_noise"].to(device)
    drop50_t = test["eval_drop50_mask"].to(device)
    block_t = test["eval_block_drop_mask"].to(device)

    # Uncontrolled reference cost J0
    zero_a = torch.zeros(b, adim, device=device)
    u_unc = u0.clone()
    j_unc = torch.zeros(b, device=device)
    for _ in range(H):
        u_unc = env.step(u_unc, zero_a)
        j_unc = j_unc + env.compute_step_cost(u_unc, zero_a)

    rows: List[Dict[str, Any]] = []

    def _eval_const(vec: torch.Tensor, label_name: str):
        a_b = vec.to(device).unsqueeze(0).expand(b, adim)
        u_c = u0.clone()
        j_c = torch.zeros(b, device=device)
        for _ in range(H):
            u_c = env.step(u_c, a_b)
            j_c = j_c + env.compute_step_cost(u_c, a_b)
        st = _summarize_costs(j_unc, j_c)
        rows.append(
            {
                "method": label_name,
                "seed": 0,
                "noise_std": noise_std,
                "sensor_mode": meta.get("sensor_mode", "full"),
                "id_control": st,
                "dropout_50pct": st,
                "block_blackout_control": st,
            }
        )

    # 1. Fixed constant vector (explicitly matching official ControlGym edge heuristic)
    fixed_vec = torch.zeros(adim)
    if env_name in ("allen_cahn", "allen_cahn_sym") and adim >= 8:
        fixed_vec = torch.tensor([1.2, 1.2, 0.0, 0.0, 0.0, 0.0, 1.2, 1.2])[:adim]
    elif adim >= 2:
        fixed_vec[0] = 1.2
        fixed_vec[-1] = 1.2
    _eval_const(fixed_vec, "fixed_const")

    # 2. Train-fitted constant vector (strictly fitted on train split)
    train_u0 = train["u"][: min(32, len(train["u"])), 0].to(device)
    rng = torch.Generator(device="cpu").manual_seed(20261216)
    cands = [torch.zeros(adim), fixed_vec, -fixed_vec, torch.full((adim,), 1.2), torch.full((adim,), -1.2)]
    for i in range(adim):
        v = torch.zeros(adim)
        v[i] = 1.2
        cands.append(v)
        cands.append(-v)
    for _ in range(12):
        cands.append((torch.rand(adim, generator=rng) * 2.0 - 1.0) * 1.2)
    best_c, best_j = cands[0], float("inf")
    for cand in cands:
        a_tr = cand.to(device).unsqueeze(0).expand(len(train_u0), adim)
        ut = train_u0.clone()
        jt = torch.zeros(len(train_u0), device=device)
        for _ in range(min(H, 20)):
            ut = env.step(ut, a_tr)
            jt = jt + env.compute_step_cost(ut, a_tr)
        jm = float(jt.mean().item())
        if jm < best_j:
            best_j = jm
            best_c = cand
    _eval_const(best_c, "train_fitted_const")

    # 3. POD + DMDc + KF + Finite-Horizon LQR (strictly fitted on train split)
    u_tr = train["u"].flatten(2).double()
    n_x = u_tr.shape[-1]
    n_tr = len(u_tr)
    d0 = min(16, n_tr * H, n_x)
    umat = u_tr.flatten(0, 1)
    _, _, D = torch.pca_lowrank(umat, q=min(d0 + 8, umat.shape[0], n_x), center=False, niter=4)
    D = D[:, :d0] * (n_x ** 0.5)
    z = u_tr @ D / n_x

    x = torch.cat([z[:, :-1], train["a"].double(), torch.ones(n_tr, H, 1, dtype=torch.float64)], dim=2).flatten(0, 1)
    nxt = z[:, 1:].flatten(0, 1)
    w_fit = torch.linalg.solve(x.T @ x + 1e-4 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ nxt)
    residual = (nxt - x @ w_fit).view(n_tr, H, -1)

    c_mat = env._obs_c.detach().cpu().double()  # [M, n_x]
    site = c_mat @ D  # [M, d0] Note: z = u @ D / n_x => u ≈ z @ D.T => C u ≈ z @ (D.T @ C.T) = z @ site.T
    eps = (u_tr.flatten(0, 1) @ c_mat.T) - (z.flatten(0, 1) @ site.T)
    variance = eps.square().mean(0) + (noise_std ** 2)

    A = w_fit[:d0].T
    B = w_fit[d0:-1].T
    f = w_fit[-1]
    W = torch.cov(residual.flatten(0, 1).T) + torch.eye(d0, dtype=torch.float64) * 1e-8
    prior = torch.cov(z[:, 0].T) + torch.eye(d0, dtype=torch.float64) * 1e-8
    init_mean = z[:, 0].mean(0)

    Q = torch.eye(d0, dtype=torch.float64)
    R = torch.eye(adim, dtype=torch.float64) * (0.01 / float(adim))

    def _build_lqr_policy(plan_h: int):
        P_lqr = torch.zeros_like(Q)
        v_lqr = torch.zeros(d0, dtype=torch.float64)
        policy = []
        for _ in range(plan_h):
            P_lqr = P_lqr + Q
            L = torch.linalg.solve(R + B.T @ P_lqr @ B, B.T)
            K = L @ P_lqr @ A
            vv = v_lqr + f @ P_lqr
            bias = vv @ L.T
            policy.insert(0, (K, bias))
            v_lqr = vv @ (A - B @ K)
            P_lqr = A.T @ P_lqr @ (A - B @ K)
        return policy

    def _run_lqr(policy: list, plan_h: int, mask_tensor: torch.Tensor | None) -> Dict[str, Any]:
        st = u0.clone()
        j_c = torch.zeros(b, device=device)
        mean = init_mean.expand(b, d0).clone()
        P = prior.expand(b, d0, d0).clone()
        for k in range(H):
            mk = mask_tensor[:, k].cpu() if mask_tensor is not None else torch.ones(b, c_mat.shape[0])
            yk, _ = env.observe_sparse(st, env.num_sensors, noise_std, dropout_mask=mk.to(device), noise_override=noise_t[:, k])
            yk_cpu = yk.cpu().double()
            c_m = mk[:, :, None].double() * site.unsqueeze(0)
            pc = P @ c_m.transpose(1, 2)
            L_kf = torch.linalg.solve(c_m @ pc + torch.diag(variance), pc.transpose(1, 2)).transpose(1, 2)
            mean = mean + ((yk_cpu - (mean @ site.T) * mk.double())[:, None, :] @ L_kf.transpose(1, 2)).squeeze(1)
            P = P - L_kf @ c_m @ P
            rem = H - k
            p_idx = 0 if rem >= plan_h else (plan_h - rem)
            K, bias = policy[p_idx]
            act = (-(mean @ K.T + bias)).clamp(-1.2, 1.2).float()
            mean = mean @ A.T + act.double() @ B.T + f
            P = A @ P @ A.T + W
            act_dev = act.to(device)
            st = env.step(st, act_dev)
            j_c = j_c + env.compute_step_cost(st, act_dev)
        return _summarize_costs(j_unc, j_c)

    if plan_horizon is None:
        horizons_lqr = (("DMDc_KF_LQR", H),)
    else:
        eff_plan_h = min(H, max(1, int(plan_horizon)))
        horizons_lqr = (("DMDc_KF_LQR_Hmatch", eff_plan_h), ("DMDc_KF_LQR_Hfull", H))
    for label_name, ph in horizons_lqr:
        pol = _build_lqr_policy(ph)
        rows.append(
            {
                "method": label_name,
                "seed": 0,
                "noise_std": noise_std,
                "sensor_mode": meta.get("sensor_mode", "full"),
                "plan_horizon": ph,
                "id_control": _run_lqr(pol, ph, None),
                "dropout_50pct": _run_lqr(pol, ph, drop50_t),
                "block_blackout_control": _run_lqr(pol, ph, block_t),
            }
        )
    return rows


def run_one_model(
    env,
    data: Dict[str, Any],
    method: str,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    use_barrier: bool = False,
    planner_cost: str = "decode",
    mpc_mode: str = "grad",
    plan_horizon: int | None = None,
) -> Dict[str, Any]:
    seed_everything(seed)
    meta = data["meta"]
    train_sp = data["train"]
    val_sp = data["val_id"]
    test_sp = data["test_id"]
    pert_sp = data["pert_5"]
    model = build_method(method, meta, device, dt=0.2)
    if isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "pod_anchored", False):
        model.init_pod_anchor(
            train_sp["u"],
            train_sp["a"],
            lambda u_in: env.observe_sparse(u_in.to(device), num_sensors=env.num_sensors, noise_std=0.0)[0].cpu(),
            noise_std=float(meta["noise_std"]),
        )

    train_ds = TensorDataset(train_sp["u"], train_sp["a"], train_sp["q"], train_sp["y_sparse"], train_sp["mask"])
    val_ds = TensorDataset(val_sp["u"], val_sp["a"], val_sp["q"], val_sp["y_sparse"], val_sp["mask"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    eff_epochs = 0 if method in ("res_linear_exact", "res_zero_exp_sat", "res_zero_imp_nosat") else int(epochs)
    if isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "pod_anchored", False):
        gal_params = [p for n, p in model.named_parameters() if n.startswith("dynamics.gal_") and p.requires_grad]
        other_params = [
            p for n, p in model.named_parameters() if (not n.startswith("dynamics.gal_")) and p.requires_grad
        ]
        param_groups = []
        if gal_params:
            param_groups.append({"params": gal_params, "lr": 3e-3, "weight_decay": 1e-2})
        if other_params:
            param_groups.append({"params": other_params, "lr": 1e-3, "weight_decay": 1e-2})
        optimizer = torch.optim.AdamW(param_groups) if param_groups else None
    else:
        req_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(req_params, lr=1e-3, weight_decay=1e-4) if req_params else None
    warmup = min(5, max(1, eff_epochs // 5)) if eff_epochs > 0 else 1
    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda ep: float(ep + 1) / warmup
            if ep < warmup
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, eff_epochs - warmup))),
        )
        if optimizer is not None
        else None
    )
    prec = "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
    best_val, best_ep, best_state = float("inf"), eff_epochs, None

    if isinstance(model, PortHamiltonianPDEWorldModel) and getattr(model, "pod_anchored", False):
        model.eval()
        vs0, vn0 = 0.0, 0
        with torch.no_grad():
            for u_v, a_v, q_v, y_v, m_v in val_loader:
                u_v, a_v, q_v, y_v, m_v = u_v.to(device), a_v.to(device), q_v.to(device), y_v.to(device), m_v.to(device)
                with autocast_context(device, prec):
                    vl, v_stats = model.compute_training_loss(u_v, a_v, y_v, m_v, q_v)
                vs0 += float(v_stats.get("val_loss_clean", vl.item()))
                vn0 += 1
        v_avg0 = vs0 / max(1, vn0)
        if math.isfinite(v_avg0):
            best_val, best_ep = v_avg0, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    for ep in range(1, eff_epochs + 1):
        model.train()
        for u_b, a_b, q_b, y_b, m_b in train_loader:
            u_b, a_b, q_b, y_b, m_b = u_b.to(device), a_b.to(device), q_b.to(device), y_b.to(device), m_b.to(device)
            pert_b = None
            if isinstance(model, ActPDEJEPA):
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
            if isinstance(model, PortHamiltonianPDEWorldModel) and model.grad_isolation:
                core_params = [p for p in model.core_parameters() if p.requires_grad]
                assim_params = [p for p in model.assimilation_parameters() if p.requires_grad]
                if core_params:
                    torch.nn.utils.clip_grad_norm_(core_params, 1.0)
                if assim_params:
                    torch.nn.utils.clip_grad_norm_(assim_params, 1.0)
            else:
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
                best_val, best_ep = v_avg, ep
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    energy_limit = None
    if use_barrier and isinstance(model, PortHamiltonianPDEWorldModel):
        with torch.no_grad():
            us = train_sp["u"][:32].reshape(-1, 1, env.n_grid).to(device)
            hs = model.hamiltonian(model.encode_privileged(us))
            energy_limit = float(1.25 * torch.quantile(hs.float(), 0.99).item())

    test_u0 = test_sp["u"][:, 0].to(device)
    test_noise = test_sp["eval_noise"]
    drop50_mask = test_sp["eval_drop50_mask"]
    block_mask = test_sp["eval_block_drop_mask"]
    horizon = int(meta["horizon"])
    eff_plan_h = min(horizon, 16) if plan_horizon is None else min(horizon, max(1, int(plan_horizon)))
    sensor_idx = env.sensor_idx

    id_res = evaluate_closed_loop_control(
        env, model, method, test_u0, horizon=horizon, num_sensors=env.num_sensors, noise_std=float(meta["noise_std"]),
        objective="stabilize", energy_limit=energy_limit, eval_noise=test_noise, cem_seed=seed * 100 + 1, sensor_idx=sensor_idx,
        planner_cost=planner_cost, mpc_mode=mpc_mode, plan_horizon=eff_plan_h,
    )
    d50_res = evaluate_closed_loop_control(
        env, model, method, test_u0, horizon=horizon, num_sensors=env.num_sensors, noise_std=float(meta["noise_std"]),
        objective="stabilize", sensor_dropout_prob=0.5, energy_limit=energy_limit, eval_noise=test_noise,
        eval_drop50_mask=drop50_mask, cem_seed=seed * 100 + 4, sensor_idx=sensor_idx,
        planner_cost=planner_cost, mpc_mode=mpc_mode, plan_horizon=eff_plan_h,
    )
    blk_res = evaluate_closed_loop_control(
        env, model, method, test_u0, horizon=horizon, num_sensors=env.num_sensors, noise_std=float(meta["noise_std"]),
        objective="stabilize", sensor_dropout_prob=0.5, energy_limit=energy_limit, eval_noise=test_noise,
        eval_drop50_mask=block_mask, cem_seed=seed * 100 + 7, sensor_idx=sensor_idx,
        planner_cost=planner_cost, mpc_mode=mpc_mode, plan_horizon=eff_plan_h,
    )
    return {
        "method": method,
        "seed": seed,
        "noise_std": float(meta["noise_std"]),
        "sensor_mode": meta.get("sensor_mode", "full"),
        "pod_anchored": bool(getattr(model, "pod_anchored", False)),
        "planner_cost": planner_cost,
        "mpc_mode": mpc_mode,
        "plan_horizon": eff_plan_h,
        "use_barrier": bool(use_barrier),
        "best_epoch": best_ep,
        "best_val_loss": best_val,
        "id_control": id_res,
        "dropout_50pct": d50_res,
        "block_blackout_control": blk_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-8 ControlGym v2 Benchmark (Allen-Cahn, Burgers, KS).")
    parser.add_argument(
        "--env",
        default="allen_cahn",
        choices=["allen_cahn", "allen_cahn_sym", "burgers", "kuramoto_sivashinsky"],
    )
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--noise-std", type=float, default=0.5)
    parser.add_argument("--sensor-mode", default="full", choices=["full", "partial4"])
    parser.add_argument("--plan-horizon", type=int, default=None)
    parser.add_argument("--planner-cost", default="decode", choices=["decode", "readout"])
    parser.add_argument("--mpc-mode", default="grad", choices=["grad", "hybrid"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--use-barrier", action="store_true")
    parser.add_argument("--synthetic-fallback", action="store_true")
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "res_ph_cayley",
            "res_ph_cayley_do",
            "res_free_lowrank",
            "res_ph_no_history",
            "res_gru_rssm",
            "fno_mpc",
        ],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    epochs = 4 if args.smoke else args.epochs
    seeds = [args.seeds[0]] if args.smoke else args.seeds
    horizon = min(8, args.horizon) if args.smoke else args.horizon
    eff_plan_h = min(horizon, 16) if args.plan_horizon is None else min(horizon, max(1, int(args.plan_horizon)))

    env, data = load_or_build_v2_dataset(
        env_name=args.env,
        cache_path=args.cache_path,
        horizon=horizon,
        noise_std=args.noise_std,
        sensor_mode=args.sensor_mode,
        device=device,
        smoke=args.smoke,
        synthetic_fallback=args.synthetic_fallback,
        seed_offset=args.seed_offset,
    )

    runs: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {}

    if not args.skip_classical:
        for crec in evaluate_classical_controlgym_baselines(env, args.env, data, plan_horizon=eff_plan_h):
            runs.append(crec)
            grouped.setdefault(crec["method"], []).append(crec)
            print(
                f"[ControlGym-v2 {args.env} H={horizon} Hp={eff_plan_h} noise={args.noise_std} {args.sensor_mode}] "
                f"{crec['method']} | id={crec['id_control']['paired_gain_pct']:.2f}% | "
                f"d50={crec['dropout_50pct']['paired_gain_pct']:.2f}% | "
                f"blk={crec['block_blackout_control']['paired_gain_pct']:.2f}%"
            )

    for method in args.methods:
        for seed in seeds:
            rec = run_one_model(
                env,
                data,
                method,
                seed,
                epochs,
                args.batch_size,
                device,
                use_barrier=args.use_barrier,
                planner_cost=args.planner_cost,
                mpc_mode=args.mpc_mode,
                plan_horizon=eff_plan_h,
            )
            runs.append(rec)
            grouped.setdefault(method, []).append(rec)
            print(
                f"[ControlGym-v2 {args.env} H={horizon} Hp={eff_plan_h} noise={args.noise_std} {args.sensor_mode}] "
                f"{method} seed={seed} best_ep={rec['best_epoch']} | id={rec['id_control']['paired_gain_pct']:.2f}% | "
                f"d50={rec['dropout_50pct']['paired_gain_pct']:.2f}% | "
                f"blk={rec['block_blackout_control']['paired_gain_pct']:.2f}%"
            )

    summary_rows = []
    for method, recs in grouped.items():
        id_g = [r["id_control"]["paired_gain_pct"] for r in recs]
        d50_g = [r["dropout_50pct"]["paired_gain_pct"] for r in recs]
        blk_g = [r["block_blackout_control"]["paired_gain_pct"] for r in recs]
        dj_id = [r["id_control"]["delta_j_abs"] for r in recs]
        w10_id = [r["id_control"]["worst_10pct_gain_pct"] for r in recs]
        summary_rows.append(
            {
                "env": args.env,
                "horizon": horizon,
                "plan_horizon": eff_plan_h,
                "noise_std": float(args.noise_std),
                "sensor_mode": args.sensor_mode,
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

    out_json = args.out_dir / "controlgym_v2_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "env": args.env,
                "horizon": horizon,
                "plan_horizon": eff_plan_h,
                "planner_cost": args.planner_cost,
                "mpc_mode": args.mpc_mode,
                "noise_std": args.noise_std,
                "sensor_mode": args.sensor_mode,
                "summary": summary_rows,
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    headers = list(summary_rows[0].keys())
    md_lines = [
        f"# ControlGym v2 Benchmark ({args.env}, H={horizon}, Hp={eff_plan_h}, noise_std={args.noise_std}, sensor={args.sensor_mode})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        vals = [f"{r[h]:.3f}" if isinstance(r[h], float) else str(r[h]) for h in headers]
        md_lines.append("| " + " | ".join(vals) + " |")
    out_md = args.out_dir / "controlgym_v2_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved -> {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
