#!/usr/bin/env python3
"""External ControlGym Allen-Cahn benchmark with matched solver budget.

Wraps `controlgym.make("allen_cahn")` into the unified field/sparse-sensor interface
so Route A, Route B, and baselines train and evaluate under identical budget and protocol.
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

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from pde_wm.models.fno_baseline import ActionFNO
from pde_wm.models.route_a_act_jepa import ActPDEJEPA
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.planners.latent_mpc import audit_action_gradients
from pde_wm.utils.runtime import JSONLLogger, apply_cuda_memory_cap, autocast_context, resolve_device, seed_everything
from scripts.run_experiment import build_method, evaluate_closed_loop_control, evaluate_passive_long_rollout


class AllenCahnControlGymWrapper:
    """Batch-compatible PyTorch wrapper around controlgym's allen_cahn PDE environment."""

    def __init__(self, action_scale: float = 1.0) -> None:
        import controlgym

        self._env = controlgym.make("allen_cahn")
        self.spatial_dim = 1
        self.spatial_shape = (int(self._env.state.shape[0]),)
        self.channels = 1
        self.action_dim = int(self._env.n_action)
        self.num_sensors = int(self._env.n_observation)
        self._obs_c = torch.as_tensor(self._env.C, dtype=torch.float32)
        self.observable_dim = 3
        self.action_scale = float(action_scale)

    def sample_initial_state(self, batch_size: int, seed: int | None = None) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        states = []
        n = self.spatial_shape[0]
        x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        for i in range(batch_size):
            # Diverse initializations around controlgym reset + smooth multi-mode perturbations
            s_seed = int(rng.integers(0, 100000))
            self._env.reset(seed=s_seed)
            base = np.asarray(self._env.state, dtype=np.float32).copy()
            if i % 2 == 1:
                c1, c2 = rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.25)
                p1, p2 = rng.uniform(0.0, 2.0 * np.pi), rng.uniform(0.0, 2.0 * np.pi)
                base = np.clip(base + c1 * np.sin(2.0 * x + p1) + c2 * np.cos(3.0 * x + p2), -1.5, 1.5)
            states.append(torch.from_numpy(base.astype(np.float32)).unsqueeze(0))
        return torch.stack(states, dim=0)  # [B, 1, N]

    def step(self, u: torch.Tensor, a: torch.Tensor, param_override: float | None = None) -> torch.Tensor:
        _ = param_override
        device, dtype = u.device, u.dtype
        u_np = u.detach().cpu().numpy()
        a_np = np.clip(a.detach().cpu().numpy(), -1.5, 1.5) * self.action_scale
        next_states = np.empty_like(u_np, dtype=np.float32)
        for i in range(u_np.shape[0]):
            self._env.state = u_np[i, 0].astype(np.float64).copy()
            self._env.step(a_np[i].astype(np.float64))
            next_states[i, 0] = np.asarray(self._env.state, dtype=np.float32)
        return torch.from_numpy(next_states).to(device=device, dtype=dtype)

    def observe_sparse(
        self,
        u: torch.Tensor,
        num_sensors: int | None = None,
        noise_std: float = 0.0,
        dropout_mask: torch.Tensor | None = None,
    ):
        _ = num_sensors
        device, dtype = u.device, u.dtype
        c_mat = self._obs_c.to(device=device, dtype=torch.float32)
        y = torch.matmul(u[:, 0].float(), c_mat.T).to(dtype)
        if noise_std > 0.0:
            y = y + torch.randn_like(y) * noise_std
        mask = torch.ones_like(y) if dropout_mask is None else dropout_mask.to(device=device, dtype=dtype)
        y = y * mask
        return y, mask

    @staticmethod
    def compute_functionals(u: torch.Tensor) -> torch.Tensor:
        u_f = u.float()
        e_l2 = u_f.square().mean(dim=(-2, -1))
        grad_e = (u_f[..., 1:] - u_f[..., :-1]).square().mean(dim=(-2, -1)) * 10.0
        mean_sq = u_f.mean(dim=(-2, -1)).square()
        return torch.stack([e_l2, grad_e, mean_sq], dim=-1)

    def compute_step_cost(
        self,
        u: torch.Tensor,
        a: torch.Tensor,
        objective: str = "stabilize",
        target_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.compute_functionals(u)
        act_pen = 0.01 * a.float().square().mean(dim=-1)
        if objective == "target_energy":
            return (q[:, 0] - 0.25).square() + act_pen
        if objective == "goal" and target_state is not None:
            return (u.float() - target_state.float()).square().mean(dim=(-2, -1)) + act_pen
        return q[:, 0] + act_pen


def _generate_split(env: AllenCahnControlGymWrapper, n_trajs: int, horizon: int, noise_std: float, seed: int) -> Dict[str, torch.Tensor]:
    rng_gen = torch.Generator().manual_seed(seed)
    u_cur = env.sample_initial_state(n_trajs, seed=seed)
    us, qs, ys, ms = [], [], [], []
    actions = []
    # Smoothly correlated bounded excitation
    a_prev = torch.zeros(n_trajs, env.action_dim)
    for k in range(horizon):
        qs.append(env.compute_functionals(u_cur))
        yk, mk = env.observe_sparse(u_cur, noise_std=noise_std)
        us.append(u_cur)
        ys.append(yk)
        ms.append(mk)
        noise_a = (torch.rand(n_trajs, env.action_dim, generator=rng_gen) * 2.0 - 1.0)
        a_cur = torch.clamp(0.6 * a_prev + 0.4 * noise_a, -1.0, 1.0)
        actions.append(a_cur)
        u_cur = env.step(u_cur, a_cur)
        a_prev = a_cur
    us.append(u_cur)
    qs.append(env.compute_functionals(u_cur))
    yk, mk = env.observe_sparse(u_cur, noise_std=noise_std)
    ys.append(yk)
    ms.append(mk)
    return {
        "u": torch.stack(us, dim=1),
        "a": torch.stack(actions, dim=1),
        "q": torch.stack(qs, dim=1),
        "y_sparse": torch.stack(ys, dim=1),
        "mask": torch.stack(ms, dim=1),
    }


def _generate_dataset(cache_path: Path, total_trajs: int, horizon: int, val_trajs: int, audit_n: int, seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    env = AllenCahnControlGymWrapper()
    noise_std = 0.01

    n_95 = max(4, int(round(0.95 * total_trajs)))
    n_pert_trajs = max(2, total_trajs - n_95)
    print(f"[ControlGym] Generating matched-budget Allen-Cahn data: train_100={total_trajs}x{horizon}, train_95={n_95}x{horizon} + pert...")

    train_95 = _generate_split(env, n_95, horizon, noise_std=noise_std, seed=seed)
    train_extra = _generate_split(env, n_pert_trajs, horizon, noise_std=noise_std, seed=seed + 101)
    train_100 = {k: torch.cat([train_95[k], train_extra[k]], dim=0) for k in train_95}

    # Budget-matched finite-difference perturbation pairs using the 5% extra budget (~n_pert_trajs * horizon / 2 pairs)
    eps = 0.05
    u_src = train_extra["u"][:, :-1].reshape(-1, 1, env.spatial_shape[0])
    a_src = train_extra["a"].reshape(-1, env.action_dim)
    max_pairs = max(8, (n_pert_trajs * horizon) // 2)
    u_t = u_src[:max_pairs]
    a_t = a_src[:max_pairs]
    rng_g = torch.Generator().manual_seed(seed + 202)
    v_dir = torch.randn(u_t.shape[0], env.action_dim, generator=rng_g)
    v_dir = v_dir / v_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u_plus = env.step(u_t, a_t + eps * v_dir)
    u_minus = env.step(u_t, a_t - eps * v_dir)
    pert_5 = {
        "u_t": u_t,
        "a_t": a_t,
        "v_dir": v_dir,
        "u_next_plus": u_plus,
        "u_next_minus": u_minus,
        "eps": eps,
    }

    val_id = _generate_split(env, val_trajs, horizon, noise_std=noise_std, seed=seed + 303)
    audit_u = val_id["u"][:audit_n, 0] if val_trajs >= audit_n else _generate_split(env, audit_n, 2, noise_std=noise_std, seed=seed + 404)["u"][:, 0]
    audit_a = (torch.rand(audit_u.shape[0], env.action_dim, generator=rng_g) * 2.0 - 1.0) * 0.6

    dataset = {
        "meta": {
            "env": "controlgym_allen_cahn",
            "spatial_dim": env.spatial_dim,
            "spatial_shape": list(env.spatial_shape),
            "channels": env.channels,
            "action_dim": env.action_dim,
            "num_sensors": env.num_sensors,
            "observable_dim": env.observable_dim,
            "horizon": horizon,
            "noise_std": noise_std,
            "pert_eps": eps,
        },
        "train_100": train_100,
        "train_95": train_95,
        "pert_5": pert_5,
        "val_id": val_id,
        "audit": {"u": audit_u, "a": audit_a},
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, cache_path)
    print(f"[ControlGym] Saved {cache_path} in {time.perf_counter() - t0:.1f}s")
    return dataset


def _train_and_eval_one(
    method: str,
    seed: int,
    dataset: Dict[str, Any],
    env: AllenCahnControlGymWrapper,
    epochs: int,
    batch_size: int,
    lr: float,
    precision: str,
    out_dir: Path,
    device: torch.device,
    eval_episodes: int,
    eval_horizon: int,
) -> Dict[str, Any]:
    seed_everything(seed)
    meta = dataset["meta"]
    model = build_method(method, meta, device, dt=0.2)

    warmup_epochs = min(5, max(1, epochs // 4))
    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = min(1.0, max(0.0, float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_95 = method == "act_jepa"
    train_split = dataset["train_95"] if use_95 else dataset["train_100"]
    pert_split = dataset["pert_5"] if use_95 else None

    train_loader = DataLoader(
        TensorDataset(train_split["u"], train_split["a"], train_split["q"], train_split["y_sparse"], train_split["mask"]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_split = dataset["val_id"]
    val_loader = DataLoader(
        TensorDataset(val_split["u"], val_split["a"], val_split["q"], val_split["y_sparse"], val_split["mask"]),
        batch_size=batch_size,
        shuffle=False,
    )

    run_dir = out_dir / f"allen_cahn__{method}__seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLLogger(run_dir / "train_log.jsonl")

    best_val = float("inf")
    best_ep = epochs
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        ep_stats: Dict[str, float] = {}
        nb = 0
        for u_b, a_b, q_b, y_b, m_b in train_loader:
            u_b, a_b, q_b, y_b, m_b = u_b.to(device), a_b.to(device), q_b.to(device), y_b.to(device), m_b.to(device)
            pert_b = None
            if pert_split is not None:
                p_idx = torch.randint(0, pert_split["u_t"].shape[0], (min(batch_size, pert_split["u_t"].shape[0]),))
                pert_b = {
                    "u_t": pert_split["u_t"][p_idx].to(device),
                    "a_t": pert_split["a_t"][p_idx].to(device),
                    "v_dir": pert_split["v_dir"][p_idx].to(device),
                    "u_next_plus": pert_split["u_next_plus"][p_idx].to(device),
                    "u_next_minus": pert_split["u_next_minus"][p_idx].to(device),
                    "eps": pert_split["eps"],
                }
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                if isinstance(model, ActPDEJEPA):
                    loss, stats = model.compute_training_loss(u_b, a_b, q_b, pert_batch=pert_b)
                elif isinstance(model, PortHamiltonianPDEWorldModel):
                    loss, stats = model.compute_training_loss(u_b, a_b, y_b, m_b, q_b)
                else:
                    loss, stats = model.compute_training_loss(u_b, a_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for k, v in stats.items():
                ep_stats[k] = ep_stats.get(k, 0.0) + v
            nb += 1
        scheduler.step()
        avg = {k: v / max(1, nb) for k, v in ep_stats.items()}
        avg["epoch"] = epoch
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            v_sum, v_nb = 0.0, 0
            with torch.no_grad():
                for u_v, a_v, q_v, y_v, m_v in val_loader:
                    u_v, a_v, q_v, y_v, m_v = u_v.to(device), a_v.to(device), q_v.to(device), y_v.to(device), m_v.to(device)
                    with autocast_context(device, precision):
                        if isinstance(model, ActPDEJEPA):
                            vl, _ = model.compute_training_loss(u_v, a_v, q_v, pert_batch=None)
                        elif isinstance(model, PortHamiltonianPDEWorldModel):
                            vl, _ = model.compute_training_loss(u_v, a_v, y_v, m_v, q_v)
                        else:
                            vl, _ = model.compute_training_loss(u_v, a_v)
                    v_sum += float(vl.item())
                    v_nb += 1
            v_avg = v_sum / max(1, v_nb)
            avg["val_loss"] = v_avg
            if math.isfinite(v_avg) and v_avg < best_val:
                best_val = v_avg
                best_ep = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        logger.log(avg)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    energy_limit = None
    if method == "ph_wm_cayley" and isinstance(model, PortHamiltonianPDEWorldModel):
        with torch.no_grad():
            u_s = train_split["u"][:48]
            z_s = model.encode_privileged(u_s.reshape(-1, *u_s.shape[2:]).to(device))
            energy_limit = float(1.25 * torch.quantile(model.hamiltonian(z_s).float(), 0.99).item())

    val_u0 = val_split["u"][:eval_episodes, 0].to(device)
    n_sens = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])

    id_ctrl = evaluate_closed_loop_control(
        env, model, method, val_u0, eval_horizon, n_sens, noise_std, objective="stabilize", energy_limit=energy_limit
    )
    drop50 = evaluate_closed_loop_control(
        env, model, method, val_u0, eval_horizon, n_sens, noise_std, objective="stabilize", sensor_dropout_prob=0.5, energy_limit=energy_limit
    )
    audit_u = dataset["audit"]["u"][: min(16, dataset["audit"]["u"].shape[0])].to(device)
    audit_a = dataset["audit"]["a"][: audit_u.shape[0]].to(device)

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

    summary = {
        "env": "controlgym_allen_cahn",
        "method": method,
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_loss": best_val if math.isfinite(best_val) else None,
        "num_params": sum(p.numel() for p in model.parameters()),
        "id_control": id_ctrl,
        "sensor_dropout_50pct": drop50,
        "action_gradient_audit": grad_audit,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "meta": meta, "summary": summary}, run_dir / "checkpoint.pt")
    print(
        f"[ControlGym] {method:18s} seed={seed} | ID_gain={id_ctrl['paired_gain_pct']:6.2f}% "
        f"| Drop50={drop50['paired_gain_pct']:6.2f}% | GradCos={grad_audit['per_state_cosine']:.3f}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="External ControlGym allen_cahn Benchmark for Wave-3")
    parser.add_argument("--cache-path", type=Path, default=Path("data/generated_v3/controlgym_allen_cahn.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave3_controlgym"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["act_jepa", "lewm_pde", "pdejepa_act", "ph_wm_cayley", "ph_dreamer_rk4", "unconstrained_rssm", "fno_mpc"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)

    if args.smoke:
        cache_path = args.out_dir / "smoke_allen_cahn.pt"
        out_dir = args.out_dir
        methods = [m for m in ["act_jepa", "ph_wm_cayley", "fno_mpc"] if m in args.methods] or args.methods[:2]
        seeds = [args.seeds[0]]
        epochs = min(args.epochs, 6)
        dataset = _generate_dataset(cache_path, total_trajs=20, horizon=10, val_trajs=8, audit_n=8, seed=42)
        eval_episodes, eval_horizon = 4, 10
    else:
        cache_path = args.cache_path
        out_dir = args.out_dir
        methods = args.methods
        seeds = args.seeds
        epochs = args.epochs
        if cache_path.exists():
            dataset = torch.load(cache_path, map_location="cpu", weights_only=False)
            print(f"[ControlGym] Reusing cached dataset: {cache_path}")
        else:
            dataset = _generate_dataset(cache_path, total_trajs=240, horizon=20, val_trajs=24, audit_n=32, seed=42)
        eval_episodes, eval_horizon = 16, int(dataset["meta"]["horizon"])

    out_dir.mkdir(parents=True, exist_ok=True)
    env = AllenCahnControlGymWrapper()

    runs: List[Dict[str, Any]] = []
    for method in methods:
        for seed in seeds:
            runs.append(
                _train_and_eval_one(
                    method=method,
                    seed=seed,
                    dataset=dataset,
                    env=env,
                    epochs=epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    precision=args.precision,
                    out_dir=out_dir,
                    device=device,
                    eval_episodes=eval_episodes,
                    eval_horizon=eval_horizon,
                )
            )

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in runs:
        grouped.setdefault(r["method"], []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for method, items in sorted(grouped.items()):
        id_vals = [x["id_control"]["paired_gain_pct"] for x in items]
        dp_vals = [x["sensor_dropout_50pct"]["paired_gain_pct"] for x in items]
        gc_vals = [x["action_gradient_audit"]["per_state_cosine"] for x in items]
        summary_rows.append({
            "method": method,
            "n_seeds": len(items),
            "num_params": items[0]["num_params"],
            "id_gain_mean": float(statistics.mean(id_vals)),
            "id_gain_std": float(statistics.stdev(id_vals)) if len(items) > 1 else 0.0,
            "drop50_gain_mean": float(statistics.mean(dp_vals)),
            "drop50_gain_std": float(statistics.stdev(dp_vals)) if len(items) > 1 else 0.0,
            "grad_cos_mean": float(statistics.mean(gc_vals)),
        })

    (out_dir / "summary_table.json").write_text(json.dumps({"rows": summary_rows, "runs": runs}, indent=2), encoding="utf-8")

    md = [
        "# Wave-3 ControlGym (allen_cahn) Benchmark Summary",
        "",
        "| Method | Seeds | Params | ID Gain % | Drop-50% Gain % | Action Grad Cos |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['method']} | {r['n_seeds']} | {r['num_params']:,} | "
            f"{r['id_gain_mean']:.2f}+/-{r['id_gain_std']:.2f} | "
            f"{r['drop50_gain_mean']:.2f}+/-{r['drop50_gain_std']:.2f} | "
            f"{r['grad_cos_mean']:.3f} |"
        )
    (out_dir / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[ControlGym] Completed -> {out_dir / 'summary_table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
