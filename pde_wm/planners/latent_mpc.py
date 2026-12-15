"""Gradient-Hybrid Latent MPC Planner and Kong & Fresca (2026) Action-Gradient Auditor."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F


class GradientHybridLatentMPC:
    """Zero-shot receding-horizon planner combining CEM exploration with analytic gradient refinement."""

    def __init__(
        self,
        action_dim: int,
        horizon: int = 8,
        cem_samples: int = 64,
        cem_iters: int = 3,
        cem_elites: int = 12,
        grad_steps: int = 5,
        grad_lr: float = 0.06,
        action_bound: float = 1.2,
        action_weight: float = 0.01,
        energy_limit: float | None = None,
        energy_penalty: float = 5.0,
    ) -> None:
        self.action_dim = action_dim
        self.horizon = horizon
        self.cem_samples = cem_samples
        self.cem_iters = cem_iters
        self.cem_elites = cem_elites
        self.grad_steps = grad_steps
        self.grad_lr = grad_lr
        self.action_bound = action_bound
        self.action_weight = action_weight
        self.energy_limit = energy_limit
        self.energy_penalty = energy_penalty
        self.last_barrier_trigger_rate: float = 0.0

    def plan_step(
        self,
        z0: torch.Tensor,
        rollout_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        readout_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        objective: str = "stabilize",
        z_goal: torch.Tensor | None = None,
        field_cost_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        rng: torch.Generator | None = None,
    ) -> Tuple[torch.Tensor, float]:
        """Plan optimal action sequence for batch of initial states z0 [B, ...].

        Returns:
            action_0: [B, action_dim]
            latency_ms: wall-clock planning time per step (ms)
        """
        t0 = time.perf_counter()
        b = z0.shape[0]
        device = z0.device

        def eval_trajectory_cost(z_start: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
            # z_start: [N, ...], act_seq: [N, H, A]
            z_traj = rollout_fn(z_start, act_seq)  # [N, H, ...]
            act_cost = self.action_weight * act_seq.square().mean(dim=(-2, -1))
            if objective == "goal" and z_goal is not None:
                # Track z_goal [B, D]
                goal_exp = z_goal
                if goal_exp.shape[0] != z_traj.shape[0]:
                    rep = z_traj.shape[0] // goal_exp.shape[0]
                    goal_exp = goal_exp.unsqueeze(1).expand(-1, rep, *goal_exp.shape[1:]).reshape(-1, *goal_exp.shape[1:])
                diff = (z_traj - goal_exp.unsqueeze(1)).reshape(z_traj.shape[0], self.horizon, -1)
                state_cost = diff.square().mean(dim=(-2, -1))
            elif field_cost_fn is not None:
                state_cost = field_cost_fn(z_traj)
            elif readout_fn is not None:
                q_pred = readout_fn(z_traj.reshape(-1, *z_traj.shape[2:])).view(z_traj.shape[0], self.horizon, -1)
                if objective == "target_energy":
                    state_cost = (q_pred[..., 0] - 0.25).square().mean(dim=-1)
                else:
                    state_cost = q_pred[..., 0].mean(dim=-1)
            else:
                state_cost = z_traj.reshape(z_traj.shape[0], self.horizon, -1).square().mean(dim=(-2, -1))

            if self.energy_limit is not None:
                # Passivity / energy safety barrier H(z) = 0.5 ||z||^2
                h_vals = 0.5 * z_traj.reshape(z_traj.shape[0], self.horizon, -1).square().sum(dim=-1)
                safety_pen = self.energy_penalty * F.relu(h_vals - self.energy_limit).square().mean(dim=-1)
            else:
                safety_pen = 0.0
            return state_cost + act_cost + safety_pen

        # 1. Batched CEM exploration (no grad)
        mean = torch.zeros(b, self.horizon, self.action_dim, device=device)
        std = torch.full_like(mean, 0.6 * self.action_bound)
        z0_rep = z0.unsqueeze(1).expand(-1, self.cem_samples, *z0.shape[1:]).reshape(b * self.cem_samples, *z0.shape[1:])

        gen_dev = rng.device if (rng is not None and hasattr(rng, "device")) else torch.device("cpu")
        with torch.no_grad():
            for _ in range(self.cem_iters):
                if rng is not None:
                    noise = torch.randn(
                        b, self.cem_samples, self.horizon, self.action_dim, generator=rng, device=gen_dev
                    ).to(device)
                else:
                    noise = torch.randn(b, self.cem_samples, self.horizon, self.action_dim, device=device)
                cand = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-self.action_bound, self.action_bound)
                costs = eval_trajectory_cost(z0_rep, cand.view(b * self.cem_samples, self.horizon, self.action_dim))
                costs = costs.view(b, self.cem_samples)
                elite_idx = costs.topk(self.cem_elites, dim=1, largest=False).indices
                gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.horizon, self.action_dim)
                elites = cand.gather(1, gather_idx)
                mean = elites.mean(dim=1)
                std = elites.std(dim=1).clamp(min=0.05)

        # 2. Analytic latent gradient refinement from CEM warm start
        a_opt = mean.detach().clone().requires_grad_(True)
        if self.grad_steps > 0:
            optim = torch.optim.Adam([a_opt], lr=self.grad_lr)
            for _ in range(self.grad_steps):
                optim.zero_grad()
                loss = eval_trajectory_cost(z0.detach(), a_opt.clamp(-self.action_bound, self.action_bound)).sum()
                loss.backward()
                optim.step()
                with torch.no_grad():
                    a_opt.clamp_(-self.action_bound, self.action_bound)

        if self.energy_limit is not None:
            with torch.no_grad():
                z_opt = rollout_fn(z0.detach(), a_opt.detach().clamp(-self.action_bound, self.action_bound))
                h_opt = 0.5 * z_opt.reshape(z_opt.shape[0], self.horizon, -1).square().sum(dim=-1)
                self.last_barrier_trigger_rate = float((h_opt > self.energy_limit).float().mean().item())
        else:
            self.last_barrier_trigger_rate = 0.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return a_opt.detach()[:, 0], latency_ms


def audit_action_gradients(
    env,
    states: torch.Tensor,
    actions: torch.Tensor,
    model_cost_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    horizon: int = 1,
    objective: str = "stabilize",
    eps: float = 1e-3,
    forcing_params: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Compute Kong & Fresca (2611.13203) held-out action-gradient audit statistics.

    Measures agreement between surrogate/world-model action gradients d(J_H)/da and
    true PDE solver central finite differences across held-out states and actuators.
    """
    b, d_a = actions.shape

    # 1. High-fidelity solver central finite-difference gradients
    hf_grads = torch.zeros_like(actions)
    with torch.no_grad():
        for i in range(d_a):
            e_i = torch.zeros_like(actions)
            e_i[:, i] = eps
            s_p = states.clone()
            s_m = states.clone()
            j_p = torch.zeros(b, device=states.device)
            j_m = torch.zeros(b, device=states.device)
            a_p = actions + e_i
            a_m = actions - e_i
            for _ in range(horizon):
                s_p = env.step(s_p, a_p, forcing_params=forcing_params)
                s_m = env.step(s_m, a_m, forcing_params=forcing_params)
                j_p = j_p + env.compute_step_cost(s_p, a_p, objective=objective)
                j_m = j_m + env.compute_step_cost(s_m, a_m, objective=objective)
            hf_grads[:, i] = (j_p - j_m) / (2.0 * eps)

    # 2. Surrogate / World Model analytic gradients
    a_req = actions.detach().clone().requires_grad_(True)
    pred_cost = model_cost_fn(states, a_req)
    wm_grads = torch.autograd.grad(pred_cost.sum(), a_req)[0].detach()

    # 3. Audit metrics
    g_true = hf_grads.reshape(-1)
    g_hat = wm_grads.reshape(-1)
    g_true_c = g_true - g_true.mean()
    g_hat_c = g_hat - g_hat.mean()
    pooled_pearson = float(
        (g_true_c * g_hat_c).sum() / (g_true_c.norm() * g_hat_c.norm() + 1e-8)
    )
    sign_agreement = float((torch.sign(g_true) == torch.sign(g_hat)).float().mean().item())
    per_state_cos = F.cosine_similarity(hf_grads, wm_grads, dim=-1).mean().item()

    actuator_corrs = []
    for i in range(d_a):
        gt_i = hf_grads[:, i] - hf_grads[:, i].mean()
        gh_i = wm_grads[:, i] - wm_grads[:, i].mean()
        actuator_corrs.append(float((gt_i * gh_i).sum() / (gt_i.norm() * gh_i.norm() + 1e-8)))
    median_act_corr = float(torch.tensor(actuator_corrs).median().item())

    return {
        "pooled_pearson": pooled_pearson,
        "sign_agreement": sign_agreement,
        "median_actuator_corr": median_act_corr,
        "per_state_cosine": float(per_state_cos),
    }
