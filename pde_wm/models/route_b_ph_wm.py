"""Route B: pH-PDE-WM (Dissipative Port-Hamiltonian Belief-Space PDE World Model).

Implements Reviewer #2 hardened architecture:
1. Dual-port dissipative absorbing-ball Port-Hamiltonian latent operator:
     dz/dt = (J_theta(z) - R_theta(z)) z + G_theta(z) a_t + F_theta^env(z)
   where J = -J^T, R = alpha*I + L L^T >= alpha*I, ||F^env|| <= M_env.
   Bounded supply port F^env allows sustained limit cycles/turbulence (no underfitting),
   while coercive dissipation R >= alpha*I traps trajectories in a compact positive-invariant ball.
2. Closed-form predictor-corrector Cayley integrator preserving exact discrete power balance
   (plus `rk4` for PH-Dreamer baseline and `unconstrained_gru` for standard RSSM baseline).
3. Privileged-to-Sparse Neural Kalman Belief Filter enabling sparse-sensor (4-16 probes)
   real-time assimilation, dropout resilience, and passivity-certified latent MPC.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrivilegedFieldEncoder(nn.Module):
    """Encodes full privileged PDE state u_t [B, C, *spatial] into canonical phase state z_t [B, D]."""

    def __init__(self, spatial_dim: int, in_channels: int = 1, latent_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.latent_dim = latent_dim
        conv_cls = nn.Conv1d if spatial_dim == 1 else nn.Conv2d
        pool_cls = nn.AdaptiveAvgPool1d if spatial_dim == 1 else nn.AdaptiveAvgPool2d
        pool_out = 8 if spatial_dim == 1 else (8, 8)
        flat_dim = hidden_dim * (8 if spatial_dim == 1 else 64)

        self.net = nn.Sequential(
            conv_cls(in_channels, hidden_dim // 2, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(),
            conv_cls(hidden_dim // 2, hidden_dim, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.SiLU(),
            conv_cls(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.SiLU(),
            pool_cls(pool_out),
            nn.Flatten(),
            nn.Linear(flat_dim, latent_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)


class SpectralFieldDecoder(nn.Module):
    """Decodes latent phase state z_t [B, D] back to physical field [B, C, *spatial]."""

    def __init__(
        self,
        spatial_dim: int,
        spatial_shape: Tuple[int, ...],
        out_channels: int = 1,
        latent_dim: int = 64,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.spatial_shape = spatial_shape
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim

        if spatial_dim == 1:
            self.base_grid = 16
            self.fc = nn.Linear(latent_dim, hidden_dim * self.base_grid)
            self.net = nn.Sequential(
                nn.Upsample(size=spatial_shape[0], mode="linear", align_corners=False),
                nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=5, padding=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(hidden_dim // 2, out_channels, kernel_size=3, padding=1, padding_mode="circular"),
            )
        else:
            self.base_grid = 8
            self.fc = nn.Linear(latent_dim, hidden_dim * self.base_grid * self.base_grid)
            self.net = nn.Sequential(
                nn.Upsample(size=(32, 32), mode="bilinear", align_corners=False),
                nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=5, padding=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Upsample(size=spatial_shape, mode="bilinear", align_corners=False),
                nn.Conv2d(hidden_dim // 2, hidden_dim // 2, kernel_size=3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(hidden_dim // 2, out_channels, kernel_size=3, padding=1, padding_mode="circular"),
            )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        h = self.fc(z)
        if self.spatial_dim == 1:
            h = h.view(b, self.hidden_dim, self.base_grid)
        else:
            h = h.view(b, self.hidden_dim, self.base_grid, self.base_grid)
        return self.net(h)


class DissipativePortHamiltonianCell(nn.Module):
    """Port-Hamiltonian latent transition with Cayley / RK4 / GRU integrator switches."""

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 4,
        hidden_dim: int = 128,
        alpha_diss: float = 0.02,
        m_env: float = 1.5,
        integrator: str = "cayley",
        dt_default: float = 0.2,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.alpha_diss = alpha_diss
        self.m_env = m_env
        self.integrator = integrator
        self.dt_default = float(dt_default)

        if integrator == "unconstrained_gru":
            # Parameter-matched residual GRU+MLP transition (~0.68M 1D / ~1.20M 2D)
            self.gru = nn.GRUCell(latent_dim + action_dim, latent_dim)
            self.res_mlp = nn.Sequential(
                nn.LayerNorm(latent_dim + action_dim),
                nn.Linear(latent_dim + action_dim, 512),
                nn.SiLU(),
                nn.Linear(512, 512),
                nn.SiLU(),
                nn.Linear(512, latent_dim),
            )
            self.proj = nn.Linear(latent_dim, latent_dim)
        else:
            # Output low-rank U, V (for J = U V^T - V U^T), L (for R = alpha*I + L L^T), G, F_env
            self.rank = min(16, latent_dim)
            out_dim = 3 * latent_dim * self.rank + latent_dim * action_dim + latent_dim
            self.op_net = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, out_dim),
            )
            self.register_buffer("eye_d", torch.eye(latent_dim))

    def _operators(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, d = z.shape
        raw = self.op_net(z)
        r_sz = d * self.rank
        scale = 0.5 / math.sqrt(self.rank)

        u_mat = scale * torch.tanh(raw[:, :r_sz].view(b, d, self.rank))
        v_mat = scale * torch.tanh(raw[:, r_sz : 2 * r_sz].view(b, d, self.rank))
        l_mat = scale * torch.tanh(raw[:, 2 * r_sz : 3 * r_sz].view(b, d, self.rank))

        j_mat = torch.bmm(u_mat, v_mat.transpose(-1, -2)) - torch.bmm(v_mat, u_mat.transpose(-1, -2))
        r_mat = self.alpha_diss * self.eye_d.unsqueeze(0) + torch.bmm(l_mat, l_mat.transpose(-1, -2))

        g_start = 3 * r_sz
        f_start = g_start + d * self.action_dim
        g_mat = raw[:, g_start:f_start].view(b, d, self.action_dim)
        # Bounded environmental supply port preventing underfitting on forced flows (0 if ablated)
        if self.m_env == 0.0:
            f_env = torch.zeros_like(raw[:, f_start:])
        else:
            f_env = self.m_env * torch.tanh(raw[:, f_start:])
        return j_mat, r_mat, g_mat, f_env

    def rhs(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        j_mat, r_mat, g_mat, f_env = self._operators(z)
        m_mat = j_mat - r_mat
        mz = torch.bmm(m_mat, z.unsqueeze(-1)).squeeze(-1)
        ga = torch.bmm(g_mat, action.unsqueeze(-1)).squeeze(-1)
        return mz + ga + f_env

    def forward_step(
        self, z: torch.Tensor, action: torch.Tensor, dt: float | None = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        step_dt = self.dt_default if dt is None else float(dt)
        if self.integrator == "unconstrained_gru":
            inp = torch.cat([z, action], dim=-1)
            h_next = self.gru(inp, z)
            z_next = self.proj(h_next) + 0.25 * self.res_mlp(inp)
            aux = {"power_residual": z.new_zeros(())}
            return z_next, aux

        if self.integrator == "rk4":
            k1 = self.rhs(z, action)
            k2 = self.rhs(z + 0.5 * step_dt * k1, action)
            k3 = self.rhs(z + 0.5 * step_dt * k2, action)
            k4 = self.rhs(z + step_dt * k3, action)
            z_next = z + (step_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            aux = {"power_residual": z.new_zeros(())}
            return z_next, aux

        if self.integrator == "cayley":
            # Differentiable Predictor-Corrector Closed-Form Cayley Integrator in fp32
            orig_dtype = z.dtype
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                z32 = z.float()
                a32 = action.float()
                z_pred = z32 + step_dt * self.rhs(z32, a32)
                z_anchor = 0.5 * (z32 + z_pred)
                j_mat, r_mat, g_mat, f_env = self._operators(z_anchor)
                m_mat = j_mat - r_mat

                eye = self.eye_d.unsqueeze(0).float()
                half_dt_m = (0.5 * step_dt) * m_mat
                lhs = eye - half_dt_m
                rhs_vec = torch.bmm((eye + half_dt_m), z32.unsqueeze(-1)).squeeze(-1) + step_dt * (
                    torch.bmm(g_mat, a32.unsqueeze(-1)).squeeze(-1) + f_env
                )
                z_next_fp32 = torch.linalg.solve(lhs, rhs_vec.unsqueeze(-1)).squeeze(-1)

                # Exact discrete power balance check: H(z_{t+1}) - H(z_t) vs rhs at z_mid
                z_mid = 0.5 * (z32 + z_next_fp32)
                dh = 0.5 * (z_next_fp32.square().sum(dim=-1) - z32.square().sum(dim=-1))
                diss = torch.bmm(z_mid.unsqueeze(1), torch.bmm(r_mat, z_mid.unsqueeze(-1))).squeeze(-1).squeeze(-1)
                supply = (
                    z_mid
                    * (torch.bmm(g_mat, a32.unsqueeze(-1)).squeeze(-1) + f_env)
                ).sum(dim=-1)
                power_res = (dh - step_dt * (-diss + supply)).abs().mean()
            return z_next_fp32.to(orig_dtype), {"power_residual": power_res}

        raise ValueError(f"Unknown integrator: {self.integrator}")


class NeuralKalmanBeliefFilter(nn.Module):
    """Gaussian belief filter assimilating sparse noisy sensor packets into pH phase space."""

    def __init__(
        self,
        obs_dim: int,
        latent_dim: int = 64,
        action_dim: int = 4,
        hidden_dim: int = 128,
        use_kalman: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.use_kalman = use_kalman

        # Encodes [y_sparse, mask] -> candidate observation embedding & measurement confidence
        self.obs_encoder = nn.Sequential(
            nn.Linear(2 * obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.prior_var_net = nn.Sequential(
            nn.Linear(2 * latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.gain_net = nn.Sequential(
            nn.Linear(latent_dim + 2 * obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Sigmoid(),
        )

    def init_belief(self, y0: torch.Tensor, mask0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        obs_in = torch.cat([y0, mask0], dim=-1)
        mu0 = self.obs_encoder(obs_in)
        logvar0 = torch.full_like(mu0, -1.0)
        return mu0, logvar0

    def assimilate_step(
        self,
        mu_prior: torch.Tensor,
        logvar_prev: torch.Tensor,
        a_prev: torch.Tensor,
        y_curr: torch.Tensor,
        mask_curr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prior_logvar = self.prior_var_net(torch.cat([mu_prior, logvar_prev, a_prev], dim=-1)).clamp(-6.0, 2.0)
        prior_var = torch.exp(prior_logvar)

        obs_in = torch.cat([y_curr, mask_curr], dim=-1)
        z_obs = self.obs_encoder(obs_in)
        if not self.use_kalman:
            return z_obs, prior_logvar

        kalman_gain = self.gain_net(torch.cat([prior_var, obs_in], dim=-1))

        # Mask-aware dampening: when all sensors drop out, rely purely on pH physics prior
        sensor_avail = mask_curr.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        effective_gain = kalman_gain * sensor_avail

        mu_post = mu_prior + effective_gain * (z_obs - mu_prior)
        post_var = (1.0 - 0.9 * effective_gain) * prior_var
        return mu_post, torch.log(post_var.clamp(min=1e-6))


class PortHamiltonianPDEWorldModel(nn.Module):
    """Complete Route B World Model with Privileged-to-Sparse Assimilation & pH Safety."""

    def __init__(
        self,
        spatial_dim: int,
        spatial_shape: Tuple[int, ...],
        action_dim: int,
        obs_dim: int,
        observable_dim: int = 3,
        in_channels: int = 1,
        latent_dim: int = 64,
        integrator: str = "cayley",
        alpha_diss: float = 0.02,
        m_env: float = 1.5,
        reactive_policy: bool = False,
        dt_default: float = 0.2,
        use_kalman: bool = True,
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.spatial_shape = spatial_shape
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.integrator = integrator
        self.dt_default = float(dt_default)

        self.priv_encoder = PrivilegedFieldEncoder(spatial_dim, in_channels, latent_dim)
        self.decoder = SpectralFieldDecoder(spatial_dim, spatial_shape, in_channels, latent_dim)
        self.dynamics = DissipativePortHamiltonianCell(
            latent_dim=latent_dim,
            action_dim=action_dim,
            alpha_diss=alpha_diss,
            m_env=m_env,
            integrator=integrator,
            dt_default=dt_default,
        )
        self.belief_filter = NeuralKalmanBeliefFilter(
            obs_dim=obs_dim, latent_dim=latent_dim, action_dim=action_dim, use_kalman=use_kalman
        )
        self.readout_head = nn.Sequential(
            nn.Linear(2 * latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, observable_dim),
        )
        self.reactive_policy = (
            nn.Sequential(nn.Linear(latent_dim, 128), nn.SiLU(), nn.Linear(128, action_dim), nn.Tanh())
            if reactive_policy
            else None
        )

    @staticmethod
    def hamiltonian(z: torch.Tensor) -> torch.Tensor:
        """Canonical quadratic energy H(z) = 0.5 * ||z||^2."""
        return 0.5 * z.square().sum(dim=-1)

    def encode_privileged(self, u: torch.Tensor) -> torch.Tensor:
        return self.priv_encoder(u)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def predict_observables(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout_head(torch.cat([z, z.square()], dim=-1)).square()

    def rollout_latent(self, z0: torch.Tensor, actions: torch.Tensor, dt: float | None = None) -> torch.Tensor:
        zs = []
        z = z0
        for h in range(actions.shape[1]):
            z, _ = self.dynamics.forward_step(z, actions[:, h], dt=dt)
            zs.append(z)
        return torch.stack(zs, dim=1)

    def filter_sparse_sequence(
        self, y_seq: torch.Tensor, mask_seq: torch.Tensor, a_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run online neural Kalman belief assimilation over sparse sensor history."""
        b, t = y_seq.shape[0], y_seq.shape[1]
        mu, logvar = self.belief_filter.init_belief(y_seq[:, 0], mask_seq[:, 0])
        mus, logvars = [mu], [logvar]
        for k in range(t - 1):
            mu_prior, _ = self.dynamics.forward_step(mu, a_seq[:, k])
            mu, logvar = self.belief_filter.assimilate_step(
                mu_prior, logvar, a_seq[:, k], y_seq[:, k + 1], mask_seq[:, k + 1]
            )
            mus.append(mu)
            logvars.append(logvar)
        return torch.stack(mus, dim=1), torch.stack(logvars, dim=1)

    def compute_imagination_policy_loss(
        self, mu_start: torch.Tensor, horizon: int = 4, action_bound: float = 1.2
    ) -> torch.Tensor:
        """Differentiable latent-imagination actor objective minimizing imagined stabilization cost."""
        assert self.reactive_policy is not None
        z = mu_start.detach()
        total_cost = z.new_zeros(())
        for _ in range(horizon):
            a = self.reactive_policy(z) * action_bound
            z, _ = self.dynamics.forward_step(z, a)
            q_pred = self.predict_observables(z)[:, 0]
            total_cost = total_cost + (q_pred.mean() + 0.01 * a.square().mean())
        return total_cost / float(horizon)

    def compute_training_loss(
        self,
        u_seq: torch.Tensor,
        a_seq: torch.Tensor,
        y_sparse_seq: torch.Tensor,
        mask_seq: torch.Tensor,
        q_seq: torch.Tensor | None = None,
        recon_weight: float = 1.0,
        dyn_weight: float = 1.0,
        belief_weight: float = 1.0,
        readout_weight: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, t = u_seq.shape[0], u_seq.shape[1]
        u_flat = u_seq.reshape(b * t, *u_seq.shape[2:])

        # 1. Privileged phase-space encoding & physical field reconstruction
        z_priv_all = self.priv_encoder(u_flat)
        z_priv_seq = z_priv_all.view(b, t, self.latent_dim)
        u_recon = self.decoder(z_priv_all).view_as(u_seq)
        recon_loss = F.mse_loss(u_recon, u_seq)

        # 2. Privileged Port-Hamiltonian 1-step + multi-step latent & decoded rollout
        z_one_step, _ = self.dynamics.forward_step(
            z_priv_seq[:, :-1].reshape(-1, self.latent_dim),
            a_seq.reshape(-1, self.action_dim),
        )
        dyn_step_loss = F.mse_loss(z_one_step.view(b, t - 1, self.latent_dim), z_priv_seq[:, 1:])

        z_roll = []
        z = z_priv_seq[:, 0]
        power_residuals = []
        for k in range(t - 1):
            z, aux = self.dynamics.forward_step(z, a_seq[:, k])
            z_roll.append(z)
            power_residuals.append(aux["power_residual"])
        z_roll_seq = torch.stack(z_roll, dim=1)
        dyn_latent_loss = F.mse_loss(z_roll_seq, z_priv_seq[:, 1:])

        u_roll_recon = self.decoder(z_roll_seq.reshape(b * (t - 1), self.latent_dim)).view_as(u_seq[:, 1:])
        dyn_field_loss = F.mse_loss(u_roll_recon, u_seq[:, 1:])
        dyn_loss = dyn_step_loss + dyn_latent_loss + 0.5 * dyn_field_loss

        # 3. Privileged-to-sparse belief filter distillation with dropout augmentation
        if self.training:
            drop_p = torch.rand(b, 1, 1, device=mask_seq.device) * 0.5
            train_mask = mask_seq * (torch.rand_like(mask_seq) > drop_p).float()
            train_y = y_sparse_seq * train_mask
        else:
            train_mask = mask_seq
            train_y = y_sparse_seq

        mu_seq, logvar_seq = self.filter_sparse_sequence(train_y, train_mask, a_seq)
        target_priv = z_priv_seq.detach()
        var_seq = torch.exp(logvar_seq)
        belief_nll = 0.5 * (((mu_seq - target_priv).square() / var_seq) + logvar_seq + 6.0).mean()
        belief_mse = F.mse_loss(mu_seq, target_priv)
        belief_loss = belief_mse + 0.05 * belief_nll

        # 4. Detached quadratic non-negative physical observable readout (fp32)
        if q_seq is not None:
            with torch.amp.autocast(device_type=u_seq.device.type, enabled=False):
                q_tgt = q_seq.reshape(-1, q_seq.shape[-1]).float()
                z_det = z_priv_all.detach().float()
                s_pred = self.readout_head(torch.cat([z_det, z_det.square()], dim=-1))
                q_pred = s_pred.square()
                q_scale = q_tgt.mean(dim=0, keepdim=True).clamp(min=1e-2)
                readout_loss = F.mse_loss(s_pred, q_tgt.clamp(min=0.0).sqrt()) + 0.5 * F.mse_loss(
                    q_pred / q_scale, q_tgt / q_scale
                )
        else:
            readout_loss = z_priv_seq.new_zeros(())

        total = (
            recon_weight * recon_loss
            + dyn_weight * dyn_loss
            + belief_weight * belief_loss
            + readout_weight * readout_loss
        )
        mean_power_res = torch.stack(power_residuals).mean() if power_residuals else z_priv_seq.new_zeros(())
        metrics = {
            "loss": float(total.item()),
            "recon": float(recon_loss.item()),
            "dyn": float(dyn_loss.item()),
            "belief_mse": float(belief_mse.item()),
            "power_res": float(mean_power_res.item()),
            "readout": float(readout_loss.item()),
        }
        return total, metrics
