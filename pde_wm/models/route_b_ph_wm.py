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
from typing import Dict, List, Tuple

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


def fit_pod_dmdc_anchor(
    u_train: torch.Tensor,
    a_train: torch.Tensor,
    y_clean_fn,
    latent_dim: int,
    noise_std: float,
    dt_default: float = 0.2,
    alpha_diss: float = 0.02,
    ridge: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """Fit zero-leakage POD basis, ridge DMDc linear model, KF noise stats, and Cayley generator strictly on train split."""
    with torch.no_grad():
        n_tr, t_len = int(u_train.shape[0]), int(u_train.shape[1])
        c_ch = int(u_train.shape[2])
        spatial_shape = tuple(int(s) for s in u_train.shape[3:])
        h_steps = t_len - 1
        u_tr = u_train.flatten(2).double()
        nx = int(u_tr.shape[-1])
        d_target = int(latent_dim)
        umat = u_tr.flatten(0, 1)
        d_eff = min(d_target, nx, max(1, int(umat.shape[0]) - 1))

        if nx >= 1024:
            q_pca = min(d_eff + 12, int(umat.shape[0]), nx)
            _, _, v_pca = torch.pca_lowrank(umat, q=q_pca, center=False, niter=4)
            d_basis = v_pca[:, :d_eff] * math.sqrt(float(nx))
        else:
            _, eigvecs = torch.linalg.eigh(umat.T @ umat)
            d_basis = eigvecs[:, -d_eff:].flip(dims=[1]) * math.sqrt(float(nx))

        if d_eff < d_target:
            pad_cols = d_target - d_eff
            d_basis = torch.cat([d_basis, u_tr.new_zeros((nx, pad_cols))], dim=1)

        z_tr = (u_tr @ d_basis) / float(nx)  # [N, T, d_target]
        a_tr = a_train.to(device=u_tr.device, dtype=torch.float64)
        ones_col = torch.ones((n_tr, h_steps, 1), device=u_tr.device, dtype=torch.float64)
        x_mat = torch.cat([z_tr[:, :-1], a_tr, ones_col], dim=2).flatten(0, 1)
        nxt_mat = z_tr[:, 1:].flatten(0, 1)
        eye_x = torch.eye(int(x_mat.shape[1]), device=u_tr.device, dtype=torch.float64)
        w_fit = torch.linalg.solve(x_mat.T @ x_mat + float(ridge) * eye_x, x_mat.T @ nxt_mat)
        res = (nxt_mat - x_mat @ w_fit).view(n_tr, h_steps, d_target)

        adim = int(a_tr.shape[-1])
        a_lin = w_fit[:d_target].T.clone()
        b_lin = w_fit[d_target : d_target + adim].T.clone()
        f_lin = w_fit[-1].clone()
        if d_eff < d_target:
            for j in range(d_eff, d_target):
                a_lin[j, j] = 0.9

        # Evaluate zero-noise observation operator on active POD modes and training states
        d_fields = d_basis.T.reshape(d_target, c_ch, *spatial_shape).to(device=u_train.device, dtype=u_train.dtype)
        c_chunks = []
        for i0 in range(0, d_target, 32):
            i1 = min(d_target, i0 + 32)
            c_chunks.append(y_clean_fn(d_fields[i0:i1]).detach().double())
        c_site = torch.cat(c_chunks, dim=0).T.contiguous()  # [M_obs, d_target]
        if d_eff < d_target:
            c_site[:, d_eff:] = 0.0

        u_all_flat = u_train.reshape(n_tr * t_len, c_ch, *spatial_shape)
        y_chunks = []
        for i0 in range(0, n_tr * t_len, 256):
            i1 = min(n_tr * t_len, i0 + 256)
            y_chunks.append(y_clean_fn(u_all_flat[i0:i1]).detach().double())
        y_clean_all = torch.cat(y_chunks, dim=0)
        eps_obs = y_clean_all - z_tr.flatten(0, 1) @ c_site.T
        m_obs = int(eps_obs.shape[1])
        reg_var = float(noise_std) ** 2 + 1e-5
        if eps_obs.shape[0] >= 2 and m_obs > 1:
            r_obs_cov = torch.cov(eps_obs.T) + reg_var * torch.eye(m_obs, device=u_tr.device, dtype=torch.float64)
        elif m_obs == 1:
            v1 = eps_obs.var(dim=0, unbiased=(eps_obs.shape[0] >= 2)).view(1, 1)
            r_obs_cov = v1 + reg_var * torch.ones((1, 1), device=u_tr.device, dtype=torch.float64)
        else:
            r_obs_cov = reg_var * torch.eye(m_obs, device=u_tr.device, dtype=torch.float64)
        r_obs_cov = 0.5 * (r_obs_cov + r_obs_cov.T)
        r_obs_var = r_obs_cov.diagonal().clamp(min=1e-6)

        eye_d = torch.eye(d_target, device=u_tr.device, dtype=torch.float64)
        res_flat = res.flatten(0, 1)
        if res_flat.shape[0] >= 2:
            q_cov = torch.cov(res_flat.T) + 1e-6 * eye_d
        else:
            q_cov = 1e-4 * eye_d
        if n_tr >= 2:
            p0_cov = torch.cov(z_tr[:, 0].T) + 1e-6 * eye_d
            traj_mean_res = res.mean(dim=1)
            _, _, vh_dist = torch.linalg.svd(
                traj_mean_res - traj_mean_res.mean(dim=0, keepdim=True), full_matrices=True
            )
            dist_basis = vh_dist.T.contiguous()
        else:
            p0_cov = eye_d.clone()
            dist_basis = eye_d.clone()
        q_cov = 0.5 * (q_cov + q_cov.T)
        p0_cov = 0.5 * (p0_cov + p0_cov.T)
        mu0_prior = z_tr[:, 0].mean(0)
        z_flat_all = z_tr.reshape(-1, d_target)
        mu_all_prior = z_flat_all.mean(0)
        if z_flat_all.shape[0] >= 2:
            p_all_cov = torch.cov(z_flat_all.T) + 1e-6 * eye_d
        else:
            p_all_cov = eye_d.clone()
        p_all_cov = 0.5 * (p_all_cov + p_all_cov.T)

        # Continuous-time Cayley inverse generator: A_lin = (I + 0.5 h M)(I - 0.5 h M)^{-1}
        denom_a = a_lin + eye_d
        if float(torch.linalg.cond(denom_a).item()) > 500.0:
            m_lin = (2.0 / float(dt_default)) * ((a_lin - eye_d) @ torch.linalg.pinv(denom_a, rcond=1e-3))
        else:
            m_lin = (2.0 / float(dt_default)) * torch.linalg.solve(denom_a.T, (a_lin - eye_d).T).T
        j_base = 0.5 * (m_lin - m_lin.T)
        s_lin = 0.5 * (m_lin + m_lin.T)
        eigvals, eigvecs = torch.linalg.eigh(s_lin)
        r_eig = (-eigvals).clamp(min=float(alpha_diss))
        s_pos_eig = (eigvals + r_eig).clamp(min=0.0)
        r_base = eigvecs @ torch.diag(r_eig) @ eigvecs.T
        r_base = 0.5 * (r_base + r_base.T)
        s_pos = eigvecs @ torch.diag(s_pos_eig) @ eigvecs.T
        s_pos = 0.5 * (s_pos + s_pos.T)

        half_inv = eye_d - 0.5 * float(dt_default) * m_lin
        g_base = (half_inv @ b_lin) / float(dt_default)
        f_base = (half_inv @ f_lin) / float(dt_default)

        z_norms = z_tr.norm(dim=-1)
        z_norm_scale = torch.tensor(float(z_norms.mean().clamp(min=0.5).item()), dtype=torch.float32)
        z_q99 = float(torch.quantile(z_norms.reshape(-1), 0.99).item())
        z_scale = torch.tensor(float(max(3.0 * z_q99, 2.0)), dtype=torch.float32)

        return {
            "pod_basis": d_basis.float().cpu(),
            "a_lin": a_lin.float().cpu(),
            "b_lin": b_lin.float().cpu(),
            "f_lin": f_lin.float().cpu(),
            "j_base": j_base.float().cpu(),
            "r_base": r_base.float().cpu(),
            "s_pos": s_pos.float().cpu(),
            "g_base": g_base.float().cpu(),
            "f_base": f_base.float().cpu(),
            "c_site": c_site.float().cpu(),
            "q_cov": q_cov.float().cpu(),
            "p0_cov": p0_cov.float().cpu(),
            "mu0_prior": mu0_prior.float().cpu(),
            "p_all_cov": p_all_cov.float().cpu(),
            "mu_all_prior": mu_all_prior.float().cpu(),
            "r_obs_var": r_obs_var.float().cpu(),
            "r_obs_cov": r_obs_cov.float().cpu(),
            "dist_basis": dist_basis.float().cpu(),
            "z_norm_scale": z_norm_scale.cpu(),
            "z_scale": z_scale.cpu(),
        }


class DissipativePortHamiltonianCell(nn.Module):
    """Port-Hamiltonian latent transition with Woodbury Cayley / RK4 / GRU / Free-LowRank / POD-Anchored switches."""

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 4,
        hidden_dim: int = 128,
        alpha_diss: float = 0.02,
        m_env: float = 1.5,
        integrator: str = "cayley",
        dt_default: float = 0.2,
        rank: int = 16,
        dynamics_structure: str = "ph",
        pod_anchored: bool = False,
        track_cond: bool = False,
        s_pos_saturate: bool | None = None,
        s_pos_placement: str | None = None,
        zero_residual: bool = False,
        gal_kj: int | None = None,
        gal_kr: int | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.alpha_diss = alpha_diss
        self.m_env = m_env
        self.integrator = integrator
        self.dt_default = float(dt_default)
        self.pod_anchored = bool(pod_anchored)
        self.track_cond = bool(track_cond)
        if dynamics_structure not in {"ph", "free_lowrank"}:
            raise ValueError(f"Unsupported dynamics_structure={dynamics_structure!r}")
        self.dynamics_structure = dynamics_structure
        if s_pos_saturate is None:
            self.s_pos_saturate = self.dynamics_structure == "ph"
        else:
            self.s_pos_saturate = bool(s_pos_saturate)
        if s_pos_placement is None:
            self.s_pos_placement = "explicit" if self.dynamics_structure == "ph" else "implicit"
        else:
            if s_pos_placement not in {"explicit", "implicit"}:
                raise ValueError(f"Unsupported s_pos_placement={s_pos_placement!r}")
            self.s_pos_placement = str(s_pos_placement)
        self.zero_residual = bool(zero_residual)

        if integrator == "linear_exact":
            if not self.pod_anchored:
                raise ValueError("integrator='linear_exact' requires pod_anchored=True")
            self.rank = 0
            self.op_net = None
            self.register_buffer("eye_d", torch.eye(latent_dim))
        elif integrator == "unconstrained_gru":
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
            if self.pod_anchored:
                self.proj.weight.data.mul_(1e-3)
                self.proj.bias.data.zero_()
                self.res_mlp[-1].weight.data.mul_(1e-3)
                self.res_mlp[-1].bias.data.zero_()
        else:
            # Output low-rank U, V (for J = U V^T - V U^T), L (for R = alpha*I + L L^T), G, F_env
            # Free-low-rank control uses identical capacity without skew/PSD structural constraints.
            self.rank = min(int(rank), latent_dim)
            if self.pod_anchored:
                self.op_net = None
                self.k_j = int(gal_kj) if gal_kj is not None else (64 if latent_dim >= 48 else 48)
                self.k_r = int(gal_kr) if gal_kr is not None else (32 if latent_dim >= 48 else 24)
                inv_sqrt_d = 1.0 / math.sqrt(float(latent_dim))
                if self.zero_residual:
                    self.gal_wj = nn.Parameter(torch.zeros(self.k_j, latent_dim), requires_grad=False)
                    self.gal_pj = nn.Parameter(torch.zeros(self.k_j, latent_dim), requires_grad=False)
                    self.gal_qj = nn.Parameter(torch.zeros(self.k_j, latent_dim), requires_grad=False)
                    self.gal_wr = nn.Parameter(torch.zeros(self.k_r, latent_dim), requires_grad=False)
                    self.gal_l1 = nn.Parameter(torch.zeros(self.k_r, latent_dim), requires_grad=False)
                    self.gal_l2 = nn.Parameter(torch.zeros(self.k_r, latent_dim), requires_grad=False)
                else:
                    self.gal_wj = nn.Parameter(torch.zeros(self.k_j, latent_dim))
                    self.gal_pj = nn.Parameter(torch.randn(self.k_j, latent_dim) * (0.5 * inv_sqrt_d))
                    self.gal_qj = nn.Parameter(torch.randn(self.k_j, latent_dim) * (0.5 * inv_sqrt_d))
                    self.gal_wr = nn.Parameter(torch.randn(self.k_r, latent_dim) * (1.0 * inv_sqrt_d))
                    self.gal_l1 = nn.Parameter(torch.randn(self.k_r, latent_dim) * (0.05 * inv_sqrt_d))
                    self.gal_l2 = nn.Parameter(torch.randn(self.k_r, latent_dim) * (0.05 * inv_sqrt_d))
            else:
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
            self.register_buffer("eye_3r", torch.eye(3 * self.rank), persistent=False)

        if self.pod_anchored:
            self.register_buffer("a_lin", torch.eye(latent_dim))
            self.register_buffer("b_lin", torch.zeros(latent_dim, action_dim))
            self.register_buffer("f_lin", torch.zeros(latent_dim))
            self.register_buffer("j_base", torch.zeros(latent_dim, latent_dim))
            self.register_buffer("r_base", float(alpha_diss) * torch.eye(latent_dim))
            self.register_buffer("s_pos", torch.zeros(latent_dim, latent_dim))
            self.register_buffer("g_base", torch.zeros(latent_dim, action_dim))
            self.register_buffer("f_base", torch.zeros(latent_dim))
            self.register_buffer("z_norm_scale", torch.tensor(1.0))
            self.register_buffer("z_scale", torch.tensor(10.0))

    def set_linear_anchor(self, anchor: Dict[str, torch.Tensor]) -> None:
        if not self.pod_anchored:
            return
        for key in (
            "a_lin",
            "b_lin",
            "f_lin",
            "j_base",
            "r_base",
            "s_pos",
            "g_base",
            "f_base",
            "z_norm_scale",
            "z_scale",
        ):
            if key in anchor:
                buf = getattr(self, key)
                buf.copy_(anchor[key].to(device=buf.device, dtype=buf.dtype))

    def _low_rank_factors(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.op_net is not None
        b, d = z.shape
        raw = self.op_net(z)
        r_sz = d * self.rank
        scale = 0.5 / math.sqrt(self.rank)

        u_mat = scale * torch.tanh(raw[:, :r_sz].view(b, d, self.rank))
        v_mat = scale * torch.tanh(raw[:, r_sz : 2 * r_sz].view(b, d, self.rank))
        l_mat = scale * torch.tanh(raw[:, 2 * r_sz : 3 * r_sz].view(b, d, self.rank))

        g_start = 3 * r_sz
        f_start = g_start + d * self.action_dim
        g_mat = raw[:, g_start:f_start].view(b, d, self.action_dim)
        if self.m_env == 0.0:
            f_env = torch.zeros_like(raw[:, f_start:])
        else:
            f_env = self.m_env * torch.tanh(raw[:, f_start:])
        return u_mat, v_mat, l_mat, g_mat, f_env

    def _galerkin_residuals(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zn = z / self.z_norm_scale.to(dtype=z.dtype).clamp(min=0.5)
        aj = torch.matmul(zn, self.gal_wj.to(dtype=z.dtype).T)
        pq = torch.einsum("bk,ki,kj->bij", aj, self.gal_pj.to(dtype=z.dtype), self.gal_qj.to(dtype=z.dtype))
        ar = torch.matmul(zn, self.gal_wr.to(dtype=z.dtype).T).square()
        l1 = self.gal_l1.to(dtype=z.dtype)
        l2 = self.gal_l2.to(dtype=z.dtype)
        if self.dynamics_structure == "ph":
            j_theta = pq - pq.transpose(-1, -2)
            r_theta = torch.einsum("bk,ki,kj->bij", ar, l1, l1) + torch.einsum("bk,ki,kj->bij", ar, l2, l2)
            return j_theta - r_theta, j_theta, r_theta
        m_r = torch.einsum("bk,ki,kj->bij", ar, l1, l2)
        return pq - m_r, pq, z.new_zeros((z.shape[0], self.latent_dim, self.latent_dim))

    def _pq_matrices(
        self, u_mat: torch.Tensor, v_mat: torch.Tensor, l_mat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        if self.dynamics_structure == "ph":
            p_mat = torch.cat([u_mat, -v_mat, -l_mat], dim=-1)  # [B, D, 3R]
            q_mat = torch.cat([v_mat, u_mat, l_mat], dim=-1)    # [B, D, 3R]
            return p_mat, q_mat, float(self.alpha_diss)
        # Matched free-low-rank control: unconstrained asymmetric P Q^T without coercivity/skew symmetry
        p_mat = torch.cat([u_mat, v_mat, l_mat], dim=-1)
        q_mat = torch.cat([v_mat, l_mat, u_mat], dim=-1)
        return p_mat, q_mat, 0.0

    def _operators(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.pod_anchored and self.op_net is None:
            _, j_theta, r_theta = self._galerkin_residuals(z)
            j_mat = self.j_base.to(dtype=z.dtype).unsqueeze(0) + j_theta
            r_mat = self.r_base.to(dtype=z.dtype).unsqueeze(0) + r_theta
            g_mat = self.g_base.to(dtype=z.dtype).unsqueeze(0).expand(z.shape[0], -1, -1)
            f_env = self.f_base.to(dtype=z.dtype).unsqueeze(0).expand(z.shape[0], -1)
            return j_mat, r_mat, g_mat, f_env
        u_mat, v_mat, l_mat, g_mat, f_env = self._low_rank_factors(z)
        j_mat = torch.bmm(u_mat, v_mat.transpose(-1, -2)) - torch.bmm(v_mat, u_mat.transpose(-1, -2))
        r_mat = self.alpha_diss * self.eye_d.unsqueeze(0) + torch.bmm(l_mat, l_mat.transpose(-1, -2))
        if self.pod_anchored:
            j_mat = j_mat + self.j_base.to(dtype=j_mat.dtype).unsqueeze(0)
            r_mat = self.r_base.to(dtype=r_mat.dtype).unsqueeze(0) + torch.bmm(l_mat, l_mat.transpose(-1, -2))
            g_mat = g_mat + self.g_base.to(dtype=g_mat.dtype).unsqueeze(0)
            f_env = f_env + self.f_base.to(dtype=f_env.dtype).unsqueeze(0)
        return j_mat, r_mat, g_mat, f_env

    def _bounded_disturbance(self, w_dist: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
        if w_dist is None or self.m_env == 0.0:
            return ref.new_zeros(())
        return self.m_env * torch.tanh(w_dist.to(device=ref.device, dtype=ref.dtype))

    def _anchored_terms(
        self, z: torch.Tensor, action: torch.Tensor, w_dist: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.zero_residual:
            m_res = z.new_zeros((z.shape[0], self.latent_dim, self.latent_dim))
            r_res = z.new_zeros((z.shape[0], self.latent_dim, self.latent_dim))
        else:
            m_res, _, r_res = self._galerkin_residuals(z)

        if self.s_pos_saturate:
            r_max = self.z_scale.to(dtype=z.dtype).clamp(min=1.0)
            sat = (1.0 + (z.norm(dim=-1, keepdim=True) / r_max).pow(4)).pow(-0.25)
        else:
            sat = z.new_ones((z.shape[0], 1))

        if self.s_pos_placement == "explicit":
            m_eff = (self.j_base - self.r_base).to(dtype=z.dtype).unsqueeze(0) + m_res
            s_pos_term = torch.matmul(z * sat, self.s_pos.to(dtype=z.dtype).T)
        else:
            m_eff = (
                (self.j_base - self.r_base).to(dtype=z.dtype).unsqueeze(0)
                + sat.unsqueeze(-1) * self.s_pos.to(dtype=z.dtype).unsqueeze(0)
                + m_res
            )
            s_pos_term = z.new_zeros(())

        if self.dynamics_structure == "ph":
            r_eff = self.r_base.to(dtype=z.dtype).unsqueeze(0) + r_res
        else:
            r_eff = self.r_base.to(dtype=z.dtype).unsqueeze(0).expand(z.shape[0], -1, -1)

        ga_fenv = (
            torch.matmul(action, self.g_base.to(dtype=z.dtype).T)
            + self.f_base.to(dtype=z.dtype).unsqueeze(0)
            + s_pos_term
            + self._bounded_disturbance(w_dist, z)
        )
        return m_eff, r_eff, ga_fenv, z.new_zeros(z.shape)

    def rhs(self, z: torch.Tensor, action: torch.Tensor, w_dist: torch.Tensor | None = None) -> torch.Tensor:
        if self.pod_anchored:
            m_eff, _, ga_fenv, _ = self._anchored_terms(z, action, w_dist=w_dist)
            return torch.bmm(m_eff, z.unsqueeze(-1)).squeeze(-1) + ga_fenv
        u_mat, v_mat, l_mat, g_mat, f_env = self._low_rank_factors(z)
        p_mat, q_mat, alpha_eff = self._pq_matrices(u_mat, v_mat, l_mat)
        qtz = torch.bmm(q_mat.transpose(-1, -2), z.unsqueeze(-1))
        mz = -alpha_eff * z + torch.bmm(p_mat, qtz).squeeze(-1)
        ga = torch.bmm(g_mat, action.unsqueeze(-1)).squeeze(-1)
        return mz + ga + f_env + self._bounded_disturbance(w_dist, z)

    def forward_step(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        dt: float | None = None,
        w_dist: torch.Tensor | None = None,
        return_aux: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        step_dt = self.dt_default if dt is None else float(dt)
        if self.integrator == "linear_exact" and self.pod_anchored:
            orig_dtype = z.dtype
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                z32 = z.float()
                a32 = action.float()
                w32 = w_dist.float() if w_dist is not None else None
                z_next_fp32 = (
                    torch.matmul(z32, self.a_lin.float().T)
                    + torch.matmul(a32, self.b_lin.float().T)
                    + self.f_lin.float()
                    + step_dt * self._bounded_disturbance(w32, z32)
                )
                if abs(step_dt - self.dt_default) > 1e-6:
                    z_next_fp32 = z32 + (step_dt / max(self.dt_default, 1e-6)) * (z_next_fp32 - z32)
                if not return_aux:
                    return z_next_fp32.to(orig_dtype), {}
                dh = 0.5 * (z_next_fp32.square().sum(dim=-1) - z32.square().sum(dim=-1))
                return z_next_fp32.to(orig_dtype), {
                    "power_residual": z32.new_zeros(()),
                    "fenv_norm": z32.new_zeros(()),
                    "b_norm_sq": z32.new_zeros(()),
                    "dh": dh.mean(),
                    "diss": z32.new_zeros(()),
                    "supply": z32.new_zeros(()),
                }

        if self.integrator == "unconstrained_gru":
            inp = torch.cat([z, action], dim=-1)
            h_next = self.gru(inp, z)
            delta = self.proj(h_next) + 0.25 * self.res_mlp(inp)
            if self.pod_anchored:
                z_lin = (
                    torch.matmul(z, self.a_lin.to(dtype=z.dtype).T)
                    + torch.matmul(action, self.b_lin.to(dtype=action.dtype).T)
                    + self.f_lin.to(dtype=z.dtype)
                )
                z_next = z_lin + delta + self._bounded_disturbance(w_dist, z)
            else:
                z_next = delta
            if not return_aux:
                return z_next, {}
            aux = {"power_residual": z.new_zeros(()), "fenv_norm": z.new_zeros(())}
            return z_next, aux

        if self.integrator == "rk4":
            f_env0 = self._low_rank_factors(z)[4] if self.op_net is not None else z.new_zeros(())
            k1 = self.rhs(z, action, w_dist=w_dist)
            k2 = self.rhs(z + 0.5 * step_dt * k1, action, w_dist=w_dist)
            k3 = self.rhs(z + 0.5 * step_dt * k2, action, w_dist=w_dist)
            k4 = self.rhs(z + step_dt * k3, action, w_dist=w_dist)
            z_next = z + (step_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not return_aux:
                return z_next, {}
            aux = {"power_residual": z.new_zeros(()), "fenv_norm": f_env0.square().mean()}
            return z_next, aux

        if self.integrator == "cayley" and self.pod_anchored:
            orig_dtype = z.dtype
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                z32 = z.float()
                a32 = action.float()
                w32 = w_dist.float() if w_dist is not None else None
                z_lin_next = (
                    torch.matmul(z32, self.a_lin.float().T)
                    + torch.matmul(a32, self.b_lin.float().T)
                    + self.f_lin.float()
                    + step_dt * self._bounded_disturbance(w32, z32)
                )
                if abs(step_dt - self.dt_default) > 1e-6:
                    z_pred = z32 + (step_dt / max(self.dt_default, 1e-6)) * (z_lin_next - z32)
                else:
                    z_pred = z_lin_next
                z_anchor = 0.5 * (z32 + z_pred)
                m_eff, r_eff, ga_fenv, f_env = self._anchored_terms(z_anchor, a32, w_dist=w32)

                half = 0.5 * step_dt
                eye_d = self.eye_d.unsqueeze(0).float()
                lhs_mat = eye_d - half * m_eff
                rhs_vec = z32 + half * torch.bmm(m_eff, z32.unsqueeze(-1)).squeeze(-1) + step_dt * ga_fenv
                singular_fallback = z32.new_zeros(())
                z_next_col, info = torch.linalg.solve_ex(lhs_mat, rhs_vec.unsqueeze(-1), check_errors=False)
                if (self.dynamics_structure != "ph" or self.s_pos_placement == "implicit") and (
                    self.training or self.track_cond
                ):
                    if bool((info != 0).any()):
                        singular_fallback = z32.new_ones(())
                        z_next_col = torch.linalg.solve(lhs_mat + 1e-5 * eye_d, rhs_vec.unsqueeze(-1))
                z_next_fp32 = z_next_col.squeeze(-1)
                if not return_aux:
                    return z_next_fp32.to(orig_dtype), {}

                cond_max = (
                    torch.linalg.cond(lhs_mat.detach()).max()
                    if ((not self.training) and self.track_cond)
                    else z32.new_zeros(())
                )
                z_mid = 0.5 * (z32 + z_next_fp32)
                dh = 0.5 * (z_next_fp32.square().sum(dim=-1) - z32.square().sum(dim=-1))
                diss = (z_mid * torch.bmm(r_eff, z_mid.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
                supply = (z_mid * ga_fenv).sum(dim=-1)
                power_res = (dh - step_dt * (-diss + supply)).abs().mean()
                fenv_norm = f_env.square().mean()
                b_norm_sq_sample = ga_fenv.square().sum(dim=-1)
                b_norm_sq = b_norm_sq_sample.mean()
            return z_next_fp32.to(orig_dtype), {
                "power_residual": power_res,
                "fenv_norm": fenv_norm,
                "b_norm_sq": b_norm_sq,
                "b_norm_sq_sample": b_norm_sq_sample,
                "dh": dh.mean(),
                "diss": diss.mean(),
                "supply": supply.mean(),
                "cayley_cond_max": cond_max,
                "singular_fallback": singular_fallback,
            }

        if self.integrator == "cayley":
            # Exact Low-Rank Woodbury Predictor-Corrector Cayley Integrator in fp32
            orig_dtype = z.dtype
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                z32 = z.float()
                a32 = action.float()
                w32 = w_dist.float() if w_dist is not None else None
                z_pred = z32 + step_dt * self.rhs(z32, a32, w_dist=w32)
                z_anchor = 0.5 * (z32 + z_pred)
                u_mat, v_mat, l_mat, g_mat, f_env = self._low_rank_factors(z_anchor)

                p_mat, q_mat, alpha_eff = self._pq_matrices(u_mat, v_mat, l_mat)
                half = 0.5 * step_dt

                ga_fenv = torch.bmm(g_mat, a32.unsqueeze(-1)).squeeze(-1) + f_env + self._bounded_disturbance(w32, z32)
                qtz = torch.bmm(q_mat.transpose(-1, -2), z32.unsqueeze(-1))
                rhs_vec = (1.0 - half * alpha_eff) * z32 + half * torch.bmm(p_mat, qtz).squeeze(-1) + step_dt * ga_fenv

                c = 1.0 + half * alpha_eff
                gamma = half / c
                qt = q_mat.transpose(-1, -2)
                qt_rhs = torch.bmm(qt, rhs_vec.unsqueeze(-1))
                qt_p = torch.bmm(qt, p_mat)
                eye_w = self.eye_3r.unsqueeze(0).float()
                mat_w = eye_w - gamma * qt_p
                singular_fallback = z32.new_zeros(())
                w_sol, info = torch.linalg.solve_ex(mat_w, qt_rhs, check_errors=False)
                if self.dynamics_structure != "ph" and (self.training or self.track_cond):
                    if bool((info != 0).any()):
                        singular_fallback = z32.new_ones(())
                        w_sol = torch.linalg.solve(mat_w + 1e-5 * eye_w, qt_rhs)
                z_next_fp32 = (rhs_vec + gamma * torch.bmm(p_mat, w_sol).squeeze(-1)) / c
                if not return_aux:
                    return z_next_fp32.to(orig_dtype), {}

                cond_max = (
                    torch.linalg.cond(mat_w.detach()).max()
                    if ((not self.training) and self.track_cond)
                    else z32.new_zeros(())
                )
                # Discrete power balance check (exact to fp32 tolerance when dynamics_structure == 'ph')
                z_mid = 0.5 * (z32 + z_next_fp32)
                dh = 0.5 * (z_next_fp32.square().sum(dim=-1) - z32.square().sum(dim=-1))
                lt_z = torch.bmm(l_mat.transpose(-1, -2), z_mid.unsqueeze(-1)).squeeze(-1)
                diss = alpha_eff * z_mid.square().sum(dim=-1) + lt_z.square().sum(dim=-1)
                supply = (z_mid * ga_fenv).sum(dim=-1)
                power_res = (dh - step_dt * (-diss + supply)).abs().mean()
                fenv_norm = f_env.square().mean()
            return z_next_fp32.to(orig_dtype), {
                "power_residual": power_res,
                "fenv_norm": fenv_norm,
                "cayley_cond_max": cond_max,
                "singular_fallback": singular_fallback,
            }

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
        filter_mode: str | None = None,
        filter_v2: bool = False,
        huber_innov: bool = False,
        disturbance_dim: int = 0,
        delta_max: float | None = None,
        pod_anchored: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.filter_v2 = bool(filter_v2)
        self.huber_innov = bool(huber_innov)
        self.disturbance_dim = int(disturbance_dim)
        self.delta_max = float(delta_max) if delta_max is not None else None
        self.pod_anchored = bool(pod_anchored)
        resolved_mode = filter_mode if filter_mode is not None else ("kalman" if use_kalman else "no_history")
        if resolved_mode not in {
            "kalman",
            "fixed_gain",
            "no_history",
            "diag_r_kalman",
            "fixed_gain_anchored",
            "lmmse_alltime",
        }:
            raise ValueError(f"Unsupported filter_mode={resolved_mode!r}")
        self.filter_mode = resolved_mode
        self.use_kalman = resolved_mode not in {"no_history", "lmmse_alltime"}
        self.last_innov_mahal: torch.Tensor | None = None
        self.last_p_trace: torch.Tensor | None = None

        if self.pod_anchored:
            self.obs_encoder = None
            self.prior_var_net = None
            self.gain_net = None
            self.kf_res_net = None
            self.register_buffer("c_site", torch.zeros(obs_dim, latent_dim))
            self.register_buffer("a_lin", torch.eye(latent_dim))
            self.register_buffer("b_lin", torch.zeros(latent_dim, action_dim))
            self.register_buffer("f_lin", torch.zeros(latent_dim))
            self.register_buffer("q_cov", 1e-4 * torch.eye(latent_dim))
            self.register_buffer("p0_cov", torch.eye(latent_dim))
            self.register_buffer("mu0_prior", torch.zeros(latent_dim))
            self.register_buffer("p_all_cov", torch.eye(latent_dim))
            self.register_buffer("mu_all_prior", torch.zeros(latent_dim))
            self.register_buffer("k_fixed", torch.zeros(latent_dim, obs_dim))
            self.register_buffer("r_obs_var", 1e-2 * torch.ones(obs_dim))
            self.register_buffer("r_obs_cov", 1e-2 * torch.eye(obs_dim))
            self.register_buffer("eye_lat", torch.eye(latent_dim), persistent=False)
        else:
            # Encodes [y_sparse, mask] -> initial belief (and no-history single-frame baseline)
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
            if self.filter_v2:
                self.innov_linear = nn.Linear(obs_dim, latent_dim)
                self.innov_net = nn.Sequential(
                    nn.Linear(2 * obs_dim + latent_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, latent_dim),
                )
                if self.huber_innov:
                    nn.init.constant_(self.gain_net[-2].bias, -1.0)
        if self.disturbance_dim > 0:
            self.dist_innov_net = nn.Sequential(
                nn.Linear(2 * obs_dim + latent_dim + self.disturbance_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.disturbance_dim),
            )
            self.dist_reset_gate = nn.Sequential(
                nn.Linear(latent_dim + 2 * obs_dim, max(16, hidden_dim // 2)),
                nn.SiLU(),
                nn.Linear(max(16, hidden_dim // 2), 2 * self.disturbance_dim),
                nn.Sigmoid(),
            )
            self.dist_proj = nn.Linear(self.disturbance_dim, latent_dim, bias=False)
            nn.init.zeros_(self.dist_innov_net[-1].bias)
            if self.pod_anchored:
                self.dist_innov_net[-1].weight.data.mul_(1e-2)
            nn.init.orthogonal_(self.dist_proj.weight, gain=0.25)

    def set_linear_anchor(self, anchor: Dict[str, torch.Tensor]) -> None:
        if not self.pod_anchored:
            return
        for key in ("c_site", "a_lin", "b_lin", "f_lin", "q_cov", "p0_cov", "mu0_prior", "r_obs_var"):
            if key in anchor:
                buf = getattr(self, key)
                buf.copy_(anchor[key].to(device=buf.device, dtype=buf.dtype))
        if "p_all_cov" in anchor:
            self.p_all_cov.copy_(anchor["p_all_cov"].to(device=self.p_all_cov.device, dtype=self.p_all_cov.dtype))
        elif "p0_cov" in anchor:
            self.p_all_cov.copy_(anchor["p0_cov"].to(device=self.p_all_cov.device, dtype=self.p_all_cov.dtype))
        if "mu_all_prior" in anchor:
            self.mu_all_prior.copy_(
                anchor["mu_all_prior"].to(device=self.mu_all_prior.device, dtype=self.mu_all_prior.dtype)
            )
        elif "mu0_prior" in anchor:
            self.mu_all_prior.copy_(
                anchor["mu0_prior"].to(device=self.mu_all_prior.device, dtype=self.mu_all_prior.dtype)
            )
        if "r_obs_cov" in anchor:
            self.r_obs_cov.copy_(
                anchor["r_obs_cov"].to(device=self.r_obs_cov.device, dtype=self.r_obs_cov.dtype)
            )
        elif "r_obs_var" in anchor:
            self.r_obs_cov.copy_(
                torch.diag(anchor["r_obs_var"]).to(device=self.r_obs_cov.device, dtype=self.r_obs_cov.dtype)
            )
        with torch.no_grad():
            a_d = self.a_lin.double()
            q_d = self.q_cov.double()
            c_d = self.c_site.double()
            r_d = self.r_obs_cov.double()
            p_dare = self.p0_cov.double().clone()
            eye_d = torch.eye(self.latent_dim, dtype=torch.float64, device=p_dare.device)
            k_ss = torch.zeros(self.latent_dim, self.obs_dim, dtype=torch.float64, device=p_dare.device)
            for _ in range(200):
                p_pr_d = a_d @ p_dare @ a_d.T + q_d
                pc_d = p_pr_d @ c_d.T
                s_d = c_d @ pc_d + r_d
                k_ss = torch.linalg.solve(s_d.T, pc_d.T).T
                ikc_d = eye_d - k_ss @ c_d
                p_dare = ikc_d @ p_pr_d @ ikc_d.T + k_ss @ r_d @ k_ss.T
                p_dare = 0.5 * (p_dare + p_dare.T)
            self.k_fixed.copy_(k_ss.to(device=self.k_fixed.device, dtype=self.k_fixed.dtype))
        if self.disturbance_dim > 0 and "dist_basis" in anchor:
            db = anchor["dist_basis"][:, : self.disturbance_dim]
            self.dist_proj.weight.data.copy_(
                (0.25 * db).to(device=self.dist_proj.weight.device, dtype=self.dist_proj.weight.dtype)
            )

    def project_disturbance(self, w: torch.Tensor | None) -> torch.Tensor | None:
        if self.disturbance_dim <= 0 or w is None:
            return None
        return self.dist_proj(w)

    def _anchored_kalman_update(
        self,
        mu_pr: torch.Tensor,
        p_pr: torch.Tensor,
        y_curr: torch.Tensor,
        mask_curr: torch.Tensor,
        y_prior_hat: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=y_curr.device.type, enabled=False):
            mu32 = mu_pr.float()
            p32 = p_pr.float()
            y32 = y_curr.float()
            m32 = mask_curr.float()
            c_s = self.c_site.float()

            y_hat = torch.matmul(mu32, c_s.T) if y_prior_hat is None else y_prior_hat.float()
            innov = (y32 - y_hat) * m32

            if self.filter_mode == "fixed_gain_anchored":
                mu_post = mu32 + torch.matmul(innov, self.k_fixed.float().T)
                p_post = self.p0_cov.float().unsqueeze(0).expand(mu32.shape[0], -1, -1)
                self.last_innov_mahal = innov.square().sum(dim=-1).detach()
                self.last_p_trace = p_post.diagonal(dim1=-2, dim2=-1).sum(dim=-1).detach()
                innov_in = innov / (1.0 + 0.25 * innov.abs()) if self.huber_innov else innov
                return mu_post, p_post, innov_in, p_post.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6)

            c_m = m32.unsqueeze(-1) * c_s.unsqueeze(0)  # [B, M, D]
            pc = torch.bmm(p32, c_m.transpose(-1, -2))  # [B, D, M]
            mm = m32.unsqueeze(-1) * m32.unsqueeze(-2)  # [B, M, M]
            r_base = (
                torch.diag(self.r_obs_var.float()) if self.filter_mode == "diag_r_kalman" else self.r_obs_cov.float()
            )
            r_masked = r_base.unsqueeze(0) * mm
            s_mat = torch.bmm(c_m, pc) + r_masked + torch.diag_embed(1.0 - m32)
            rhs_kf = torch.cat([pc.transpose(-1, -2), innov.unsqueeze(-1)], dim=-1)
            sol_kf = torch.linalg.solve(s_mat, rhs_kf)
            k_kf = sol_kf[:, :, : self.latent_dim].transpose(-1, -2)  # [B, D, M]
            sinv_innov = sol_kf[:, :, -1]
            mu_post = mu32 + torch.bmm(k_kf, innov.unsqueeze(-1)).squeeze(-1)

            ikc = self.eye_lat.float().unsqueeze(0) - torch.bmm(k_kf, c_m)
            p_post = torch.bmm(torch.bmm(ikc, p32), ikc.transpose(-1, -2)) + torch.bmm(
                torch.bmm(k_kf, r_masked), k_kf.transpose(-1, -2)
            )
            p_post = 0.5 * (p_post + p_post.transpose(-1, -2))

            self.last_innov_mahal = (innov * sinv_innov).sum(dim=-1).detach()
            self.last_p_trace = p_post.diagonal(dim1=-2, dim2=-1).sum(dim=-1).detach()
            innov_in = innov / (1.0 + 0.25 * innov.abs()) if self.huber_innov else innov
            return mu_post, p_post, innov_in, p32.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6)

    def init_belief_anchored(self, y0: torch.Tensor, mask0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = int(y0.shape[0])
        if self.filter_mode == "lmmse_alltime":
            mu_pr = self.mu_all_prior.float().unsqueeze(0).expand(b, -1)
            p_pr = self.p_all_cov.float().unsqueeze(0).expand(b, -1, -1)
        else:
            mu_pr = self.mu0_prior.float().unsqueeze(0).expand(b, -1)
            p_pr = self.p0_cov.float().unsqueeze(0).expand(b, -1, -1)
        mu0, p0, _, _ = self._anchored_kalman_update(mu_pr, p_pr, y0, mask0, y_prior_hat=None)
        return mu0.to(y0.dtype), p0

    def assimilate_step_anchored(
        self,
        mu_prior: torch.Tensor,
        p_prev: torch.Tensor,
        a_prev: torch.Tensor,
        y_curr: torch.Tensor,
        mask_curr: torch.Tensor,
        y_prior_hat: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        return_disturbance: bool = False,
        reset_prior: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        _ = a_prev
        b = int(y_curr.shape[0])
        is_reset = bool(reset_prior or self.filter_mode in ("no_history", "lmmse_alltime"))
        with torch.amp.autocast(device_type=y_curr.device.type, enabled=False):
            if is_reset:
                if self.filter_mode == "lmmse_alltime":
                    mu_pr_eff = self.mu_all_prior.float().unsqueeze(0).expand(b, -1)
                    p_pr = self.p_all_cov.float().unsqueeze(0).expand(b, -1, -1)
                else:
                    mu_pr_eff = self.mu0_prior.float().unsqueeze(0).expand(b, -1)
                    p_pr = self.p0_cov.float().unsqueeze(0).expand(b, -1, -1)
                y_hat_eff = None
            elif self.filter_mode == "fixed_gain_anchored":
                mu_pr_eff = mu_prior.float()
                p_pr = self.p0_cov.float().unsqueeze(0).expand(b, -1, -1)
                y_hat_eff = y_prior_hat
            else:
                mu_pr_eff = mu_prior.float()
                a_l = self.a_lin.float()
                p_pr = torch.matmul(torch.matmul(a_l, p_prev.float()), a_l.T) + self.q_cov.float().unsqueeze(0)
                p_pr = 0.5 * (p_pr + p_pr.transpose(-1, -2))
                y_hat_eff = y_prior_hat

            mu_post, p_post, innov_in, p_pr_diag = self._anchored_kalman_update(
                mu_pr_eff, p_pr, y_curr, mask_curr, y_prior_hat=y_hat_eff
            )
            if return_disturbance and self.disturbance_dim > 0:
                if is_reset:
                    w_post = mu_post.new_zeros((b, self.disturbance_dim))
                else:
                    w_cur = mu_post.new_zeros((b, self.disturbance_dim)) if w_prev is None else w_prev.float()
                    m32 = mask_curr.float()
                    sensor_avail = m32.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    gates = self.dist_reset_gate(torch.cat([p_pr_diag, innov_in.abs(), m32], dim=-1))
                    beta_reset = gates[:, : self.disturbance_dim]
                    gain_w = gates[:, self.disturbance_dim :]
                    delta_w = self.dist_innov_net(torch.cat([innov_in, m32, mu_pr_eff, w_cur], dim=-1))
                    w_prior = 0.98 * w_cur
                    w_post = ((1.0 - beta_reset * sensor_avail) * w_prior + (gain_w * sensor_avail) * delta_w).clamp(
                        -3.0, 3.0
                    )
                return mu_post.to(y_curr.dtype), p_post, w_post.to(y_curr.dtype)
            return mu_post.to(y_curr.dtype), p_post

    def init_belief(self, y0: torch.Tensor, mask0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pod_anchored:
            mu0, p0 = self.init_belief_anchored(y0, mask0)
            return mu0, torch.log(p0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6))
        obs_in = torch.cat([y0, mask0], dim=-1)
        mu0 = self.obs_encoder(obs_in)
        logvar0 = torch.zeros_like(mu0) if self.filter_v2 else torch.full_like(mu0, -1.0)
        return mu0, logvar0

    def assimilate_step(
        self,
        mu_prior: torch.Tensor,
        logvar_prev: torch.Tensor,
        a_prev: torch.Tensor,
        y_curr: torch.Tensor,
        mask_curr: torch.Tensor,
        y_prior_hat: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        return_disturbance: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        if self.pod_anchored:
            if logvar_prev.ndim == 3:
                p_in = logvar_prev
            else:
                p_in = torch.diag_embed(torch.exp(logvar_prev.float().clamp(-6.0, 4.0)))
            out = self.assimilate_step_anchored(
                mu_prior,
                p_in,
                a_prev,
                y_curr,
                mask_curr,
                y_prior_hat=y_prior_hat,
                w_prev=w_prev,
                return_disturbance=return_disturbance,
            )
            if logvar_prev.ndim == 3:
                return out
            lv_post = torch.log(out[1].diagonal(dim1=-2, dim2=-1).clamp(min=1e-6))
            if return_disturbance and self.disturbance_dim > 0:
                return out[0], lv_post, out[2]
            return out[0], lv_post

        lv_min = -3.0 if self.filter_v2 else -6.0
        prior_logvar = self.prior_var_net(torch.cat([mu_prior, logvar_prev, a_prev], dim=-1)).clamp(lv_min, 2.0)
        prior_var = torch.exp(prior_logvar)

        obs_in = torch.cat([y_curr, mask_curr], dim=-1)
        if self.filter_mode == "no_history":
            z_obs = self.obs_encoder(obs_in)
            if return_disturbance and self.disturbance_dim > 0:
                return z_obs, prior_logvar, mu_prior.new_zeros((mu_prior.shape[0], self.disturbance_dim))
            return z_obs, prior_logvar

        sensor_avail = mask_curr.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        if self.filter_v2 and y_prior_hat is not None:
            innov = (y_curr - y_prior_hat) * mask_curr
            innov_in = innov / (1.0 + 0.25 * innov.abs()) if self.huber_innov else innov
            if self.huber_innov:
                delta_z = (self.innov_linear(innov_in) / math.sqrt(self.obs_dim)) + self.innov_net(
                    torch.cat([innov_in, mask_curr, mu_prior], dim=-1)
                )
            else:
                delta_z = self.innov_linear(innov_in) + self.innov_net(
                    torch.cat([innov_in, mask_curr, mu_prior], dim=-1)
                ) * sensor_avail
            if self.filter_mode == "fixed_gain":
                kalman_gain = torch.full_like(mu_prior, 0.5)
            else:
                kalman_gain = self.gain_net(torch.cat([prior_var, innov_in.abs(), mask_curr], dim=-1))
            effective_gain = kalman_gain * sensor_avail
            upd = effective_gain * delta_z
            if self.delta_max is not None:
                upd_norm = upd.norm(dim=-1, keepdim=True)
                scale = (self.delta_max / upd_norm.clamp(min=1e-6)).clamp(max=1.0)
                upd = upd * scale
            mu_post = mu_prior + upd
            post_var = (1.0 - 0.85 * effective_gain) * prior_var
            logvar_post = torch.log(post_var.clamp(min=1e-6))

            if return_disturbance and self.disturbance_dim > 0:
                w_cur = mu_prior.new_zeros((mu_prior.shape[0], self.disturbance_dim)) if w_prev is None else w_prev
                gates = self.dist_reset_gate(torch.cat([prior_var, innov_in.abs(), mask_curr], dim=-1))
                beta_reset = gates[:, : self.disturbance_dim]
                gain_w = gates[:, self.disturbance_dim :]
                delta_w = self.dist_innov_net(torch.cat([innov_in, mask_curr, mu_prior, w_cur], dim=-1))
                w_prior = 0.98 * w_cur
                w_post = ((1.0 - beta_reset * sensor_avail) * w_prior + (gain_w * sensor_avail) * delta_w).clamp(
                    -3.0, 3.0
                )
                return mu_post, logvar_post, w_post
            return mu_post, logvar_post

        z_obs = self.obs_encoder(obs_in)
        if self.filter_mode == "fixed_gain":
            kalman_gain = torch.full_like(mu_prior, 0.5)
        else:
            kalman_gain = self.gain_net(torch.cat([prior_var, obs_in], dim=-1))

        # Mask-aware dampening: when all sensors drop out, rely purely on pH physics prior
        effective_gain = kalman_gain * sensor_avail
        upd = effective_gain * (z_obs - mu_prior)
        if self.delta_max is not None:
            upd_norm = upd.norm(dim=-1, keepdim=True)
            upd = upd * (self.delta_max / upd_norm.clamp(min=1e-6)).clamp(max=1.0)
        mu_post = mu_prior + upd
        post_var = (1.0 - 0.9 * effective_gain) * prior_var
        if return_disturbance and self.disturbance_dim > 0:
            w_cur = mu_prior.new_zeros((mu_prior.shape[0], self.disturbance_dim)) if w_prev is None else w_prev
            return mu_post, torch.log(post_var.clamp(min=1e-6)), 0.98 * w_cur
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
        filter_mode: str | None = None,
        fenv_reg_weight: float = 1e-3,
        rank: int = 16,
        filter_v2: bool = False,
        route_b_v3: bool = False,
        dynamics_structure: str = "ph",
        grad_isolation: bool | None = None,
        use_disturbance_port: bool = False,
        disturbance_dim: int = 8,
        delta_max: float | None = None,
        pod_anchored: bool = False,
        max_train_window: int = 20,
        track_cond: bool = False,
        s_pos_saturate: bool | None = None,
        s_pos_placement: str | None = None,
        zero_residual: bool = False,
        gal_kj: int | None = None,
        gal_kr: int | None = None,
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.spatial_shape = tuple(int(s) for s in spatial_shape)
        self.in_channels = int(in_channels)
        self.action_dim = action_dim
        self.obs_dim = int(obs_dim)
        self.latent_dim = latent_dim
        self.integrator = integrator
        self.dt_default = float(dt_default)
        self.alpha_diss = float(alpha_diss)
        self.fenv_reg_weight = float(fenv_reg_weight)
        self.rank = int(rank)
        self.filter_v2 = bool(filter_v2)
        self.route_b_v3 = bool(route_b_v3)
        self.dynamics_structure = str(dynamics_structure)
        self.grad_isolation = bool(route_b_v3) if grad_isolation is None else bool(grad_isolation)
        self.use_disturbance_port = bool(use_disturbance_port)
        eff_dist_dim = int(disturbance_dim) if self.use_disturbance_port else 0
        self.disturbance_dim = eff_dist_dim
        self.pod_anchored = bool(pod_anchored)
        self.max_train_window = int(max_train_window)
        self.track_cond = bool(track_cond)
        if delta_max is not None:
            self.delta_max: float | None = float(delta_max)
        elif self.pod_anchored:
            self.delta_max = 1.5
        elif self.use_disturbance_port:
            self.delta_max = 2.0
        else:
            self.delta_max = None
        resolved_mode = filter_mode if filter_mode is not None else ("kalman" if use_kalman else "no_history")
        self.filter_mode = resolved_mode

        if self.pod_anchored:
            self.priv_encoder = None
            n_flat = self.in_channels * math.prod(self.spatial_shape)
            self.register_buffer("pod_basis", torch.zeros(n_flat, latent_dim))
            self.decoder = None
        else:
            self.priv_encoder = PrivilegedFieldEncoder(spatial_dim, in_channels, latent_dim)
            self.decoder = SpectralFieldDecoder(spatial_dim, self.spatial_shape, in_channels, latent_dim)

        self.dynamics = DissipativePortHamiltonianCell(
            latent_dim=latent_dim,
            action_dim=action_dim,
            alpha_diss=alpha_diss,
            m_env=m_env,
            integrator=integrator,
            dt_default=dt_default,
            rank=rank,
            dynamics_structure=self.dynamics_structure,
            pod_anchored=self.pod_anchored,
            track_cond=self.track_cond,
            s_pos_saturate=s_pos_saturate,
            s_pos_placement=s_pos_placement,
            zero_residual=zero_residual,
            gal_kj=gal_kj,
            gal_kr=gal_kr,
        )
        self.s_pos_saturate = bool(self.dynamics.s_pos_saturate)
        self.s_pos_placement = str(self.dynamics.s_pos_placement)
        self.zero_residual = bool(self.dynamics.zero_residual)
        self.gal_kj = getattr(self.dynamics, "k_j", None)
        self.gal_kr = getattr(self.dynamics, "k_r", None)
        self.belief_filter = NeuralKalmanBeliefFilter(
            obs_dim=obs_dim,
            latent_dim=latent_dim,
            action_dim=action_dim,
            use_kalman=(resolved_mode not in {"no_history", "lmmse_alltime"}),
            filter_mode=resolved_mode,
            filter_v2=self.filter_v2,
            huber_innov=self.route_b_v3,
            disturbance_dim=eff_dist_dim,
            delta_max=self.delta_max,
            pod_anchored=self.pod_anchored,
        )
        self.obs_pred_head = (
            nn.Sequential(nn.Linear(latent_dim, 128), nn.SiLU(), nn.Linear(128, obs_dim))
            if (self.filter_v2 and not self.pod_anchored)
            else None
        )

        self.readout_head = nn.Sequential(
            nn.Linear(2 * latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, observable_dim),
        )
        if self.route_b_v3:
            nn.init.constant_(self.readout_head[-1].bias, -0.5)
        self.reactive_policy = (
            nn.Sequential(nn.Linear(latent_dim, 128), nn.SiLU(), nn.Linear(128, action_dim), nn.Tanh())
            if reactive_policy
            else None
        )

    def init_pod_anchor(
        self,
        u_train: torch.Tensor,
        a_train: torch.Tensor,
        y_clean_fn,
        noise_std: float,
    ) -> Dict[str, torch.Tensor]:
        """Populate POD basis, DMDc anchor, and KF statistics strictly from training trajectories."""
        anchor = fit_pod_dmdc_anchor(
            u_train=u_train,
            a_train=a_train,
            y_clean_fn=y_clean_fn,
            latent_dim=self.latent_dim,
            noise_std=noise_std,
            dt_default=self.dt_default,
            alpha_diss=self.alpha_diss,
        )
        if hasattr(self, "pod_basis"):
            self.pod_basis.copy_(anchor["pod_basis"].to(device=self.pod_basis.device, dtype=self.pod_basis.dtype))
        self.dynamics.set_linear_anchor(anchor)
        self.belief_filter.set_linear_anchor(anchor)
        return anchor

    def core_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging strictly to the privileged physical core."""
        mods: List[nn.Module] = [self.dynamics, self.readout_head]
        if self.decoder is not None:
            mods.append(self.decoder)
        if self.priv_encoder is not None:
            mods.append(self.priv_encoder)
        return [p for mod in mods for p in mod.parameters()]

    def assimilation_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging strictly to sparse observation assimilation & disturbance estimation."""
        mods: List[nn.Module] = [self.belief_filter]
        if self.obs_pred_head is not None:
            mods.append(self.obs_pred_head)
        return [p for mod in mods for p in mod.parameters()]

    @staticmethod
    def hamiltonian(z: torch.Tensor) -> torch.Tensor:
        """Canonical quadratic energy H(z) = 0.5 * ||z||^2."""
        return 0.5 * z.square().sum(dim=-1)

    def encode_privileged(self, u: torch.Tensor) -> torch.Tensor:
        if self.pod_anchored:
            u_flat = u.flatten(1)
            nx = float(self.pod_basis.shape[0])
            return torch.matmul(u_flat, self.pod_basis.to(device=u.device, dtype=u.dtype)) / nx
        assert self.priv_encoder is not None
        return self.priv_encoder(u)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.pod_anchored:
            b = int(z.shape[0])
            u_lin = torch.matmul(z, self.pod_basis.to(device=z.device, dtype=z.dtype).T).view(
                b, self.in_channels, *self.spatial_shape
            )
            return u_lin if self.decoder is None else u_lin + self.decoder(z)
        assert self.decoder is not None
        return self.decoder(z)

    def predict_obs(self, z: torch.Tensor) -> torch.Tensor | None:
        if not self.pod_anchored:
            return self.obs_pred_head(z) if self.obs_pred_head is not None else None
        y_lin = torch.matmul(z, self.belief_filter.c_site.to(device=z.device, dtype=z.dtype).T)
        if self.obs_pred_head is not None:
            return y_lin + self.obs_pred_head(z)
        return y_lin

    def predict_observables(self, z: torch.Tensor) -> torch.Tensor:
        if self.route_b_v3:
            z_sq = z.square() / (1.0 + 0.1 * z.square())
            return F.softplus(self.readout_head(torch.cat([z, z_sq], dim=-1)), beta=2.0).square()
        return self.readout_head(torch.cat([z, z.square()], dim=-1)).square()

    def rollout_latent(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        dt: float | None = None,
        w_dist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        zs = []
        z = z0
        if self.use_disturbance_port and w_dist is not None:
            w_in = w_dist
            if w_in.shape[0] != z0.shape[0] and z0.shape[0] % w_in.shape[0] == 0:
                rep = z0.shape[0] // w_in.shape[0]
                w_in = w_in.unsqueeze(1).expand(-1, rep, *w_in.shape[1:]).reshape(-1, *w_in.shape[1:])
            if w_in.ndim == 2 and w_in.shape[-1] == self.disturbance_dim:
                w_lat0 = self.belief_filter.project_disturbance(w_in)
            else:
                w_lat0 = w_in
        else:
            w_lat0 = None
        for h in range(actions.shape[1]):
            if w_lat0 is None:
                w_step = None
            elif w_lat0.ndim == 3:
                w_step = (
                    self.belief_filter.project_disturbance(w_lat0[:, h])
                    if w_lat0.shape[-1] == self.disturbance_dim
                    else w_lat0[:, h]
                )
            else:
                w_step = (0.98**h) * w_lat0
            z, _ = self.dynamics.forward_step(z, actions[:, h], dt=dt, w_dist=w_step, return_aux=False)
            zs.append(z)
        return torch.stack(zs, dim=1)

    def belief_init_online(
        self, y0: torch.Tensor, mask0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Initialize online closed-loop belief (mean, cov-or-logvar, optional disturbance)."""
        b = int(y0.shape[0])
        w0 = y0.new_zeros((b, self.disturbance_dim)) if self.use_disturbance_port else None
        if self.pod_anchored:
            mu0, p0 = self.belief_filter.init_belief_anchored(y0, mask0)
            return mu0, p0, w0
        mu0, lv0 = self.belief_filter.init_belief(y0, mask0)
        return mu0, lv0, w0

    def belief_step_online(
        self,
        mu_prev: torch.Tensor,
        state_prev: torch.Tensor,
        a_prev: torch.Tensor,
        y_curr: torch.Tensor,
        mask_curr: torch.Tensor,
        w_prev: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Advance online belief state across one physical step."""
        w_lat = (
            self.belief_filter.project_disturbance(w_prev)
            if (self.use_disturbance_port and w_prev is not None)
            else None
        )
        if self.pod_anchored:
            reset_p = self.filter_mode in ("no_history", "lmmse_alltime")
            if reset_p:
                mu_prior = mu_prev
                y_prior_hat = None
            else:
                mu_prior, _ = self.dynamics.forward_step(mu_prev, a_prev, w_dist=w_lat, return_aux=False)
                y_prior_hat = self.predict_obs(mu_prior)
            if self.use_disturbance_port:
                mu_post, p_post, w_post = self.belief_filter.assimilate_step_anchored(
                    mu_prior,
                    state_prev,
                    a_prev,
                    y_curr,
                    mask_curr,
                    y_prior_hat=y_prior_hat,
                    w_prev=w_prev,
                    return_disturbance=True,
                    reset_prior=reset_p,
                )
                return mu_post, p_post, w_post
            mu_post, p_post = self.belief_filter.assimilate_step_anchored(
                mu_prior,
                state_prev,
                a_prev,
                y_curr,
                mask_curr,
                y_prior_hat=y_prior_hat,
                reset_prior=reset_p,
            )
            return mu_post, p_post, None

        mu_prior, _ = self.dynamics.forward_step(mu_prev, a_prev, w_dist=w_lat, return_aux=False)
        y_prior_hat = self.obs_pred_head(mu_prior) if self.obs_pred_head is not None else None
        if self.use_disturbance_port:
            mu_post, lv_post, w_post = self.belief_filter.assimilate_step(
                mu_prior,
                state_prev,
                a_prev,
                y_curr,
                mask_curr,
                y_prior_hat=y_prior_hat,
                w_prev=w_prev,
                return_disturbance=True,
            )
            return mu_post, lv_post, w_post
        mu_post, lv_post = self.belief_filter.assimilate_step(
            mu_prior, state_prev, a_prev, y_curr, mask_curr, y_prior_hat=y_prior_hat
        )
        return mu_post, lv_post, None

    def filter_sparse_sequence(
        self,
        y_seq: torch.Tensor,
        mask_seq: torch.Tensor,
        a_seq: torch.Tensor,
        return_priors: bool = False,
        detach_dynamics_params: bool = False,
        return_disturbance: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Run online neural Kalman belief assimilation over sparse sensor history."""
        b, t = y_seq.shape[0], y_seq.shape[1]
        frozen = []
        if detach_dynamics_params:
            modules = [self.dynamics]
            if self.obs_pred_head is not None:
                modules.append(self.obs_pred_head)
            for mod in modules:
                for p in mod.parameters():
                    frozen.append((p, p.requires_grad))
                    if p.requires_grad:
                        p.requires_grad_(False)
        try:
            mu, state_cur, w = self.belief_init_online(y_seq[:, 0], mask_seq[:, 0])
            logvar = (
                torch.log(state_cur.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6))
                if self.pod_anchored
                else state_cur
            )
            mus, logvars, priors, ws = [mu], [logvar], [mu], ([w] if w is not None else [])
            for k in range(t - 1):
                if return_priors or (self.filter_mode not in ("no_history", "lmmse_alltime")) or (not self.pod_anchored):
                    w_lat = self.belief_filter.project_disturbance(w) if self.use_disturbance_port else None
                    mu_prior, _ = self.dynamics.forward_step(mu, a_seq[:, k], w_dist=w_lat, return_aux=False)
                else:
                    mu_prior = mu
                priors.append(mu_prior)
                if self.pod_anchored:
                    reset_p = self.filter_mode in ("no_history", "lmmse_alltime")
                    y_prior_hat = None if reset_p else self.predict_obs(mu_prior)
                    if self.use_disturbance_port:
                        mu, state_cur, w = self.belief_filter.assimilate_step_anchored(
                            mu_prior,
                            state_cur,
                            a_seq[:, k],
                            y_seq[:, k + 1],
                            mask_seq[:, k + 1],
                            y_prior_hat=y_prior_hat,
                            w_prev=w,
                            return_disturbance=True,
                            reset_prior=reset_p,
                        )
                        ws.append(w)
                    else:
                        mu, state_cur = self.belief_filter.assimilate_step_anchored(
                            mu_prior,
                            state_cur,
                            a_seq[:, k],
                            y_seq[:, k + 1],
                            mask_seq[:, k + 1],
                            y_prior_hat=y_prior_hat,
                            reset_prior=reset_p,
                        )
                    logvar = torch.log(state_cur.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6))
                else:
                    y_prior_hat = self.obs_pred_head(mu_prior) if self.obs_pred_head is not None else None
                    if self.use_disturbance_port:
                        mu, state_cur, w = self.belief_filter.assimilate_step(
                            mu_prior,
                            state_cur,
                            a_seq[:, k],
                            y_seq[:, k + 1],
                            mask_seq[:, k + 1],
                            y_prior_hat=y_prior_hat,
                            w_prev=w,
                            return_disturbance=True,
                        )
                        ws.append(w)
                    else:
                        mu, state_cur = self.belief_filter.assimilate_step(
                            mu_prior,
                            state_cur,
                            a_seq[:, k],
                            y_seq[:, k + 1],
                            mask_seq[:, k + 1],
                            y_prior_hat=y_prior_hat,
                        )
                    logvar = state_cur
                mus.append(mu)
                logvars.append(logvar)
        finally:
            for p, orig_rg in frozen:
                p.requires_grad_(orig_rg)
        mu_seq = torch.stack(mus, dim=1)
        logvar_seq = torch.stack(logvars, dim=1)
        out: Tuple[torch.Tensor, ...] = (mu_seq, logvar_seq)
        if return_priors:
            out = out + (torch.stack(priors, dim=1),)
        if return_disturbance:
            w_seq = torch.stack(ws, dim=1) if ws else y_seq.new_zeros((b, t, 0))
            out = out + (w_seq,)
        return out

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

    def _compute_readout_loss(self, z_lat: torch.Tensor, q_seq: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=q_seq.device.type, enabled=False):
            q_tgt = q_seq.reshape(-1, q_seq.shape[-1]).float()
            z_det = z_lat.detach().float()
            if self.route_b_v3:
                z_sq = z_det.square() / (1.0 + 0.1 * z_det.square())
                s_pred = F.softplus(self.readout_head(torch.cat([z_det, z_sq], dim=-1)), beta=2.0)
                q_pred = s_pred.square()
                q_scale = q_tgt.mean(dim=0, keepdim=True).clamp(min=0.1)
                return F.mse_loss(s_pred, q_tgt.clamp(min=0.0).sqrt()) + 0.5 * F.smooth_l1_loss(
                    q_pred / q_scale, q_tgt / q_scale, beta=1.0
                )
            s_pred = self.readout_head(torch.cat([z_det, z_det.square()], dim=-1))
            q_pred = s_pred.square()
            q_scale = q_tgt.mean(dim=0, keepdim=True).clamp(min=1e-2)
            return F.mse_loss(s_pred, q_tgt.clamp(min=0.0).sqrt()) + 0.5 * F.mse_loss(
                q_pred / q_scale, q_tgt / q_scale
            )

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
        if self.pod_anchored:
            if self.training and self.max_train_window > 0 and (t - 1) > self.max_train_window:
                win_len = self.max_train_window
                max_start = (t - 1) - win_len
                s0 = int(torch.randint(0, max_start + 1, (1,)).item())
                u_seq = u_seq[:, s0 : s0 + win_len + 1]
                a_seq = a_seq[:, s0 : s0 + win_len]
                y_sparse_seq = y_sparse_seq[:, s0 : s0 + win_len + 1]
                mask_seq = mask_seq[:, s0 : s0 + win_len + 1]
                if q_seq is not None:
                    q_seq = q_seq[:, s0 : s0 + win_len + 1]
                t = win_len + 1

            u_flat_full = u_seq.reshape(b * t, *u_seq.shape[2:])
            z_priv_full = self.encode_privileged(u_flat_full).view(b, t, self.latent_dim)
            z_one_step, _ = self.dynamics.forward_step(
                z_priv_full[:, :-1].reshape(-1, self.latent_dim),
                a_seq.reshape(-1, self.action_dim),
                return_aux=False,
            )
            dyn_step_loss = F.mse_loss(z_one_step.view(b, t - 1, self.latent_dim), z_priv_full[:, 1:])

            k_roll = min(4, max(1, t - 1))
            if self.training:
                s_roll_list = [int(torch.randint(0, max(1, (t - 1) - k_roll + 1), (1,)).item())]
            elif (t - 1) > self.max_train_window:
                max_s = max(0, (t - 1) - k_roll)
                s_roll_list = sorted({0, max_s // 2, max_s})
            else:
                s_roll_list = [0]

            short_losses = []
            power_residuals = []
            fenv_norms = []
            for sr in s_roll_list:
                zr_list = []
                zr_cur = z_priv_full[:, sr]
                for hk in range(k_roll):
                    zr_cur, aux = self.dynamics.forward_step(zr_cur, a_seq[:, sr + hk])
                    zr_list.append(zr_cur)
                    power_residuals.append(aux["power_residual"])
                    fenv_norms.append(aux["fenv_norm"])
                zr_seq = torch.stack(zr_list, dim=1)
                short_losses.append(F.mse_loss(zr_seq, z_priv_full[:, sr + 1 : sr + k_roll + 1]))
            dyn_short_loss = torch.stack(short_losses).mean()
            dyn_loss = dyn_step_loss + 0.15 * dyn_short_loss

            if (not self.training) and self.max_train_window > 0 and (t - 1) > self.max_train_window:
                win_len = self.max_train_window
                z_priv_filt = z_priv_full[:, : win_len + 1]
                a_filt = a_seq[:, :win_len]
                y_filt = y_sparse_seq[:, : win_len + 1]
                m_filt = mask_seq[:, : win_len + 1]
                q_filt = q_seq[:, : win_len + 1] if q_seq is not None else None
                t_filt = win_len + 1
            else:
                z_priv_filt = z_priv_full
                a_filt = a_seq
                y_filt = y_sparse_seq
                m_filt = mask_seq
                q_filt = q_seq
                t_filt = t

            if self.training:
                drop_p = torch.rand(b, 1, 1, device=m_filt.device) * 0.5
                train_mask = m_filt * (torch.rand_like(m_filt) > drop_p).float()
                train_y = y_filt * train_mask
            else:
                train_mask = m_filt
                train_y = y_filt

            if self.use_disturbance_port:
                mu_seq, _, prior_seq, w_seq = self.filter_sparse_sequence(
                    train_y,
                    train_mask,
                    a_filt,
                    return_priors=True,
                    detach_dynamics_params=self.grad_isolation,
                    return_disturbance=True,
                )
            else:
                mu_seq, _, prior_seq = self.filter_sparse_sequence(
                    train_y,
                    train_mask,
                    a_filt,
                    return_priors=True,
                    detach_dynamics_params=self.grad_isolation,
                    return_disturbance=False,
                )
                w_seq = None

            target_priv = z_priv_filt.detach()
            belief_mse = F.mse_loss(mu_seq, target_priv)
            prior_mse = F.mse_loss(prior_seq[:, 1:], target_priv[:, 1:])

            w_roll_loss = z_priv_full.new_zeros(())
            if self.use_disturbance_port and w_seq is not None and (t_filt - 1) >= 2:
                k_w = min(4, max(0, t_filt - 4))
                h_w = min(3, (t_filt - 1) - k_w)
                if h_w >= 1 and k_w < w_seq.shape[1]:
                    frozen_dyn = []
                    if self.grad_isolation:
                        for p in self.dynamics.parameters():
                            frozen_dyn.append((p, p.requires_grad))
                            if p.requires_grad:
                                p.requires_grad_(False)
                    try:
                        z_w_roll = self.rollout_latent(
                            mu_seq[:, k_w].detach(),
                            a_filt[:, k_w : k_w + h_w],
                            w_dist=w_seq[:, k_w],
                        )
                        w_roll_loss = F.mse_loss(z_w_roll, target_priv[:, k_w + 1 : k_w + 1 + h_w])
                    finally:
                        for p, orig_rg in frozen_dyn:
                            p.requires_grad_(orig_rg)
                belief_loss = belief_mse + 1.0 * prior_mse + 0.5 * w_roll_loss
            else:
                belief_loss = belief_mse

            if q_filt is not None:
                readout_loss = self._compute_readout_loss(z_priv_filt.reshape(-1, self.latent_dim), q_filt)
            else:
                readout_loss = z_priv_full.new_zeros(())

            mean_fenv_norm = torch.stack(fenv_norms).mean() if fenv_norms else z_priv_full.new_zeros(())
            mean_power_res = torch.stack(power_residuals).mean() if power_residuals else z_priv_full.new_zeros(())
            total = (
                dyn_weight * dyn_loss
                + belief_weight * belief_loss
                + 0.1 * readout_loss
                + self.fenv_reg_weight * mean_fenv_norm
            )
            val_loss_core = dyn_step_loss + 0.5 * dyn_short_loss
            val_loss_clean = val_loss_core + (
                0.5 * prior_mse if self.use_disturbance_port else z_priv_full.new_zeros(())
            )
            metrics = {
                "loss": float(total.item()),
                "val_loss_clean": float(val_loss_clean.item()),
                "val_loss_core": float(val_loss_core.item()),
                "val_loss_assim": float(belief_mse.item()),
                "recon": 0.0,
                "dyn": float(dyn_loss.item()),
                "belief_mse": float(belief_mse.item()),
                "prior_mse": float(prior_mse.item()),
                "obs_loss": 0.0,
                "power_res": float(mean_power_res.item()),
                "fenv_norm": float(mean_fenv_norm.item()),
                "readout": float(readout_loss.item()),
            }
            return total, metrics

        if self.max_train_window > 0 and (t - 1) > self.max_train_window:
            win_len = self.max_train_window
            max_start = (t - 1) - win_len
            s0 = int(torch.randint(0, max_start + 1, (1,)).item()) if self.training else 0
            u_seq = u_seq[:, s0 : s0 + win_len + 1]
            a_seq = a_seq[:, s0 : s0 + win_len]
            y_sparse_seq = y_sparse_seq[:, s0 : s0 + win_len + 1]
            mask_seq = mask_seq[:, s0 : s0 + win_len + 1]
            if q_seq is not None:
                q_seq = q_seq[:, s0 : s0 + win_len + 1]
            t = win_len + 1

        u_flat = u_seq.reshape(b * t, *u_seq.shape[2:])

        # 1. Privileged phase-space encoding & physical field reconstruction
        z_priv_all = self.encode_privileged(u_flat)
        z_priv_seq = z_priv_all.view(b, t, self.latent_dim)
        u_recon = self.decode(z_priv_all).view_as(u_seq)
        recon_loss = F.mse_loss(u_recon, u_seq)

        # 2. Privileged Port-Hamiltonian 1-step + multi-step latent & decoded rollout
        z_one_step, _ = self.dynamics.forward_step(
            z_priv_seq[:, :-1].reshape(-1, self.latent_dim),
            a_seq.reshape(-1, self.action_dim),
            return_aux=False,
        )
        dyn_step_loss = F.mse_loss(z_one_step.view(b, t - 1, self.latent_dim), z_priv_seq[:, 1:])

        z_roll = []
        z = z_priv_seq[:, 0]
        power_residuals = []
        fenv_norms = []
        for k in range(t - 1):
            z, aux = self.dynamics.forward_step(z, a_seq[:, k])
            z_roll.append(z)
            power_residuals.append(aux["power_residual"])
            fenv_norms.append(aux["fenv_norm"])
        z_roll_seq = torch.stack(z_roll, dim=1)
        dyn_latent_loss = F.mse_loss(z_roll_seq, z_priv_seq[:, 1:])

        u_roll_recon = self.decode(z_roll_seq.reshape(b * (t - 1), self.latent_dim)).view_as(u_seq[:, 1:])
        dyn_field_loss = F.mse_loss(u_roll_recon, u_seq[:, 1:])
        dyn_loss = dyn_step_loss + dyn_latent_loss + 0.5 * dyn_field_loss

        # 3. Privileged-to-sparse belief filter distillation with dropout augmentation
        if self.training:
            max_drop = 0.6 if self.obs_pred_head is not None else 0.5
            drop_p = torch.rand(b, 1, 1, device=mask_seq.device) * max_drop
            train_mask = mask_seq * (torch.rand_like(mask_seq) > drop_p).float()
            train_y = y_sparse_seq * train_mask
        else:
            train_mask = mask_seq
            train_y = y_sparse_seq

        mu_seq, logvar_seq = self.filter_sparse_sequence(
            train_y, train_mask, a_seq, detach_dynamics_params=self.grad_isolation
        )
        target_priv = z_priv_seq.detach()
        var_seq = torch.exp(logvar_seq)
        belief_nll = 0.5 * (((mu_seq - target_priv).square() / var_seq) + logvar_seq + 6.0).mean()
        belief_mse = F.mse_loss(mu_seq, target_priv)
        belief_loss = belief_mse if self.pod_anchored else (belief_mse + 0.05 * belief_nll)
        if self.route_b_v3 and self.filter_mode != "no_history" and (not self.pod_anchored):
            obs_all = torch.cat([train_y, train_mask], dim=-1).reshape(-1, 2 * train_y.shape[-1])
            init_all = self.belief_filter.obs_encoder(obs_all).view(b, t, self.latent_dim)
            belief_loss = belief_loss + 0.25 * F.mse_loss(init_all, target_priv)

        if self.obs_pred_head is not None:
            z_for_obs = z_priv_all.detach() if self.grad_isolation else z_priv_all
            y_priv_hat = self.predict_obs(z_for_obs).view_as(y_sparse_seq)
            obs_loss = F.mse_loss(y_priv_hat * mask_seq, y_sparse_seq * mask_seq)
        else:
            obs_loss = z_priv_seq.new_zeros(())

        # 4. Detached quadratic non-negative physical observable readout (pure privileged when grad_isolation=True)
        if q_seq is not None:
            ro_priv = self._compute_readout_loss(z_priv_all, q_seq)
            if self.obs_pred_head is not None and not self.grad_isolation:
                ro_filt = self._compute_readout_loss(mu_seq.reshape(-1, self.latent_dim), q_seq)
                readout_loss = 0.5 * ro_priv + 0.5 * ro_filt
            else:
                readout_loss = ro_priv
        else:
            readout_loss = z_priv_seq.new_zeros(())

        mean_fenv_norm = torch.stack(fenv_norms).mean() if fenv_norms else z_priv_seq.new_zeros(())
        total = (
            recon_weight * recon_loss
            + dyn_weight * dyn_loss
            + belief_weight * belief_loss
            + readout_weight * readout_loss
            + 0.5 * obs_loss
            + self.fenv_reg_weight * mean_fenv_norm
        )
        val_loss_core = (
            recon_weight * recon_loss
            + dyn_weight * dyn_loss
            + readout_weight * readout_loss
            + self.fenv_reg_weight * mean_fenv_norm
        )
        val_loss_clean = val_loss_core + belief_weight * belief_mse + 0.5 * obs_loss
        mean_power_res = torch.stack(power_residuals).mean() if power_residuals else z_priv_seq.new_zeros(())
        metrics = {
            "loss": float(total.item()),
            "val_loss_clean": float(val_loss_clean.item()),
            "val_loss_core": float(val_loss_core.item()),
            "val_loss_assim": float(belief_mse.item()),
            "recon": float(recon_loss.item()),
            "dyn": float(dyn_loss.item()),
            "belief_mse": float(belief_mse.item()),
            "obs_loss": float(obs_loss.item()),
            "power_res": float(mean_power_res.item()),
            "fenv_norm": float(mean_fenv_norm.item()),
            "readout": float(readout_loss.item()),
        }
        return total, metrics
