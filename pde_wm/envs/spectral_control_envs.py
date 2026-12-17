"""Differentiable GPU-accelerated pseudo-spectral PDE control environments.

All environments support:
- Batched PyTorch execution [B, C, *spatial] on CPU/GPU
- Exact differentiable action-gradient / directional JVP evaluation
- Configurable sparse noisy sensor observations y_t = C u_t + eps (with dropout)
- Physical functional readouts q(u_t) for task-agnostic world model evaluation
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Tuple

import torch
import torch.nn as nn


class BaseSpectralPDEEnv(nn.Module, ABC):
    """Unified differentiable PDE control environment interface."""

    name: str
    spatial_dim: int
    channels: int
    action_dim: int
    observable_dim: int

    @abstractmethod
    def sample_initial_state(
        self, batch_size: int, device: torch.device, param_scale: float = 1.0
    ) -> torch.Tensor:
        """Sample diverse initial physical fields [B, C, *spatial]."""

    @abstractmethod
    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance state by one control step under action [B, action_dim]."""

    @abstractmethod
    def compute_functionals(self, state: torch.Tensor) -> torch.Tensor:
        """Return physical observables [B, Q] (e.g. energy, enstrophy/dissipation proxy)."""

    @staticmethod
    def sensor_indices(state: torch.Tensor, num_sensors: int = 8) -> torch.Tensor:
        if state.ndim == 3:
            return torch.linspace(0, state.shape[-1] - 1, num_sensors, device=state.device).long()
        raise ValueError("sensor_indices expects 1D field [B, C, N]")

    def observe_sparse(
        self,
        state: torch.Tensor,
        num_sensors: int = 8,
        noise_std: float = 0.02,
        dropout_mask: torch.Tensor | None = None,
        noise_override: torch.Tensor | None = None,
        sensor_coords: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample uniform or custom-coordinate spatial sensor measurements y_t = C u_t + eps.

        Returns:
            y_sparse: [B, C * num_sensors]
            mask: [B, C * num_sensors] binary indicator (1=valid, 0=dropped)
        """
        b = state.shape[0]
        if sensor_coords is not None:
            sc = sensor_coords.to(device=state.device, dtype=torch.long)
            if state.ndim == 3:
                idx = sc.reshape(-1)
                vals = state.index_select(-1, idx).reshape(b, -1)
            else:
                vals = state[:, :, sc[:, 0], sc[:, 1]].reshape(b, -1)
        elif state.ndim == 3:
            # [B, C, N]
            idx = self.sensor_indices(state, num_sensors=num_sensors)
            vals = state.index_select(-1, idx).reshape(b, -1)
        else:
            # [B, C, H, W] -> sample grid of sensors
            h, w = state.shape[-2], state.shape[-1]
            g = max(1, int(round(math.sqrt(num_sensors))))
            iy = torch.linspace(0, h - 1, g, device=state.device).long()
            ix = torch.linspace(0, w - 1, g, device=state.device).long()
            grid_vals = state.index_select(-2, iy).index_select(-1, ix).reshape(b, -1)
            vals = grid_vals[:, : state.shape[1] * num_sensors]

        if noise_override is not None:
            vals = vals + noise_override.to(vals.device, dtype=vals.dtype)
        elif noise_std > 0:
            vals = vals + noise_std * torch.randn_like(vals)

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
        action_weight: float = 0.01,
    ) -> torch.Tensor:
        """Evaluate per-sample scalar control cost [B]."""
        act_pen = action_weight * action.square().mean(dim=-1)
        if objective in ("goal", "goal_phys") and target_state is not None:
            diff = (state - target_state).reshape(state.shape[0], -1)
            return diff.square().mean(dim=-1) + act_pen
        if objective == "target_energy":
            q = self.compute_functionals(state)
            # q[:, 0] is domain mean squared energy; regulate toward 0.25 target
            return (q[:, 0] - 0.25).square() + act_pen
        # Default "stabilize": minimize field energy / enstrophy
        q = self.compute_functionals(state)
        return q[:, 0] + act_pen

    def directional_action_perturbation(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        direction: torch.Tensor,
        eps: float = 1e-3,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute O(2)-cost central finite difference along unit/Rademacher direction v.

        Returns:
            next_plus, next_minus, fd_tangent = (next_plus - next_minus) / (2 * eps)
        """
        with torch.no_grad():
            next_plus = self.step(
                state, action + eps * direction, param_override=param_override, forcing_params=forcing_params
            )
            next_minus = self.step(
                state, action - eps * direction, param_override=param_override, forcing_params=forcing_params
            )
            tangent = (next_plus - next_minus) / (2.0 * eps)
        return next_plus, next_minus, tangent


class ControlledBurgers1D(BaseSpectralPDEEnv):
    """1D Viscous Burgers equation with localized Gaussian actuators (ControlGym/DiffPhyCon style)."""

    def __init__(
        self,
        n_grid: int = 128,
        length: float = 2.0 * math.pi,
        nu: float = 0.01,
        dt: float = 0.005,
        substeps: int = 10,
        action_dim: int = 4,
    ) -> None:
        super().__init__()
        self.name = "burgers1d"
        self.spatial_dim = 1
        self.channels = 1
        self.n_grid = n_grid
        self.length = length
        self.nu = nu
        self.dt = dt
        self.substeps = substeps
        self.action_dim = action_dim
        self.observable_dim = 3

        x = torch.linspace(0.0, length, n_grid + 1)[:-1]
        centers = torch.linspace(0.0, length, action_dim + 1)[:-1] + length / (2.0 * action_dim)
        sigma = length / (2.5 * action_dim)
        dist = torch.remainder(x.unsqueeze(0) - centers.unsqueeze(1) + 0.5 * length, length) - 0.5 * length
        basis = torch.exp(-0.5 * (dist / sigma).square())
        self.register_buffer("actuator_basis", basis)  # [action_dim, N]

        k = torch.fft.rfftfreq(n_grid, d=length / (2.0 * math.pi * n_grid))
        self.register_buffer("k_rfft", k)
        dealias = (k <= (2.0 / 3.0) * (n_grid / 2.0)).float()
        self.register_buffer("dealias", dealias)

    def sample_initial_state(
        self, batch_size: int, device: torch.device, param_scale: float = 1.0
    ) -> torch.Tensor:
        x = torch.linspace(0.0, self.length, self.n_grid + 1, device=device)[:-1].view(1, 1, -1)
        u = torch.zeros(batch_size, 1, self.n_grid, device=device)
        for m in range(1, 5):
            amp = (torch.rand(batch_size, 1, 1, device=device) * 0.6 + 0.2) * param_scale / m
            phase = torch.rand(batch_size, 1, 1, device=device) * (2.0 * math.pi)
            u = u + amp * torch.sin(m * (2.0 * math.pi / self.length) * x + phase)
        return u

    def _rhs_nonlinear_and_force(self, u: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        u_hat = torch.fft.rfft(u, dim=-1)
        ux = torch.fft.irfft(1j * self.k_rfft * u_hat, n=self.n_grid, dim=-1)
        nl_hat = torch.fft.rfft(-u * ux + force, dim=-1) * self.dealias
        return nl_hat

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = forcing_params
        nu = self.nu if param_override is None else float(param_override)
        force = torch.einsum("ba,an->bn", action.clamp(-2.0, 2.0), self.actuator_basis).unsqueeze(1)
        lin = -nu * self.k_rfft.square()
        exp_half = torch.exp(0.5 * self.dt * lin)
        exp_full = torch.exp(self.dt * lin)

        u = state
        for _ in range(self.substeps):
            u_hat = torch.fft.rfft(u, dim=-1)
            k1 = self._rhs_nonlinear_and_force(u, force)
            u2 = torch.fft.irfft(exp_half * (u_hat + 0.5 * self.dt * k1), n=self.n_grid, dim=-1)
            k2 = self._rhs_nonlinear_and_force(u2, force)
            u3 = torch.fft.irfft(exp_half * u_hat + 0.5 * self.dt * k2, n=self.n_grid, dim=-1)
            k3 = self._rhs_nonlinear_and_force(u3, force)
            u4 = torch.fft.irfft(exp_full * u_hat + self.dt * exp_half * k3, n=self.n_grid, dim=-1)
            k4 = self._rhs_nonlinear_and_force(u4, force)
            u_next_hat = exp_full * u_hat + (self.dt / 6.0) * (
                exp_full * k1 + 2.0 * exp_half * (k2 + k3) + k4
            )
            u = torch.fft.irfft(u_next_hat, n=self.n_grid, dim=-1)
        return u

    def compute_functionals(self, state: torch.Tensor) -> torch.Tensor:
        energy = state.square().mean(dim=(-2, -1))
        u_hat = torch.fft.rfft(state, dim=-1)
        ux = torch.fft.irfft(1j * self.k_rfft * u_hat, n=self.n_grid, dim=-1)
        dissipation = self.nu * ux.square().mean(dim=(-2, -1))
        max_abs = state.abs().amax(dim=(-2, -1))
        return torch.stack([energy, dissipation, max_abs], dim=-1)


class ControlledKuramotoSivashinsky1D(BaseSpectralPDEEnv):
    """Parametric Chaotic KS equation (Kong & Fresca 2026 Eq. 3 / ControlGym style)."""

    def __init__(
        self,
        n_grid: int = 128,
        length: float = 22.0,
        mu: float = 0.225,
        dt: float = 0.05,
        substeps: int = 4,
        action_dim: int = 8,
    ) -> None:
        super().__init__()
        self.name = "ks1d"
        self.spatial_dim = 1
        self.channels = 1
        self.n_grid = n_grid
        self.length = length
        self.mu = mu
        self.dt = dt
        self.substeps = substeps
        self.action_dim = action_dim
        self.observable_dim = 3

        x = torch.linspace(0.0, length, n_grid + 1)[:-1]
        centers = torch.linspace(0.0, length, action_dim + 1)[:-1] + length / (2.0 * action_dim)
        sigma = length / (3.0 * action_dim)
        dist = torch.remainder(x.unsqueeze(0) - centers.unsqueeze(1) + 0.5 * length, length) - 0.5 * length
        basis = torch.exp(-0.5 * (dist / sigma).square())
        self.register_buffer("actuator_basis", basis)
        self.register_buffer("static_forcing_cos", torch.cos(4.0 * math.pi * x / length).view(1, 1, -1))

        k = torch.fft.rfftfreq(n_grid, d=length / (2.0 * math.pi * n_grid))
        self.register_buffer("k_rfft", k)
        dealias = (k <= (2.0 / 3.0) * k.max()).float()
        self.register_buffer("dealias", dealias)

    def sample_initial_state(
        self, batch_size: int, device: torch.device, param_scale: float = 1.0
    ) -> torch.Tensor:
        x = torch.linspace(0.0, self.length, self.n_grid + 1, device=device)[:-1].view(1, 1, -1)
        u = torch.zeros(batch_size, 1, self.n_grid, device=device)
        for m in range(1, 6):
            amp = (torch.rand(batch_size, 1, 1, device=device) * 0.4 + 0.1) * param_scale
            phase = torch.rand(batch_size, 1, 1, device=device) * (2.0 * math.pi)
            u = u + amp * torch.cos(m * (2.0 * math.pi / self.length) * x + phase)
        return u

    def _nl_hat(self, u: torch.Tensor, total_force: torch.Tensor) -> torch.Tensor:
        u_hat = torch.fft.rfft(u, dim=-1)
        ux = torch.fft.irfft(1j * self.k_rfft * u_hat, n=self.n_grid, dim=-1)
        return torch.fft.rfft(-u * ux + total_force, dim=-1) * self.dealias

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = forcing_params
        mu = self.mu if param_override is None else float(param_override)
        ctrl = torch.einsum("ba,an->bn", action.clamp(-2.0, 2.0), self.actuator_basis).unsqueeze(1)
        total_force = ctrl + mu * self.static_forcing_cos

        lin = self.k_rfft.square() - self.k_rfft.pow(4)
        # Crank-Nicolson / Adams-Bashforth-2 semi-implicit stabilizing integrator
        denom = 1.0 - 0.5 * self.dt * lin
        numer = 1.0 + 0.5 * self.dt * lin

        u = state
        for _ in range(self.substeps):
            u_hat = torch.fft.rfft(u, dim=-1)
            k1 = self._nl_hat(u, total_force)
            u_pred = torch.fft.irfft((numer * u_hat + self.dt * k1) / denom, n=self.n_grid, dim=-1)
            k2 = self._nl_hat(u_pred, total_force)
            u_next_hat = (numer * u_hat + 0.5 * self.dt * (k1 + k2)) / denom
            u = torch.fft.irfft(u_next_hat, n=self.n_grid, dim=-1)
        return u

    def compute_functionals(self, state: torch.Tensor) -> torch.Tensor:
        energy = state.square().mean(dim=(-2, -1))
        u_hat = torch.fft.rfft(state, dim=-1)
        ux = torch.fft.irfft(1j * self.k_rfft * u_hat, n=self.n_grid, dim=-1)
        grad_energy = ux.square().mean(dim=(-2, -1))
        max_abs = state.abs().amax(dim=(-2, -1))
        return torch.stack([energy, grad_energy, max_abs], dim=-1)


class ControlledNS2DVorticity(BaseSpectralPDEEnv):
    """2D Forced Incompressible Navier-Stokes Vorticity Eq. (Kong & Fresca 2026 Eq. 2)."""

    def __init__(
        self,
        resolution: int = 64,
        reynolds: float = 100.0,
        dt: float = 0.01,
        substeps: int = 5,
        kf: int = 4,
        action_dim: int = 4,
    ) -> None:
        super().__init__()
        self.name = "ns2d_turb"
        self.spatial_dim = 2
        self.channels = 1
        self.resolution = resolution
        self.reynolds = reynolds

        # CFL auto-scaling: preserve control interval T_ctrl = dt * substeps across resolutions
        t_ctrl = float(dt) * int(substeps)
        if resolution > 64:
            substeps = max(int(substeps), int(round(float(substeps) * (float(resolution) / 64.0))))
            dt = t_ctrl / float(substeps)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.kf = kf
        self.action_dim = action_dim
        self.observable_dim = 3

        y = torch.linspace(0.0, 2.0 * math.pi, resolution + 1)[:-1].view(1, resolution, 1)
        x = torch.linspace(0.0, 2.0 * math.pi, resolution + 1)[:-1].view(1, 1, resolution)
        self.register_buffer("y_grid", y)
        self.register_buffer("x_grid", x)
        # Curl of [sin(k y), 0] e_x is -k cos(k y)
        base_curl = -float(kf) * torch.cos(float(kf) * y).expand(1, resolution, resolution)
        self.register_buffer("base_curl", base_curl)

        ctrl_curls = []
        for idx in range(action_dim):
            k_mode = float(kf + idx)
            ctrl_curls.append((-k_mode * torch.cos(k_mode * y)).squeeze(0).expand(resolution, resolution))
        self.register_buffer("ctrl_curls", torch.stack(ctrl_curls, dim=0))  # [A, H, W]

        ky = torch.fft.fftfreq(resolution, d=1.0 / resolution).view(resolution, 1)
        kx = torch.fft.rfftfreq(resolution, d=1.0 / resolution).view(1, resolution // 2 + 1)
        k2 = kx.square() + ky.square()
        inv_k2 = torch.where(k2 > 0, 1.0 / k2.clamp(min=1e-12), torch.zeros_like(k2))
        dealias = ((kx <= (2.0 / 3.0) * (resolution // 2)) & (ky.abs() <= (2.0 / 3.0) * (resolution // 2))).float()

        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.register_buffer("k2", k2)
        self.register_buffer("inv_k2", inv_k2)
        self.register_buffer("dealias", dealias)

    def sample_initial_state(
        self, batch_size: int, device: torch.device, param_scale: float = 1.0
    ) -> torch.Tensor:
        w = torch.randn(batch_size, 1, self.resolution, self.resolution, device=device)
        w_hat = torch.fft.rfft2(w, dim=(-2, -1))
        filter_spec = torch.exp(-0.15 * self.k2) * (self.k2 > 0).float()
        w_smooth = torch.fft.irfft2(w_hat * filter_spec, s=(self.resolution, self.resolution), dim=(-2, -1))
        norm = w_smooth.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return (w_smooth / norm) * (1.5 * param_scale)

    def _advection_and_force_hat(self, w: torch.Tensor, curl_force_hat: torch.Tensor) -> torch.Tensor:
        w_hat = torch.fft.rfft2(w, dim=(-2, -1))
        psi_hat = w_hat * self.inv_k2
        u = torch.fft.irfft2(1j * self.ky * psi_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        v = torch.fft.irfft2(-1j * self.kx * psi_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        wx = torch.fft.irfft2(1j * self.kx * w_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        wy = torch.fft.irfft2(1j * self.ky * w_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        adv_hat = torch.fft.rfft2(-(u * wx + v * wy), dim=(-2, -1)) * self.dealias
        return adv_hat + curl_force_hat

    def _integrate(self, state: torch.Tensor, total_curl: torch.Tensor, re: float) -> torch.Tensor:
        curl_force_hat = torch.fft.rfft2(total_curl, dim=(-2, -1))
        lin = -(1.0 / re) * self.k2
        denom = 1.0 - 0.5 * self.dt * lin
        numer = 1.0 + 0.5 * self.dt * lin

        w = state
        for _ in range(self.substeps):
            w_hat = torch.fft.rfft2(w, dim=(-2, -1))
            k1 = self._advection_and_force_hat(w, curl_force_hat)
            w_pred = torch.fft.irfft2(
                (numer * w_hat + self.dt * k1) / denom, s=(self.resolution, self.resolution), dim=(-2, -1)
            )
            k2 = self._advection_and_force_hat(w_pred, curl_force_hat)
            w_next_hat = (numer * w_hat + 0.5 * self.dt * (k1 + k2)) / denom
            w = torch.fft.irfft2(w_next_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        return w

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = forcing_params
        re = self.reynolds if param_override is None else float(param_override)
        ctrl_curl = torch.einsum("ba,ahw->bhw", action.clamp(-1.5, 1.5), self.ctrl_curls)
        total_curl = (self.base_curl + ctrl_curl).unsqueeze(1)
        return self._integrate(state, total_curl, re)

    def compute_functionals(self, state: torch.Tensor) -> torch.Tensor:
        w_hat = torch.fft.rfft2(state, dim=(-2, -1))
        psi_hat = w_hat * self.inv_k2
        u = torch.fft.irfft2(1j * self.ky * psi_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        v = torch.fft.irfft2(-1j * self.kx * psi_hat, s=(self.resolution, self.resolution), dim=(-2, -1))
        kinetic_energy = 0.5 * (u.square() + v.square()).mean(dim=(-3, -2, -1))
        enstrophy = 0.5 * state.square().mean(dim=(-3, -2, -1))
        dissipation = (1.0 / self.reynolds) * state.square().mean(dim=(-3, -2, -1))
        return torch.stack([enstrophy, kinetic_energy, dissipation], dim=-1)


class ControlledNS2DPhaseForced(ControlledNS2DVorticity):
    """Feedback-mandatory 2D Navier-Stokes with random per-episode forcing phase/amplitude.

    Uses 4 quadrature actuators [-kf*cos(kf*y), -kf*sin(kf*y), -kf*cos(kf*x), -kf*sin(kf*x)]
    so no constant open-loop action can stabilize randomized phase forcing (phi_y, phi_x ~ U[0, 2pi)).
    """

    def __init__(
        self,
        resolution: int = 64,
        reynolds: float = 100.0,
        dt: float = 0.01,
        substeps: int = 5,
        kf: int = 4,
        action_dim: int = 4,
    ) -> None:
        super().__init__(
            resolution=resolution, reynolds=reynolds, dt=dt, substeps=substeps, kf=kf, action_dim=action_dim
        )
        self.name = "ns2d_phase"
        kf_f = float(kf)
        c_y = (-kf_f * torch.cos(kf_f * self.y_grid)).squeeze(0).expand(resolution, resolution)
        s_y = (-kf_f * torch.sin(kf_f * self.y_grid)).squeeze(0).expand(resolution, resolution)
        c_x = (-kf_f * torch.cos(kf_f * self.x_grid)).squeeze(0).expand(resolution, resolution)
        s_x = (-kf_f * torch.sin(kf_f * self.x_grid)).squeeze(0).expand(resolution, resolution)
        quad_curls = torch.stack([c_y, s_y, c_x, s_x], dim=0)[:action_dim]
        self.ctrl_curls[: quad_curls.shape[0]].copy_(quad_curls)

    @staticmethod
    def sample_forcing_params(batch_size: int, device: torch.device) -> torch.Tensor:
        phi_y = torch.rand(batch_size, device=device) * (2.0 * math.pi)
        phi_x = torch.rand(batch_size, device=device) * (2.0 * math.pi)
        amp = torch.rand(batch_size, device=device) * 0.5 + 0.8
        return torch.stack([phi_y, phi_x, amp], dim=-1)  # [B, 3]

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        param_override: float | None = None,
        forcing_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        re = self.reynolds if param_override is None else float(param_override)
        b = state.shape[0]
        if forcing_params is None:
            base_curl = state.new_zeros((b, self.resolution, self.resolution))
        else:
            fp = forcing_params.to(device=state.device, dtype=state.dtype)
            if fp.ndim == 3:
                fp = fp[:, 0]
            phi_y = fp[:, 0].view(b, 1, 1)
            phi_x = fp[:, 1].view(b, 1, 1)
            amp = fp[:, 2].view(b, 1, 1)
            kf_f = float(self.kf)
            base_curl = -amp * kf_f * (
                torch.cos(kf_f * self.y_grid + phi_y) + 0.5 * torch.cos(kf_f * self.x_grid + phi_x)
            )
        ctrl_curl = torch.einsum("ba,ahw->bhw", action.clamp(-1.5, 1.5), self.ctrl_curls)
        total_curl = (base_curl + ctrl_curl).unsqueeze(1)
        return self._integrate(state, total_curl, re)


class ControlledNS2DPhaseJets(ControlledNS2DPhaseForced):
    """Multi-scale 2D Navier-Stokes with random phase forcing and 8 localized Gaussian vortex jets.

    Unlike global cos/sin actuators in ns2d_phase, the 8 localized zero-mean jets inject energy
    across ALL 4 dyadic spatial frequency bands while still requiring online phase estimation
    because (phi_y, phi_x, amp) randomize each episode.
    """

    def __init__(
        self,
        resolution: int = 64,
        reynolds: float = 100.0,
        dt: float = 0.01,
        substeps: int = 5,
        kf: int = 4,
        action_dim: int = 8,
    ) -> None:
        super().__init__(
            resolution=resolution, reynolds=reynolds, dt=dt, substeps=substeps, kf=kf, action_dim=action_dim
        )
        self.name = "ns2d_jets"
        centers = [
            (0.000 * math.pi, 0.250 * math.pi),
            (0.375 * math.pi, 1.000 * math.pi),
            (0.500 * math.pi, 1.750 * math.pi),
            (0.875 * math.pi, 0.500 * math.pi),
            (1.000 * math.pi, 1.250 * math.pi),
            (1.375 * math.pi, 0.000 * math.pi),
            (1.500 * math.pi, 0.750 * math.pi),
            (1.875 * math.pi, 1.500 * math.pi),
        ]
        sigma_env = 1.20
        target_rms = 1.6 * float(kf) / math.sqrt(2.0)
        yg = self.y_grid.squeeze(0)
        xg = self.x_grid.squeeze(0)
        jets = []
        for idx, (cy, cx) in enumerate(centers[:action_dim]):
            dy = torch.remainder(yg - cy + math.pi, 2.0 * math.pi) - math.pi
            dx = torch.remainder(xg - cx + math.pi, 2.0 * math.pi) - math.pi
            r2 = dy.square() + dx.square()
            env_g = torch.exp(-0.5 * r2 / (sigma_env * sigma_env))
            sharp_g = torch.exp(-0.5 * r2 / (0.20 * 0.20))
            carrier = torch.cos(float(kf) * dy) if idx % 2 == 0 else torch.cos(float(kf) * dx)
            g = env_g * (0.45 + carrier) + 0.40 * sharp_g
            g = g - g.mean()
            g = g / g.square().mean().sqrt().clamp(min=1e-6) * target_rms
            jets.append(g)
        self.ctrl_curls[: len(jets)].copy_(torch.stack(jets, dim=0))


class ControlledNS2DPhaseJetsSwitch(ControlledNS2DPhaseJets):
    """Non-stationary 2D multi-scale vortex jets with unknown mid-episode forcing switches or drift."""

    def __init__(
        self,
        resolution: int = 64,
        reynolds: float = 100.0,
        dt: float = 0.01,
        substeps: int = 5,
        kf: int = 4,
        action_dim: int = 8,
    ) -> None:
        super().__init__(
            resolution=resolution, reynolds=reynolds, dt=dt, substeps=substeps, kf=kf, action_dim=action_dim
        )
        self.name = "ns2d_jets_switch"

    @staticmethod
    def sample_forcing_schedule(
        batch_size: int,
        horizon: int,
        device: torch.device,
        mode: str = "jump",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fp0 = ControlledNS2DPhaseJets.sample_forcing_params(batch_size, device)
        phi_y0 = fp0[:, 0:1]
        phi_x0 = fp0[:, 1:2]
        amp0 = fp0[:, 2:3]
        t_grid = torch.arange(horizon, device=device, dtype=fp0.dtype).unsqueeze(0)

        if mode == "drift":
            phi_y = torch.remainder(phi_y0 + 0.25 * t_grid, 2.0 * math.pi)
            phi_x = torch.remainder(phi_x0 - 0.20 * t_grid, 2.0 * math.pi)
            amp = amp0.expand(batch_size, horizon)
            fp_seq = torch.stack([phi_y, phi_x, amp], dim=-1)
            return fp_seq, torch.zeros(batch_size, dtype=torch.long, device=device)

        if mode == "fast_drift":
            phi_y = torch.remainder(phi_y0 + 0.45 * t_grid + 0.40 * torch.sin(0.25 * t_grid), 2.0 * math.pi)
            phi_x = torch.remainder(phi_x0 - 0.35 * t_grid + 0.30 * torch.cos(0.20 * t_grid), 2.0 * math.pi)
            amp = amp0 * (1.0 + 0.15 * torch.sin(0.18 * t_grid))
            fp_seq = torch.stack([phi_y, phi_x, amp], dim=-1)
            return fp_seq, torch.zeros(batch_size, dtype=torch.long, device=device)

        if mode == "multi_jump":
            phi_y = phi_y0.expand(batch_size, horizon).clone()
            phi_x = phi_x0.expand(batch_size, horizon).clone()
            amp = amp0.expand(batch_size, horizon).clone()
            first_sw = torch.full((batch_size,), max(1, horizon), dtype=torch.long, device=device)
            t_cur = torch.randint(7, 13, (batch_size, 1), device=device)
            first_sw = t_cur.squeeze(1).clamp(max=max(0, horizon - 1))
            max_segments = max(2, horizon // 6 + 2)
            for _ in range(max_segments):
                if not bool((t_cur < horizon).any()):
                    break
                sgn_y = torch.randint(0, 2, (batch_size, 1), device=device, dtype=fp0.dtype) * 2.0 - 1.0
                sgn_x = torch.randint(0, 2, (batch_size, 1), device=device, dtype=fp0.dtype) * 2.0 - 1.0
                dphi_y = sgn_y * (0.6 + 0.8 * torch.rand(batch_size, 1, device=device, dtype=fp0.dtype)) * math.pi
                dphi_x = sgn_x * (0.6 + 0.8 * torch.rand(batch_size, 1, device=device, dtype=fp0.dtype)) * math.pi
                amp_new = torch.rand(batch_size, 1, device=device, dtype=fp0.dtype) * 0.5 + 0.8
                active = t_grid >= t_cur
                phi_y = torch.where(active, torch.remainder(phi_y + dphi_y, 2.0 * math.pi), phi_y)
                phi_x = torch.where(active, torch.remainder(phi_x + dphi_x, 2.0 * math.pi), phi_x)
                amp = torch.where(active, amp_new.expand_as(amp), amp)
                t_cur = t_cur + torch.randint(9, 15, (batch_size, 1), device=device)
            fp_seq = torch.stack([phi_y, phi_x, amp], dim=-1)
            return fp_seq, first_sw

        if mode != "jump":
            raise ValueError(f"Unknown forcing schedule mode={mode!r}")

        low = min(6, max(1, horizon // 3))
        high_excl = min(13, max(low + 1, horizon - 1))
        t_switch = torch.randint(low, high_excl, (batch_size,), device=device)
        sgn_y = torch.randint(0, 2, (batch_size, 1), device=device, dtype=fp0.dtype) * 2.0 - 1.0
        sgn_x = torch.randint(0, 2, (batch_size, 1), device=device, dtype=fp0.dtype) * 2.0 - 1.0
        dphi_y = sgn_y * (0.6 + 0.8 * torch.rand(batch_size, 1, device=device, dtype=fp0.dtype)) * math.pi
        dphi_x = sgn_x * (0.6 + 0.8 * torch.rand(batch_size, 1, device=device, dtype=fp0.dtype)) * math.pi
        amp1 = torch.rand(batch_size, 1, device=device, dtype=fp0.dtype) * 0.5 + 0.8

        after = (t_grid >= t_switch.unsqueeze(1)).to(fp0.dtype)
        phi_y = torch.remainder(phi_y0 + after * dphi_y, 2.0 * math.pi)
        phi_x = torch.remainder(phi_x0 + after * dphi_x, 2.0 * math.pi)
        amp = (1.0 - after) * amp0 + after * amp1
        fp_seq = torch.stack([phi_y, phi_x, amp], dim=-1)
        return fp_seq, t_switch


class ControlledNS2DTurbJetsSwitch(ControlledNS2DPhaseJetsSwitch):
    """High-Re (Re=1000, w_scale=2.0, dt=0.0025, substeps=40) turbulent vortex jets with switches/drift."""

    def __init__(
        self,
        resolution: int = 64,
        reynolds: float = 1000.0,
        dt: float = 0.0025,
        substeps: int = 40,
        kf: int = 4,
        action_dim: int = 8,
    ) -> None:
        super().__init__(
            resolution=resolution, reynolds=reynolds, dt=dt, substeps=substeps, kf=kf, action_dim=action_dim
        )
        self.name = "ns2d_turb_switch"

    def sample_initial_state(
        self, batch_size: int, device: torch.device, param_scale: float = 2.0
    ) -> torch.Tensor:
        return super().sample_initial_state(batch_size, device, param_scale=param_scale)


def build_env(env_name: str, **kwargs) -> BaseSpectralPDEEnv:
    key = env_name.lower()
    if key == "burgers1d":
        return ControlledBurgers1D(**kwargs)
    if key == "ks1d":
        return ControlledKuramotoSivashinsky1D(**kwargs)
    if key == "ks1d_burnin":
        env = ControlledKuramotoSivashinsky1D(**kwargs)
        env.name = "ks1d_burnin"
        return env
    if key in {"ns2d_turb", "ns2d"}:
        return ControlledNS2DVorticity(**kwargs)
    if key == "ns2d_phase":
        return ControlledNS2DPhaseForced(**kwargs)
    if key == "ns2d_jets":
        return ControlledNS2DPhaseJets(**kwargs)
    if key == "ns2d_jets_switch":
        return ControlledNS2DPhaseJetsSwitch(**kwargs)
    if key == "ns2d_turb_switch":
        return ControlledNS2DTurbJetsSwitch(**kwargs)
    raise ValueError(f"Unknown internal spectral env: {env_name}")
