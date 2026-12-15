"""Route A: ActPDE-JEPA (Spectral Band-Stratified Action-Conditioned JEPA World Model).

Also provides unified ablation modes for fair same-parameter comparison against:
- `act_jepa`: Band-Wise SIGReg + Control-Affine Semigroup + Rademacher Sensitivity + IDM
- `lewm_pde`: Single isotropic Gaussian band (num_bands=1, no sensitivity, no IDM)
- `pdejepa_act`: Multi-band/geometry-projected JEPA with action conditioning but no sensitivity alignment
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pde_wm.losses.jepa_losses import band_wise_sigreg, rademacher_tangent_sensitivity_loss


def _dyadic_band_masks_1d(n: int, num_bands: int, device: torch.device) -> torch.Tensor:
    k = torch.fft.rfftfreq(n, d=1.0 / n, device=device)
    k_max = max(1.0, float(k.max().item()))
    if num_bands == 1:
        return torch.ones(1, k.shape[0], device=device)
    edges = [0.0] + [k_max * (2.0 ** (i - num_bands)) for i in range(1, num_bands)] + [k_max + 1.0]
    masks = []
    for m in range(num_bands):
        lo, hi = edges[m], edges[m + 1]
        if m == 0:
            mask = (k >= lo) & (k <= hi)
        else:
            mask = (k > lo) & (k <= hi)
        masks.append(mask.float())
    return torch.stack(masks, dim=0)  # [M, K]


def _dyadic_band_masks_2d(h: int, w: int, num_bands: int, device: torch.device) -> torch.Tensor:
    ky = torch.fft.fftfreq(h, d=1.0 / h, device=device).view(h, 1)
    kx = torch.fft.rfftfreq(w, d=1.0 / w, device=device).view(1, w // 2 + 1)
    kr = torch.sqrt(kx.square() + ky.square())
    k_max = max(1.0, float(min(h // 2, w // 2)))
    if num_bands == 1:
        return torch.ones(1, h, w // 2 + 1, device=device)
    edges = [0.0] + [2.0 ** i for i in range(1, num_bands)] + [k_max * 2.0 + 1.0]
    masks = []
    for m in range(num_bands):
        lo, hi = edges[m], edges[m + 1]
        if m == 0:
            mask = (kr >= lo) & (kr <= hi)
        else:
            mask = (kr > lo) & (kr <= hi)
        masks.append(mask.float())
    return torch.stack(masks, dim=0)  # [M, H, W//2+1]


class SpectralBandEncoder(nn.Module):
    """Encodes 1D [B, C, N] or 2D [B, C, H, W] PDE fields into M spectral band latents [B, M, D_b]."""

    def __init__(
        self,
        spatial_dim: int,
        in_channels: int = 1,
        num_bands: int = 4,
        band_dim: int = 32,
        hidden_dim: int = 64,
        use_geometry_proj: bool = False,
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.in_channels = in_channels
        self.num_bands = num_bands
        self.band_dim = band_dim
        self.total_dim = num_bands * band_dim

        conv_cls = nn.Conv1d if spatial_dim == 1 else nn.Conv2d
        pool_cls = nn.AdaptiveAvgPool1d if spatial_dim == 1 else nn.AdaptiveAvgPool2d
        pool_out = 8 if spatial_dim == 1 else (8, 8)
        flat_size = 64 * (8 if spatial_dim == 1 else 64)
        enc_in_ch = 2 * in_channels if num_bands > 1 else in_channels

        self.band_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    conv_cls(enc_in_ch, 32, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
                    nn.GELU(),
                    conv_cls(32, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
                    nn.GELU(),
                    conv_cls(64, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
                    nn.GELU(),
                    pool_cls(pool_out),
                    nn.Flatten(),
                    nn.Linear(flat_size, band_dim),
                )
                for _ in range(num_bands)
            ]
        )

        self.use_geometry_proj = use_geometry_proj
        if use_geometry_proj:
            self.geom_proj = nn.Sequential(
                nn.Linear(self.total_dim, self.total_dim),
                nn.LayerNorm(self.total_dim),
                nn.GELU(),
                nn.Linear(self.total_dim, self.total_dim),
            )

        # Learnable log std initialized with physical 1/k^alpha decay prior
        init_log_stds = torch.tensor([-0.35 * m for m in range(num_bands)], dtype=torch.float32)
        self.band_log_stds = nn.Parameter(init_log_stds)

    def decompose_bands(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Decompose physical field into M spatial sub-band fields and band energy tensor [B, M]."""
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            if self.spatial_dim == 1:
                n = x32.shape[-1]
                spec = torch.fft.rfft(x32, dim=-1)
                masks = _dyadic_band_masks_1d(n, self.num_bands, x32.device)  # [M, K]
                band_fields = []
                energies = []
                for m in range(self.num_bands):
                    sub_spec = spec * masks[m].view(1, 1, -1)
                    sub_field = torch.fft.irfft(sub_spec, n=n, dim=-1)
                    band_fields.append(sub_field.to(orig_dtype))
                    energies.append(sub_field.square().mean(dim=(-2, -1)))
                return band_fields, torch.stack(energies, dim=-1)

            h, w = x32.shape[-2], x32.shape[-1]
            spec = torch.fft.rfft2(x32, dim=(-2, -1))
            masks = _dyadic_band_masks_2d(h, w, self.num_bands, x32.device)  # [M, H, W//2+1]
            band_fields = []
            energies = []
            for m in range(self.num_bands):
                sub_spec = spec * masks[m].view(1, 1, h, w // 2 + 1)
                sub_field = torch.fft.irfft2(sub_spec, s=(h, w), dim=(-2, -1))
                band_fields.append(sub_field.to(orig_dtype))
                energies.append(sub_field.square().mean(dim=(-3, -2, -1)))
            return band_fields, torch.stack(energies, dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns:
            band_latents: [B, M, D_b]
            band_energies: [B, M]
        """
        band_fields, band_energies = self.decompose_bands(x)
        if self.num_bands > 1:
            encoded = []
            for enc, bf in zip(self.band_encoders, band_fields):
                rms = bf.square().mean(dim=tuple(range(1, bf.ndim)), keepdim=True).sqrt()
                bf_in = torch.cat([bf, bf / (rms + 1e-2)], dim=1)
                encoded.append(enc(bf_in))
        else:
            encoded = [enc(bf) for enc, bf in zip(self.band_encoders, band_fields)]
        z_raw = torch.stack(encoded, dim=1)  # [B, M, D_b]
        z_shape = F.layer_norm(z_raw, (self.band_dim,))
        amp = torch.sqrt(band_energies.clamp(min=0.0) + 1e-8).unsqueeze(-1)
        z_bands = torch.log1p(2.0 * amp) * z_shape
        if self.use_geometry_proj:
            total_amp = torch.sqrt(band_energies.sum(dim=-1, keepdim=True).clamp(min=0.0) + 1e-8)
            z_flat = torch.log1p(2.0 * total_amp) * F.layer_norm(
                self.geom_proj(z_bands.reshape(x.shape[0], -1)), (self.total_dim,)
            )
            z_bands = z_flat.view(x.shape[0], self.num_bands, self.band_dim)
        return z_bands, band_energies


class ControlAffineSemigroupPredictor(nn.Module):
    """Control-affine semigroup latent transition: z_{t+1} = z_t + dt*(Phi(z_t) + B(z_t) a_t - damp*z_t)."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        self.drift_net = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.ctrl_net = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * action_dim),
        )
        self.log_damp = nn.Parameter(torch.tensor(-3.5))

        nn.init.normal_(self.drift_net[-1].weight, std=0.02)
        nn.init.zeros_(self.drift_net[-1].bias)
        nn.init.normal_(self.ctrl_net[-1].weight, std=0.02)
        nn.init.zeros_(self.ctrl_net[-1].bias)

    def forward_step(self, z: torch.Tensor, action: torch.Tensor, dt: float = 0.25) -> torch.Tensor:
        b = z.shape[0]
        drift = 3.0 * torch.tanh(self.drift_net(z) / 3.0)
        b_mat = 3.0 * torch.tanh(self.ctrl_net(z).view(b, self.latent_dim, self.action_dim) / 3.0)
        ctrl_effect = torch.bmm(b_mat, action.unsqueeze(-1)).squeeze(-1)
        damp = F.softplus(self.log_damp).clamp(min=0.02, max=0.2)
        return z + dt * (drift + ctrl_effect - damp * z)

    def action_jvp(self, z: torch.Tensor, v_dir: torch.Tensor, dt: float = 0.25) -> torch.Tensor:
        """Exact analytic directional action derivative d(z_{t+1})/da * v_dir = dt * B(z) v_dir."""
        b = z.shape[0]
        b_mat = 3.0 * torch.tanh(self.ctrl_net(z).view(b, self.latent_dim, self.action_dim) / 3.0)
        return dt * torch.bmm(b_mat, v_dir.unsqueeze(-1)).squeeze(-1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor, dt: float = 0.25) -> torch.Tensor:
        """Rollout H steps from z0 [B, D] under actions [B, H, A] -> [B, H, D]."""
        zs = []
        z = z0
        for h in range(actions.shape[1]):
            z = self.forward_step(z, actions[:, h], dt=dt)
            zs.append(z)
        return torch.stack(zs, dim=1)


class ActPDEJEPA(nn.Module):
    """Unified Route A World Model (with variant flags for LeWM-PDE and PDE-JEPA+Action)."""

    def __init__(
        self,
        spatial_dim: int,
        action_dim: int,
        observable_dim: int = 3,
        in_channels: int = 1,
        num_bands: int = 4,
        band_dim: int = 32,
        hidden_dim: int = 256,
        use_geometry_proj: bool = False,
        use_sens: bool = True,
        use_idm: bool = True,
        sens_mode: str = "tangent",
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.action_dim = action_dim
        self.num_bands = num_bands
        self.band_dim = band_dim
        self.latent_dim = num_bands * band_dim
        if not use_sens:
            sens_mode = "none"
        if sens_mode not in {"tangent", "endpoints_only", "none"}:
            raise ValueError(f"Unsupported sens_mode={sens_mode!r}")
        self.sens_mode = sens_mode
        self.use_sens = sens_mode != "none"
        self.use_idm = use_idm

        self.encoder = SpectralBandEncoder(
            spatial_dim=spatial_dim,
            in_channels=in_channels,
            num_bands=num_bands,
            band_dim=band_dim,
            hidden_dim=64,
            use_geometry_proj=use_geometry_proj,
        )
        self.predictor = ControlAffineSemigroupPredictor(
            latent_dim=self.latent_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        )
        self.idm_head = nn.Sequential(
            nn.Linear(2 * self.latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, action_dim),
        )
        # Task-agnostic physical observable readout head on quadratic features [z, z^2]
        self.readout_head = nn.Sequential(
            nn.Linear(2 * self.latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, observable_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode physical state -> (z_flat [B, D], z_bands [B, M, D_b], band_energies [B, M])."""
        z_bands, energies = self.encoder(x)
        return z_bands.reshape(x.shape[0], -1), z_bands, energies

    def predict_observables(self, z_flat: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z_flat, z_flat.square()], dim=-1)
        return self.readout_head(feat).square()

    def rollout_latent(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.predictor.rollout(z0, actions)

    def compute_training_loss(
        self,
        u_seq: torch.Tensor,
        a_seq: torch.Tensor,
        q_seq: torch.Tensor | None = None,
        pert_batch: Dict[str, torch.Tensor] | None = None,
        sigreg_weight: float = 0.25,
        sens_weight: float = 0.5,
        idm_weight: float = 0.2,
        readout_weight: float = 2.0,
        jvp_eta: float = 1e-3,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute joint JEPA + Band-SIGReg + O(2) Rademacher Sensitivity + IDM + Readout loss.

        Args:
            u_seq: [B, T, C, *spatial]
            a_seq: [B, T-1, action_dim]
            q_seq: optional [B, T, observable_dim]
            pert_batch: optional dict with keys 'u_t', 'a_t', 'v_dir', 'u_next_plus', 'u_next_minus', 'eps'
        """
        _ = jvp_eta  # preserved for signature compatibility; analytic action_jvp is used
        b, t = u_seq.shape[0], u_seq.shape[1]
        u_flat = u_seq.reshape(b * t, *u_seq.shape[2:])
        z_flat_all, z_bands_all, energies_all = self.encode(u_flat)
        z_seq = z_flat_all.view(b, t, self.latent_dim)

        # 1. Teacher-forced 1-step + multi-step recursive semigroup JEPA loss
        z_step1 = self.predictor.forward_step(
            z_seq[:, :-1].reshape(-1, self.latent_dim),
            a_seq.reshape(-1, self.action_dim),
        ).view(b, t - 1, self.latent_dim)
        z_pred_seq = self.predictor.rollout(z_seq[:, 0], a_seq)  # [B, T-1, D]
        pred_loss = 0.5 * F.mse_loss(z_step1, z_seq[:, 1:].detach()) + 0.5 * F.mse_loss(
            z_pred_seq, z_seq[:, 1:].detach()
        )

        # 2. Band-Wise Spectral SIGReg (or standard isotropic SIGReg when num_bands == 1)
        sigreg_loss, env_loss = band_wise_sigreg(
            band_latents=z_bands_all,
            band_log_stds=self.encoder.band_log_stds,
            physical_band_energies=energies_all if self.num_bands > 1 else None,
        )

        # 3. Inverse dynamics loss preventing local actuation collapse
        if self.use_idm:
            idm_in = torch.cat([z_seq[:, :-1], z_seq[:, 1:]], dim=-1).reshape(-1, 2 * self.latent_dim)
            a_pred = self.idm_head(idm_in)
            idm_loss = F.mse_loss(a_pred, a_seq.reshape(-1, self.action_dim))
        else:
            idm_loss = z_seq.new_zeros(())

        # 4. O(2) Rademacher Tangent Action-Sensitivity Alignment (fp32 analytic JVP + endpoints)
        if self.sens_mode != "none" and pert_batch is not None:
            with torch.amp.autocast(device_type=u_seq.device.type, enabled=False):
                a_base = pert_batch["a_t"].float()
                v_dir = pert_batch["v_dir"].float()
                eps_fd = float(pert_batch.get("eps", 0.05))

                with torch.no_grad():
                    z_p0, _, _ = self.encode(pert_batch["u_t"].float())
                    z_phys_plus, _, _ = self.encode(pert_batch["u_next_plus"].float())
                    z_phys_minus, _, _ = self.encode(pert_batch["u_next_minus"].float())

                ep_plus = self.predictor.forward_step(z_p0.float(), a_base + eps_fd * v_dir)
                ep_minus = self.predictor.forward_step(z_p0.float(), a_base - eps_fd * v_dir)
                ep_loss = 0.5 * (F.mse_loss(ep_plus, z_phys_plus) + F.mse_loss(ep_minus, z_phys_minus))

                if self.sens_mode == "tangent":
                    target_tangent = (z_phys_plus - z_phys_minus) / (2.0 * eps_fd)
                    pred_tangent = self.predictor.action_jvp(z_p0.float(), v_dir)
                    tan_loss, mean_cos = rademacher_tangent_sensitivity_loss(pred_tangent, target_tangent)
                    sens_loss = tan_loss + ep_loss
                else:
                    # endpoints_only ablation: same perturbation budget & endpoints, zero tangent/JVP term
                    sens_loss = ep_loss
                    mean_cos = z_seq.new_zeros(())
        else:
            sens_loss = z_seq.new_zeros(())
            mean_cos = z_seq.new_zeros(())

        # 5. Detached quadratic non-negative physical observable readout head (fp32)
        if q_seq is not None:
            with torch.amp.autocast(device_type=u_seq.device.type, enabled=False):
                q_tgt = q_seq.reshape(-1, q_seq.shape[-1]).float()
                z_det = z_flat_all.detach().float()
                s_pred = self.readout_head(torch.cat([z_det, z_det.square()], dim=-1))
                q_pred = s_pred.square()
                q_scale = q_tgt.mean(dim=0, keepdim=True).clamp(min=1e-2)
                readout_loss = F.mse_loss(s_pred, q_tgt.clamp(min=0.0).sqrt()) + 0.5 * F.mse_loss(
                    q_pred / q_scale, q_tgt / q_scale
                )
        else:
            readout_loss = z_seq.new_zeros(())

        total = (
            pred_loss
            + sigreg_weight * sigreg_loss
            + idm_weight * idm_loss
            + sens_weight * sens_loss
            + readout_weight * readout_loss
        )
        metrics = {
            "loss": float(total.item()),
            "pred": float(pred_loss.item()),
            "sigreg": float(sigreg_loss.item()),
            "env": float(env_loss.item()),
            "idm": float(idm_loss.item()),
            "sens": float(sens_loss.item()),
            "tangent_cos": float(mean_cos.item()),
            "readout": float(readout_loss.item()),
        }
        return total, metrics
