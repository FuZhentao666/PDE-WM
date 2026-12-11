"""Losses for ActPDE-JEPA: Band-Wise SIGReg, Rademacher action-sensitivity alignment, and IDM."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def epps_pulley_sigreg(
    z: torch.Tensor,
    num_projections: int = 128,
    num_quad_points: int = 17,
    t_max: float = 4.0,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (LeWM / LeJEPA, Epps-Pulley test).

    Projects embeddings z [N, D] onto random 1D unit directions and matches the
    empirical characteristic function to N(0, 1) under Gaussian quadrature weighting.
    """
    if z.ndim != 2:
        z = z.reshape(-1, z.shape[-1])
    n, d = z.shape
    if n < 2:
        return z.new_zeros(())

    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        z32 = z.float()
        proj = torch.randn(d, num_projections, device=z32.device, dtype=torch.float32)
        proj = F.normalize(proj, dim=0)
        s = z32 @ proj  # [N, P]

        t = torch.linspace(-t_max, t_max, num_quad_points, device=z32.device, dtype=torch.float32)
        dt = (2.0 * t_max) / max(1, num_quad_points - 1)
        # s_t: [N, P, T]
        angles = s.unsqueeze(-1) * t.view(1, 1, -1)
        ecf_real = torch.cos(angles).mean(dim=0)  # [P, T]
        ecf_imag = torch.sin(angles).mean(dim=0)  # [P, T]
        target_cf = torch.exp(-0.5 * t.square()).view(1, -1)  # [1, T]
        weight = target_cf  # Gaussian weight function exp(-t^2 / 2)

        diff_sq = (ecf_real - target_cf).square() + ecf_imag.square()
        # Batch-size-invariant Epps-Pulley test + bounded-gradient Gaussian moment anchor
        ep = (diff_sq * weight).sum(dim=-1).mean() * dt
        z_mean = z32.mean(dim=0)
        z_std = torch.sqrt(z32.var(dim=0, unbiased=False) + 1e-6)
        moment_anchor = 0.1 * (
            F.smooth_l1_loss(z_mean, torch.zeros_like(z_mean))
            + F.smooth_l1_loss(z_std, torch.ones_like(z_std))
        )
        return ep + moment_anchor


def band_wise_sigreg(
    band_latents: torch.Tensor,
    band_log_stds: torch.Tensor,
    physical_band_energies: torch.Tensor | None = None,
    num_projections: int = 96,
    envelope_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Band-Wise Spectral SIGReg for multi-scale PDE representations.

    Applies isotropic Gaussian regularization *within* active frequency bands
    while preserving cross-band spectral energy hierarchy E_band(m) so Sobolev
    operator conditioning does not blow up at high wavenumbers.

    Args:
        band_latents: [N, M, D_b]
        band_log_stds: [M] learnable per-band log standard deviations
        physical_band_energies: optional [N, M] physical energy per dyadic band
    Returns:
        total_reg, spec_envelope_loss
    """
    with torch.amp.autocast(device_type=band_latents.device.type, enabled=False):
        z_bands32 = band_latents.float()
        log_stds32 = band_log_stds.float()
        n, m, _ = z_bands32.shape
        stds = torch.exp(log_stds32.clamp(-2.0, 0.5)).view(1, m, 1)
        z_norm = z_bands32 / stds

        band_losses = []
        for band_idx in range(m):
            band_losses.append(epps_pulley_sigreg(z_norm[:, band_idx, :], num_projections=num_projections))
        band_loss_stack = torch.stack(band_losses)

        if physical_band_energies is not None:
            phys32 = physical_band_energies.float()
            phys_mean = phys32.mean(dim=0) + 1e-8  # [M]
            phys_rel = phys_mean / phys_mean.sum().clamp(min=1e-8)
            active = (phys_rel > 1e-4).float()
            if active.sum() > 0:
                weights = active / active.sum().clamp(min=1.0)
            else:
                weights = torch.full_like(phys_rel, 1.0 / max(1, m))
            intra_band_reg = (band_loss_stack * weights).sum()

            pred_var = z_bands32.var(dim=0, unbiased=False).mean(dim=-1) + 1e-8  # [M]
            pred_rel = pred_var / pred_var.sum().clamp(min=1e-8)
            envelope_loss = F.kl_div(pred_rel.log(), phys_rel, reduction="batchmean")
            inactive_shrink = ((1.0 - active) * z_bands32.square().mean(dim=(0, 2))).sum()
            return intra_band_reg + 0.5 * inactive_shrink + envelope_weight * envelope_loss, envelope_loss
        else:
            intra_band_reg = band_loss_stack.mean()
            envelope_loss = z_bands32.new_zeros(())
            return intra_band_reg + envelope_weight * envelope_loss, envelope_loss


def rademacher_tangent_sensitivity_loss(
    pred_tangent: torch.Tensor,
    target_tangent: torch.Tensor,
    scale_weight: float = 0.5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align predicted latent directional action derivative with ground-truth encoded tangent.

    Returns:
        loss: directional cosine misalignment + smooth L1 magnitude matching
        mean_cos: mean cosine similarity for monitoring (target -> 1.0)
    """
    with torch.amp.autocast(device_type=pred_tangent.device.type, enabled=False):
        pred_flat = pred_tangent.float().reshape(pred_tangent.shape[0], -1)
        tgt_flat = target_tangent.float().reshape(target_tangent.shape[0], -1)

        pred_norm = pred_flat.norm(dim=-1, keepdim=True)
        tgt_norm = tgt_flat.norm(dim=-1, keepdim=True)
        valid = (tgt_norm.squeeze(-1) > eps).float()
        valid_denom = valid.sum().clamp(min=1.0)

        cos_sim = (pred_flat * tgt_flat).sum(dim=-1) / (pred_norm.squeeze(-1) * tgt_norm.squeeze(-1) + eps)
        dir_loss = ((1.0 - cos_sim) * valid).sum() / valid_denom

        elem_l1 = F.smooth_l1_loss(pred_flat, tgt_flat, reduction="none").mean(dim=-1)
        mag_loss = (elem_l1 * valid).sum() / valid_denom

        mean_cos = (cos_sim * valid).sum() / valid_denom
        return dir_loss + scale_weight * mag_loss, mean_cos
