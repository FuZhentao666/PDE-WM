"""Action-Conditioned Fourier Neural Operator (FNO-MPC) baseline for 1D and 2D PDEs."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int) -> None:
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.weight_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))
        self.weight_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, n = x.shape
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            x_ft = torch.fft.rfft(x32, dim=-1)
            m = min(self.modes, x_ft.shape[-1])
            out_ft = torch.zeros(b, self.weight_r.shape[1], x_ft.shape[-1], device=x.device, dtype=x_ft.dtype)
            w = torch.complex(self.weight_r[:, :, :m].float(), self.weight_i[:, :, :m].float()).to(x_ft.dtype)
            out_ft[:, :, :m] = torch.einsum("bim,iom->bom", x_ft[:, :, :m], w)
            out = torch.fft.irfft(out_ft, n=n, dim=-1)
        return out.to(orig_dtype)


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes_x: int, modes_y: int) -> None:
        super().__init__()
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / (in_ch * out_ch)
        self.w1_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_x, modes_y))
        self.w1_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_x, modes_y))
        self.w2_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_x, modes_y))
        self.w2_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_x, modes_y))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            x_ft = torch.fft.rfft2(x32, dim=(-2, -1))
            mx = min(self.modes_x, h // 2)
            my = min(self.modes_y, w // 2 + 1)
            out_ft = torch.zeros(b, self.w1_r.shape[1], h, w // 2 + 1, device=x.device, dtype=x_ft.dtype)

            w1 = torch.complex(self.w1_r[:, :, :mx, :my].float(), self.w1_i[:, :, :mx, :my].float()).to(x_ft.dtype)
            w2 = torch.complex(self.w2_r[:, :, :mx, :my].float(), self.w2_i[:, :, :mx, :my].float()).to(x_ft.dtype)
            out_ft[:, :, :mx, :my] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :mx, :my], w1)
            out_ft[:, :, -mx:, :my] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -mx:, :my], w2)
            out = torch.fft.irfft2(out_ft, s=(h, w), dim=(-2, -1))
        return out.to(orig_dtype)


class ActionFNO(nn.Module):
    """Residual Action-Conditioned FNO surrogate (1D or 2D) for Neural Operator vs WM contrast."""

    def __init__(
        self,
        spatial_dim: int,
        action_dim: int,
        in_channels: int = 1,
        width: int = 32,
        modes: int = 16,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.action_dim = action_dim
        coord_dim = 2 if spatial_dim == 1 else 4
        in_dim = in_channels + action_dim + coord_dim

        if spatial_dim == 1:
            self.lift = nn.Conv1d(in_dim, width, kernel_size=1)
            self.spec_layers = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
            self.skip_layers = nn.ModuleList([nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)])
            self.proj = nn.Sequential(nn.Conv1d(width, width, kernel_size=1), nn.GELU(), nn.Conv1d(width, in_channels, 1))
        else:
            self.lift = nn.Conv2d(in_dim, width, kernel_size=1)
            self.spec_layers = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
            self.skip_layers = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
            self.proj = nn.Sequential(nn.Conv2d(width, width, kernel_size=1), nn.GELU(), nn.Conv2d(width, in_channels, 1))

    def step_field(self, u: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if self.spatial_dim == 1:
            n = u.shape[-1]
            a_broad = action.unsqueeze(-1).expand(-1, -1, n)
            theta = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=u.device, dtype=u.dtype)[:-1]
            coords = torch.stack([torch.sin(theta), torch.cos(theta)], dim=0).unsqueeze(0).expand(u.shape[0], -1, -1)
        else:
            h_dim, w_dim = u.shape[-2], u.shape[-1]
            a_broad = action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h_dim, w_dim)
            ty = torch.linspace(0.0, 2.0 * math.pi, h_dim + 1, device=u.device, dtype=u.dtype)[:-1].view(h_dim, 1).expand(h_dim, w_dim)
            tx = torch.linspace(0.0, 2.0 * math.pi, w_dim + 1, device=u.device, dtype=u.dtype)[:-1].view(1, w_dim).expand(h_dim, w_dim)
            coords = (
                torch.stack([torch.sin(ty), torch.cos(ty), torch.sin(tx), torch.cos(tx)], dim=0)
                .unsqueeze(0)
                .expand(u.shape[0], -1, -1, -1)
            )
        h = self.lift(torch.cat([u, a_broad, coords], dim=1))
        for spec, skip in zip(self.spec_layers, self.skip_layers):
            h = F.gelu(spec(h) + skip(h))
        return u + self.proj(h)

    def rollout_field(self, u0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        us = []
        u = u0
        for k in range(actions.shape[1]):
            u = self.step_field(u, actions[:, k])
            us.append(u)
        return torch.stack(us, dim=1)

    def compute_training_loss(self, u_seq: torch.Tensor, a_seq: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, t_p1 = u_seq.shape[0], u_seq.shape[1]
        step1 = self.step_field(
            u_seq[:, :-1].reshape(b * (t_p1 - 1), *u_seq.shape[2:]),
            a_seq.reshape(b * (t_p1 - 1), -1),
        ).view_as(u_seq[:, 1:])
        pred = self.rollout_field(u_seq[:, 0], a_seq)
        loss = 0.5 * F.mse_loss(step1, u_seq[:, 1:]) + 0.5 * F.mse_loss(pred, u_seq[:, 1:])
        return loss, {"loss": float(loss.item())}
