"""Runtime safety (shared-GPU VRAM capping), seeding, logging, and spectral diagnostics."""

from __future__ import annotations

import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def apply_cuda_memory_cap(device: torch.device | None = None) -> float | None:
    """Enforce PDE_WM_CUDA_MEM_FRACTION on shared GPU nodes to prevent OOMing peers."""
    if not torch.cuda.is_available():
        return None
    if device is not None and device.type != "cuda":
        return None

    raw = os.environ.get("PDE_WM_CUDA_MEM_FRACTION", "").strip()
    if not raw:
        return None
    frac = max(0.05, min(0.95, float(raw)))
    dev_idx = 0 if (device is None or device.index is None) else device.index
    torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
    return frac


def autocast_context(device: torch.device, precision: str = "bf16"):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    if precision == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def compute_energy_spectrum(field: torch.Tensor) -> torch.Tensor:
    """Compute 1D or radial 2D wavenumber energy spectrum E(k).

    Args:
        field: Tensor of shape [B, C, N] (1D) or [B, C, H, W] (2D).
    Returns:
        Spectrum tensor of shape [B, K] averaged across channels.
    """
    if field.ndim == 3:
        # [B, C, N] -> [B, C, N//2 + 1]
        spec = torch.fft.rfft(field, dim=-1)
        power = (spec.real.square() + spec.imag.square()) / (field.shape[-1] ** 2)
        return power.mean(dim=1)
    if field.ndim == 4:
        b, c, h, w = field.shape
        spec = torch.fft.rfft2(field, dim=(-2, -1))
        power = (spec.real.square() + spec.imag.square()) / float(h * w) ** 2
        ky = torch.fft.fftfreq(h, d=1.0 / h, device=field.device).view(h, 1)
        kx = torch.fft.rfftfreq(w, d=1.0 / w, device=field.device).view(1, w // 2 + 1)
        kr = torch.sqrt(kx.square() + ky.square()).round().long()
        k_max = min(h // 2, w // 2) + 1
        kr_clamped = kr.clamp(max=k_max - 1).reshape(-1)
        flat_power = power.mean(dim=1).reshape(b, -1)
        out = torch.zeros(b, k_max, device=field.device, dtype=field.dtype)
        out.scatter_add_(1, kr_clamped.unsqueeze(0).expand(b, -1), flat_power)
        return out
    raise ValueError(f"Unsupported field ndim={field.ndim}; expected 3 or 4.")


def spectral_log_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean absolute error in log energy spectrum log(E(k) + eps)."""
    e_pred = compute_energy_spectrum(pred)
    e_true = compute_energy_spectrum(target)
    return (torch.log(e_pred + eps) - torch.log(e_true + eps)).abs().mean()


class JSONLLogger:
    """Lightweight JSON-lines logger for training and evaluation metrics."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
