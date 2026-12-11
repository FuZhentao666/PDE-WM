"""Adapters for external benchmarks: PDEBench (HDF5), FluidGym, ControlGym, PDEControlGym."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def create_sparse_sensor_mask(
    shape: Tuple[int, ...],
    keep_ratio: float = 0.1,
    seed: int = 42,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Create a static or episode-level binary sensor mask over spatial coordinates."""
    rng = np.random.default_rng(seed)
    mask_np = (rng.random(shape) < keep_ratio).astype(np.float32)
    if mask_np.sum() == 0:
        mask_np.flat[0] = 1.0
    t = torch.from_numpy(mask_np)
    return t.to(device) if device is not None else t


def download_pdebench_subset_hf_mirror(
    repo_id: str,
    filename: str,
    local_dir: str | Path = "data/pdebench",
) -> Path:
    """Download a lightweight PDEBench HDF5 file via direct HF-Mirror (no local proxy)."""
    # Enforce direct routing to hf-mirror.com as benchmarked on pro5000
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(var, None)
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,hf-mirror.com,.hf-mirror.com"

    from huggingface_hub import hf_hub_download

    Path(local_dir).mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    return Path(downloaded)


def load_pdebench_2d_trajectories(
    h5_path: str | Path,
    max_trajectories: int = 128,
    max_steps: int = 101,
    downsample: int = 2,
) -> torch.Tensor:
    """Load PDEBench 2D HDF5 data into tensor [N, T, C, H, W].

    Supports common PDEBench layouts:
    - 'tensor': [N, T, H, W, C] or [N, T, H, W]
    - numbered groups '0000', '0001', ... containing 'data' [T, H, W, C]
    """
    import h5py

    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"PDEBench HDF5 not found: {path}")

    trajs = []
    with h5py.File(path, "r") as f:
        if "tensor" in f:
            arr = np.asarray(f["tensor"][:max_trajectories, :max_steps])
            if arr.ndim == 4:
                arr = arr[..., None]
            # [N, T, H, W, C] -> [N, T, C, H, W]
            arr = np.transpose(arr, (0, 1, 4, 2, 3))
            if downsample > 1:
                arr = arr[..., ::downsample, ::downsample]
            return torch.from_numpy(arr.astype(np.float32))

        keys = sorted(k for k in f.keys() if k.isdigit())[:max_trajectories]
        for k in keys:
            d = np.asarray(f[k]["data"][:max_steps])
            if d.ndim == 3:
                d = d[..., None]
            d = np.transpose(d, (0, 3, 1, 2))
            if downsample > 1:
                d = d[..., ::downsample, ::downsample]
            trajs.append(d.astype(np.float32))
    if not trajs:
        raise ValueError(f"Unrecognized HDF5 schema in {path}; top keys={list(h5py.File(path, 'r').keys())}")
    return torch.from_numpy(np.stack(trajs, axis=0))


def check_external_suites() -> Dict[str, bool]:
    """Report which optional external Gym/PDE benchmark packages are importable."""
    status: Dict[str, bool] = {}
    for pkg in ("fluidgym", "controlgym", "pde_control_gym", "h5py"):
        try:
            __import__(pkg)
            status[pkg] = True
        except ImportError:
            status[pkg] = False
    return status


def make_external_gym_env(suite: str, env_id: str, **kwargs):
    """Instantiate an external Gymnasium environment if installed."""
    if suite == "fluidgym":
        import fluidgym

        return fluidgym.make(env_id, **kwargs)
    if suite == "controlgym":
        import controlgym

        return controlgym.make(env_id, **kwargs)
    if suite == "pde_control_gym":
        import gymnasium as gym
        import pde_control_gym  # noqa: F401

        return gym.make(env_id, **kwargs)
    raise ValueError(f"Unsupported external suite: {suite}")
