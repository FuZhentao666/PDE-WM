#!/usr/bin/env python3
"""Strictly Matched-Protocol PDEBench 1D Burgers Evaluation.

Implements two fair, matched-information protocols over PDEBench trajectories (t=0..40):
  1. protocol_openloop: ALL models observe ONLY initial condition u_0 with zero actions.
     - Fields models (FNO, Route B) report physical Rel-L2, spectral log error, blow-up rate.
     - Route A (decoder-free) reports latent Rel-L2 & blow-up rate against encoded true trajectory.
  2. protocol_matched_sparse_8: ALL models observe the EXACT SAME 8 sparse noisy probes at every t=0..40:
     - ph_* / rssm: online Kalman/filter assimilation on [y_0..y_t].
     - fno_mpc: sequential sensor nudging (0.5 * u_pred + 0.5 * interp(y_t)) + exact sensor site injection.
     - act_jepa / lewm_pde / pdejepa_act: sequential sensor nudging in interpolated grid + exact sensor site injection.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import statistics
import sys
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from pde_wm.models.fno_baseline import ActionFNO
from pde_wm.models.route_a_act_jepa import ActPDEJEPA
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything, spectral_log_error
from scripts.run_experiment import _reconstruct_grid_from_sparse, build_method


def _safe_float(val: float | torch.Tensor) -> float | None:
    v = float(val.item() if isinstance(val, torch.Tensor) else val)
    return v if math.isfinite(v) else None


def _safe_mean(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return float(statistics.mean(clean)) if clean else None


def _safe_std(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    return float(statistics.pstdev(clean)) if len(clean) == 1 else float(statistics.stdev(clean))


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by cached HTTP 206 Range blocks."""

    def __init__(self, url: str, block_size: int = 2 * 1024 * 1024, max_blocks: int = 64) -> None:
        super().__init__()
        self.url = url
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)
        self.pos = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.bytes_fetched = 0

        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "PDE-WM-HTTPRange/1.0"})
        with self._opener.open(req, timeout=25) as resp:
            cr = resp.headers.get("Content-Range")
            if not cr or "/" not in cr:
                raise RuntimeError(f"Server did not return Content-Range for {url}: status={resp.status}")
            self.size = int(cr.split("/")[-1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def _get_block(self, blk: int) -> bytes:
        if blk in self.cache:
            self.cache.move_to_end(blk)
            return self.cache[blk]
        b0 = blk * self.block_size
        b1 = min(self.size - 1, b0 + self.block_size - 1)
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "PDE-WM-HTTPRange/1.0"}
        )
        with self._opener.open(req, timeout=45) as resp:
            chunk = resp.read()
        self.bytes_fetched += len(chunk)
        self.cache[blk] = chunk
        if len(self.cache) > self.max_blocks:
            self.cache.popitem(last=False)
        return chunk

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        out = bytearray()
        cur = self.pos
        while cur < end:
            blk = cur // self.block_size
            data_blk = self._get_block(blk)
            off = cur % self.block_size
            take = min(end - cur, len(data_blk) - off)
            if take <= 0:
                break
            out.extend(data_blk[off : off + take])
            cur += take
        self.pos = cur
        return bytes(out)

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _extract_tensor_from_h5(
    hf,
    max_trajs: int,
    max_steps: int,
    target_dt: float,
    target_x: int = 128,
) -> Tuple[torch.Tensor, float, int, float]:
    import h5py

    if "tensor" in hf:
        ds = hf["tensor"]
    else:
        best_key = max(
            (k for k in hf.keys() if isinstance(hf[k], h5py.Dataset) and hf[k].ndim >= 3),
            key=lambda k: hf[k].size,
        )
        ds = hf[best_key]

    if "t-coordinate" in hf:
        t_coord = np.asarray(hf["t-coordinate"][:2], dtype=np.float64)
        dt_pb = float(t_coord[1] - t_coord[0]) if len(t_coord) >= 2 else float(target_dt)
    else:
        dt_pb = float(target_dt)

    time_stride = max(1, int(round(target_dt / max(dt_pb, 1e-8))))
    raw_t = min(int(ds.shape[1]), int(max_steps) * time_stride)
    raw = np.asarray(ds[:max_trajs, :raw_t], dtype=np.float32)
    raw_sub = raw[:, ::time_stride][:, :max_steps]

    t_tensor = torch.from_numpy(raw_sub)
    if t_tensor.ndim == 3:
        t_tensor = t_tensor.unsqueeze(2)
    elif t_tensor.ndim == 4 and t_tensor.shape[2] > 1:
        t_tensor = t_tensor[:, :, :1, :]
    n, t_len, c, x = t_tensor.shape
    if x != target_x:
        t_tensor = F.interpolate(
            t_tensor.reshape(n * t_len, c, x), size=target_x, mode="linear", align_corners=False
        ).reshape(n, t_len, c, target_x)

    return t_tensor, dt_pb, time_stride, dt_pb * float(time_stride)


def _load_or_stream_pdebench(
    repo_id: str,
    filename: str,
    cache_dir: Path,
    local_h5: Path | None,
    max_trajs: int,
    max_steps: int,
    target_dt: float,
    target_x: int = 128,
) -> Tuple[torch.Tensor, str]:
    import h5py

    cache_dir.mkdir(parents=True, exist_ok=True)
    if local_h5 is not None and local_h5.exists():
        with h5py.File(local_h5, "r") as hf:
            trajs, _, _, _ = _extract_tensor_from_h5(hf, max_trajs, max_steps, target_dt, target_x=target_x)
        return trajs, str(local_h5)

    exact_pt = cache_dir / f"{Path(filename).stem}_n{max_trajs}_dt{target_dt:g}.pt"
    cand_pts = [exact_pt] if exact_pt.exists() else []
    cand_pts.extend(sorted(p for p in cache_dir.glob("*Burgers*.pt") if p not in cand_pts))
    cand_pts.extend(sorted(p for p in cache_dir.glob("*.pt") if p not in cand_pts))
    for pt_path in cand_pts:
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "trajs" in payload and payload["trajs"].shape[0] >= max_trajs:
            trajs = payload["trajs"][:max_trajs, :max_steps]
            b, t_len, c, x = trajs.shape
            if x != target_x:
                trajs = F.interpolate(trajs.reshape(b * t_len, c, x), size=target_x, mode="linear", align_corners=False).reshape(b, t_len, c, target_x)
            return trajs, str(pt_path)

    for h5p in sorted(list(cache_dir.glob("*.hdf5")) + list(cache_dir.glob("*.h5"))):
        with h5py.File(h5p, "r") as hf:
            trajs, _, _, _ = _extract_tensor_from_h5(hf, max_trajs, max_steps, target_dt, target_x=target_x)
        return trajs, str(h5p)

    for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(_pk, None)
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    url = f"https://hf-mirror.com/datasets/{repo_id}/resolve/main/{filename}"
    print(f"[PDEBench] Streaming leading trajectories via HTTP Range from {url}...")
    range_fh = HTTPRangeFile(url)
    with h5py.File(range_fh, "r") as hf:
        trajs, dt_pb, stride, eff_dt = _extract_tensor_from_h5(hf, max_trajs, max_steps, target_dt, target_x=target_x)
    payload = {
        "trajs": trajs,
        "dt_pb": dt_pb,
        "time_stride": stride,
        "effective_dt": eff_dt,
        "source": f"{repo_id}/{filename}",
        "bytes_fetched": range_fh.bytes_fetched,
    }
    torch.save(payload, exact_pt)
    return trajs, str(exact_pt)


def _load_ckpt(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    meta = ckpt["meta"]
    summary = ckpt.get("summary", {})
    method = summary.get("method") or ckpt_path.parent.name.split("__")[1]
    dt_val = float(summary.get("dt", 0.2))
    filter_v2 = "obs_pred_head.0.weight" in sd
    route_b_v3 = int(summary.get("route_b_version", 1)) >= 3
    latent_dim = int(sd["pod_basis"].shape[1]) if "pod_basis" in sd else summary.get("latent_dim")
    gal_kj = int(sd["dynamics.gal_wj"].shape[0]) if "dynamics.gal_wj" in sd else summary.get("gal_kj")
    gal_kr = int(sd["dynamics.gal_wr"].shape[0]) if "dynamics.gal_wr" in sd else summary.get("gal_kr")
    rank = 8
    if "dynamics.op_net.5.weight" in sd:
        probe = build_method(
            method,
            meta,
            torch.device("cpu"),
            dt=dt_val,
            rank=8,
            filter_v2=filter_v2,
            route_b_v3=route_b_v3,
            latent_dim=latent_dim,
            gal_kj=gal_kj,
            gal_kr=gal_kr,
        )
        d = int(getattr(probe, "latent_dim", 64))
        adim = int(meta["action_dim"])
        out_dim = int(sd["dynamics.op_net.5.weight"].shape[0])
        if out_dim > d * adim + d and (out_dim - d * adim - d) % (3 * d) == 0:
            rank = (out_dim - d * adim - d) // (3 * d)
    model = build_method(
        method,
        meta,
        device,
        dt=dt_val,
        rank=rank,
        filter_v2=filter_v2,
        route_b_v3=route_b_v3,
        latent_dim=latent_dim,
        gal_kj=gal_kj,
        gal_kr=gal_kr,
    )
    incompat = model.load_state_dict(sd, strict=False)
    allowed_missing = {
        "belief_filter.p_all_cov",
        "belief_filter.mu_all_prior",
        "belief_filter.k_fixed",
    }
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected state_dict keys loading {ckpt_path}: {incompat.unexpected_keys}")
    extra_missing = set(incompat.missing_keys) - allowed_missing
    if extra_missing:
        raise RuntimeError(f"Missing required state_dict keys loading {ckpt_path}: {sorted(extra_missing)}")
    model.eval()
    return model, meta, method


@torch.no_grad()
def eval_protocol_openloop(model, u_seq: torch.Tensor) -> Dict[str, Any]:
    """Protocol 1: All models observe ONLY initial field u_0 for t=1..steps."""
    b, t_tot, c, n = u_seq.shape
    steps = t_tot - 1
    device = u_seq.device
    u0 = u_seq[:, 0]
    u_true = u_seq[:, 1:]
    true_flat = u_true.reshape(b, steps, -1)
    true_norm = true_flat.norm(dim=-1).clamp(min=1e-6)
    zero_a = torch.zeros(b, steps, getattr(model, "action_dim", 4), device=device)

    if isinstance(model, ActionFNO):
        pred = model.rollout_field(u0, zero_a)
        pred_flat = pred.reshape(b, steps, -1)
        finite = torch.isfinite(pred_flat)
        blown = (~finite) | (pred_flat.abs() > 100.0)
        return {
            "rel_l2": _safe_float(((pred_flat - true_flat).norm(dim=-1) / true_norm).mean()) if finite.all() else None,
            "latent_rel_l2": None,
            "spectral_log_err": _safe_float(spectral_log_error(pred[:, -1], u_true[:, -1])) if torch.isfinite(pred[:, -1]).all() else None,
            "blowup_rate": float(blown.any(dim=-1).any(dim=-1).float().mean().item()),
        }

    if isinstance(model, PortHamiltonianPDEWorldModel):
        z0 = model.encode_privileged(u0)
        z_pred = model.rollout_latent(z0, zero_a)
        z_true = model.encode_privileged(u_true.reshape(b * steps, c, n)).view(b, steps, -1)
        z_finite = torch.isfinite(z_pred)
        blown = (~z_finite) | (z_pred.abs() > 100.0)
        u_dec = model.decode(z_pred.reshape(b * steps, -1)).view_as(u_true) if z_finite.all() else None
        rel_l2 = _safe_float(((u_dec.reshape(b, steps, -1) - true_flat).norm(dim=-1) / true_norm).mean()) if (u_dec is not None and torch.isfinite(u_dec).all()) else None
        spec_err = _safe_float(spectral_log_error(u_dec[:, -1], u_true[:, -1])) if (u_dec is not None and torch.isfinite(u_dec[:, -1]).all()) else None
        lat_rel = _safe_float(((z_pred - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean()) if z_finite.all() else None
        return {
            "rel_l2": rel_l2,
            "latent_rel_l2": lat_rel,
            "spectral_log_err": spec_err,
            "blowup_rate": float(blown.any(dim=-1).any(dim=-1).float().mean().item()),
        }

    # ActPDEJEPA (decoder-free)
    z0, _, _ = model.encode(u0)
    z_pred = model.rollout_latent(z0, zero_a)
    z_true, _, _ = model.encode(u_true.reshape(b * steps, c, n))
    z_true = z_true.view(b, steps, -1)
    z_finite = torch.isfinite(z_pred)
    blown = (~z_finite) | (z_pred.abs() > 100.0)
    lat_rel = _safe_float(((z_pred - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean()) if z_finite.all() else None
    return {
        "rel_l2": None,
        "latent_rel_l2": lat_rel,
        "spectral_log_err": None,
        "blowup_rate": float(blown.any(dim=-1).any(dim=-1).float().mean().item()),
    }


@torch.no_grad()
def eval_protocol_matched_sparse_8(
    model,
    u_seq: torch.Tensor,
    y_seq: torch.Tensor,
    m_seq: torch.Tensor,
    sensor_idx: torch.Tensor,
) -> Dict[str, Any]:
    """Protocol 2: ALL models receive the EXACT SAME 8 sparse noisy probes at t=0..steps."""
    b, t_tot, c, n = u_seq.shape
    steps = t_tot - 1
    device = u_seq.device
    u_true = u_seq[:, 1:]
    true_flat = u_true.reshape(b, steps, -1)
    true_norm = true_flat.norm(dim=-1).clamp(min=1e-6)
    zero_a = torch.zeros(b, steps, getattr(model, "action_dim", 4), device=device)

    if isinstance(model, PortHamiltonianPDEWorldModel):
        z_post, _, z_prior = model.filter_sparse_sequence(y_seq, m_seq, zero_a, return_priors=True)
        z_roll = z_post[:, 1:]
        z_pri_roll = z_prior[:, 1:]
        z_true = model.encode_privileged(u_true.reshape(b * steps, c, n)).view(b, steps, -1)

        u_post = model.decode(z_roll.reshape(b * steps, -1)).view_as(u_true)
        u_pri = model.decode(z_pri_roll.reshape(b * steps, -1)).view_as(u_true)
        finite = torch.isfinite(u_post)
        blown = (~torch.isfinite(z_roll)) | (z_roll.abs() > 100.0)
        return {
            "rel_l2": _safe_float(((u_post.reshape(b, steps, -1) - true_flat).norm(dim=-1) / true_norm).mean()) if finite.all() else None,
            "prior_rel_l2": _safe_float(((u_pri.reshape(b, steps, -1) - true_flat).norm(dim=-1) / true_norm).mean()) if torch.isfinite(u_pri).all() else None,
            "latent_rel_l2": _safe_float(((z_roll - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean()),
            "spectral_log_err": _safe_float(spectral_log_error(u_post[:, -1], u_true[:, -1])) if torch.isfinite(u_post[:, -1]).all() else None,
            "blowup_rate": float(blown.any(dim=-1).any(dim=-1).float().mean().item()),
        }

    if isinstance(model, ActionFNO):
        # Match Kalman sequential updates: initial grid reconstruction + exact site injection,
        # then sequential predict -> 0.5*u_pred + 0.5*interp(y_t) + exact site injection.
        u_cur = _reconstruct_grid_from_sparse(u_seq[:, 0], y_seq[:, 0], m_seq[:, 0], sensor_idx=sensor_idx)
        u_cur[:, :, sensor_idx] = y_seq[:, 0].view(b, c, -1)
        preds_prior = []
        preds_post = []
        u_prev = u_cur
        a_prev = zero_a[:, 0]
        use_hist = getattr(model, "history_len", 1) == 2
        for k in range(steps):
            u_pred = (
                model.step_field(u_cur, zero_a[:, k], u_prev=u_prev, a_prev=a_prev)
                if use_hist
                else model.step_field(u_cur, zero_a[:, k])
            )
            preds_prior.append(u_pred)
            u_obs = _reconstruct_grid_from_sparse(u_pred, y_seq[:, k + 1], m_seq[:, k + 1], sensor_idx=sensor_idx)
            u_assim = 0.5 * u_pred + 0.5 * u_obs
            u_assim[:, :, sensor_idx] = y_seq[:, k + 1].view(b, c, -1)
            preds_post.append(u_assim)
            u_prev = u_cur
            a_prev = zero_a[:, k]
            u_cur = u_assim

        u_pri_seq = torch.stack(preds_prior, dim=1)
        u_post_seq = torch.stack(preds_post, dim=1)
        post_flat = u_post_seq.reshape(b, steps, -1)
        finite = torch.isfinite(post_flat)
        blown = (~finite) | (post_flat.abs() > 100.0)
        return {
            "rel_l2": _safe_float(((post_flat - true_flat).norm(dim=-1) / true_norm).mean()) if finite.all() else None,
            "prior_rel_l2": _safe_float(((u_pri_seq.reshape(b, steps, -1) - true_flat).norm(dim=-1) / true_norm).mean()) if torch.isfinite(u_pri_seq).all() else None,
            "latent_rel_l2": None,
            "spectral_log_err": _safe_float(spectral_log_error(u_post_seq[:, -1], u_true[:, -1])) if torch.isfinite(u_post_seq[:, -1]).all() else None,
            "blowup_rate": float(blown.any(dim=-1).any(dim=-1).float().mean().item()),
        }

    # ActPDEJEPA sequential observation nudging + exact site injection in encoded space
    u_cur = _reconstruct_grid_from_sparse(u_seq[:, 0], y_seq[:, 0], m_seq[:, 0], sensor_idx=sensor_idx)
    u_cur[:, :, sensor_idx] = y_seq[:, 0].view(b, c, -1)
    z_cur, _, _ = model.encode(u_cur)
    zs_post = []
    zs_prior = []
    for k in range(steps):
        z_pred = model.predictor.forward_step(z_cur, zero_a[:, k])
        zs_prior.append(z_pred)
        u_obs = _reconstruct_grid_from_sparse(u_cur, y_seq[:, k + 1], m_seq[:, k + 1], sensor_idx=sensor_idx)
        u_cur = 0.5 * u_cur + 0.5 * u_obs
        u_cur[:, :, sensor_idx] = y_seq[:, k + 1].view(b, c, -1)
        z_obs, _, _ = model.encode(u_cur)
        z_cur = 0.5 * z_pred + 0.5 * z_obs
        zs_post.append(z_cur)

    z_post_seq = torch.stack(zs_post, dim=1)
    z_pri_seq = torch.stack(zs_prior, dim=1)
    z_true, _, _ = model.encode(u_true.reshape(b * steps, c, n))
    z_true = z_true.view(b, steps, -1)
    z_finite = torch.isfinite(z_post_seq)
    blown = (~z_finite) | (z_post_seq.abs() > 100.0)
    return {
        "rel_l2": None,
        "prior_rel_l2": None,
        "latent_rel_l2": _safe_float(((z_post_seq - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean()) if z_finite.all() else None,
        "prior_latent_rel_l2": _safe_float(((z_pri_seq - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean()),
        "spectral_log_err": None,
        "blowup_rate": float(blown.any(dim=-1).any(dim=-1).float().mean().item()),
    }


def _file_sha256(path_str: str) -> str | None:
    p = Path(path_str)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def eval_non_ckpt_baselines(
    u_seq: torch.Tensor,
    y_seq: torch.Tensor,
    m_seq: torch.Tensor,
    sensor_idx: torch.Tensor,
    noise_std: float,
    fit_dataset_path: Path | None = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Evaluate zero_field, persistence, frame_interp, and zero-leakage POD_DMDc_KF baselines."""
    b, t_tot, c, n = u_seq.shape
    steps = t_tot - 1
    u0 = u_seq[:, 0]
    u_true = u_seq[:, 1:]
    true_flat = u_true.reshape(b, steps, -1)
    true_norm = true_flat.norm(dim=-1).clamp(min=1e-6)

    def _eval_seq(pred_seq: torch.Tensor) -> Tuple[float | None, float | None, float]:
        pf = pred_seq.reshape(b, steps, -1)
        finite = torch.isfinite(pf)
        blown = (~finite) | (pf.abs() > 100.0)
        rel = _safe_float(((pf - true_flat).norm(dim=-1) / true_norm).mean()) if finite.all() else None
        spec = _safe_float(spectral_log_error(pred_seq[:, -1], u_true[:, -1])) if torch.isfinite(pred_seq[:, -1]).all() else None
        return rel, spec, float(blown.any(dim=-1).any(dim=-1).float().mean().item())

    rows: List[Dict[str, Any]] = []

    # 1. zero_field
    z_seq = torch.zeros_like(u_true)
    z_rel, z_spec, z_blow = _eval_seq(z_seq)
    rows.append(
        {
            "checkpoint": "non_learned://zero_field",
            "method": "zero_field",
            "protocol_openloop": {"rel_l2": z_rel, "latent_rel_l2": None, "spectral_log_err": z_spec, "blowup_rate": z_blow},
            "protocol_matched_sparse_8": {"rel_l2": z_rel, "prior_rel_l2": z_rel, "latent_rel_l2": None, "spectral_log_err": z_spec, "blowup_rate": z_blow},
        }
    )

    # 2 & 3. persistence and frame_interp
    pers_ol = u0.unsqueeze(1).expand(b, steps, c, n).clone()
    p_ol_rel, p_ol_spec, p_ol_blow = _eval_seq(pers_ol)

    interp_posts = []
    interp_priors = []
    pers_posts = []
    pers_priors = []
    u_prev_interp = _reconstruct_grid_from_sparse(u0, y_seq[:, 0], m_seq[:, 0], sensor_idx=sensor_idx)
    u_prev_interp[:, :, sensor_idx] = y_seq[:, 0].view(b, c, -1)
    u_prev_prev_interp = u_prev_interp.clone()
    for k in range(steps):
        u_interp_k = _reconstruct_grid_from_sparse(u0, y_seq[:, k + 1], m_seq[:, k + 1], sensor_idx=sensor_idx)
        u_interp_k[:, :, sensor_idx] = y_seq[:, k + 1].view(b, c, -1)
        pers_priors.append(u_prev_interp)
        pers_posts.append(u_interp_k)
        # Causal linear extrapolation prior for frame_interp vs immediate spatial interpolation posterior
        extrap_k = u_prev_interp if k == 0 else (2.0 * u_prev_interp - u_prev_prev_interp)
        interp_priors.append(extrap_k)
        interp_posts.append(u_interp_k)
        u_prev_prev_interp = u_prev_interp
        u_prev_interp = u_interp_k

    pers_pri_seq = torch.stack(pers_priors, dim=1)
    pers_post_seq = torch.stack(pers_posts, dim=1)
    interp_pri_seq = torch.stack(interp_priors, dim=1)
    interp_post_seq = torch.stack(interp_posts, dim=1)

    pp_rel, _, _ = _eval_seq(pers_pri_seq)
    po_rel, po_spec, po_blow = _eval_seq(pers_post_seq)
    ip_rel, _, _ = _eval_seq(interp_pri_seq)
    io_rel, io_spec, io_blow = _eval_seq(interp_post_seq)

    rows.append(
        {
            "checkpoint": "non_learned://persistence",
            "method": "persistence",
            "protocol_openloop": {"rel_l2": p_ol_rel, "latent_rel_l2": None, "spectral_log_err": p_ol_spec, "blowup_rate": p_ol_blow},
            "protocol_matched_sparse_8": {"rel_l2": po_rel, "prior_rel_l2": pp_rel, "latent_rel_l2": None, "spectral_log_err": po_spec, "blowup_rate": po_blow},
        }
    )
    rows.append(
        {
            "checkpoint": "non_learned://frame_interp",
            "method": "frame_interp",
            "protocol_openloop": {"rel_l2": p_ol_rel, "latent_rel_l2": None, "spectral_log_err": p_ol_spec, "blowup_rate": p_ol_blow},
            "protocol_matched_sparse_8": {"rel_l2": io_rel, "prior_rel_l2": ip_rel, "latent_rel_l2": None, "spectral_log_err": io_spec, "blowup_rate": io_blow},
        }
    )

    # 4. Zero-leakage POD_DMDc_KF fitted strictly on burgers1d training split (never on PDEBench test data)
    fit_src = "none"
    cand_fit = fit_dataset_path
    if cand_fit is None:
        for default_p in (
            Path("data/generated_v7/burgers1d_dataset.pt"),
            Path("data/generated_v6/burgers1d_dataset.pt"),
            Path("data/generated_v4/burgers1d_dataset.pt"),
        ):
            if default_p.exists():
                cand_fit = default_p
                break

    if cand_fit is not None and cand_fit.exists():
        ds = torch.load(cand_fit, map_location="cpu", weights_only=False)
        tr = ds["train_100"]
        u_tr = tr["u"].double()
        a_tr = tr["a"].double()
        fit_src = str(cand_fit)
    else:
        from pde_wm.envs.spectral_control_envs import build_env
        from scripts.generate_datasets import collect_trajectories

        env_b = build_env("burgers1d")
        tr = collect_trajectories(env_b, 48, 20, torch.device("cpu"), num_sensors=len(sensor_idx), noise_std=noise_std)
        u_tr = tr["u"].double()
        a_tr = tr["a"].double()
        fit_src = "synthetic_burgers1d_train48"

    n_tr, t_tr, _, n_fit_x = u_tr.shape
    if n_fit_x != n:
        u_tr = F.interpolate(u_tr.reshape(n_tr * t_tr, 1, n_fit_x).float(), size=n, mode="linear", align_corners=False).reshape(n_tr, t_tr, 1, n).double()

    u_flat_tr = u_tr.flatten(2)
    d0 = min(16, n)
    umat = u_flat_tr.flatten(0, 1)
    D = torch.linalg.eigh(umat.T @ umat)[1][:, -d0:] * (n ** 0.5)
    z_tr = u_flat_tr @ D / n
    h_tr = t_tr - 1
    x_reg = torch.cat([z_tr[:, :-1], a_tr, torch.ones(n_tr, h_tr, 1, dtype=torch.float64)], dim=2).flatten(0, 1)
    nxt = z_tr[:, 1:].flatten(0, 1)
    w_fit = torch.linalg.solve(x_reg.T @ x_reg + 1e-4 * torch.eye(x_reg.shape[1], dtype=torch.float64), x_reg.T @ nxt)
    residual = nxt - x_reg @ w_fit

    A = w_fit[:d0].T
    f = w_fit[-1]
    idx_cpu = sensor_idx.detach().cpu().long()
    C_pod = D[idx_cpu, :]  # [S, d0], consistent with u ≈ z @ D.T -> C u ≈ z @ C_pod.T
    eps = u_flat_tr.flatten(0, 1)[:, idx_cpu] - (z_tr.flatten(0, 1) @ C_pod.T)
    variance = eps.square().mean(0) + (noise_std ** 2)
    W = torch.cov(residual.T) + torch.eye(d0, dtype=torch.float64) * 1e-8
    P0 = torch.cov(z_tr[:, 0].T) + torch.eye(d0, dtype=torch.float64) * 1e-8

    # Evaluate open-loop and Kalman-assimilated POD_DMDc on PDEBench targets
    u_cpu = u_seq.detach().cpu().double()
    y_cpu = y_seq.detach().cpu().double()
    m_cpu = m_seq.detach().cpu().double()

    z_ol = u_cpu[:, 0].flatten(1) @ D / n
    ol_preds = []
    for _ in range(steps):
        z_ol = z_ol @ A.T + f
        ol_preds.append((z_ol @ D.T).view(b, c, n).float().to(u_seq.device))
    ol_pred_seq = torch.stack(ol_preds, dim=1)
    dmd_ol_rel, dmd_ol_spec, dmd_ol_blow = _eval_seq(ol_pred_seq)

    mean = z_tr[:, 0].mean(0).expand(b, d0).clone()
    P = P0.expand(b, d0, d0).clone()
    c_m0 = m_cpu[:, 0, :, None] * C_pod.unsqueeze(0)
    pc0 = P @ c_m0.transpose(1, 2)
    L0 = torch.linalg.solve(c_m0 @ pc0 + torch.diag(variance), pc0.transpose(1, 2)).transpose(1, 2)
    mean = mean + ((y_cpu[:, 0] - (mean @ C_pod.T) * m_cpu[:, 0])[:, None, :] @ L0.transpose(1, 2)).squeeze(1)
    P = P - L0 @ c_m0 @ P

    sp_priors, sp_posts = [], []
    for k in range(steps):
        mean_pri = mean @ A.T + f
        P_pri = A @ P @ A.T + W
        sp_priors.append((mean_pri @ D.T).view(b, c, n).float().to(u_seq.device))
        mk = m_cpu[:, k + 1]
        yk = y_cpu[:, k + 1]
        ck = mk[:, :, None] * C_pod.unsqueeze(0)
        pck = P_pri @ ck.transpose(1, 2)
        Lk = torch.linalg.solve(ck @ pck + torch.diag(variance), pck.transpose(1, 2)).transpose(1, 2)
        mean = mean_pri + ((yk - (mean_pri @ C_pod.T) * mk)[:, None, :] @ Lk.transpose(1, 2)).squeeze(1)
        P = P_pri - Lk @ ck @ P_pri
        sp_posts.append((mean @ D.T).view(b, c, n).float().to(u_seq.device))

    dmd_pri_seq = torch.stack(sp_priors, dim=1)
    dmd_post_seq = torch.stack(sp_posts, dim=1)
    dmd_pri_rel, _, _ = _eval_seq(dmd_pri_seq)
    dmd_post_rel, dmd_post_spec, dmd_post_blow = _eval_seq(dmd_post_seq)

    rows.append(
        {
            "checkpoint": f"classical://POD_DMDc_KF?fit={fit_src}",
            "method": "POD_DMDc_KF",
            "protocol_openloop": {"rel_l2": dmd_ol_rel, "latent_rel_l2": None, "spectral_log_err": dmd_ol_spec, "blowup_rate": dmd_ol_blow},
            "protocol_matched_sparse_8": {"rel_l2": dmd_post_rel, "prior_rel_l2": dmd_pri_rel, "latent_rel_l2": None, "spectral_log_err": dmd_post_spec, "blowup_rate": dmd_post_blow},
        }
    )
    return rows, fit_src


def main() -> int:
    parser = argparse.ArgumentParser(description="Matched-Protocol PDEBench Burgers1D Evaluation.")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/wave4_main"))
    parser.add_argument("--extra-runs-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--fit-dataset", type=Path, default=None, help="Training dataset for zero-leakage POD_DMDc_KF fit.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave4_pdebench"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/pdebench_cache"))
    parser.add_argument("--h5", type=Path, default=None)
    parser.add_argument("--repo-id", default="pdebench/Burgers")
    parser.add_argument("--filename", default="1D_Burgers_Sols_Nu0.01.hdf5")
    parser.add_argument("--target-dt", type=float, default=0.05)
    parser.add_argument("--num-trajs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--num-sensors", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    max_n = 4 if args.smoke else args.num_trajs
    max_t = 11 if args.smoke else args.steps + 1

    u_seq, source_desc = _load_or_stream_pdebench(
        repo_id=args.repo_id,
        filename=args.filename,
        cache_dir=args.cache_dir,
        local_h5=args.h5,
        max_trajs=max_n,
        max_steps=max_t,
        target_dt=args.target_dt,
        target_x=128,
    )
    u_seq = u_seq.to(device)
    source_sha256 = _file_sha256(source_desc)
    tensor_sha256 = hashlib.sha256(u_seq.detach().cpu().numpy().tobytes()).hexdigest()

    b, t_tot, c, n = u_seq.shape
    sensor_idx = torch.linspace(0, n - 1, args.num_sensors, device=device).long()
    obs_rng = torch.Generator(device=device)
    obs_rng.manual_seed(2027)
    raw_probes = u_seq.index_select(-1, sensor_idx).reshape(b, t_tot, c * args.num_sensors)
    noise = args.noise_std * torch.randn(raw_probes.shape, device=device, generator=obs_rng)
    y_seq = raw_probes + noise
    m_seq = torch.ones_like(y_seq)

    search_dirs = [args.runs_dir, *args.extra_runs_dirs]
    ckpts = []
    for d in search_dirs:
        if d.exists():
            ckpts.extend(sorted(d.glob("burgers1d__*/checkpoint.pt")))
    if not ckpts:
        raise FileNotFoundError(f"No burgers1d checkpoints found under {search_dirs}")

    non_ckpt_rows, pod_fit_src = eval_non_ckpt_baselines(
        u_seq, y_seq, m_seq, sensor_idx, noise_std=args.noise_std, fit_dataset_path=args.fit_dataset
    )

    per_run: List[Dict[str, Any]] = list(non_ckpt_rows)
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for rec in non_ckpt_rows:
        by_method.setdefault(rec["method"], []).append(rec)

    loaded_meta = []
    seen_method_dirs: Dict[str, set] = {}
    for cp in ckpts:
        model, _, method = _load_ckpt(cp, device)
        seen_method_dirs.setdefault(method, set()).add(cp.parent.parent.name)
        loaded_meta.append((cp, model, method))

    for cp, model, method in loaded_meta:
        label = f"{method}@{cp.parent.parent.name}" if len(seen_method_dirs[method]) > 1 else method
        p_ol = eval_protocol_openloop(model, u_seq)
        p_sp = eval_protocol_matched_sparse_8(model, u_seq, y_seq, m_seq, sensor_idx)
        rec = {
            "checkpoint": str(cp),
            "method": label,
            "protocol_openloop": p_ol,
            "protocol_matched_sparse_8": p_sp,
        }
        per_run.append(rec)
        by_method.setdefault(label, []).append(rec)

    summary_rows: List[Dict[str, Any]] = []
    for method, recs in sorted(by_method.items()):
        post_mean = _safe_mean([r["protocol_matched_sparse_8"]["rel_l2"] for r in recs])
        prior_mean = _safe_mean([r["protocol_matched_sparse_8"]["prior_rel_l2"] for r in recs])
        assim_gain = (
            100.0 * (prior_mean - post_mean) / max(prior_mean, 1e-6)
            if (post_mean is not None and prior_mean is not None)
            else None
        )
        summary_rows.append(
            {
                "method": method,
                "seeds": len(recs),
                "openloop_rel_l2_mean": _safe_mean([r["protocol_openloop"]["rel_l2"] for r in recs]),
                "openloop_latent_rel_l2_mean": _safe_mean([r["protocol_openloop"]["latent_rel_l2"] for r in recs]),
                "openloop_spec_err_mean": _safe_mean([r["protocol_openloop"]["spectral_log_err"] for r in recs]),
                "openloop_blowup_mean": _safe_mean([r["protocol_openloop"]["blowup_rate"] for r in recs]),
                "sparse8_prior_rel_l2_mean": prior_mean,
                "sparse8_post_rel_l2_mean": post_mean,
                "sparse8_post_rel_l2_std": _safe_std([r["protocol_matched_sparse_8"]["rel_l2"] for r in recs]),
                "sparse8_assim_gain_pct": assim_gain,
                "sparse8_latent_rel_l2_mean": _safe_mean([r["protocol_matched_sparse_8"]["latent_rel_l2"] for r in recs]),
                "sparse8_spec_err_mean": _safe_mean([r["protocol_matched_sparse_8"]["spectral_log_err"] for r in recs]),
                "sparse8_blowup_mean": _safe_mean([r["protocol_matched_sparse_8"]["blowup_rate"] for r in recs]),
            }
        )

    out_payload = {
        "source": source_desc,
        "source_sha256": source_sha256,
        "tensor_sha256": tensor_sha256,
        "pod_fit_source": pod_fit_src,
        "num_trajs": int(b),
        "steps": int(t_tot - 1),
        "num_sensors": int(args.num_sensors),
        "noise_std": float(args.noise_std),
        "summary": summary_rows,
        "per_run": per_run,
    }
    json_path = args.out_dir / "pdebench_matched_summary.json"
    json_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    headers = list(summary_rows[0].keys())
    md_lines = [
        "# Matched-Protocol PDEBench Burgers1D Evaluation",
        "",
        f"Source: `{source_desc}` (file_sha256=`{source_sha256}`, tensor_sha256=`{tensor_sha256[:16]}...`) | POD fit: `{pod_fit_src}` | trajs={b} | steps={t_tot - 1} | sensors={args.num_sensors} | noise_std={args.noise_std}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        vals = [f"{r[h]:.4f}" if isinstance(r[h], float) else ("N/A" if r[h] is None else str(r[h])) for h in headers]
        md_lines.append("| " + " | ".join(vals) + " |")
    md_path = args.out_dir / "pdebench_matched_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n".join(md_lines))
    print(f"\nSaved -> {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
