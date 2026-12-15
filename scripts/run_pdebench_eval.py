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
    rank = 8
    if "dynamics.op_net.5.weight" in sd:
        probe = build_method(
            method, meta, torch.device("cpu"), dt=dt_val, rank=8, filter_v2=filter_v2, route_b_v3=route_b_v3
        )
        d = int(getattr(probe, "latent_dim", 64))
        adim = int(meta["action_dim"])
        out_dim = int(sd["dynamics.op_net.5.weight"].shape[0])
        if out_dim > d * adim + d and (out_dim - d * adim - d) % (3 * d) == 0:
            rank = (out_dim - d * adim - d) // (3 * d)
    model = build_method(method, meta, device, dt=dt_val, rank=rank, filter_v2=filter_v2, route_b_v3=route_b_v3)
    model.load_state_dict(sd, strict=True)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Matched-Protocol PDEBench Burgers1D Evaluation.")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/wave4_main"))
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

    b, t_tot, c, n = u_seq.shape
    sensor_idx = torch.linspace(0, n - 1, args.num_sensors, device=device).long()
    obs_rng = torch.Generator(device=device)
    obs_rng.manual_seed(2027)
    raw_probes = u_seq.index_select(-1, sensor_idx).reshape(b, t_tot, c * args.num_sensors)
    noise = args.noise_std * torch.randn(raw_probes.shape, device=device, generator=obs_rng)
    y_seq = raw_probes + noise
    m_seq = torch.ones_like(y_seq)

    ckpts = sorted(args.runs_dir.glob("burgers1d__*/checkpoint.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No burgers1d checkpoints found under {args.runs_dir}")

    per_run: List[Dict[str, Any]] = []
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for cp in ckpts:
        model, _, method = _load_ckpt(cp, device)
        p_ol = eval_protocol_openloop(model, u_seq)
        p_sp = eval_protocol_matched_sparse_8(model, u_seq, y_seq, m_seq, sensor_idx)
        rec = {
            "checkpoint": str(cp),
            "method": method,
            "protocol_openloop": p_ol,
            "protocol_matched_sparse_8": p_sp,
        }
        per_run.append(rec)
        by_method.setdefault(method, []).append(rec)

    summary_rows: List[Dict[str, Any]] = []
    for method, recs in sorted(by_method.items()):
        summary_rows.append(
            {
                "method": method,
                "seeds": len(recs),
                "openloop_rel_l2_mean": _safe_mean([r["protocol_openloop"]["rel_l2"] for r in recs]),
                "openloop_latent_rel_l2_mean": _safe_mean([r["protocol_openloop"]["latent_rel_l2"] for r in recs]),
                "openloop_spec_err_mean": _safe_mean([r["protocol_openloop"]["spectral_log_err"] for r in recs]),
                "openloop_blowup_mean": _safe_mean([r["protocol_openloop"]["blowup_rate"] for r in recs]),
                "sparse8_rel_l2_mean": _safe_mean([r["protocol_matched_sparse_8"]["rel_l2"] for r in recs]),
                "sparse8_rel_l2_std": _safe_std([r["protocol_matched_sparse_8"]["rel_l2"] for r in recs]),
                "sparse8_prior_rel_l2_mean": _safe_mean([r["protocol_matched_sparse_8"]["prior_rel_l2"] for r in recs]),
                "sparse8_latent_rel_l2_mean": _safe_mean([r["protocol_matched_sparse_8"]["latent_rel_l2"] for r in recs]),
                "sparse8_spec_err_mean": _safe_mean([r["protocol_matched_sparse_8"]["spectral_log_err"] for r in recs]),
                "sparse8_blowup_mean": _safe_mean([r["protocol_matched_sparse_8"]["blowup_rate"] for r in recs]),
            }
        )

    out_payload = {
        "source": source_desc,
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
        f"Source: `{source_desc}` | trajs={b} | steps={t_tot - 1} | sensors={args.num_sensors} | noise_std={args.noise_std}",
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
