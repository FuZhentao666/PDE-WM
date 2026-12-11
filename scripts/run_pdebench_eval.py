#!/usr/bin/env python3
"""Evaluate Wave-3 burgers1d checkpoints on external PDEBench Burgers HDF5 data.

Uses HTTP 206 byte-range streaming via HF-Mirror (`HTTPRangeFile` + `h5py`) so
only the needed leading trajectories (~26 MiB) are fetched instead of downloading
an entire 7.85 GiB HDF5 archive, then caches the resampled `.pt` slice locally.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Route all requests directly through HF-Mirror without proxy interference
for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_pk, None)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from pde_wm.models.fno_baseline import ActionFNO
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, spectral_log_error
from scripts.run_experiment import _reconstruct_grid_from_sparse, build_method


def _safe_float(val: float | torch.Tensor) -> float | None:
    v = float(val.item() if isinstance(val, torch.Tensor) else val)
    return v if math.isfinite(v) else None


def _safe_mean(vals: List[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return float(statistics.mean(clean)) if clean else None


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

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._opener = opener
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
    raw = np.asarray(ds[:max_trajs, :raw_t], dtype=np.float32)  # [N, T_raw, X]
    raw_sub = raw[:, ::time_stride][:, :max_steps]

    t_tensor = torch.from_numpy(raw_sub)
    if t_tensor.ndim == 3:
        t_tensor = t_tensor.unsqueeze(2)  # [N, T, 1, X]
    elif t_tensor.ndim == 4 and t_tensor.shape[2] > 1:
        t_tensor = t_tensor[:, :, :1, :]
    n, t, c, x = t_tensor.shape
    if x != target_x:
        t_tensor = F.interpolate(
            t_tensor.reshape(n * t, c, x), size=target_x, mode="linear", align_corners=False
        ).reshape(n, t, c, target_x)

    effective_dt = dt_pb * float(time_stride)
    return t_tensor, dt_pb, time_stride, effective_dt


def _load_or_stream_pdebench(
    repo_id: str,
    filename: str,
    cache_dir: Path,
    local_h5: Path | None,
    max_trajs: int,
    max_steps: int,
    target_dt: float,
) -> Dict[str, Any]:
    import h5py

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_pt = cache_dir / f"{Path(filename).stem}_n{max_trajs}_dt{target_dt:g}.pt"

    if local_h5 is not None and local_h5.exists():
        print(f"[PDEBench] Loading local HDF5: {local_h5}")
        with h5py.File(local_h5, "r") as hf:
            trajs, dt_pb, stride, eff_dt = _extract_tensor_from_h5(hf, max_trajs, max_steps, target_dt)
        return {
            "trajs": trajs,
            "dt_pb": dt_pb,
            "time_stride": stride,
            "effective_dt": eff_dt,
            "source": str(local_h5),
            "bytes_fetched": 0,
        }

    if cache_pt.exists():
        payload = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if payload["trajs"].shape[1] >= min(max_steps, payload["trajs"].shape[1]):
            print(f"[PDEBench] Reusing cached slice: {cache_pt} shape={tuple(payload['trajs'].shape)}")
            return payload

    url = f"https://hf-mirror.com/datasets/{repo_id}/resolve/main/{filename}"
    print(f"[PDEBench] Streaming leading trajectories via HTTP Range from {url}...")
    t0 = time.perf_counter()
    range_fh = HTTPRangeFile(url)
    with h5py.File(range_fh, "r") as hf:
        trajs, dt_pb, stride, eff_dt = _extract_tensor_from_h5(hf, max_trajs, max_steps, target_dt)
    elapsed = time.perf_counter() - t0
    fetched_mib = range_fh.bytes_fetched / (1024 * 1024)
    print(
        f"[PDEBench] Streamed shape={tuple(trajs.shape)} dt_pb={dt_pb:.4f} stride={stride} "
        f"effective_dt={eff_dt:.4f} ({fetched_mib:.2f} MiB in {elapsed:.1f}s)"
    )

    payload = {
        "trajs": trajs,
        "dt_pb": dt_pb,
        "time_stride": stride,
        "effective_dt": eff_dt,
        "source": f"{repo_id}/{filename}",
        "bytes_fetched": range_fh.bytes_fetched,
    }
    torch.save(payload, cache_pt)
    print(f"[PDEBench] Cached slice -> {cache_pt}")
    return payload


@torch.no_grad()
def _eval_checkpoint_on_pdebench(ckpt_path: Path, pb_trajs: torch.Tensor, device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    summary = ckpt.get("summary", {})
    method = summary.get("method") or ckpt_path.parent.name.split("__")[1]
    dt_val = float(summary.get("dt", 0.2))

    model = build_method(method, meta, device, dt=dt_val)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    trajs = pb_trajs.to(device)
    b, total_t, c, x_res = trajs.shape
    steps = total_t - 1
    zero_a = torch.zeros(b, steps, int(meta["action_dim"]), device=device)
    u0 = trajs[:, 0]
    u_true_seq = trajs[:, 1:]

    n_sensors = int(meta["num_sensors"])
    idx_s = torch.linspace(0, x_res - 1, n_sensors, device=device).long()
    y_full = trajs[:, :, :, idx_s].reshape(b, total_t, n_sensors * c)
    m_full = torch.ones_like(y_full)

    n_10pct = max(1, int(round(0.1 * x_res)))
    idx_10 = torch.linspace(0, x_res - 1, n_10pct, device=device).long()
    y_10_0 = u0[:, :, idx_10].reshape(b, n_10pct * c)
    m_10_0 = torch.ones_like(y_10_0)
    u0_from_10 = _reconstruct_grid_from_sparse(u0, y_10_0, m_10_0)

    out: Dict[str, Any] = {"method": method, "seed": int(ckpt_path.parent.name.split("__seed")[-1]), "steps": steps}

    if isinstance(model, ActionFNO):
        pred_seq = model.rollout_field(u0, zero_a)
        pred_10 = model.rollout_field(u0_from_10, zero_a)
        out["openloop_rel_l2"] = _safe_float(
            ((pred_seq - u_true_seq).reshape(b, steps, -1).norm(dim=-1)
             / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)).mean()
        )
        out["openloop_spec_err"] = _safe_float(spectral_log_error(pred_seq[:, -1], u_true_seq[:, -1])) if torch.isfinite(pred_seq[:, -1]).all() else None
        out["sparse_assim_rel_l2"] = _safe_float(
            ((pred_10 - u_true_seq).reshape(b, steps, -1).norm(dim=-1)
             / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)).mean()
        )
        out["sparse_assim_spec_err"] = _safe_float(spectral_log_error(pred_10[:, -1], u_true_seq[:, -1])) if torch.isfinite(pred_10[:, -1]).all() else None
        out["blowup_rate"] = float((~torch.isfinite(pred_seq) | (pred_seq.abs() > 100.0)).any(dim=-1).any(dim=-1).any(dim=-1).float().mean().item())
        return out

    if isinstance(model, PortHamiltonianPDEWorldModel):
        z0 = model.encode_privileged(u0)
        z_ol = model.rollout_latent(z0, zero_a)
        u_ol = model.decode(z_ol.reshape(b * steps, -1)).view_as(u_true_seq)
        out["openloop_rel_l2"] = _safe_float(
            ((u_ol - u_true_seq).reshape(b, steps, -1).norm(dim=-1)
             / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)).mean()
        )
        out["openloop_spec_err"] = _safe_float(spectral_log_error(u_ol[:, -1], u_true_seq[:, -1])) if torch.isfinite(u_ol[:, -1]).all() else None

        z_ass, _ = model.filter_sparse_sequence(y_full, m_full, zero_a)
        z_ass_roll = z_ass[:, 1:]
        u_ass = model.decode(z_ass_roll.reshape(b * steps, -1)).view_as(u_true_seq)
        out["sparse_assim_rel_l2"] = _safe_float(
            ((u_ass - u_true_seq).reshape(b, steps, -1).norm(dim=-1)
             / u_true_seq.reshape(b, steps, -1).norm(dim=-1).clamp(min=1e-6)).mean()
        )
        out["sparse_assim_spec_err"] = _safe_float(spectral_log_error(u_ass[:, -1], u_true_seq[:, -1])) if torch.isfinite(u_ass[:, -1]).all() else None
        out["max_hamiltonian"] = _safe_float(model.hamiltonian(z_ol).amax())
        out["blowup_rate"] = float((~torch.isfinite(z_ol) | (z_ol.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
        return out

    z0, _, _ = model.encode(u0)
    z_ol = model.rollout_latent(z0, zero_a)
    z_true, _, _ = model.encode(u_true_seq.reshape(b * steps, *u_true_seq.shape[2:]))
    z_true = z_true.view(b, steps, -1)
    out["openloop_latent_rel_l2"] = _safe_float(((z_ol - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean())

    z0_sp, _, _ = model.encode(u0_from_10)
    z_sp = model.rollout_latent(z0_sp, zero_a)
    out["sparse_10pct_latent_rel_l2"] = _safe_float(((z_sp - z_true).norm(dim=-1) / z_true.norm(dim=-1).clamp(min=1e-6)).mean())
    out["blowup_rate"] = float((~torch.isfinite(z_ol) | (z_ol.abs() > 100.0)).any(dim=-1).any(dim=-1).float().mean().item())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Wave-3 burgers1d models on PDEBench Burgers via HTTP-Range streaming")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/wave3_main"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave3_pdebench"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/pdebench_cache"))
    parser.add_argument("--repo-id", default="pdebench/Burgers")
    parser.add_argument("--filename", default="1D_Burgers_Sols_Nu0.01.hdf5")
    parser.add_argument("--target-dt", type=float, default=0.05)
    parser.add_argument("--local-h5", type=Path, default=None)
    parser.add_argument("--max-trajs", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=101)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)

    try:
        payload = _load_or_stream_pdebench(
            repo_id=args.repo_id,
            filename=args.filename,
            cache_dir=args.cache_dir,
            local_h5=args.local_h5,
            max_trajs=args.max_trajs,
            max_steps=args.max_steps,
            target_dt=args.target_dt,
        )
    except Exception as exc:
        msg = f"[PDEBench] Streaming skipped due to network/hub error: {exc}"
        print(msg, file=sys.stderr)
        (args.out_dir / "pdebench_summary.json").write_text(
            json.dumps({"status": "skipped_network_error", "error": str(exc)}, indent=2), encoding="utf-8"
        )
        return 0

    pb_trajs = payload["trajs"]
    dt_pb = float(payload["dt_pb"])
    time_stride = int(payload["time_stride"])
    effective_dt = float(payload["effective_dt"])

    methods = [
        "act_jepa",
        "lewm_pde",
        "pdejepa_act",
        "ph_wm_cayley",
        "ph_dreamer_rk4",
        "unconstrained_rssm",
        "platent_reactive",
        "fno_mpc",
    ]
    records: List[Dict[str, Any]] = []
    for method in methods:
        for seed in args.seeds:
            ckpt_path = args.runs_dir / f"burgers1d__{method}__seed{seed}" / "checkpoint.pt"
            if not ckpt_path.exists():
                continue
            records.append(_eval_checkpoint_on_pdebench(ckpt_path, pb_trajs, device))

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault(r["method"], []).append(r)

    aggregated = []
    for method, items in sorted(grouped.items()):
        aggregated.append({
            "method": method,
            "n_seeds": len(items),
            "openloop_rel_l2_mean": _safe_mean([x.get("openloop_rel_l2") for x in items]),
            "openloop_spec_err_mean": _safe_mean([x.get("openloop_spec_err") for x in items]),
            "sparse_assim_rel_l2_mean": _safe_mean([x.get("sparse_assim_rel_l2") for x in items]),
            "sparse_assim_spec_err_mean": _safe_mean([x.get("sparse_assim_spec_err") for x in items]),
            "openloop_latent_rel_l2_mean": _safe_mean([x.get("openloop_latent_rel_l2") for x in items]),
            "sparse_10pct_latent_rel_l2_mean": _safe_mean([x.get("sparse_10pct_latent_rel_l2") for x in items]),
            "blowup_rate_mean": _safe_mean([x.get("blowup_rate") for x in items]),
        })

    out = {
        "status": "ok",
        "source": payload["source"],
        "dt_pb": dt_pb,
        "time_stride": time_stride,
        "effective_dt": effective_dt,
        "tensor_shape": list(pb_trajs.shape),
        "records": records,
        "aggregated": aggregated,
    }
    (args.out_dir / "pdebench_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        f"# Wave-3 External PDEBench Burgers Evaluation ({payload['source']})",
        "",
        f"Evaluated shape: `{tuple(pb_trajs.shape)}` (X resampled to 128, `dt_pb={dt_pb:.4f}`, `time_stride={time_stride}`, `effective_dt={effective_dt:.4f}`, {pb_trajs.shape[1] - 1} steps).",
        "",
        "| Method | Seeds | OpenLoop Rel-L2 | OpenLoop SpecErr | Sparse Assim Rel-L2 | Sparse Assim SpecErr | Latent Rel-L2 | Blowup |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregated:
        ol = f"{row['openloop_rel_l2_mean']:.4f}" if row["openloop_rel_l2_mean"] is not None else "—"
        os_ = f"{row['openloop_spec_err_mean']:.3f}" if row["openloop_spec_err_mean"] is not None else "—"
        sa = f"{row['sparse_assim_rel_l2_mean']:.4f}" if row["sparse_assim_rel_l2_mean"] is not None else "—"
        sas = f"{row['sparse_assim_spec_err_mean']:.3f}" if row["sparse_assim_spec_err_mean"] is not None else "—"
        lat = f"{row['openloop_latent_rel_l2_mean']:.4f}" if row["openloop_latent_rel_l2_mean"] is not None else "—"
        bu = f"{row['blowup_rate_mean']:.3f}" if row["blowup_rate_mean"] is not None else "N/A"
        md.append(f"| {row['method']} | {row['n_seeds']} | {ol} | {os_} | {sa} | {sas} | {lat} | {bu} |")
    (args.out_dir / "pdebench_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[PDEBench] Saved summary -> {args.out_dir / 'pdebench_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
