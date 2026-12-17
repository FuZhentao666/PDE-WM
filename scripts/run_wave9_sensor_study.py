#!/usr/bin/env python3
"""Wave-9 E7: Sensor Placement Aliasing Audit (E7b) & Sparsity Sweep (E7a).

Covers:
- E7b: uniform_legacy ([0,21,42,63]^2), periodic_uniform ([0,16,32,48]^2),
  jittered_0..4, and pivoted-QR POD sensors (pod_qr), including Fourier
  k_f=4 aliasing scores and cond(C Phi_POD).
- Zero-shot layout transfer of checkpointed res_ph_cayley + matched training
  of res_ph_cayley, res_linear_exact, and DMDc_KF_LQR per layout.
- E7a: Sparsity curve M in {4,9,16,25,36,64} (2D) or {4,8,16,32} (1D).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pde_wm.envs.spectral_control_envs import build_env  # noqa: E402
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything  # noqa: E402
from scripts.run_experiment import build_method, evaluate_closed_loop_control  # noqa: E402
from scripts.run_pdebench_eval import _load_ckpt  # noqa: E402


def _fp_at(fp: torch.Tensor | None, k: int) -> torch.Tensor | None:
    if fp is None:
        return None
    return fp[:, min(k, fp.shape[1] - 1)] if fp.ndim == 3 else fp


def _compute_pod_basis(u_train: torch.Tensor, max_modes: int = 16) -> torch.Tensor:
    """Return orthonormal POD spatial modes Phi [grid_total, d_modes] on CPU float64."""
    n, t, c = u_train.shape[0], u_train.shape[1], u_train.shape[2]
    flat = u_train.reshape(n * t, -1).double().cpu()
    if flat.shape[0] > 4096:
        idx = torch.linspace(0, flat.shape[0] - 1, 4096).long()
        flat = flat[idx]
    flat = flat - flat.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(flat, full_matrices=False)
    d = min(int(max_modes), int(vh.shape[0]))
    return vh[:d].T.contiguous()  # [grid_total, d]


def _pivoted_qr_sensors(phi: torch.Tensor, num_sensors: int) -> torch.Tensor:
    """Pure-PyTorch column-pivoted QR sensor selection on Phi^T [d, grid_total]."""
    mat = phi[:, : min(num_sensors, phi.shape[1])].T.clone()  # [d, N]
    selected: List[int] = []
    chosen = set()
    for _ in range(num_sensors):
        norms = mat.square().sum(dim=0)
        for idx_c in chosen:
            norms[idx_c] = -1.0
        best = int(torch.argmax(norms).item())
        selected.append(best)
        chosen.add(best)
        col = mat[:, best].clone()
        cn = col.norm()
        if cn > 1e-12:
            v = col / cn
            mat = mat - torch.outer(v, v @ mat)
    return torch.tensor(selected, dtype=torch.long)


def build_sensor_coords(
    layout: str,
    spatial_shape: Tuple[int, ...],
    num_sensors: int,
    pod_phi: torch.Tensor,
) -> torch.Tensor:
    """Construct integer grid coordinates [M, 1] (1D) or [M, 2] (2D)."""
    if len(spatial_shape) == 1:
        nx = int(spatial_shape[0])
        if layout == "uniform_legacy":
            idx = torch.linspace(0, nx - 1, num_sensors).long()
        elif layout == "periodic_uniform":
            idx = (torch.arange(num_sensors) * max(1, nx // num_sensors)) % nx
        elif layout.startswith("jittered_"):
            seed_j = int(layout.split("_")[-1])
            g = torch.Generator(device="cpu").manual_seed(1000 + seed_j)
            base = torch.arange(num_sensors) * max(1, nx // num_sensors)
            span = max(1, min(5, max(1, nx // (2 * num_sensors) - 1)))
            jit = torch.randint(-span, span + 1, (num_sensors,), generator=g)
            idx = (base + jit) % nx
            # Deduplicate if rare collision occurs at high M
            used = set()
            clean = []
            for v in idx.tolist():
                while v in used:
                    v = (v + 1) % nx
                used.add(v)
                clean.append(v)
            idx = torch.tensor(clean, dtype=torch.long)
        elif layout == "pod_qr":
            idx = _pivoted_qr_sensors(pod_phi, num_sensors)
        else:
            raise ValueError(f"Unknown 1D sensor layout: {layout!r}")
        return idx.unsqueeze(-1).long()

    h, w = int(spatial_shape[0]), int(spatial_shape[1])
    if layout == "pod_qr":
        flat = _pivoted_qr_sensors(pod_phi, num_sensors)
        return torch.stack([flat // w, flat % w], dim=-1).long()

    gs = max(1, int(round(math.sqrt(num_sensors))))
    if layout == "uniform_legacy":
        iy = torch.linspace(0, h - 1, gs).long()
        ix = torch.linspace(0, w - 1, gs).long()
        yy, xx = torch.meshgrid(iy, ix, indexing="ij")
        coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)[:num_sensors]
        return coords.long()

    if layout == "periodic_uniform":
        iy = (torch.arange(gs) * max(1, h // gs)) % h
        ix = (torch.arange(gs) * max(1, w // gs)) % w
        yy, xx = torch.meshgrid(iy, ix, indexing="ij")
        coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)[:num_sensors]
        return coords.long()

    if layout.startswith("jittered_"):
        seed_j = int(layout.split("_")[-1])
        gen = torch.Generator(device="cpu").manual_seed(1000 + seed_j)
        iy = (torch.arange(gs) * max(1, h // gs)) % h
        ix = (torch.arange(gs) * max(1, w // gs)) % w
        yy, xx = torch.meshgrid(iy, ix, indexing="ij")
        base = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)[:num_sensors]
        span_y = max(1, min(5, max(1, h // (2 * gs) - 1)))
        span_x = max(1, min(5, max(1, w // (2 * gs) - 1)))
        jit_y = torch.randint(-span_y, span_y + 1, (base.shape[0],), generator=gen)
        jit_x = torch.randint(-span_x, span_x + 1, (base.shape[0],), generator=gen)
        cy = (base[:, 0] + jit_y) % h
        cx = (base[:, 1] + jit_x) % w
        used = set()
        pts = []
        for yv, xv in zip(cy.tolist(), cx.tolist()):
            while (yv, xv) in used:
                xv = (xv + 1) % w
            used.add((yv, xv))
            pts.append([yv, xv])
        return torch.tensor(pts, dtype=torch.long)

    raise ValueError(f"Unknown 2D sensor layout: {layout!r}")


def audit_layout_observability(
    coords: torch.Tensor,
    spatial_shape: Tuple[int, ...],
    pod_phi: torch.Tensor,
) -> Dict[str, float]:
    """Compute cond(C Phi_POD), sigma_min(C Phi_POD), and Fourier aliasing magnitude."""
    if len(spatial_shape) == 1:
        nx = int(spatial_shape[0])
        flat_idx = coords[:, 0].long()
        x = 2.0 * math.pi * coords[:, 0].double() / float(nx)
        alias_vals = []
        for k in (1, 2, 3, 4):
            re = torch.cos(-k * x).mean()
            im = torch.sin(-k * x).mean()
            alias_vals.append(float(torch.sqrt(re * re + im * im).item()))
    else:
        h, w = int(spatial_shape[0]), int(spatial_shape[1])
        flat_idx = (coords[:, 0] * w + coords[:, 1]).long()
        y = 2.0 * math.pi * coords[:, 0].double() / float(h)
        x = 2.0 * math.pi * coords[:, 1].double() / float(w)
        alias_vals = []
        for ky, kx in ((4, 0), (0, 4), (4, 4), (4, -4)):
            phase = -(ky * y + kx * x)
            re = torch.cos(phase).mean()
            im = torch.sin(phase).mean()
            alias_vals.append(float(torch.sqrt(re * re + im * im).item()))

    d_obs = min(int(coords.shape[0]), int(pod_phi.shape[1]), 16)
    c_phi = pod_phi[flat_idx, :d_obs]
    sv = torch.linalg.svdvals(c_phi)
    smax = float(sv[0].item())
    smin = float(sv[-1].item())
    return {
        "d_obs_check": int(d_obs),
        "cond_c_phi_pod": float(smax / max(smin, 1e-12)),
        "sigma_min_c_phi_pod": smin,
        "aliasing_max_mag_kf4": max(alias_vals),
        "aliasing_mean_mag_kf4": float(sum(alias_vals) / len(alias_vals)),
    }


def _fit_and_eval_dmdc_coords(
    env,
    env_key: str,
    data: Dict[str, Any],
    coords: torch.Tensor,
    num_sensors: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Fit classical DMDc_KF_LQR using exact sensor_coords and evaluate ID/D50/Blackout."""
    meta = data["meta"]
    noise_std = float(meta["noise_std"])
    tr = data["train_100"]
    u_tr = tr["u"].cpu()
    a_tr = tr["a"].cpu()
    nt, tt, ch = u_tr.shape[0], u_tr.shape[1], u_tr.shape[2]
    n_grid = int(u_tr[0, 0].numel())
    u_flat = u_tr.reshape(nt, tt, n_grid).double()
    d0 = min(48 if "ns2d" in env_key else 13, n_grid)
    drift_dim = 4 if env_key in ("ns2d_jets_switch", "ns2d_turb_switch") else 0

    umat = u_flat.flatten(0, 1)
    if n_grid >= 1024:
        _, _, vh_low = torch.pca_lowrank(umat, q=min(d0 + 12, umat.shape[0], n_grid), center=False, niter=4)
        basis_d = vh_low[:, :d0] * math.sqrt(float(n_grid))
    else:
        basis_d = torch.linalg.eigh(umat.T @ umat)[1][:, -d0:] * math.sqrt(float(n_grid))
    z = (u_flat @ basis_d) / float(n_grid)
    adim = int(a_tr.shape[-1])
    x = torch.cat([z[:, :-1], a_tr.double(), torch.ones(nt, tt - 1, 1, dtype=torch.float64)], dim=-1).flatten(0, 1)
    y_next = z[:, 1:].flatten(0, 1)
    w_reg = torch.linalg.solve(
        x.T @ x + torch.eye(x.shape[1], dtype=torch.float64) * 1e-4, x.T @ y_next
    ).T

    d_tot = d0 + drift_dim
    a_mat = torch.eye(d_tot, dtype=torch.float64)
    a_mat[:d0, :d0] = w_reg[:, :d0]
    b_mat = torch.zeros(d_tot, adim, dtype=torch.float64)
    b_mat[:d0] = w_reg[:, d0 : d0 + adim]
    f_vec = torch.zeros(d_tot, dtype=torch.float64)
    f_vec[:d0] = w_reg[:, -1]

    residual = z[:, 1:] - (z[:, :-1] @ w_reg[:, :d0].T + a_tr.double() @ w_reg[:, d0 : d0 + adim].T + w_reg[:, -1])
    sc_dev = coords.to(device)
    obs_rows = env.observe_sparse(
        basis_d.T.reshape(d0, *u_tr.shape[2:]).float().to(device), num_sensors=num_sensors, noise_std=0.0, sensor_coords=sc_dev
    )[0].cpu().double().T
    y_clean_tr = env.observe_sparse(
        u_tr.flatten(0, 1).float().to(device), num_sensors=num_sensors, noise_std=0.0, sensor_coords=sc_dev
    )[0].cpu().double()
    eps = y_clean_tr - (z.flatten(0, 1) @ obs_rows.T)
    c_mat = torch.zeros(obs_rows.shape[0], d_tot, dtype=torch.float64)
    c_mat[:, :d0] = obs_rows

    init_z = z[:, 0]
    err = residual
    if drift_dim > 0:
        r_m = residual.mean(1)
        u_dr = torch.linalg.eigh(r_m.T @ r_m)[1][:, -drift_dim:]
        a_mat[:d0, d0:] = u_dr
        init_z = torch.cat([init_z, r_m @ u_dr], dim=1)
        err = residual - (r_m @ u_dr @ u_dr.T)[:, None]
    w_cov = torch.eye(d_tot, dtype=torch.float64) * 1e-8
    w_cov[:d0, :d0] = w_cov[:d0, :d0] + torch.cov(err.flatten(0, 1).T)
    prior_cov = torch.cov(init_z.T) + torch.eye(d_tot, dtype=torch.float64) * 1e-8
    r_var = eps.square().mean(0) + (noise_std ** 2) + 1e-8
    r_diag = torch.diag(r_var)

    # Compute LQR policy (H_plan=6 matched)
    plan_h = 6
    q_lqr = torch.eye(d_tot, dtype=torch.float64)
    q_lqr[d0:, d0:] = 0.0
    r_lqr = torch.eye(adim, dtype=torch.float64) * (0.01 / float(adim))
    p_lqr = torch.zeros_like(q_lqr)
    v_lqr = torch.zeros(d_tot, dtype=torch.float64)
    policy = []
    for _ in range(plan_h):
        p_lqr = p_lqr + q_lqr
        l_gain = torch.linalg.solve(r_lqr + b_mat.T @ p_lqr @ b_mat, b_mat.T)
        k_lqr = l_gain @ p_lqr @ a_mat
        vv = v_lqr + f_vec @ p_lqr
        bias = vv @ l_gain.T
        policy.insert(0, (k_lqr, bias))
        v_lqr = vv @ (a_mat - b_mat @ k_lqr)
        p_lqr = a_mat.T @ p_lqr @ (a_mat - b_mat @ k_lqr)
    k0, bias0 = policy[0]

    test_id = data["test_id"]
    n_test = min(64, int(test_id["u"].shape[0]))
    h_ep = int(meta["horizon"])
    u0 = test_id["u"][:n_test, 0].to(device)
    fp = test_id["forcing_params"][:n_test].to(device) if test_id.get("forcing_params") is not None else None
    sc_dev = coords.to(device)

    out_cond: Dict[str, Any] = {}
    for cond_name, mode in (("id_control", "clean"), ("sensor_dropout_50pct", "drop50"), ("block_blackout_control", "block")):
        gen = torch.Generator(device=device).manual_seed(777 + (0 if mode == "clean" else (1 if mode == "drop50" else 2)))
        state = u0.clone()
        u_unc = u0.clone()
        j_ctrl = torch.zeros(n_test, device=device)
        j_unc = torch.zeros(n_test, device=device)
        za = torch.zeros(n_test, adim, device=device)
        mean = init_z.mean(0).expand(n_test, d_tot).clone()
        p_cov = prior_cov.expand(n_test, d_tot, d_tot).clone()
        prev_a = torch.zeros(n_test, adim, dtype=torch.float64)

        for k in range(h_ep):
            m_k = torch.ones(n_test, int(num_sensors * ch), device=device)
            if mode == "drop50" and k > 0:
                m_k = (torch.rand(m_k.shape, device=device, generator=gen) > 0.5).float()
            elif mode == "block" and (h_ep // 3 <= k < (2 * h_ep) // 3):
                m_k.zero_()
            noise_k = noise_std * torch.randn(m_k.shape, device=device, generator=gen)
            yk, mk = env.observe_sparse(
                state, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=m_k, noise_override=noise_k, sensor_coords=sc_dev
            )
            yk_c, mk_c = yk.cpu().double(), mk.cpu().double()
            if k > 0:
                mean = mean @ a_mat.T + prev_a @ b_mat.T + f_vec
                p_cov = a_mat @ p_cov @ a_mat.T + w_cov
            ck = mk_c[:, :, None] * c_mat.unsqueeze(0)
            pck = p_cov @ ck.transpose(1, 2)
            l_kf = torch.linalg.solve(ck @ pck + r_diag, pck.transpose(1, 2)).transpose(1, 2)
            mean = mean + ((yk_c - (mean @ c_mat.T) * mk_c)[:, None, :] @ l_kf.transpose(1, 2)).squeeze(1)
            p_cov = p_cov - l_kf @ ck @ p_cov
            act = (-(mean @ k0.T + bias0)).clamp(-1.2, 1.2).float().to(device)
            prev_a = act.cpu().double()
            state = env.step(state, act, forcing_params=_fp_at(fp, k))
            u_unc = env.step(u_unc, za, forcing_params=_fp_at(fp, k))
            j_ctrl = j_ctrl + env.compute_step_cost(state, act)
            j_unc = j_unc + env.compute_step_cost(u_unc, za)

        gains = (j_unc - j_ctrl) / j_unc.clamp(min=1e-6) * 100.0
        k_w = max(1, int(math.ceil(0.1 * n_test)))
        out_cond[cond_name] = {
            "paired_gain_pct": float(gains.mean().item()),
            "worst_10pct_gain_pct": float(gains.sort().values[:k_w].mean().item()),
            "negative_gain_rate": float((j_ctrl > j_unc).float().mean().item()),
        }
    return out_cond


def _train_eval_layout(
    env,
    env_key: str,
    data: Dict[str, Any],
    method: str,
    coords: torch.Tensor,
    num_sensors: int,
    epochs: int,
    seed: int,
    device: torch.device,
    pretrained_model: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Fit/train `method` with observations at `coords` (or evaluate pretrained zero-shot) on ID/D50/Blackout."""
    meta_mod = copy.deepcopy(data["meta"])
    meta_mod["num_sensors"] = int(num_sensors)
    sc_dev = coords.to(device)
    noise_std = float(meta_mod["noise_std"])
    h_ep = int(meta_mod["horizon"])
    ch = int(meta_mod["channels"])

    def _reobs(split: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        u_s = split["u"]
        n_b, t_b = u_s.shape[0], u_s.shape[1]
        gen_o = torch.Generator(device="cpu").manual_seed(9001 + n_b * 10 + num_sensors)
        y_clean, _ = env.observe_sparse(
            u_s.reshape(-1, *u_s.shape[2:]).to(device), num_sensors=num_sensors, noise_std=0.0, sensor_coords=sc_dev
        )
        y_clean = y_clean.cpu().view(n_b, t_b, -1)
        noise = noise_std * torch.randn(y_clean.shape, generator=gen_o)
        y_sp = y_clean + noise
        m_sp = torch.ones_like(y_sp)
        return y_sp, m_sp

    if pretrained_model is None:
        seed_everything(seed)
        model = build_method(method, meta_mod, device, dt=0.2)
        tr = data["train_100"]
        va = data["val_id"]
        y_tr, m_tr = _reobs(tr)
        y_va, m_va = _reobs(va)

        model.init_pod_anchor(
            tr["u"],
            tr["a"],
            lambda u_in: env.observe_sparse(u_in.to(device), num_sensors=num_sensors, noise_std=0.0, sensor_coords=sc_dev)[0].cpu(),
            noise_std=noise_std,
        )

        eff_epochs = 0 if method == "res_linear_exact" else int(epochs)
        if eff_epochs > 0:
            gal_params = [p for n, p in model.named_parameters() if n.startswith("dynamics.gal_") and p.requires_grad]
            other_params = [p for n, p in model.named_parameters() if (not n.startswith("dynamics.gal_")) and p.requires_grad]
            groups = []
            if gal_params:
                groups.append({"params": gal_params, "lr": 3e-3, "weight_decay": 1e-2})
            if other_params:
                groups.append({"params": other_params, "lr": 1e-3, "weight_decay": 1e-2})
            opt = torch.optim.AdamW(groups)
            train_loader = DataLoader(TensorDataset(tr["u"], tr["a"], tr["q"], y_tr, m_tr), batch_size=32, shuffle=True)
            val_loader = DataLoader(TensorDataset(va["u"], va["a"], va["q"], y_va, m_va), batch_size=32, shuffle=False)
            best_v = float("inf")
            best_sd = None
            for ep in range(1, eff_epochs + 1):
                model.train()
                for ub, ab, qb, yb, mb in train_loader:
                    ub, ab, qb, yb, mb = ub.to(device), ab.to(device), qb.to(device), yb.to(device), mb.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss, _ = model.compute_training_loss(ub, ab, yb, mb, qb)
                    if torch.isfinite(loss):
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                if ep % 5 == 0 or ep == eff_epochs:
                    model.eval()
                    vs, vc = 0.0, 0
                    with torch.no_grad():
                        for ub, ab, qb, yb, mb in val_loader:
                            ub, ab, qb, yb, mb = ub.to(device), ab.to(device), qb.to(device), yb.to(device), mb.to(device)
                            vl, vst = model.compute_training_loss(ub, ab, yb, mb, qb)
                            vs += float(vst.get("val_loss_clean", vl.item()))
                            vc += 1
                    vavg = vs / max(1, vc)
                    if math.isfinite(vavg) and vavg < best_v:
                        best_v = vavg
                        best_sd = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if best_sd is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    else:
        model = pretrained_model

    model.eval()
    test_id = data["test_id"]
    n_test = min(64, int(test_id["u"].shape[0]))
    id_u0 = test_id["u"][:n_test, 0].to(device)
    id_fp = test_id["forcing_params"][:n_test].to(device) if test_id.get("forcing_params") is not None else None
    gen_e = torch.Generator(device="cpu").manual_seed(4200 + num_sensors)
    eval_noise = noise_std * torch.randn((n_test, h_ep + 1, num_sensors * ch), generator=gen_e)
    drop50 = (torch.rand((n_test, h_ep + 1, num_sensors * ch), generator=gen_e) > 0.5).float()
    blk_mask = torch.ones((n_test, h_ep + 1, num_sensors * ch))
    t0_b = max(1, (h_ep + 1) // 3)
    t1_b = max(t0_b + 1, (2 * (h_ep + 1)) // 3)
    blk_mask[:, t0_b:t1_b, :] = 0.0

    id_res = evaluate_closed_loop_control(
        env, model, method, id_u0, h_ep, num_sensors, noise_std,
        objective="stabilize", forcing_params=id_fp, eval_noise=eval_noise,
        cem_seed=seed * 100 + 1, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20, sensor_coords=sc_dev,
    )
    d50_res = evaluate_closed_loop_control(
        env, model, method, id_u0, h_ep, num_sensors, noise_std,
        objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=eval_noise, eval_drop50_mask=drop50,
        cem_seed=seed * 100 + 4, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20, sensor_coords=sc_dev,
    )
    blk_res = evaluate_closed_loop_control(
        env, model, method, id_u0, h_ep, num_sensors, noise_std,
        objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=eval_noise, eval_drop50_mask=blk_mask,
        cem_seed=seed * 100 + 7, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20, sensor_coords=sc_dev,
    )
    return {
        "id_control": id_res,
        "sensor_dropout_50pct": d50_res,
        "block_blackout_control": blk_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-9 E7 Sensor Aliasing & Sparsity Sweep.")
    parser.add_argument("--env", required=True, choices=["ns2d_turb_switch", "ns2d_jets_switch", "ks1d_burnin"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/wave9_p0_attrib"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    spatial_shape = tuple(int(v) for v in meta["spatial_shape"])
    is_2d = len(spatial_shape) == 2
    env = build_env(args.env, **({"resolution": spatial_shape[0]} if is_2d else {})).to(device)
    epochs = 4 if args.smoke else int(args.epochs)

    pod_phi = _compute_pod_basis(data["train_100"]["u"], max_modes=32)

    # E7b: Placement & Aliasing Audit at matched M_base (16 for 2D so aliasing of [0,21,42,63]^2 vs [0,16,32,48]^2 is directly tested; 8 for 1D)
    m_base = 16 if is_2d else 8
    all_layouts = ["uniform_legacy", "periodic_uniform", "jittered_0", "jittered_1", "jittered_2", "jittered_3", "jittered_4", "pod_qr"]
    neural_layouts = ["uniform_legacy", "jittered_0", "pod_qr"] if args.smoke else ["uniform_legacy", "periodic_uniform", "jittered_0", "jittered_1", "jittered_2", "pod_qr"]

    # Optional pretrained checkpoint on legacy layout (valid when meta["num_sensors"] == m_base)
    pretrained_ph = None
    cp_ph = args.ckpt_dir / f"{args.env}__res_ph_cayley__seed{args.seed}/checkpoint.pt"
    if cp_ph.exists() and int(meta["num_sensors"]) == m_base:
        pretrained_ph, _, _ = _load_ckpt(cp_ph, device)

    e7b_rows: List[Dict[str, Any]] = []
    for lay in all_layouts:
        coords = build_sensor_coords(lay, spatial_shape, m_base, pod_phi)
        obs_audit = audit_layout_observability(coords, spatial_shape, pod_phi)

        # Classical DMDc + Deterministic res_linear_exact evaluated on ALL 8 layouts
        dmdc_res = _fit_and_eval_dmdc_coords(env, args.env, data, coords, m_base, device)
        e7b_rows.append({"layout": lay, "mode": "DMDc_KF_LQR", "num_sensors": m_base, **obs_audit, **dmdc_res})

        lin_res = _train_eval_layout(env, args.env, data, "res_linear_exact", coords, m_base, 0, args.seed, device)
        e7b_rows.append({"layout": lay, "mode": "res_linear_exact", "num_sensors": m_base, **obs_audit, **lin_res})

        if pretrained_ph is not None:
            zs_res = _train_eval_layout(env, args.env, data, "res_ph_cayley", coords, m_base, 0, args.seed, device, pretrained_model=pretrained_ph)
            e7b_rows.append({"layout": lay, "mode": "res_ph_cayley_zeroshot_transfer", "num_sensors": m_base, **obs_audit, **zs_res})

        if lay in neural_layouts:
            ph_res = _train_eval_layout(env, args.env, data, "res_ph_cayley", coords, m_base, epochs, args.seed, device)
            e7b_rows.append({"layout": lay, "mode": "res_ph_cayley_matched", "num_sensors": m_base, **obs_audit, **ph_res})
            print(
                f"[E7b {args.env} s={args.seed}] {lay:18s} | cond={obs_audit['cond_c_phi_pod']:7.2f} | "
                f"alias={obs_audit['aliasing_max_mag_kf4']:.3f} | PH={ph_res['id_control']['paired_gain_pct']:6.2f}% | "
                f"Lin={lin_res['id_control']['paired_gain_pct']:6.2f}% | DMDc={dmdc_res['id_control']['paired_gain_pct']:6.2f}%",
                flush=True,
            )

    # E7a: Sensor Sparsity Curve (jittered_0 grid to prevent aliasing artifacts)
    m_sweep = ([4, 16, 64] if args.smoke else [4, 9, 16, 25, 36, 64]) if is_2d else ([4, 8, 16] if args.smoke else [4, 8, 16, 32])
    e7a_rows: List[Dict[str, Any]] = []
    for m_cnt in m_sweep:
        coords_m = build_sensor_coords("jittered_0", spatial_shape, m_cnt, pod_phi)
        obs_m = audit_layout_observability(coords_m, spatial_shape, pod_phi)
        dmdc_m = _fit_and_eval_dmdc_coords(env, args.env, data, coords_m, m_cnt, device)
        lin_m = _train_eval_layout(env, args.env, data, "res_linear_exact", coords_m, m_cnt, 0, args.seed, device)
        ph_m = _train_eval_layout(env, args.env, data, "res_ph_cayley", coords_m, m_cnt, epochs, args.seed, device)
        e7a_rows.append({"num_sensors": m_cnt, "mode": "DMDc_KF_LQR", **obs_m, **dmdc_m})
        e7a_rows.append({"num_sensors": m_cnt, "mode": "res_linear_exact", **obs_m, **lin_m})
        e7a_rows.append({"num_sensors": m_cnt, "mode": "res_ph_cayley", **obs_m, **ph_m})
        print(
            f"[E7a {args.env} s={args.seed}] M={m_cnt:2d} | cond={obs_m['cond_c_phi_pod']:7.2f} | "
            f"PH={ph_m['id_control']['paired_gain_pct']:6.2f}% (blk={ph_m['block_blackout_control']['paired_gain_pct']:6.2f}%) | "
            f"Lin={lin_m['id_control']['paired_gain_pct']:6.2f}%",
            flush=True,
        )

    out_json = args.out_dir / "e7_sensor_summary.json"
    out_json.write_text(
        json.dumps({"env": args.env, "seed": args.seed, "e7b_placements": e7b_rows, "e7a_sparsity_sweep": e7a_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
