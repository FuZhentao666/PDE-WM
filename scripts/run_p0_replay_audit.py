#!/usr/bin/env python3
"""P0 Audit & Classical Baseline Replay (Wave-7).

Provides:
1. Exact zero-checkpoint replay of ``two_frame_then_hold``, ``DMDc_KF_LQR`` (POD + DMDc + KF + LQR,
   both ``drift=0`` and ``drift=4``), and ``best_const_cross_episode`` (fitted strictly on ``train_100``).
2. Paired ``J0`` exactness check (rtol=1e-4, atol=1e-5) against archived Wave-6 per-seed records when
   replaying archived ``data/generated_v6/*_dataset.pt`` datasets.
3. Closed-loop evaluation across Wave-7 conditions: ``ID``, ``D50`` (IID 50% dropout), ``Blackout``
   (contiguous blackout mask), ``OOD``, ``Drift`` (``test_drift``), ``ZSG`` (``eval_goal_u``), and
   ``ZSG_phys`` (``eval_goal_decorr_u``).
4. Independent NumPy 500-step pseudo-spectral reference stability check (``check_ref500``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from pde_wm.envs.spectral_control_envs import build_env


def _fp_at(fp: torch.Tensor | None, k: int) -> torch.Tensor | None:
    if fp is None:
        return None
    if fp.ndim == 3:
        return fp[:, min(k, fp.shape[1] - 1)]
    return fp


def _summarize_costs(j_unc: torch.Tensor, j_ctrl: torch.Tensor) -> Dict[str, Any]:
    delta_j = j_unc - j_ctrl
    gain = 100.0 * delta_j / j_unc.clamp(min=1e-6)
    b = int(len(j_unc))
    k_worst = max(1, int(math.ceil(0.1 * b)))
    worst10 = float(gain.sort().values[:k_worst].mean().item())
    q25, q75 = torch.quantile(gain.float(), torch.tensor([0.25, 0.75]))
    return {
        "n": b,
        "j0_mean": float(j_unc.mean().item()),
        "j_ctrl_mean": float(j_ctrl.mean().item()),
        "delta_j_abs": float(delta_j.mean().item()),
        "paired_gain_pct": float(gain.mean().item()),
        "median_gain_pct": float(gain.median().item()),
        "worst_10pct_gain_pct": worst10,
        "gain_iqr_across_trajs": float((q75 - q25).item()),
        "se_gain_pct": float((gain.std(unbiased=True) / math.sqrt(max(1, b))).item()) if b > 1 else 0.0,
        "negative_gain_rate": float((j_ctrl > j_unc).float().mean().item()),
        "per_traj_j_unc": [float(v) for v in j_unc.tolist()],
        "per_traj_j_ctrl": [float(v) for v in j_ctrl.tolist()],
        "per_traj_gain_pct": [float(v) for v in gain.tolist()],
    }


def _check_archive_match(
    condition: str,
    j_unc: torch.Tensor,
    gain_pct: torch.Tensor,
    archive_records: List[Dict[str, Any]],
) -> tuple[Optional[bool], List[Dict[str, Any]]]:
    field_map = {
        "ID": "id_control",
        "OOD": "ood_control",
        "D50": "sensor_dropout_50pct",
        "ZSG": "zero_shot_goal_control",
    }
    field = field_map.get(condition)
    if not archive_records or field is None:
        return None, []

    valid_recs = [r for r in archive_records if isinstance(r.get(field), dict) and "per_traj_j_unc" in r[field]]
    if not valid_recs:
        return None, []

    matched = True
    for r in valid_recs:
        j0 = torch.tensor(r[field]["per_traj_j_unc"], dtype=j_unc.dtype)
        if j_unc.shape != j0.shape or not torch.allclose(j_unc, j0, rtol=1e-4, atol=1e-5):
            matched = False
            break

    paired: List[Dict[str, Any]] = []
    if matched:
        for r in valid_recs:
            old = r[field]
            old_gain = torch.tensor(old["per_traj_gain_pct"], dtype=gain_pct.dtype)
            diff = gain_pct - old_gain
            paired.append(
                {
                    "method": r["method"],
                    "seed": r["seed"],
                    "baseline_minus_method_pp": float(diff.mean().item()),
                    "baseline_wins": int((diff > 0).sum().item()),
                    "n": int(len(diff)),
                }
            )
    return matched, paired


@torch.no_grad()
def eval_two_frame_then_hold(
    env,
    env_key: str,
    data: Dict[str, Any],
    archive_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exact two-frame finite-difference action inverse held constant for H-1 steps."""
    if env_key not in ("ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch"):
        return []
    meta = data["meta"]
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    ds_sha = meta.get("dataset_sha256")

    modes = build_env("ns2d_phase", resolution=int(meta["spatial_shape"][0])).ctrl_curls
    D = env.ctrl_curls.flatten(1)
    inverse = torch.linalg.pinv(D)
    if env_key in ("ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch"):
        table = env.observe_sparse(modes[:, None], M, noise_std=0)[0]
        inverse = torch.linalg.pinv(table) @ modes.flatten(1) @ inverse

    dt_step = float(getattr(env, "dt", 0.01)) * float(getattr(env, "substeps", 5))
    cond_specs = [("ID", "test_id", None)]
    if "test_ood" in data:
        cond_specs.append(("OOD", "test_ood", float(meta["ood_param"])))
    if "test_drift" in data and data["test_drift"] is not None:
        cond_specs.append(("Drift", "test_drift", None))

    rows: List[Dict[str, Any]] = []
    for cond_label, split_key, mu_val in cond_specs:
        split = data[split_key]
        initial = split["u"][:, 0]
        count = len(initial)
        a0 = torch.zeros(count, env.action_dim)
        fp = split.get("forcing_params")
        noise = split.get("eval_noise")

        first = env.step(initial, a0, param_override=mu_val, forcing_params=_fp_at(fp, 0))
        if env_key == "ns2d_phase":
            diff = (first - initial).flatten(1)
        else:
            n0 = noise[:, 0] if (noise is not None and noise.ndim == 3) else None
            n1 = noise[:, 1] if (noise is not None and noise.ndim == 3) else None
            y0 = env.observe_sparse(initial, M, noise_std=noise_std, noise_override=n0)[0]
            y1 = env.observe_sparse(first, M, noise_std=noise_std, noise_override=n1)[0]
            diff = y1 - y0
        fixed = (-diff / dt_step @ inverse).clamp(-1.2, 1.2)

        def _roll_from_step1(act_const: torch.Tensor) -> torch.Tensor:
            u = first.clone()
            j = env.compute_step_cost(first, a0)
            for step_k in range(1, H):
                u = env.step(u, act_const, param_override=mu_val, forcing_params=_fp_at(fp, step_k))
                j = j + env.compute_step_cost(u, act_const)
            return j

        j_unc = _roll_from_step1(a0)
        j_ctrl = _roll_from_step1(fixed)
        stats = _summarize_costs(j_unc, j_ctrl)
        gain_t = torch.tensor(stats["per_traj_gain_pct"])
        matched, paired = _check_archive_match(cond_label, j_unc, gain_t, archive_records)
        rows.append(
            {
                "env": env_key,
                "dataset_sha256": ds_sha,
                "baseline": "two_frame_then_hold",
                "condition": cond_label,
                "archive_j0_match": matched,
                "paired_vs_archive": paired,
                **stats,
            }
        )
    return rows


@torch.no_grad()
def eval_best_const_cross_episode(
    env,
    env_key: str,
    data: Dict[str, Any],
    archive_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Train-fitted static constant action minimizing closed-loop cost strictly on ``train_100``."""
    meta = data["meta"]
    H = int(meta["horizon"])
    ds_sha = meta.get("dataset_sha256")
    train = data["train_100"]

    # Sample candidate constant actions without touching val/test splits
    rng = torch.Generator(device="cpu").manual_seed(20261215)
    n_sub = min(32, len(train["u"]))
    u_sub0 = train["u"][:n_sub, 0]
    fp_sub = train.get("forcing_params")
    if fp_sub is not None:
        fp_sub = fp_sub[:n_sub]

    adim = int(env.action_dim)
    cands = [torch.zeros(adim)]
    for i in range(adim):
        for sgn in (-1.2, -0.6, 0.6, 1.2):
            v = torch.zeros(adim)
            v[i] = sgn
            cands.append(v)
    cands.append(torch.full((adim,), 0.6))
    cands.append(torch.full((adim,), -0.6))
    for _ in range(16):
        cands.append((torch.rand(adim, generator=rng) * 2.0 - 1.0) * 1.2)

    best_a = cands[0]
    best_j = float("inf")
    for cand in cands:
        a_batch = cand.unsqueeze(0).expand(n_sub, adim)
        u = u_sub0.clone()
        j = torch.zeros(n_sub)
        for k in range(H):
            u = env.step(u, a_batch, forcing_params=_fp_at(fp_sub, k))
            j = j + env.compute_step_cost(u, a_batch)
        jm = float(j.mean().item())
        if jm < best_j:
            best_j = jm
            best_a = cand

    cond_specs = [("ID", "test_id", None)]
    if "test_ood" in data:
        cond_specs.append(("OOD", "test_ood", float(meta["ood_param"])))
    if "test_drift" in data and data["test_drift"] is not None:
        cond_specs.append(("Drift", "test_drift", None))

    rows: List[Dict[str, Any]] = []
    for cond_label, split_key, mu_val in cond_specs:
        split = data[split_key]
        u0 = split["u"][:, 0]
        b = len(u0)
        fp = split.get("forcing_params")
        zero_a = torch.zeros(b, adim)
        best_a_b = best_a.unsqueeze(0).expand(b, adim)

        u_unc, j_unc = u0.clone(), torch.zeros(b)
        u_ctrl, j_ctrl = u0.clone(), torch.zeros(b)
        for k in range(H):
            fp_k = _fp_at(fp, k)
            u_unc = env.step(u_unc, zero_a, param_override=mu_val, forcing_params=fp_k)
            j_unc = j_unc + env.compute_step_cost(u_unc, zero_a)
            u_ctrl = env.step(u_ctrl, best_a_b, param_override=mu_val, forcing_params=fp_k)
            j_ctrl = j_ctrl + env.compute_step_cost(u_ctrl, best_a_b)

        stats = _summarize_costs(j_unc, j_ctrl)
        gain_t = torch.tensor(stats["per_traj_gain_pct"])
        matched, paired = _check_archive_match(cond_label, j_unc, gain_t, archive_records)
        rows.append(
            {
                "env": env_key,
                "dataset_sha256": ds_sha,
                "baseline": "best_const_cross_episode",
                "condition": cond_label,
                "archive_j0_match": matched,
                "paired_vs_archive": paired,
                **stats,
            }
        )
    return rows


@torch.no_grad()
def eval_dmdc_kf_lqr(
    env,
    env_key: str,
    data: Dict[str, Any],
    archive_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exact POD + DMDc + Kalman Filter + Finite-Horizon LQR baseline strictly fitted on ``train_100``."""
    meta = data["meta"]
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    ds_sha = meta.get("dataset_sha256")
    train = data["train_100"]
    train_n = len(train["u"])

    is_2d = env_key in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    is_jets = env_key in ("ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    d0 = 48 if is_jets else (16 if env_key == "ns2d_phase" else 13)
    weight_q = 0.5 if is_2d else 1.0
    adim = int(env.action_dim)

    u = train["u"].flatten(2).double()
    n = u.shape[-1]
    umat = u.flatten(0, 1)
    if n >= 1024:
        _, _, D = torch.pca_lowrank(umat, q=min(d0 + 12, umat.shape[0], n), center=False, niter=4)
        D = D[:, :d0] * (n ** 0.5)
    else:
        D = torch.linalg.eigh(umat.T @ umat)[1][:, -d0:] * (n ** 0.5)
    z = u @ D / n

    x = torch.cat([z[:, :-1], train["a"].double(), torch.ones(train_n, H, 1, dtype=torch.float64)], dim=2).flatten(0, 1)
    nxt = z[:, 1:].flatten(0, 1)
    weights = torch.linalg.solve(x.T @ x + 1e-4 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ nxt)
    residual = (nxt - x @ weights).view(train_n, H, -1)

    obs_zero = lambda q: env.observe_sparse(q, M, noise_std=0.0)[0]
    site = obs_zero(D.T.reshape(d0, *train["u"].shape[2:]).float()).double().T
    eps = obs_zero(train["u"].flatten(0, 1).float()).double() - z.flatten(0, 1) @ site.T
    variance = eps.square().mean(0) + (noise_std ** 2)

    drift_modes = [0, 4] if (is_jets or env_key == "ns2d_phase") else [0]
    rows: List[Dict[str, Any]] = []

    for drift in drift_modes:
        d = d0 + drift
        A = torch.eye(d, dtype=torch.float64)
        A[:d0, :d0] = weights[:d0].T
        B = torch.zeros(d, adim, dtype=torch.float64)
        B[:d0] = weights[d0:-1].T
        f = torch.zeros(d, dtype=torch.float64)
        f[:d0] = weights[-1]
        C = torch.zeros(M * int(train["u"].shape[2]), d, dtype=torch.float64)
        C[:, :d0] = site
        init = z[:, 0]
        error = residual
        if drift:
            r = residual.mean(1)
            U = torch.linalg.eigh(r.T @ r)[1][:, -drift:]
            A[:d0, d0:] = U
            init = torch.cat([init, r @ U], dim=1)
            error = residual - (r @ U @ U.T)[:, None]
        W = torch.eye(d, dtype=torch.float64) * 1e-8
        W[:d0, :d0] = W[:d0, :d0] + torch.cov(error.flatten(0, 1).T)
        prior = torch.cov(init.T) + torch.eye(d, dtype=torch.float64) * 1e-8

        def _lqr(target: torch.Tensor, q_wt: float, plan_h: int):
            Q = torch.eye(d, dtype=torch.float64) * q_wt
            Q[d0:, d0:] = 0.0
            R = torch.eye(adim, dtype=torch.float64) * (0.01 / float(adim))
            P = torch.zeros_like(Q)
            v = torch.zeros_like(target)
            policy = []
            for _ in range(plan_h):
                P = P + Q
                v = v - target @ Q
                L = torch.linalg.solve(R + B.T @ P @ B, B.T)
                K = L @ P @ A
                vv = v + f @ P
                bias = vv @ L.T
                policy.insert(0, (K, bias))
                v = vv @ (A - B @ K)
                P = A.T @ P @ (A - B @ K)
            return policy

        cond_list: List[tuple[str, str, Optional[float], str]] = [
            ("ID", "test_id", None, "clean"),
            ("D50", "test_id", None, "drop50"),
        ]
        if data["test_id"].get("eval_block_drop_mask") is not None:
            cond_list.append(("Blackout", "test_id", None, "block"))
        if "test_ood" in data:
            cond_list.append(("OOD", "test_ood", float(meta["ood_param"]), "clean"))
        if data.get("test_drift") is not None:
            cond_list.append(("Drift", "test_drift", None, "clean"))
        if data["test_id"].get("eval_goal_u") is not None:
            cond_list.append(("ZSG", "test_id", None, "goal"))
        if data["test_id"].get("eval_goal_decorr_u") is not None:
            cond_list.append(("ZSG_phys", "test_id", None, "goal_phys"))

        horizons_to_run = [("full", H, f"DMDc_KF_LQR_d{d0}_drift{drift}")]
        if H > 6:
            horizons_to_run.append(("h6", 6, f"DMDc_KF_LQR_H6_d{d0}_drift{drift}"))

        for cond_label, split_key, mu_val, mask_mode in cond_list:
            split = data[split_key]
            count = len(split["u"])
            fp = split.get("forcing_params")
            noise_tensor = split.get("eval_noise")

            goal = None
            obj = "stabilize"
            q_wt = weight_q
            if mask_mode == "goal":
                raw_g = split["eval_goal_u"]
                goal = raw_g[:, -1] if raw_g.ndim == split["u"].ndim else raw_g
                obj = "goal"
                q_wt = 1.0
            elif mask_mode == "goal_phys":
                raw_g = split["eval_goal_decorr_u"]
                goal = raw_g[:, -1] if raw_g.ndim == split["u"].ndim else raw_g
                obj = "goal_phys"
                q_wt = 1.0

            target = torch.zeros(count, d, dtype=torch.float64)
            if goal is not None:
                target[:, :d0] = goal.flatten(1).double() @ D / n

            # Shared uncontrolled cost J0 once per condition
            state_z = split["u"][:, 0].clone()
            j_unc = torch.zeros(count)
            zero_act = torch.zeros(count, adim)
            for step_k in range(H):
                state_z = env.step(state_z, zero_act, param_override=mu_val, forcing_params=_fp_at(fp, step_k))
                j_unc = j_unc + env.compute_step_cost(state_z, zero_act, objective=obj, target_state=goal)

            for h_tag, plan_h, base_label in horizons_to_run:
                policy = _lqr(target, q_wt, plan_h)
                state = split["u"][:, 0].clone()
                j_ctrl = torch.zeros(count)
                mean = init.mean(0).expand(count, d).clone()
                P = prior.expand(count, d, d).clone()
                for step_k in range(H):
                    if mask_mode == "drop50" and split.get("eval_drop50_mask") is not None:
                        mask = split["eval_drop50_mask"][:, step_k]
                    elif mask_mode == "block" and split.get("eval_block_drop_mask") is not None:
                        mask = split["eval_block_drop_mask"][:, step_k]
                    else:
                        mask = torch.ones(count, C.shape[0])
                    n_k = noise_tensor[:, step_k] if (noise_tensor is not None and noise_tensor.ndim == 3) else None
                    y, _ = env.observe_sparse(state, M, noise_std, dropout_mask=mask, noise_override=n_k)
                    c = mask[:, :, None].double() * C.unsqueeze(0)
                    pc = P @ c.transpose(1, 2)
                    L = torch.linalg.solve(c @ pc + torch.diag(variance), pc.transpose(1, 2)).transpose(1, 2)
                    mean = mean + ((y.double() - (mean @ C.T) * mask.double())[:, None, :] @ L.transpose(1, 2)).squeeze(1)
                    P = P - L @ c @ P
                    K, bias = policy[step_k] if h_tag == "full" else policy[0]
                    action = (-(mean @ K.T + bias)).clamp(-1.2, 1.2).float()
                    mean = mean @ A.T + action.double() @ B.T + f
                    P = A @ P @ A.T + W
                    state = env.step(state, action, param_override=mu_val, forcing_params=_fp_at(fp, step_k))
                    j_ctrl = j_ctrl + env.compute_step_cost(state, action, objective=obj, target_state=goal)

                stats = _summarize_costs(j_unc, j_ctrl)
                gain_t = torch.tensor(stats["per_traj_gain_pct"])
                matched, paired = _check_archive_match(cond_label, j_unc, gain_t, archive_records)
                rows.append(
                    {
                        "env": env_key,
                        "dataset_sha256": ds_sha,
                        "baseline": base_label,
                        "condition": cond_label,
                        "archive_j0_match": matched,
                        "paired_vs_archive": paired,
                        **stats,
                    }
                )
    return rows


def _run_numpy_ns2d_ref500(
    w_init: np.ndarray,
    forcing: np.ndarray,
    re: float = 100.0,
    dt_sub_pairs: List[tuple[float, int]] | None = None,
) -> Dict[str, Any]:
    N = int(w_init.shape[-1])
    n = int(w_init.shape[0])
    ky = np.fft.fftfreq(N, d=1 / N)[:, None]
    kx = np.fft.rfftfreq(N, d=1 / N)[None, :]
    k2 = kx ** 2 + ky ** 2
    inv_k2 = np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 != 0)
    keep = (kx <= N / 3) & (np.abs(ky) <= N / 3)
    force_hat = np.fft.rfft2(forcing)

    def _adv_and_force(w_hat):
        psi = w_hat * inv_k2
        u = np.fft.irfft2(1j * ky * psi, s=(N, N))
        v = np.fft.irfft2(-1j * kx * psi, s=(N, N))
        wx = np.fft.irfft2(1j * kx * w_hat, s=(N, N))
        wy = np.fft.irfft2(1j * ky * w_hat, s=(N, N))
        return np.fft.rfft2(-(u * wx + v * wy)) * keep + force_hat

    results = {}
    pairs = dt_sub_pairs if dt_sub_pairs is not None else [(0.01, 5), (0.005, 10)]
    for dt, substeps in pairs:
        state = w_init.copy()
        failures = np.zeros(n, int)
        denom = 1 + 0.5 * dt * k2 / re
        numer = 1 - 0.5 * dt * k2 / re
        for step_k in range(500):
            with np.errstate(all="ignore"):
                w_hat = np.fft.rfft2(state)
                for _ in range(substeps):
                    s1 = _adv_and_force(w_hat)
                    pred = (numer * w_hat + dt * s1) / denom
                    s2 = _adv_and_force(pred)
                    w_hat = (numer * w_hat + 0.5 * dt * (s1 + s2)) / denom
                state = np.fft.irfft2(w_hat, s=(N, N))
            failed = ~np.isfinite(state).all(axis=(1, 2))
            failures[(failures == 0) & failed] = step_k + 1
            state[failed] = 0
        results[f"dt{dt}_sub{substeps}"] = {
            "num_trajs": n,
            "steps": 500,
            "num_nonfinite": int((failures > 0).sum()),
            "first_nonfinite_steps": failures.tolist(),
        }
    return results


def run_check_ref500(archived_jets_data: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Independent NumPy 500-step pseudo-spectral reference stability check (seed-1485 + archived ICs)."""
    meta_env = archived_jets_data.get("meta", {}).get("env") if archived_jets_data is not None else None
    is_turb_sw = meta_env == "ns2d_turb_switch"
    re_check = 1000.0 if is_turb_sw else 100.0
    w_scale = 2.0 if is_turb_sw else 1.5
    dt_pairs = [(0.0025, 40), (0.00125, 80)] if is_turb_sw else [(0.01, 5), (0.005, 10)]

    N = 64
    ky = np.fft.fftfreq(N, d=1 / N)[:, None]
    kx = np.fft.rfftfreq(N, d=1 / N)[None, :]
    k2 = kx ** 2 + ky ** 2
    pi = np.pi
    t = np.arange(N) * (2 * pi / N)
    x = t[None, :]
    y = t[:, None]
    rng = np.random.default_rng(1485)
    n = 8
    w = np.fft.irfft2(np.fft.rfft2(rng.normal(size=(n, N, N))) * np.exp(-0.15 * k2) * (k2 > 0), s=(N, N))
    w *= w_scale / w.std(axis=(1, 2), ddof=1, keepdims=True)
    py, px = rng.uniform(0, 2 * pi, (2, n, 1, 1))
    amp = rng.uniform(0.8, 1.3, (n, 1, 1))
    forcing = -amp * 4 * (np.cos(4 * y + py) + 0.5 * np.cos(4 * x + px))
    out: Dict[str, Any] = {"fresh_seed1485": _run_numpy_ns2d_ref500(w, forcing, re=re_check, dt_sub_pairs=dt_pairs)}

    if archived_jets_data is not None and "test_id" in archived_jets_data:
        test_id = archived_jets_data["test_id"]
        w_arch = test_id["u"][:8, 0, 0].cpu().numpy().astype(np.float64)
        fp = test_id.get("forcing_params")
        if fp is not None:
            fp0 = fp[:8, 0] if fp.ndim == 3 else fp[:8]
            fp_np = fp0.cpu().numpy().astype(np.float64)
            n_a, n_grid = w_arch.shape[0], w_arch.shape[-1]
            t_a = np.arange(n_grid) * (2 * pi / n_grid)
            xa = t_a[None, :]
            ya = t_a[:, None]
            py_a = fp_np[:, 0:1, None]
            px_a = fp_np[:, 1:2, None]
            amp_a = fp_np[:, 2:3, None]
            forcing_a = -amp_a * 4 * (np.cos(4 * ya + py_a) + 0.5 * np.cos(4 * xa + px_a))
        else:
            forcing_a = np.zeros_like(w_arch)
        out["archived_test_id_8"] = _run_numpy_ns2d_ref500(w_arch, forcing_a, re=re_check, dt_sub_pairs=dt_pairs)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-7 P0 Replay Audit & Classical Baselines.")
    parser.add_argument("--datasets", type=Path, nargs="+", required=True)
    parser.add_argument("--archive-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave7_p0"))
    parser.add_argument("--run-ref500", action="store_true")
    parser.add_argument("--require-j0-match", action="store_true")
    parser.add_argument("--skip-best-const", action="store_true")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    archive_all: List[Dict[str, Any]] = []
    if args.archive_json is not None and args.archive_json.exists():
        raw_arch = json.loads(args.archive_json.read_text(encoding="utf-8"))
        for rows in raw_arch.values():
            archive_all.extend(rows)

    all_rows: List[Dict[str, Any]] = []
    j0_mismatches = []
    archived_jets_data = None
    for ds_path in args.datasets:
        data = torch.load(ds_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        env_key = meta["env"]
        if env_key in ("ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch") and (
            archived_jets_data is None or env_key == "ns2d_turb_switch"
        ):
            archived_jets_data = data
        is_2d = env_key in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
        env_kwargs = {"resolution": meta["spatial_shape"][0]} if is_2d else {}
        env = build_env(env_key, **env_kwargs)

        arch_recs = [
            r
            for r in archive_all
            if r.get("env") == env_key and r.get("method") in ("ph_wm_cayley", "unconstrained_rssm", "ph_wm_fixed_gain", "ph_wm_no_history")
        ]

        rows_ds = []
        rows_ds.extend(eval_two_frame_then_hold(env, env_key, data, arch_recs))
        rows_ds.extend(eval_dmdc_kf_lqr(env, env_key, data, arch_recs))
        if not args.skip_best_const:
            rows_ds.extend(eval_best_const_cross_episode(env, env_key, data, arch_recs))

        for row in rows_ds:
            if row["archive_j0_match"] is False:
                j0_mismatches.append((env_key, row["baseline"], row["condition"]))
            print(
                f"[P0] {env_key} | {row['baseline']} | {row['condition']} | "
                f"gain={row['paired_gain_pct']:.2f}% (w10={row['worst_10pct_gain_pct']:.2f}%, "
                f"J0={row['j0_mean']:.4f}, Jc={row['j_ctrl_mean']:.4f}, dJ={row['delta_j_abs']:.4f}, "
                f"arch_match={row['archive_j0_match']})",
                flush=True,
            )
            all_rows.append(row)

    ref500 = run_check_ref500(archived_jets_data=archived_jets_data) if args.run_ref500 else {}
    if ref500:
        print("[P0 ref500]", json.dumps(ref500), flush=True)

    summary_rows = [
        {k: v for k, v in r.items() if not k.startswith("per_traj_") and k != "paired_vs_archive"}
        for r in all_rows
    ]
    payload = {
        "summary": summary_rows,
        "full_results": all_rows,
        "ref500": ref500,
        "j0_mismatches": j0_mismatches,
    }
    json_path = args.out_dir / "p0_replay_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if summary_rows:
        headers = ["env", "baseline", "condition", "n", "j0_mean", "j_ctrl_mean", "delta_j_abs", "paired_gain_pct", "worst_10pct_gain_pct", "negative_gain_rate", "archive_j0_match"]
        md_lines = [
            "# Wave-7 P0 Classical Baseline & Archive Replay Summary",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in summary_rows:
            vals = [f"{r[h]:.4f}" if isinstance(r[h], float) else ("N/A" if r[h] is None else str(r[h])) for h in headers]
            md_lines.append("| " + " | ".join(vals) + " |")
        md_path = args.out_dir / "p0_replay_summary.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"Saved -> {json_path} and {md_path}")

    if args.require_j0_match and j0_mismatches:
        print(f"[ERROR] Archived Wave-6 J0 mismatch detected: {j0_mismatches}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
