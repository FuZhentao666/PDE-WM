#!/usr/bin/env python3
"""Wave-9 E4 + Theorem 1 + Figure 1/2 Audit: 100/500-step True Active Closed-Loop MPC.

Measures:
1. True active closed-loop PureGrad MPC performance across H=20, H=100 (N=64) and H=500 (N=32)
   under non-stationary forcing schedules (`multi_jump` and continuous `drift`).
2. Separate physical blowup rate, latent blowup rate, first failure step, control effort, and
   physical-field reconstruction Rel-L2 + radial energy spectra E(k) at t=20, 100, 500 (Figure 2).
3. Formal Theorem 1 discrete power-balance residual, finite-horizon latent energy bound ratio
   H_T / (H_0 + (h / (4 alpha)) sum ||b_k||^2), and Kalman assimilation energy jump Delta H_assim.
4. Full 100-step forcing-switch + blackout timeline telemetry for Figure 1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel, fit_pod_dmdc_anchor
from pde_wm.planners.latent_mpc import GradientHybridLatentMPC
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything
from scripts.run_pdebench_eval import _load_ckpt


def _radial_energy_spectrum(u: torch.Tensor) -> List[float]:
    """Compute batch-averaged 1D/2D spatial power spectrum E(k)."""
    with torch.no_grad():
        x = u.float()
        if x.ndim == 3:
            spec = torch.fft.rfft(x, dim=-1).abs().square().mean(dim=(0, 1))
            n_bins = min(16, int(spec.shape[0]))
            return [float(v) for v in spec[:n_bins].detach().cpu().tolist()]
        res = int(x.shape[-1])
        w_hat = torch.fft.rfft2(x, dim=(-2, -1)).abs().square().mean(dim=(0, 1))
        ky = torch.fft.fftfreq(res, d=1.0 / res, device=x.device).view(res, 1)
        kx = torch.fft.rfftfreq(res, d=1.0 / res, device=x.device).view(1, res // 2 + 1)
        kr = torch.sqrt(kx.square() + ky.square()).round().long()
        k_max = min(16, res // 2)
        out = []
        for kb in range(k_max + 1):
            mask = kr == kb
            if bool(mask.any()):
                out.append(float(w_hat[mask].mean().item()))
            else:
                out.append(0.0)
        return out


def _sample_forcing_and_noise(
    env,
    env_name: str,
    batch_size: int,
    horizon: int,
    noise_std: float,
    num_sensors: int,
    schedule_mode: str,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor | None, torch.Tensor]:
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    obs_dim = int(num_sensors * env.channels)
    eval_noise = float(noise_std) * torch.randn(batch_size, horizon + 1, obs_dim, generator=g_cpu)
    eval_noise = eval_noise.to(device)
    if not hasattr(env, "sample_forcing_schedule"):
        return None, eval_noise

    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed + 17)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 17)
        fp_seq, _ = env.sample_forcing_schedule(batch_size, horizon, device=device, mode=schedule_mode)
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return fp_seq, eval_noise


@torch.no_grad()
def _fit_dmdc_lqr_controller(env, env_name: str, train_split: Dict[str, torch.Tensor], meta: Dict[str, Any]):
    u_tr = train_split["u"].flatten(2).double()
    a_tr = train_split["a"].double()
    n_tr = int(u_tr.shape[0])
    h_tr = int(a_tr.shape[1])
    nx = int(u_tr.shape[-1])
    adim = int(env.action_dim)
    m_sens = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    is_2d = env_name in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    is_jets = env_name in ("ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    d0 = 48 if is_jets else (16 if env_name == "ns2d_phase" else 13)
    weight_q = 0.5 if is_2d else 1.0
    drift = 4 if (is_jets or env_name == "ns2d_phase") else 0

    umat = u_tr.flatten(0, 1)
    if nx >= 1024:
        _, _, d_mat = torch.pca_lowrank(umat, q=min(d0 + 12, umat.shape[0], nx), center=False, niter=4)
        d_mat = d_mat[:, :d0] * math.sqrt(float(nx))
    else:
        d_mat = torch.linalg.eigh(umat.T @ umat)[1][:, -d0:] * math.sqrt(float(nx))
    z = (u_tr @ d_mat) / float(nx)

    x_mat = torch.cat([z[:, :-1], a_tr, torch.ones(n_tr, h_tr, 1, dtype=torch.float64)], dim=2).flatten(0, 1)
    nxt = z[:, 1:].flatten(0, 1)
    w_fit = torch.linalg.solve(x_mat.T @ x_mat + 1e-4 * torch.eye(x_mat.shape[1], dtype=torch.float64), x_mat.T @ nxt)
    residual = (nxt - x_mat @ w_fit).view(n_tr, h_tr, -1)

    obs_dev = env.device if hasattr(env, "device") else next(env.buffers()).device
    obs_zero = lambda q: env.observe_sparse(q.to(obs_dev), m_sens, noise_std=0.0)[0].cpu()
    site = obs_zero(d_mat.T.reshape(d0, *train_split["u"].shape[2:]).float()).double().T
    eps = obs_zero(train_split["u"].flatten(0, 1).float()).double() - z.flatten(0, 1) @ site.T
    variance = eps.square().mean(0) + (noise_std ** 2)

    d = d0 + drift
    a_mat = torch.eye(d, dtype=torch.float64)
    a_mat[:d0, :d0] = w_fit[:d0].T
    b_mat = torch.zeros(d, adim, dtype=torch.float64)
    b_mat[:d0] = w_fit[d0:-1].T
    f_vec = torch.zeros(d, dtype=torch.float64)
    f_vec[:d0] = w_fit[-1]
    c_mat = torch.zeros(m_sens * int(train_split["u"].shape[2]), d, dtype=torch.float64)
    c_mat[:, :d0] = site
    init = z[:, 0]
    error = residual
    if drift:
        r_m = residual.mean(1)
        u_eig = torch.linalg.eigh(r_m.T @ r_m)[1][:, -drift:]
        a_mat[:d0, d0:] = u_eig
        init = torch.cat([init, r_m @ u_eig], dim=1)
        error = residual - (r_m @ u_eig @ u_eig.T)[:, None]
    w_cov = torch.eye(d, dtype=torch.float64) * 1e-8
    w_cov[:d0, :d0] = w_cov[:d0, :d0] + torch.cov(error.flatten(0, 1).T)
    prior = torch.cov(init.T) + torch.eye(d, dtype=torch.float64) * 1e-8

    q_lqr = torch.eye(d, dtype=torch.float64) * weight_q
    q_lqr[d0:, d0:] = 0.0
    r_lqr = torch.eye(adim, dtype=torch.float64) * (0.01 / float(adim))
    p_lqr = torch.zeros_like(q_lqr)
    v_lqr = torch.zeros(d, dtype=torch.float64)
    policy = []
    for _ in range(6):
        p_lqr = p_lqr + q_lqr
        l_mat = torch.linalg.solve(r_lqr + b_mat.T @ p_lqr @ b_mat, b_mat.T)
        k_gain = l_mat @ p_lqr @ a_mat
        vv = v_lqr + f_vec @ p_lqr
        bias = vv @ l_mat.T
        policy.insert(0, (k_gain, bias))
        v_lqr = vv @ (a_mat - b_mat @ k_gain)
        p_lqr = a_mat.T @ p_lqr @ (a_mat - b_mat @ k_gain)

    return {
        "d0": d0,
        "d": d,
        "A": a_mat,
        "B": b_mat,
        "f": f_vec,
        "C": c_mat,
        "D_pod": d_mat,
        "nx": nx,
        "W": w_cov,
        "prior": prior,
        "init_mean": init.mean(0),
        "var": variance,
        "K0": policy[0][0],
        "bias0": policy[0][1],
        "m_sens": m_sens,
        "noise_std": noise_std,
    }


def _eval_dmdc_long(
    env,
    ctrl_spec: Dict[str, Any],
    u0: torch.Tensor,
    fp_seq: torch.Tensor | None,
    eval_noise: torch.Tensor,
    j_unc_checkpoints: Dict[int, torch.Tensor],
    horizon: int,
    checkpoints: List[int],
    blk_window: Tuple[int, int] | None = None,
) -> Dict[str, Any]:
    b = int(u0.shape[0])
    device = u0.device
    d = ctrl_spec["d"]
    d0 = ctrl_spec["d0"]
    a_mat = ctrl_spec["A"]
    b_mat = ctrl_spec["B"]
    f_vec = ctrl_spec["f"]
    c_mat = ctrl_spec["C"]
    d_pod = ctrl_spec["D_pod"]
    nx = ctrl_spec["nx"]
    w_cov = ctrl_spec["W"]
    r_diag = torch.diag(ctrl_spec["var"])
    k0, bias0 = ctrl_spec["K0"], ctrl_spec["bias0"]

    st = u0.clone()
    mean = ctrl_spec["init_mean"].expand(b, d).clone()
    p_cov = ctrl_spec["prior"].expand(b, d, d).clone()
    init_e = env.compute_functionals(st)[:, 0]
    j_cum = torch.zeros(b, device=device)
    effort_sq = torch.zeros(b, device=device)
    first_fail = torch.full((b,), -1, dtype=torch.long, device=device)
    phys_blow = torch.zeros(b, dtype=torch.bool, device=device)
    lat_blow = torch.zeros(b, dtype=torch.bool, device=device)

    gains_at_cp: Dict[str, Any] = {}
    spectra_at_cp: Dict[str, Any] = {}
    rel_l2_at_cp: Dict[str, Any] = {}
    traj0_enstrophy = []

    with torch.no_grad():
        for k in range(horizon):
            m_k = torch.ones(b, c_mat.shape[0], device=device)
            if blk_window is not None and blk_window[0] <= k < blk_window[1]:
                m_k.zero_()
            yk, mk = env.observe_sparse(
                st,
                num_sensors=ctrl_spec["m_sens"],
                noise_std=ctrl_spec["noise_std"],
                dropout_mask=m_k,
                noise_override=eval_noise[:, k],
            )
            yk_c = yk.cpu().double()
            mk_c = mk.cpu().double()
            c_m = mk_c[:, :, None] * c_mat.unsqueeze(0)
            pc = p_cov @ c_m.transpose(1, 2)
            l_kf = torch.linalg.solve(c_m @ pc + r_diag + torch.diag_embed(1.0 - mk_c), pc.transpose(1, 2)).transpose(
                1, 2
            )
            mean = mean + ((yk_c - (mean @ c_mat.T) * mk_c)[:, None, :] @ l_kf.transpose(1, 2)).squeeze(1)
            p_cov = p_cov - l_kf @ c_m @ p_cov
            act = (-(mean @ k0.T + bias0)).clamp(-1.2, 1.2).float().to(device)
            mean = mean @ a_mat.T + act.cpu().double() @ b_mat.T + f_vec
            p_cov = a_mat @ p_cov @ a_mat.T + w_cov

            fp_k = fp_seq[:, k] if (fp_seq is not None and fp_seq.ndim == 3) else fp_seq
            st = env.step(st, act, forcing_params=fp_k)
            j_cum = j_cum + env.compute_step_cost(st, act)
            effort_sq = effort_sq + act.square().mean(dim=-1)

            e_k = env.compute_functionals(st)[:, 0]
            traj0_enstrophy.append(float(e_k[0].item()))
            p_bad = (~torch.isfinite(st.reshape(b, -1)).all(dim=-1)) | (~torch.isfinite(j_cum)) | (e_k > 100.0 * init_e.clamp(min=1.0))
            l_bad = (~torch.isfinite(mean.to(device))) | (mean.to(device).abs() > 100.0)
            l_bad_any = l_bad.any(dim=-1)
            phys_blow = phys_blow | p_bad
            lat_blow = lat_blow | l_bad_any
            just_failed = (first_fail < 0) & (p_bad | l_bad_any)
            first_fail = torch.where(just_failed, torch.full_like(first_fail, k + 1), first_fail)

            step_num = k + 1
            if step_num in checkpoints:
                ju = j_unc_checkpoints[step_num]
                g = (ju - j_cum) / ju.clamp(min=1e-6) * 100.0
                k_w = max(1, int(math.ceil(0.1 * b)))
                gains_at_cp[str(step_num)] = {
                    "paired_gain_pct": float(g.mean().item()),
                    "worst_10pct_gain_pct": float(g.sort().values[:k_w].mean().item()),
                    "negative_gain_rate": float((j_cum > ju).float().mean().item()),
                    "per_traj_gain_pct": [float(v) for v in g.detach().cpu().tolist()],
                }
                u_pred = (mean[:, :d0].cpu().double() @ d_pod.T).float().view_as(st).to(device)
                diff_n = (u_pred - st).reshape(b, -1).norm(dim=-1)
                true_n = st.reshape(b, -1).norm(dim=-1).clamp(min=1e-6)
                rel_l2_at_cp[str(step_num)] = float((diff_n / true_n).mean().item())
                spectra_at_cp[str(step_num)] = {
                    "phys_spectrum": _radial_energy_spectrum(st),
                    "pred_spectrum": _radial_energy_spectrum(u_pred),
                }

    fail_steps = [int(v) for v in first_fail.cpu().tolist() if v >= 0]
    return {
        "method": "DMDc_KF_LQR",
        "horizon": horizon,
        "num_trajs": b,
        "gains_by_step": gains_at_cp,
        "phys_rel_l2_by_step": rel_l2_at_cp,
        "spectra_by_step": spectra_at_cp,
        "phys_blowup_rate": float(phys_blow.float().mean().item()),
        "latent_blowup_rate": float(lat_blow.float().mean().item()),
        "first_failure_step_min": min(fail_steps) if fail_steps else None,
        "mean_action_sq": float((effort_sq / max(1, horizon)).mean().item()),
        "traj0_enstrophy": traj0_enstrophy,
    }


def _eval_neural_long(
    env,
    model: PortHamiltonianPDEWorldModel,
    method: str,
    u0: torch.Tensor,
    fp_seq: torch.Tensor | None,
    eval_noise: torch.Tensor,
    j_unc_checkpoints: Dict[int, torch.Tensor],
    horizon: int,
    num_sensors: int,
    noise_std: float,
    checkpoints: List[int],
    blk_window: Tuple[int, int] | None = None,
) -> Dict[str, Any]:
    b = int(u0.shape[0])
    device = u0.device
    mpc = GradientHybridLatentMPC(
        action_dim=env.action_dim,
        horizon=6,
        cem_samples=0,
        cem_iters=0,
        cem_elites=1,
        grad_steps=20,
        grad_lr=0.15,
        action_bound=1.2,
    )
    energy_scale = 0.5 if int(getattr(env, "spatial_dim", 1)) == 2 else 1.0
    if getattr(model, "pod_anchored", False) and getattr(model, "decoder", None) is None:
        field_cost_fn = lambda z_traj: (energy_scale * z_traj.square().sum(dim=-1)).mean(dim=-1)
    else:
        field_cost_fn = lambda z_traj: (
            energy_scale * model.decode(z_traj.reshape(-1, model.latent_dim)).reshape(z_traj.shape[0], z_traj.shape[1], -1).square().mean(dim=-1)
        ).mean(dim=-1)

    st = u0.clone()
    init_e = env.compute_functionals(st)[:, 0]
    j_cum = torch.zeros(b, device=device)
    effort_sq = torch.zeros(b, device=device)
    first_fail = torch.full((b,), -1, dtype=torch.long, device=device)
    phys_blow = torch.zeros(b, dtype=torch.bool, device=device)
    lat_blow = torch.zeros(b, dtype=torch.bool, device=device)

    m0_mask = torch.ones(b, int(num_sensors * env.channels), device=device)
    y0, m0 = env.observe_sparse(st, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=m0_mask, noise_override=eval_noise[:, 0])
    with torch.no_grad():
        mu_b, state_b, w_b = model.belief_init_online(y0, m0)

    warm_seq = None
    prev_act = torch.zeros(b, env.action_dim, device=device)
    gains_at_cp: Dict[str, Any] = {}
    spectra_at_cp: Dict[str, Any] = {}
    rel_l2_at_cp: Dict[str, Any] = {}
    delta_h_assim_list: List[float] = []
    traj0_enstrophy: List[float] = []
    traj0_act_norm: List[float] = []
    traj0_belief_err: List[float] = []
    traj0_mask_avail: List[float] = []
    exec_actions: List[torch.Tensor] = []

    for k in range(horizon):
        with torch.no_grad():
            if k > 0:
                m_k = torch.ones(b, int(num_sensors * env.channels), device=device)
                if blk_window is not None and blk_window[0] <= k < blk_window[1]:
                    m_k.zero_()
                yk, mk = env.observe_sparse(
                    st, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=m_k, noise_override=eval_noise[:, k]
                )
                w_lat = model.belief_filter.project_disturbance(w_b) if (model.use_disturbance_port and w_b is not None) else None
                mu_pr, _ = model.dynamics.forward_step(mu_b, prev_act, w_dist=w_lat, return_aux=False)
                mu_b, state_b, w_b = model.belief_step_online(mu_b, state_b, prev_act, yk, mk, w_prev=w_b)
                if bool(torch.isfinite(mu_b).all() and torch.isfinite(mu_pr).all()):
                    dh_a = (model.hamiltonian(mu_b) - model.hamiltonian(mu_pr)).abs().mean().item()
                    delta_h_assim_list.append(float(dh_a))
                traj0_mask_avail.append(float(mk[0].mean().item()))
            else:
                traj0_mask_avail.append(1.0)

        if getattr(model, "use_disturbance_port", False) and w_b is not None:
            w_fixed = w_b.detach()
            rfn = lambda z_in, a_in, _w=w_fixed: model.rollout_latent(z_in, a_in, w_dist=_w)
        else:
            rfn = model.rollout_latent

        act, _, a_opt_seq = mpc.plan_step(
            mu_b,
            rollout_fn=rfn,
            readout_fn=model.predict_observables,
            field_cost_fn=field_cost_fn,
            objective="stabilize",
            return_seq=True,
            warm_start=warm_seq,
        )
        warm_seq = torch.cat([a_opt_seq[:, 1:], a_opt_seq.new_zeros((b, 1, env.action_dim))], dim=1)
        prev_act = act
        exec_actions.append(act.detach())

        with torch.no_grad():
            fp_k = fp_seq[:, k] if (fp_seq is not None and fp_seq.ndim == 3) else fp_seq
            st = env.step(st, act, forcing_params=fp_k)
            j_cum = j_cum + env.compute_step_cost(st, act)
            effort_sq = effort_sq + act.square().mean(dim=-1)

            e_k = env.compute_functionals(st)[:, 0]
            traj0_enstrophy.append(float(e_k[0].item()))
            traj0_act_norm.append(float(act[0].norm().item()))
            z_true0 = model.encode_privileged(st[:1])
            b_err0 = (mu_b[:1] - z_true0).norm() / z_true0.norm().clamp(min=1e-6)
            traj0_belief_err.append(float(b_err0.item()) if bool(torch.isfinite(b_err0)) else 100.0)

            p_bad = (~torch.isfinite(st.reshape(b, -1)).all(dim=-1)) | (~torch.isfinite(j_cum)) | (e_k > 100.0 * init_e.clamp(min=1.0))
            l_bad = ((~torch.isfinite(mu_b)) | (mu_b.abs() > 100.0)).any(dim=-1)
            phys_blow = phys_blow | p_bad
            lat_blow = lat_blow | l_bad
            just_failed = (first_fail < 0) & (p_bad | l_bad)
            first_fail = torch.where(just_failed, torch.full_like(first_fail, k + 1), first_fail)

            step_num = k + 1
            if step_num in checkpoints:
                ju = j_unc_checkpoints[step_num]
                g = (ju - j_cum) / ju.clamp(min=1e-6) * 100.0
                k_w = max(1, int(math.ceil(0.1 * b)))
                gains_at_cp[str(step_num)] = {
                    "paired_gain_pct": float(g.mean().item()) if bool(torch.isfinite(g).all()) else float("nan"),
                    "worst_10pct_gain_pct": float(g.sort().values[:k_w].mean().item()),
                    "negative_gain_rate": float((j_cum > ju).float().mean().item()),
                    "per_traj_gain_pct": [float(v) for v in g.detach().cpu().tolist()],
                }
                u_pred = model.decode(mu_b)
                diff_n = (u_pred - st).reshape(b, -1).norm(dim=-1)
                true_n = st.reshape(b, -1).norm(dim=-1).clamp(min=1e-6)
                rl2 = (diff_n / true_n).mean()
                rel_l2_at_cp[str(step_num)] = float(rl2.item()) if bool(torch.isfinite(rl2)) else float("nan")
                spectra_at_cp[str(step_num)] = {
                    "phys_spectrum": _radial_energy_spectrum(st),
                    "pred_spectrum": _radial_energy_spectrum(u_pred) if bool(torch.isfinite(u_pred).all()) else [],
                }

    # Theorem 1 Exact Latent Prediction Bound Verification on Open-Loop Rollout of Executed Actions
    theorem1 = {}
    if getattr(model, "integrator", "") == "cayley" and getattr(model, "pod_anchored", False):
        with torch.no_grad():
            z_ol = model.encode_privileged(u0).float()
            h0 = 0.5 * z_ol.square().sum(dim=-1)
            sum_b2 = torch.zeros(b, device=device)
            max_pwr_res = 0.0
            max_bound_ratio = 0.0
            h_dt = float(model.dt_default)
            alpha = float(model.alpha_diss)
            for k in range(horizon):
                ak = exec_actions[k]
                z_ol, aux = model.dynamics.forward_step(z_ol, ak, return_aux=True)
                if not bool(torch.isfinite(z_ol).all()):
                    max_bound_ratio = float("inf")
                    break
                max_pwr_res = max(max_pwr_res, float(aux.get("power_residual", 0.0)))
                # Exact per-sample ||b_k||^2 reconstruction via forward_step's anchored terms
                z_prev = z_ol
                _ = z_prev
                sum_b2 = sum_b2 + aux.get("b_norm_sq_sample", aux.get("b_norm_sq", 0.0))
                ht = 0.5 * z_ol.square().sum(dim=-1)
                rhs_bound = h0 + (h_dt / (4.0 * max(alpha, 1e-8))) * sum_b2
                ratio = (ht / rhs_bound.clamp(min=1e-8)).amax()
                max_bound_ratio = max(max_bound_ratio, float(ratio.item()))
            theorem1 = {
                "max_power_balance_residual": max_pwr_res,
                "max_bound_ratio_H_over_RHS": max_bound_ratio,
                "bound_satisfied": bool(math.isfinite(max_bound_ratio) and max_bound_ratio <= 1.0001),
            }

    fail_steps = [int(v) for v in first_fail.cpu().tolist() if v >= 0]
    dh_t = torch.tensor(delta_h_assim_list) if delta_h_assim_list else torch.zeros(1)
    return {
        "method": method,
        "horizon": horizon,
        "num_trajs": b,
        "gains_by_step": gains_at_cp,
        "phys_rel_l2_by_step": rel_l2_at_cp,
        "spectra_by_step": spectra_at_cp,
        "phys_blowup_rate": float(phys_blow.float().mean().item()),
        "latent_blowup_rate": float(lat_blow.float().mean().item()),
        "first_failure_step_min": min(fail_steps) if fail_steps else None,
        "mean_action_sq": float((effort_sq / max(1, horizon)).mean().item()),
        "theorem1_openloop": theorem1,
        "assim_delta_h": {
            "mean": float(dh_t.mean().item()),
            "p95": float(torch.quantile(dh_t, 0.95).item()),
            "max": float(dh_t.max().item()),
        },
        "traj0_timeline": {
            "enstrophy": traj0_enstrophy,
            "action_norm": traj0_act_norm,
            "belief_rel_err": traj0_belief_err,
            "mask_avail": traj0_mask_avail,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-9 E4 Long Closed-Loop (100/500-step) & Theorem 1 Audit.")
    parser.add_argument("--env", required=True, choices=["ns2d_turb_switch", "ns2d_jets_switch", "ks1d_burnin"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/wave9_p0_attrib"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizons", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--schedules", nargs="+", default=["multi_jump", "drift"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "res_linear_exact",
            "DMDc_KF_LQR",
            "res_ph_cayley",
            "res_ph_exp_nosat",
            "res_free_exp_sat",
            "res_free_exp_nosat",
            "res_free_lowrank",
            "res_gru_rssm",
        ],
    )
    parser.add_argument("--n-h100", type=int, default=64)
    parser.add_argument("--n-h500", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = args.env in ("ns2d_turb_switch", "ns2d_jets_switch")
    env = build_env(args.env, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    num_sensors = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    test_u0_all = data["test_id"]["u"][:, 0].to(device)

    horizons = [16] if args.smoke else [int(h) for h in args.horizons]
    schedules = [args.schedules[0]] if (not hasattr(env, "sample_forcing_schedule")) else list(args.schedules)
    if not hasattr(env, "sample_forcing_schedule"):
        schedules = ["stationary"]

    dmdc_spec = _fit_dmdc_lqr_controller(env, args.env, data["train_100"], meta) if "DMDc_KF_LQR" in args.methods else None
    loaded_models: Dict[str, PortHamiltonianPDEWorldModel] = {}
    for m in args.methods:
        if m == "DMDc_KF_LQR":
            continue
        use_seed = 42 if m in ("res_linear_exact", "res_zero_exp_sat", "res_zero_imp_nosat") else args.seed
        cp = args.ckpt_dir / f"{args.env}__{m}__seed{use_seed}" / "checkpoint.pt"
        if cp.exists():
            mod, _, _ = _load_ckpt(cp, device)
            loaded_models[m] = mod
        else:
            print(f"[WARN] Missing checkpoint {cp}, skipping {m}", flush=True)

    records: List[Dict[str, Any]] = []
    fig1_export: Dict[str, Any] = {}
    fig2_export: Dict[str, Any] = {}

    for sched in schedules:
        for h_long in horizons:
            n_eval = 4 if args.smoke else (args.n_h100 if h_long <= 100 else args.n_h500)
            n_eval = min(n_eval, int(test_u0_all.shape[0]))
            u0 = test_u0_all[:n_eval]
            fp_seq, eval_noise = _sample_forcing_and_noise(
                env, args.env, n_eval, h_long, noise_std, num_sensors, sched, device, seed=9100 + h_long
            )
            cps = sorted({c for c in (20, 100, h_long) if c <= h_long})
            u_unc = u0.clone()
            j_unc = torch.zeros(n_eval, device=device)
            zero_a = torch.zeros(n_eval, env.action_dim, device=device)
            j_unc_cp: Dict[int, torch.Tensor] = {}
            unc_spectra: Dict[str, Any] = {}
            unc_traj0_e: List[float] = []
            with torch.no_grad():
                for k in range(h_long):
                    fp_k = fp_seq[:, k] if (fp_seq is not None and fp_seq.ndim == 3) else fp_seq
                    u_unc = env.step(u_unc, zero_a, forcing_params=fp_k)
                    j_unc = j_unc + env.compute_step_cost(u_unc, zero_a)
                    unc_traj0_e.append(float(env.compute_functionals(u_unc[:1])[0, 0].item()))
                    if (k + 1) in cps:
                        j_unc_cp[k + 1] = j_unc.clone()
                        unc_spectra[str(k + 1)] = _radial_energy_spectrum(u_unc)

            if h_long <= 100:
                fig1_export[f"{sched}_h{h_long}_uncontrolled"] = {
                    "enstrophy": unc_traj0_e,
                    "forcing_traj0": fp_seq[0].detach().cpu().tolist() if fp_seq is not None else [],
                }
                fig2_export[f"{sched}_h{h_long}_uncontrolled"] = unc_spectra

            if dmdc_spec is not None:
                res_d = _eval_dmdc_long(env, dmdc_spec, u0, fp_seq, eval_noise, j_unc_cp, h_long, cps)
                res_d["schedule"] = sched
                res_d["seed"] = args.seed
                records.append(res_d)

            for m, mod in loaded_models.items():
                res_m = _eval_neural_long(
                    env, mod, m, u0, fp_seq, eval_noise, j_unc_cp, h_long, num_sensors, noise_std, cps
                )
                res_m["schedule"] = sched
                res_m["seed"] = args.seed
                t1 = res_m.get("theorem1_openloop", {})
                g_h = res_m["gains_by_step"].get(str(h_long), {}).get("paired_gain_pct", float("nan"))
                print(
                    f"[E4 {args.env} {sched} H={h_long} seed={args.seed}] {m:18s} | "
                    f"gain={g_h:6.2f}% | phys_bu={res_m['phys_blowup_rate']:.3f} | "
                    f"lat_bu={res_m['latent_blowup_rate']:.3f} | thm1={t1.get('max_bound_ratio_H_over_RHS', 'N/A')}",
                    flush=True,
                )
                if h_long <= 100:
                    fig1_export[f"{sched}_h{h_long}_{m}"] = res_m.pop("traj0_timeline", {})
                else:
                    res_m.pop("traj0_timeline", None)
                fig2_export[f"{sched}_h{h_long}_{m}"] = res_m.get("spectra_by_step", {})
                records.append(res_m)

            # Explicit Figure 1 blackout + switch diagnostic trace at H=100 (t=40..50 blackout)
            if h_long == 100 and sched == schedules[0] and not args.smoke:
                blk = (40, 50)
                for m_fig in [k for k in ("res_ph_cayley", "res_linear_exact", "res_ph_no_history") if k in loaded_models]:
                    r_blk = _eval_neural_long(
                        env,
                        loaded_models[m_fig],
                        m_fig,
                        u0[:4],
                        fp_seq[:4] if fp_seq is not None else None,
                        eval_noise[:4],
                        {k_c: v_c[:4] for k_c, v_c in j_unc_cp.items()},
                        h_long,
                        num_sensors,
                        noise_std,
                        cps,
                        blk_window=blk,
                    )
                    fig1_export[f"{sched}_h100_blackout40_50_{m_fig}"] = r_blk.get("traj0_timeline", {})

    (args.out_dir / "e4_long_summary.json").write_text(
        json.dumps({"env": args.env, "seed": args.seed, "records": records}, indent=2), encoding="utf-8"
    )
    (args.out_dir / "figure1_timeline.json").write_text(json.dumps(fig1_export, indent=2), encoding="utf-8")
    (args.out_dir / "figure2_spectra.json").write_text(json.dumps(fig2_export, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_dir / 'e4_long_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
