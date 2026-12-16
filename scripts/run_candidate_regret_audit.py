#!/usr/bin/env python3
"""Wave-7 P4 Audit: 64-Candidate Finite-Set Regret, End-to-End Batch=1 D5 Curve & Switch Transfer.

Implements three targeted empirical checks:
A. 64-Candidate Finite-Set Regret across 5 trajectory regimes (early, mid, late, blackout, goal_phys)
   and 3 belief modes (oracle privileged, online deployed, replay posterior), alongside full [B, H, A]
   action-gradient cosine and norm-ratio audits with/without 0.01*||a||^2 action penalty.
B. Exclusive-GPU End-to-End batch=1 D5 latency-budget curve (synchronized timing over >=200 iterations,
   nested CEM sample sizes N in {16, 48, 96} and grad_steps in {0, 4} vs classical DMDc_KF_LQR).
C. Zero-shot Wave-6 -> Wave-7 non-stationary forcing switch transfer (test_id jump & test_drift drift).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.models.fno_baseline import ActionFNO
from pde_wm.models.route_a_act_jepa import ActPDEJEPA
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.planners.latent_mpc import GradientHybridLatentMPC, audit_action_gradients
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything
from scripts.run_experiment import _make_horizon_cost_fn, _reconstruct_grid_from_sparse, evaluate_closed_loop_control
from scripts.run_pdebench_eval import _load_ckpt


def _spearman_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    n = int(x.numel())
    if n < 2:
        return 0.0
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    return float(((rx_c * ry_c).sum() / (rx_c.norm() * ry_c.norm() + 1e-8)).item())


def _fp_slice(fp: torch.Tensor | None, step_k: int) -> torch.Tensor | None:
    if fp is None:
        return None
    if fp.ndim == 3:
        return fp[:, min(step_k, fp.shape[1] - 1)]
    return fp


@torch.no_grad()
def _collect_trajectory_and_beliefs(
    env,
    model,
    init_u0: torch.Tensor,
    horizon: int,
    num_sensors: int,
    noise_std: float,
    fp: torch.Tensor | None,
    eval_noise: torch.Tensor | None,
    mask_seq: torch.Tensor | None,
    seed: int = 101,
) -> Dict[str, Any]:
    b = init_u0.shape[0]
    device = init_u0.device
    mpc = GradientHybridLatentMPC(
        action_dim=env.action_dim, horizon=6, cem_samples=48, cem_iters=2, cem_elites=8, grad_steps=4, grad_lr=0.06, action_bound=1.2
    )
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    is_b = isinstance(model, PortHamiltonianPDEWorldModel)
    is_a = isinstance(model, ActPDEJEPA)
    u = init_u0.clone()
    u_list = [u.clone()]
    y_list, m_list, a_list = [], [], []
    mu_dep_list, w_dep_list = [], []

    state_b = None
    w_b = None
    mu_b = None
    u_prev = None
    a_prev = None
    prev_act = torch.zeros(b, env.action_dim, device=device)

    for k in range(horizon):
        n_k = eval_noise[:b, min(k, eval_noise.shape[1] - 1)].to(device) if (eval_noise is not None and eval_noise.ndim == 3) else None
        mk_in = mask_seq[:b, min(k, mask_seq.shape[1] - 1)].to(device) if (mask_seq is not None and mask_seq.ndim == 3) else None
        yk, mk = env.observe_sparse(u, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=mk_in, noise_override=n_k)
        y_list.append(yk)
        m_list.append(mk)

        if is_b:
            if k == 0:
                mu_b, state_b, w_b = model.belief_init_online(yk, mk)
            else:
                mu_b, state_b, w_b = model.belief_step_online(mu_b, state_b, prev_act, yk, mk, w_prev=w_b)
            mu_dep_list.append(mu_b.clone())
            if w_b is not None:
                w_dep_list.append(w_b.clone())
            rfn = (lambda zi, ai, _w=w_b.detach(): model.rollout_latent(zi, ai, w_dist=_w)) if w_b is not None else model.rollout_latent
            with torch.enable_grad():
                act, _ = mpc.plan_step(mu_b, rollout_fn=rfn, readout_fn=model.predict_observables, objective="stabilize", rng=rng)
            prev_act = act
        elif is_a:
            u_in = _reconstruct_grid_from_sparse(u, yk, mk) if mk_in is not None else u
            z0, _, _ = model.encode(u_in)
            mu_dep_list.append(z0.clone())
            with torch.enable_grad():
                act, _ = mpc.plan_step(z0, rollout_fn=model.rollout_latent, readout_fn=model.predict_observables, objective="stabilize", rng=rng)
        else:
            u_in = _reconstruct_grid_from_sparse(u, yk, mk) if mk_in is not None else u
            fno_cost = lambda traj: env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1]).mean(dim=-1)
            mu_dep_list.append(u_in.clone())
            if getattr(model, "history_len", 1) == 2:
                up = u_prev if u_prev is not None else u_in
                ap = a_prev if a_prev is not None else torch.zeros(b, env.action_dim, device=device, dtype=u_in.dtype)
                def _rfn(si, ai, _up=up, _ap=ap):
                    if _up.shape[0] != si.shape[0]:
                        rep = si.shape[0] // _up.shape[0]
                        return model.rollout_field(
                            si,
                            ai,
                            u_prev=_up.unsqueeze(1).expand(-1, rep, *_up.shape[1:]).reshape(-1, *_up.shape[1:]),
                            a_prev=_ap.unsqueeze(1).expand(-1, rep, *_ap.shape[1:]).reshape(-1, *_ap.shape[1:]),
                        )
                    return model.rollout_field(si, ai, u_prev=_up, a_prev=_ap)
                with torch.enable_grad():
                    act, _ = mpc.plan_step(u_in, rollout_fn=_rfn, field_cost_fn=fno_cost, objective="stabilize", rng=rng)
                u_prev, a_prev = u_in.clone(), act.clone()
            else:
                with torch.enable_grad():
                    act, _ = mpc.plan_step(u_in, rollout_fn=model.rollout_field, field_cost_fn=fno_cost, objective="stabilize", rng=rng)

        a_list.append(act.clone())
        u = env.step(u, act, forcing_params=_fp_slice(fp, k))
        u_list.append(u.clone())

    y_seq = torch.stack(y_list, dim=1)
    m_seq = torch.stack(m_list, dim=1)
    a_seq = torch.stack(a_list, dim=1)
    u_seq = torch.stack(u_list, dim=1)

    mu_rep_seq, w_rep_seq = None, None
    if is_b:
        if getattr(model, "use_disturbance_port", False):
            mu_rep_seq, _, w_rep_seq = model.filter_sparse_sequence(y_seq, m_seq, a_seq[:, :-1] if horizon > 1 else a_seq, return_disturbance=True)
        else:
            mu_rep_seq, _ = model.filter_sparse_sequence(y_seq, m_seq, a_seq[:, :-1] if horizon > 1 else a_seq)

    return {
        "u_seq": u_seq,
        "a_seq": a_seq,
        "mu_dep": torch.stack(mu_dep_list, dim=1) if mu_dep_list else None,
        "w_dep": torch.stack(w_dep_list, dim=1) if w_dep_list else None,
        "mu_rep": mu_rep_seq,
        "w_rep": w_rep_seq,
    }


@torch.no_grad()
def eval_finite_set_regret_and_grad(
    env,
    model,
    method: str,
    data: Dict[str, Any],
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    meta = data["meta"]
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    test_id = data["test_id"] if "test_id" in data else data["val_id"]
    b_eval = 4 if smoke else min(12, int(test_id["u"].shape[0]))
    h_mpc = 6
    n_cand = 64

    u0 = test_id["u"][:b_eval, 0].to(device)
    fp = test_id["forcing_params"][:b_eval].to(device) if test_id.get("forcing_params") is not None else None
    noise = test_id.get("eval_noise")
    blk_mask = test_id.get("eval_block_drop_mask")

    raw_decorr = test_id.get("eval_goal_decorr_u")
    goal_phys = (
        (raw_decorr[:b_eval, -1] if raw_decorr.ndim == test_id["u"].ndim else raw_decorr[:b_eval]).to(device)
        if raw_decorr is not None
        else test_id["u"][:b_eval, -1].to(device)
    )

    clean_pack = _collect_trajectory_and_beliefs(env, model, u0, H, M, noise_std, fp, noise, None, seed=501)
    blk_pack = (
        _collect_trajectory_and_beliefs(env, model, u0, H, M, noise_std, fp, noise, blk_mask, seed=502)
        if blk_mask is not None
        else clean_pack
    )

    is_b = isinstance(model, PortHamiltonianPDEWorldModel)
    is_a = isinstance(model, ActPDEJEPA)
    regimes = [
        ("early", 1, clean_pack, "stabilize"),
        ("mid", max(1, H // 2), clean_pack, "stabilize"),
        ("late", max(1, H - 3), clean_pack, "stabilize"),
        ("blackout", max(1, H // 2), blk_pack, "stabilize"),
        ("goal_phys", 1, clean_pack, "goal_phys"),
    ]
    belief_modes = ["oracle", "deployed", "replay"] if is_b else ["deployed"]

    gen_c = torch.Generator(device="cpu").manual_seed(202707)
    cand_master = (torch.rand(n_cand, h_mpc, env.action_dim, generator=gen_c) * 2.0 - 1.0) * 1.2
    cand_master = cand_master.to(device)

    results_by_regime: Dict[str, Any] = {}
    all_regret_pct = []
    all_spearman = []
    all_top5 = []

    for r_idx, (r_name, step_t, pack, obj_mode) in enumerate(regimes):
        step_clamped = min(step_t, pack["u_seq"].shape[1] - 2)
        u_st = pack["u_seq"][:, step_clamped]  # [B, C, ...]

        # Ground-truth costs over all 64 candidates per trajectory
        # [B, 64]
        j_true_mat = torch.zeros(b_eval, n_cand, device=device)
        j_step1_mat = torch.zeros(b_eval, n_cand, device=device)
        j_step1_zero = torch.zeros(b_eval, device=device)
        u_z = env.step(u_st, torch.zeros(b_eval, env.action_dim, device=device), forcing_params=_fp_slice(fp, step_clamped))
        j_step1_zero = env.compute_step_cost(
            u_z, torch.zeros(b_eval, env.action_dim, device=device), objective=obj_mode, target_state=goal_phys if obj_mode == "goal_phys" else None
        )

        for ci in range(n_cand):
            a_seq_c = cand_master[ci].unsqueeze(0).expand(b_eval, h_mpc, env.action_dim)
            uc = u_st.clone()
            jc = torch.zeros(b_eval, device=device)
            for hk in range(h_mpc):
                uc = env.step(uc, a_seq_c[:, hk], forcing_params=_fp_slice(fp, step_clamped + hk))
                sc = env.compute_step_cost(
                    uc, a_seq_c[:, hk], objective=obj_mode, target_state=goal_phys if obj_mode == "goal_phys" else None
                )
                if hk == 0:
                    j_step1_mat[:, ci] = sc
                jc = jc + sc
            j_true_mat[:, ci] = jc

        for b_mode in belief_modes:
            if is_b:
                if b_mode == "oracle":
                    z_start = model.encode_privileged(u_st)
                    w_start = None
                elif b_mode == "deployed":
                    z_start = pack["mu_dep"][:, step_clamped]
                    w_start = pack["w_dep"][:, step_clamped] if pack["w_dep"] is not None else None
                else:
                    z_start = pack["mu_rep"][:, step_clamped]
                    w_start = pack["w_rep"][:, step_clamped] if pack["w_rep"] is not None else None

                j_hat_mat = torch.zeros(b_eval, n_cand, device=device)
                for i in range(b_eval):
                    zi = z_start[i : i + 1].expand(n_cand, -1)
                    wi = w_start[i : i + 1].expand(n_cand, -1) if w_start is not None else None
                    z_tr = model.rollout_latent(zi, cand_master, w_dist=wi)  # [64, H, D]
                    act_pen = 0.01 * cand_master.square().mean(dim=(-2, -1))
                    if obj_mode == "goal_phys":
                        u_dec = model.decode(z_tr.reshape(n_cand * h_mpc, -1)).reshape(n_cand, h_mpc, -1)
                        tgt_i = goal_phys[i : i + 1].reshape(1, 1, -1)
                        sc = (u_dec - tgt_i).square().mean(dim=(-2, -1))
                    else:
                        q_pred = model.predict_observables(z_tr.reshape(n_cand * h_mpc, -1)).view(n_cand, h_mpc, -1)
                        sc = q_pred[..., 0].mean(dim=-1)
                    j_hat_mat[i] = sc + act_pen
            elif is_a:
                z_start, _, _ = model.encode(u_st)
                j_hat_mat = torch.zeros(b_eval, n_cand, device=device)
                for i in range(b_eval):
                    zi = z_start[i : i + 1].expand(n_cand, -1)
                    z_tr = model.rollout_latent(zi, cand_master)
                    q_pred = model.predict_observables(z_tr.reshape(n_cand * h_mpc, -1)).view(n_cand, h_mpc, -1)
                    j_hat_mat[i] = q_pred[..., 0].mean(dim=-1) + 0.01 * cand_master.square().mean(dim=(-2, -1))
            else:
                # ActionFNO
                j_hat_mat = torch.zeros(b_eval, n_cand, device=device)
                u_prev_i = pack["u_seq"][:, max(0, step_clamped - 1)]
                a_prev_i = pack["a_seq"][:, max(0, step_clamped - 1)]
                use_hist = getattr(model, "history_len", 1) == 2
                for i in range(b_eval):
                    ui = u_st[i : i + 1].expand(n_cand, *u_st.shape[1:])
                    if use_hist:
                        upi = u_prev_i[i : i + 1].expand(n_cand, *u_st.shape[1:])
                        api = a_prev_i[i : i + 1].expand(n_cand, env.action_dim)
                        u_tr = model.rollout_field(ui, cand_master, u_prev=upi, a_prev=api)
                    else:
                        u_tr = model.rollout_field(ui, cand_master)
                    if obj_mode == "goal_phys":
                        tgt_i = goal_phys[i : i + 1].reshape(1, 1, -1)
                        sc = (u_tr.reshape(n_cand, h_mpc, -1) - tgt_i).square().mean(dim=(-2, -1))
                    else:
                        sc = env.compute_functionals(u_tr.reshape(n_cand * h_mpc, *u_tr.shape[2:]))[:, 0].view(n_cand, h_mpc).mean(dim=-1)
                    j_hat_mat[i] = sc + 0.01 * cand_master.square().mean(dim=(-2, -1))

            reg_abs_l, reg_pct_l, sp_l, top5_l, imp1_l = [], [], [], [], []
            for i in range(b_eval):
                jh = j_hat_mat[i]
                jt = j_true_mat[i]
                i_hat = int(torch.argmin(jh).item())
                i_opt = int(torch.argmin(jt).item())
                ra = float((jt[i_hat] - jt[i_opt]).item())
                rp = float(100.0 * ra / max(float(jt[i_opt].item()), 1e-6))
                reg_abs_l.append(ra)
                reg_pct_l.append(rp)
                sp_l.append(_spearman_1d(jh, jt))
                t_hat = set(torch.topk(jh, 5, largest=False).indices.tolist())
                t_opt = set(torch.topk(jt, 5, largest=False).indices.tolist())
                top5_l.append(float(len(t_hat & t_opt)) / 5.0)
                imp1_l.append(float(100.0 * (j_step1_zero[i] - j_step1_mat[i, i_hat]) / max(float(j_step1_zero[i].item()), 1e-6)))

            rec_key = f"{r_name}__{b_mode}"
            rec_val = {
                "regret_abs_mean": float(sum(reg_abs_l) / len(reg_abs_l)),
                "regret_pct_mean": float(sum(reg_pct_l) / len(reg_pct_l)),
                "spearman_rank_corr": float(sum(sp_l) / len(sp_l)),
                "top5_recall": float(sum(top5_l) / len(top5_l)),
                "one_step_true_improvement_pct": float(sum(imp1_l) / len(imp1_l)),
            }
            results_by_regime[rec_key] = rec_val
            if obj_mode == "stabilize" and b_mode != "oracle":
                all_regret_pct.append(rec_val["regret_pct_mean"])
                all_spearman.append(rec_val["spearman_rank_corr"])
                all_top5.append(rec_val["top5_recall"])

    # Full-sequence [B, H, A] action-gradient audit across stratified rollout steps (with & without penalty)
    strat_u = torch.cat([clean_pack["u_seq"][:, 1], clean_pack["u_seq"][:, max(1, H // 2)], clean_pack["u_seq"][:, max(1, H - 3)]], dim=0)
    strat_a0 = torch.cat([clean_pack["a_seq"][:, 1], clean_pack["a_seq"][:, max(1, H // 2)], clean_pack["a_seq"][:, max(1, H - 3)]], dim=0)
    strat_mu = torch.cat([clean_pack["mu_dep"][:, 1], clean_pack["mu_dep"][:, max(1, H // 2)], clean_pack["mu_dep"][:, max(1, H - 3)]], dim=0) if is_b else None
    strat_w = (
        torch.cat([clean_pack["w_dep"][:, 1], clean_pack["w_dep"][:, max(1, H // 2)], clean_pack["w_dep"][:, max(1, H - 3)]], dim=0)
        if (is_b and clean_pack["w_dep"] is not None)
        else None
    )
    strat_fp = None
    if fp is not None:
        strat_fp = torch.cat([_fp_slice(fp, 1), _fp_slice(fp, max(1, H // 2)), _fp_slice(fp, max(1, H - 3))], dim=0)

    grad_full_seq: Dict[str, Any] = {}
    with torch.enable_grad():
        for h_aud in (1, 3, 6):
            g_aud = torch.Generator(device="cpu").manual_seed(8800 + h_aud)
            if h_aud == 1:
                a_sq = strat_a0.unsqueeze(1)
            else:
                tail = (torch.rand(strat_a0.shape[0], h_aud - 1, env.action_dim, generator=g_aud) * 2.0 - 1.0) * 0.8
                a_sq = torch.cat([strat_a0.unsqueeze(1), tail.to(device)], dim=1)
            for pen in (True, False):
                tag = f"h{h_aud}" + ("" if pen else "_no_pen")
                grad_full_seq[tag] = audit_action_gradients(
                    env,
                    strat_u,
                    a_sq,
                    _make_horizon_cost_fn(env, model, h_aud, latent_override=strat_mu, w_dist_override=strat_w, include_action_penalty=pen),
                    horizon=h_aud,
                    objective="stabilize",
                    forcing_params=strat_fp,
                    include_action_penalty=pen,
                )

    return {
        "method": method,
        "by_regime_and_belief": results_by_regime,
        "aggregate_stabilize_deployed": {
            "regret_pct_mean": float(sum(all_regret_pct) / max(1, len(all_regret_pct))),
            "spearman_rank_corr": float(sum(all_spearman) / max(1, len(all_spearman))),
            "top5_recall": float(sum(all_top5) / max(1, len(all_top5))),
        },
        "full_seq_grad_audit": grad_full_seq,
    }


@torch.no_grad()
def eval_d5_end_to_end_curve(
    env,
    model,
    method: str,
    data: Dict[str, Any],
    device: torch.device,
    n_iters: int = 200,
    smoke: bool = False,
) -> List[Dict[str, Any]]:
    """Exclusive-GPU end-to-end batch=1 D5 latency & nested-budget control curve."""
    meta = data["meta"]
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    test_id = data["test_id"] if "test_id" in data else data["val_id"]
    b_eval = 4 if smoke else min(16, int(test_id["u"].shape[0]))
    u0 = test_id["u"][:b_eval, 0].to(device)
    fp = test_id["forcing_params"][:b_eval].to(device) if test_id.get("forcing_params") is not None else None
    eval_noise = test_id.get("eval_noise")

    is_b = isinstance(model, PortHamiltonianPDEWorldModel)
    is_a = isinstance(model, ActPDEJEPA)
    w_dim = getattr(model, "disturbance_dim", 0)
    use_do = is_b and getattr(model, "use_disturbance_port", False)

    # Pre-generate single master noise [b_eval, H, 96, 6, A] for strict nested slicing
    max_n_cem = 96
    h_mpc = 6
    gen_m = torch.Generator(device="cpu").manual_seed(202799)
    master_noise = torch.randn(b_eval, H, 2, max_n_cem, h_mpc, env.action_dim, generator=gen_m).to(device)

    budgets = [(16, 0), (16, 4), (48, 4), (96, 4)] if is_b else [(48, 4)]
    rows: List[Dict[str, Any]] = []

    # Shared uncontrolled baseline cost
    u_unc = u0.clone()
    j_unc = torch.zeros(b_eval, device=device)
    zero_a = torch.zeros(b_eval, env.action_dim, device=device)
    for step_k in range(H):
        u_unc = env.step(u_unc, zero_a, forcing_params=_fp_slice(fp, step_k))
        j_unc = j_unc + env.compute_step_cost(u_unc, zero_a)

    for cem_n, grad_steps in budgets:
        # 1. Exact closed-loop control gain over b_eval trajs using nested CEM slice [:cem_n]
        u_ctrl = u0.clone()
        j_ctrl = torch.zeros(b_eval, device=device)
        w_b = None
        state_b = None
        mu_b = None
        prev_a = zero_a.clone()
        for step_k in range(H):
            n_k = eval_noise[:b_eval, min(step_k, eval_noise.shape[1] - 1)].to(device) if (eval_noise is not None and eval_noise.ndim == 3) else None
            yk, mk = env.observe_sparse(u_ctrl, M, noise_std, noise_override=n_k)
            if is_b:
                if step_k == 0:
                    mu_b, state_b, w_b = model.belief_init_online(yk, mk)
                else:
                    mu_b, state_b, w_b = model.belief_step_online(mu_b, state_b, prev_a, yk, mk, w_prev=w_b)
                mean = torch.zeros(b_eval, h_mpc, env.action_dim, device=device)
                std = torch.full_like(mean, 0.72)
                z0_rep = mu_b.unsqueeze(1).expand(-1, cem_n, -1).reshape(b_eval * cem_n, -1)
                w_rep = w_b.unsqueeze(1).expand(-1, cem_n, -1).reshape(b_eval * cem_n, -1) if w_b is not None else None
                for it_c in range(2):
                    noise_c = master_noise[:, step_k, it_c, :cem_n]
                    cand = (mean.unsqueeze(1) + std.unsqueeze(1) * noise_c).clamp(-1.2, 1.2)
                    zt = model.rollout_latent(z0_rep, cand.view(b_eval * cem_n, h_mpc, env.action_dim), w_dist=w_rep)
                    qp = model.predict_observables(zt.reshape(b_eval * cem_n * h_mpc, -1)).view(b_eval * cem_n, h_mpc, -1)
                    costs = (qp[..., 0].mean(dim=-1) + 0.01 * cand.view(b_eval * cem_n, h_mpc, -1).square().mean(dim=(-2, -1))).view(b_eval, cem_n)
                    el_idx = costs.topk(min(8, cem_n), dim=1, largest=False).indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h_mpc, env.action_dim)
                    elites = cand.gather(1, el_idx)
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1).clamp(min=0.05)

                a_opt = mean.detach().clone().requires_grad_(True)
                if grad_steps > 0:
                    with torch.enable_grad():
                        opt = torch.optim.Adam([a_opt], lr=0.06)
                        for _ in range(grad_steps):
                            opt.zero_grad()
                            zt = model.rollout_latent(mu_b.detach(), a_opt.clamp(-1.2, 1.2), w_dist=w_b.detach() if w_b is not None else None)
                            qp = model.predict_observables(zt.reshape(b_eval * h_mpc, -1)).view(b_eval, h_mpc, -1)
                            loss = (qp[..., 0].mean(dim=-1) + 0.01 * a_opt.clamp(-1.2, 1.2).square().mean(dim=(-2, -1))).sum()
                            loss.backward()
                            opt.step()
                            with torch.no_grad():
                                a_opt.clamp_(-1.2, 1.2)
                act = a_opt.detach()[:, 0]
                prev_a = act
            elif is_a:
                mpc = GradientHybridLatentMPC(env.action_dim, h_mpc, cem_n, 2, min(8, cem_n), grad_steps, 0.06, 1.2)
                z0, _, _ = model.encode(u_ctrl)
                with torch.enable_grad():
                    act, _ = mpc.plan_step(z0, model.rollout_latent, model.predict_observables, objective="stabilize")
            else:
                mpc = GradientHybridLatentMPC(env.action_dim, h_mpc, cem_n, 2, min(8, cem_n), grad_steps, 0.06, 1.2)
                fno_c = lambda traj: env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1]).mean(dim=-1)
                with torch.enable_grad():
                    act, _ = mpc.plan_step(u_ctrl, model.rollout_field, field_cost_fn=fno_c, objective="stabilize")

            u_ctrl = env.step(u_ctrl, act, forcing_params=_fp_slice(fp, step_k))
            j_ctrl = j_ctrl + env.compute_step_cost(u_ctrl, act)

        gain_pct = float((100.0 * (j_unc - j_ctrl) / j_unc.clamp(min=1e-6)).mean().item())
        delta_j = float((j_unc - j_ctrl).mean().item())

        # 2. Exclusive synchronized batch=1 end-to-end timing (assimilation + planning) over >= n_iters
        y1, m1 = env.observe_sparse(u0[:1], M, noise_std)
        a1 = zero_a[:1]
        if is_b:
            mu1, state1, w1 = model.belief_init_online(y1, m1)
        mpc1 = GradientHybridLatentMPC(env.action_dim, h_mpc, cem_n, 2, min(8, cem_n), grad_steps, 0.06, 1.2)
        times_ms = []
        n_warm = 5 if smoke else 15
        for it in range(n_warm + n_iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if is_b:
                m_cur, _, w_cur = model.belief_step_online(mu1, state1, a1, y1, m1, w_prev=w1)
                rfn1 = (lambda zi, ai, _w=w_cur: model.rollout_latent(zi, ai, w_dist=_w)) if w_cur is not None else model.rollout_latent
                with torch.enable_grad():
                    _a, _ = mpc1.plan_step(m_cur, rollout_fn=rfn1, readout_fn=model.predict_observables, objective="stabilize")
            elif is_a:
                z1, _, _ = model.encode(u0[:1])
                with torch.enable_grad():
                    _a, _ = mpc1.plan_step(z1, rollout_fn=model.rollout_latent, readout_fn=model.predict_observables, objective="stabilize")
            else:
                fc1 = lambda traj: env.compute_functionals(traj.reshape(-1, *traj.shape[2:]))[:, 0].view(traj.shape[0], traj.shape[1]).mean(dim=-1)
                with torch.enable_grad():
                    _a, _ = mpc1.plan_step(u0[:1], rollout_fn=model.rollout_field, field_cost_fn=fc1, objective="stabilize")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if it >= n_warm:
                times_ms.append(dt_ms)

        tt = torch.tensor(times_ms, dtype=torch.float64)
        rows.append(
            {
                "method": method,
                "cem_samples": int(cem_n),
                "grad_steps": int(grad_steps),
                "iters": int(n_iters),
                "p50_ms": float(torch.quantile(tt, 0.50).item()),
                "p95_ms": float(torch.quantile(tt, 0.95).item()),
                "mean_ms": float(tt.mean().item()),
                "paired_gain_pct": gain_pct,
                "delta_j_abs": delta_j,
            }
        )
    return rows


@torch.no_grad()
def eval_dmdc_d5_latency(env, data: Dict[str, Any], n_iters: int = 200) -> Dict[str, Any]:
    """Measure DMDc_KF_LQR end-to-end CPU/GPU batch=1 latency on identical data."""
    meta = data["meta"]
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    train = data["train_100"]
    u = train["u"].flatten(2).double()
    n_tr, n_x = len(u), u.shape[-1]
    d0 = 48 if n_x >= 1024 else 13
    adim = int(env.action_dim)
    umat = u.flatten(0, 1)
    if n_x >= 1024:
        _, _, D = torch.pca_lowrank(umat, q=min(d0 + 12, umat.shape[0], n_x), center=False, niter=4)
        D = D[:, :d0] * (n_x ** 0.5)
    else:
        D = torch.linalg.eigh(umat.T @ umat)[1][:, -d0:] * (n_x ** 0.5)
    z = u @ D / n_x
    x = torch.cat([z[:, :-1], train["a"].double(), torch.ones(n_tr, H, 1, dtype=torch.float64)], dim=2).flatten(0, 1)
    nxt = z[:, 1:].flatten(0, 1)
    w_fit = torch.linalg.solve(x.T @ x + 1e-4 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ nxt)
    residual = (nxt - x @ w_fit).view(n_tr, H, -1)
    site = env.observe_sparse(D.T.reshape(d0, *train["u"].shape[2:]).float().cpu(), M, noise_std=0)[0].double().T
    eps = env.observe_sparse(train["u"].flatten(0, 1).float().cpu(), M, noise_std=0)[0].double() - z.flatten(0, 1) @ site.T
    var = torch.diag(eps.square().mean(0) + noise_std ** 2)
    A, B, f = w_fit[:d0].T, w_fit[d0:-1].T, w_fit[-1]
    W = torch.cov(residual.flatten(0, 1).T) + torch.eye(d0, dtype=torch.float64) * 1e-8
    P = torch.cov(z[:, 0].T) + torch.eye(d0, dtype=torch.float64) * 1e-8
    K = torch.linalg.solve(torch.eye(adim, dtype=torch.float64) * (0.01 / adim) + B.T @ B, B.T @ A)
    mean = z[:, 0].mean(0).unsqueeze(0)
    y1 = torch.zeros(1, site.shape[0], dtype=torch.float64)
    times = []
    for it in range(15 + n_iters):
        t0 = time.perf_counter()
        pc = P @ site.T
        L = torch.linalg.solve(site @ pc + var, pc.T).T
        mn = mean + (y1 - mean @ site.T) @ L.T
        act = (-(mn @ K.T)).clamp(-1.2, 1.2)
        _ = mn @ A.T + act @ B.T + f
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if it >= 15:
            times.append(dt_ms)
    tt = torch.tensor(times, dtype=torch.float64)
    return {
        "method": f"DMDc_KF_LQR_d{d0}",
        "cem_samples": 0,
        "grad_steps": 0,
        "iters": int(n_iters),
        "p50_ms": float(torch.quantile(tt, 0.50).item()),
        "p95_ms": float(torch.quantile(tt, 0.95).item()),
        "mean_ms": float(tt.mean().item()),
        "paired_gain_pct": None,
        "delta_j_abs": None,
    }


def eval_zero_shot_switch_transfer(
    transfer_runs_dir: Path,
    transfer_dataset: Path,
    device: torch.device,
    smoke: bool = False,
) -> List[Dict[str, Any]]:
    """Zero-shot evaluation of archived Wave-6 ns2d_jets models on ns2d_jets_switch (jump + drift)."""
    data = torch.load(transfer_dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    env_key = meta["env"]
    env = build_env(env_key, resolution=meta["spatial_shape"][0]).to(device)
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])

    test_id = data["test_id"]
    n_eval = 8 if smoke else min(64, int(test_id["u"].shape[0]))
    id_u0 = test_id["u"][:n_eval, 0].to(device)
    id_fp = test_id["forcing_params"][:n_eval].to(device) if test_id.get("forcing_params") is not None else None
    id_noise = test_id.get("eval_noise")
    id_blk = test_id.get("eval_block_drop_mask")

    drift_sp = data.get("test_drift")
    d_u0 = drift_sp["u"][:n_eval, 0].to(device) if drift_sp is not None else None
    d_fp = drift_sp["forcing_params"][:n_eval].to(device) if (drift_sp is not None and drift_sp.get("forcing_params") is not None) else None
    d_noise = drift_sp.get("eval_noise") if drift_sp is not None else None

    ckpts = sorted(transfer_runs_dir.glob("ns2d_jets__*/checkpoint.pt"))
    rows: List[Dict[str, Any]] = []
    for cp in ckpts:
        model, _, method = _load_ckpt(cp, device)
        jump_res = evaluate_closed_loop_control(
            env, model, method, id_u0, H, M, noise_std, objective="stabilize", forcing_params=id_fp, eval_noise=id_noise, cem_seed=4201
        )
        drift_res = (
            evaluate_closed_loop_control(
                env, model, method, d_u0, H, M, noise_std, objective="stabilize", forcing_params=d_fp, eval_noise=d_noise, cem_seed=4202
            )
            if d_u0 is not None
            else {}
        )
        blk_res = (
            evaluate_closed_loop_control(
                env, model, method, id_u0, H, M, noise_std, objective="stabilize", sensor_dropout_prob=0.5, forcing_params=id_fp, eval_noise=id_noise, eval_drop50_mask=id_blk, cem_seed=4203
            )
            if id_blk is not None
            else {}
        )
        rows.append(
            {
                "checkpoint": str(cp),
                "source_env": "ns2d_jets",
                "target_env": env_key,
                "method": method,
                "jump_id_gain_pct": jump_res["paired_gain_pct"],
                "jump_id_worst10_pct": jump_res["worst_10pct_gain_pct"],
                "drift_gain_pct": drift_res.get("paired_gain_pct"),
                "blackout_gain_pct": blk_res.get("paired_gain_pct"),
            }
        )
        print(
            f"[Transfer Wave6->Switch] {method} | jump={jump_res['paired_gain_pct']:.2f}% | "
            f"drift={drift_res.get('paired_gain_pct', 0.0):.2f}% | blk={blk_res.get('paired_gain_pct', 0.0):.2f}%"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-7 P4 Candidate Regret, End-to-End D5 & Zero-Shot Transfer Audit.")
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave7_p4"))
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seed-filter", type=int, default=None, help="Only evaluate checkpoints matching __seed{N}.")
    parser.add_argument("--only-d5", action="store_true", help="Skip finite-set regret audit and only run D5 latency curve.")
    parser.add_argument("--run-d5", action="store_true")
    parser.add_argument("--d5-iters", type=int, default=200)
    parser.add_argument("--transfer-runs-dir", type=Path, default=None)
    parser.add_argument("--transfer-dataset", type=Path, default=None)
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
    env_key = meta["env"]
    is_2d = env_key in ("ns2d_turb", "ns2d_phase", "ns2d_jets", "ns2d_jets_switch", "ns2d_turb_switch")
    env_kwargs = {"resolution": meta["spatial_shape"][0]} if is_2d else {}
    env = build_env(env_key, **env_kwargs).to(device)

    ckpts = sorted(args.runs_dir.glob(f"{env_key}__*/checkpoint.pt"))
    if args.methods:
        allow = set(args.methods)
        ckpts = [c for c in ckpts if c.parent.name.split("__")[1] in allow]
    if args.seed_filter is not None:
        ckpts = [c for c in ckpts if c.parent.name.endswith(f"__seed{args.seed_filter}")]
    if not ckpts:
        raise FileNotFoundError(f"No {env_key} checkpoints found under {args.runs_dir}")

    regret_rows: List[Dict[str, Any]] = []
    d5_rows: List[Dict[str, Any]] = []

    n_d5_iters = 20 if args.smoke else args.d5_iters
    for cp in ckpts:
        model, _, method = _load_ckpt(cp, device)
        if not args.only_d5:
            reg = eval_finite_set_regret_and_grad(env, model, method, data, device, smoke=args.smoke)
            reg["checkpoint"] = str(cp)
            regret_rows.append(reg)
            agg = reg["aggregate_stabilize_deployed"]
            print(
                f"[P4 Regret] {env_key} | {method} | regret_pct={agg['regret_pct_mean']:.2f}% | "
                f"spearman={agg['spearman_rank_corr']:.3f} | top5={agg['top5_recall']:.3f}"
            )
        if args.run_d5:
            d5_list = eval_d5_end_to_end_curve(env, model, method, data, device, n_iters=n_d5_iters, smoke=args.smoke)
            d5_rows.extend(d5_list)

    if args.run_d5:
        d5_rows.append(eval_dmdc_d5_latency(env, data, n_iters=n_d5_iters))

    transfer_rows: List[Dict[str, Any]] = []
    if args.transfer_runs_dir is not None and args.transfer_dataset is not None and args.transfer_runs_dir.exists() and args.transfer_dataset.exists():
        transfer_rows = eval_zero_shot_switch_transfer(args.transfer_runs_dir, args.transfer_dataset, device, smoke=args.smoke)

    payload = {
        "env": env_key,
        "dataset": str(args.dataset),
        "dataset_sha256": meta.get("dataset_sha256"),
        "regret_audits": regret_rows,
        "d5_latency_curve": d5_rows,
        "zero_shot_transfer": transfer_rows,
    }
    json_path = args.out_dir / "candidate_regret_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [f"# Wave-7 P4 Regret, D5 Curve & Switch Transfer ({env_key})"]
    if regret_rows:
        md.extend(["", "## 64-Candidate Deployed Stabilize Summary", "", "| checkpoint | method | regret_pct | spearman | top5_recall | h6_cos | h6_nopen_cos |", "| --- | --- | --- | --- | --- | --- | --- |"])
        for r in regret_rows:
            agg = r["aggregate_stabilize_deployed"]
            c6 = r["full_seq_grad_audit"]["h6"]["per_state_cosine"]
            c6n = r["full_seq_grad_audit"]["h6_no_pen"]["per_state_cosine"]
            md.append(f"| {Path(r['checkpoint']).parent.name} | {r['method']} | {agg['regret_pct_mean']:.3f}% | {agg['spearman_rank_corr']:.3f} | {agg['top5_recall']:.3f} | {c6:.3f} | {c6n:.3f} |")

    if d5_rows:
        md.extend(["", "## Exclusive-GPU End-to-End Batch=1 D5 Curve", "", "| method | cem_samples | grad_steps | iters | p50_ms | p95_ms | gain_pct |", "| --- | --- | --- | --- | --- | --- | --- |"])
        for r in d5_rows:
            g_str = f"{r['paired_gain_pct']:.2f}%" if r["paired_gain_pct"] is not None else "ref"
            md.append(f"| {r['method']} | {r['cem_samples']} | {r['grad_steps']} | {r['iters']} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {g_str} |")

    if transfer_rows:
        md.extend(["", "## Wave-6 -> Wave-7 Zero-Shot Switch Transfer", "", "| checkpoint | method | jump_id_gain | jump_w10 | drift_gain | blackout_gain |", "| --- | --- | --- | --- | --- | --- |"])
        for r in transfer_rows:
            md.append(f"| {Path(r['checkpoint']).parent.name} | {r['method']} | {r['jump_id_gain_pct']:.2f}% | {r['jump_id_worst10_pct']:.2f}% | {r.get('drift_gain_pct', 0.0):.2f}% | {r.get('blackout_gain_pct', 0.0):.2f}% |")

    md_path = args.out_dir / "candidate_regret_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved -> {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
