#!/usr/bin/env python3
"""Wave-9 E6 (Shared-State 64-Candidate Regret + Figure 3) and E12 (End-to-End Batch=1 Budget Pareto)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from pde_wm.planners.latent_mpc import GradientHybridLatentMPC, audit_action_gradients
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything
from scripts.run_experiment import _make_horizon_cost_fn, evaluate_closed_loop_control
from scripts.run_pdebench_eval import _load_ckpt
from scripts.run_wave9_long_closed_loop import _eval_dmdc_long, _fit_dmdc_lqr_controller


def _spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 2:
        return 0.0
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rxc, ryc = rx - rx.mean(), ry - ry.mean()
    return float(((rxc * ryc).sum() / (rxc.norm() * ryc.norm() + 1e-8)).item())


def _fp_at(fp: torch.Tensor | None, k: int) -> torch.Tensor | None:
    if fp is None:
        return None
    return fp[:, min(k, fp.shape[1] - 1)] if fp.ndim == 3 else fp


def _fp_seq_slice(fp: torch.Tensor | None, start: int, h_len: int) -> torch.Tensor | None:
    if fp is None:
        return None
    if fp.ndim == 2:
        return fp.unsqueeze(1).expand(-1, h_len, -1)
    end = min(fp.shape[1], start + h_len)
    sl = fp[:, start:end]
    if sl.shape[1] < h_len:
        sl = torch.cat([sl, fp[:, -1:].expand(-1, h_len - sl.shape[1], -1)], dim=1)
    return sl


@torch.no_grad()
def _collect_shared_physical_rollout(
    env,
    ref_model: PortHamiltonianPDEWorldModel,
    u0: torch.Tensor,
    horizon: int,
    num_sensors: int,
    noise_std: float,
    fp: torch.Tensor | None,
    noise: torch.Tensor | None,
    blk_mask: torch.Tensor | None,
) -> Dict[str, Any]:
    b = int(u0.shape[0])
    device = u0.device
    mpc = GradientHybridLatentMPC(
        action_dim=env.action_dim, horizon=6, cem_samples=0, cem_iters=0, cem_elites=1, grad_steps=20, grad_lr=0.15, action_bound=1.2
    )
    energy_scale = 0.5 if int(getattr(env, "spatial_dim", 1)) == 2 else 1.0
    cost_fn = lambda z_tr: (energy_scale * z_tr.square().sum(dim=-1)).mean(dim=-1)

    u = u0.clone()
    u_list, y_list, m_list, a_list = [u.clone()], [], [], []
    mu_b, state_b, w_b = None, None, None
    warm = None
    prev_act = torch.zeros(b, env.action_dim, device=device)

    for k in range(horizon):
        nk = noise[:b, min(k, noise.shape[1] - 1)].to(device) if (noise is not None and noise.ndim == 3) else None
        mk_in = blk_mask[:b, min(k, blk_mask.shape[1] - 1)].to(device) if (blk_mask is not None and blk_mask.ndim == 3) else None
        yk, mk = env.observe_sparse(u, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=mk_in, noise_override=nk)
        y_list.append(yk)
        m_list.append(mk)
        if k == 0:
            mu_b, state_b, w_b = ref_model.belief_init_online(yk, mk)
        else:
            mu_b, state_b, w_b = ref_model.belief_step_online(mu_b, state_b, prev_act, yk, mk, w_prev=w_b)
        with torch.enable_grad():
            act, _, a_seq = mpc.plan_step(
                mu_b, rollout_fn=ref_model.rollout_latent, field_cost_fn=cost_fn, objective="stabilize", return_seq=True, warm_start=warm
            )
        warm = torch.cat([a_seq[:, 1:], a_seq.new_zeros((b, 1, env.action_dim))], dim=1)
        prev_act = act
        a_list.append(act.clone())
        u = env.step(u, act, forcing_params=_fp_at(fp, k))
        u_list.append(u.clone())

    return {
        "u_seq": torch.stack(u_list, dim=1),
        "y_seq": torch.stack(y_list, dim=1),
        "m_seq": torch.stack(m_list, dim=1),
        "a_seq": torch.stack(a_list, dim=1),
    }


def _run_mode_regret(args: argparse.Namespace, device: torch.device) -> int:
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = args.env in ("ns2d_turb_switch", "ns2d_jets_switch")
    env = build_env(args.env, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    test_id = data["test_id"]
    b_eval = 4 if args.smoke else min(24, int(test_id["u"].shape[0]))
    h_mpc = 6

    u0 = test_id["u"][:b_eval, 0].to(device)
    fp = test_id["forcing_params"][:b_eval].to(device) if test_id.get("forcing_params") is not None else None
    noise = test_id.get("eval_noise")
    blk_mask = test_id.get("eval_block_drop_mask")
    raw_dec = test_id.get("eval_goal_decorr_u")
    goal_phys = (
        (raw_dec[:b_eval, -1] if raw_dec.ndim == test_id["u"].ndim else raw_dec[:b_eval]).to(device)
        if raw_dec is not None
        else test_id["u"][:b_eval, -1].to(device)
    )

    loaded_models: Dict[str, PortHamiltonianPDEWorldModel] = {}
    for m in args.methods:
        use_seed = 42 if m in ("res_linear_exact", "res_zero_exp_sat", "res_zero_imp_nosat") else args.seed
        cp = args.ckpt_dir / f"{args.env}__{m}__seed{use_seed}" / "checkpoint.pt"
        if cp.exists():
            mod, _, _ = _load_ckpt(cp, device)
            loaded_models[m] = mod
        else:
            print(f"[WARN] Missing checkpoint {cp}, skipping {m}", flush=True)

    ref_key = "res_ph_cayley" if "res_ph_cayley" in loaded_models else next(iter(loaded_models.keys()))
    clean_pack = _collect_shared_physical_rollout(env, loaded_models[ref_key], u0, H, M, noise_std, fp, noise, None)
    blk_pack = (
        _collect_shared_physical_rollout(env, loaded_models[ref_key], u0, H, M, noise_std, fp, noise, blk_mask)
        if blk_mask is not None
        else clean_pack
    )

    regimes = [
        ("early", 1, clean_pack, "stabilize"),
        ("mid", max(1, H // 2), clean_pack, "stabilize"),
        ("late", max(1, H - 3), clean_pack, "stabilize"),
        ("blackout", max(1, H // 2), blk_pack, "stabilize"),
        ("goal_phys", 1, clean_pack, "goal_phys"),
    ]

    # Precompute 64 shared candidates (48 random + 16 MPC-informed perturbations) & EXACT ground-truth costs
    gen_c = torch.Generator(device="cpu").manual_seed(202709)
    n_rand = 48
    n_cand = 64
    cand_rand = (torch.rand(n_rand, h_mpc, env.action_dim, generator=gen_c) * 2.0 - 1.0) * 1.2
    cand_rand = cand_rand.to(device)
    base_scale = clean_pack["a_seq"][:1, 1 : 1 + h_mpc]
    if base_scale.shape[1] < h_mpc:
        base_scale = torch.zeros(1, h_mpc, env.action_dim, device=device)
    pert_noise = (torch.rand(n_cand - n_rand, h_mpc, env.action_dim, generator=gen_c).to(device) * 2.0 - 1.0) * 0.4
    cand_master = torch.cat([cand_rand, (base_scale + pert_noise).clamp(-1.2, 1.2)], dim=0)  # [64, 6, A]

    gt_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for r_name, step_t, pack, obj_mode in regimes:
            sc_t = min(step_t, pack["u_seq"].shape[1] - 2)
            u_st = pack["u_seq"][:, sc_t]
            j_true_mat = torch.zeros(b_eval, n_cand, device=device)
            j_step1_mat = torch.zeros(b_eval, n_cand, device=device)
            u_z = env.step(u_st, torch.zeros(b_eval, env.action_dim, device=device), forcing_params=_fp_at(fp, sc_t))
            j_zero1 = env.compute_step_cost(
                u_z, torch.zeros(b_eval, env.action_dim, device=device), objective=obj_mode, target_state=goal_phys if obj_mode == "goal_phys" else None
            )
            for ci in range(n_cand):
                a_c = cand_master[ci].unsqueeze(0).expand(b_eval, h_mpc, env.action_dim)
                uc = u_st.clone()
                jc = torch.zeros(b_eval, device=device)
                for hk in range(h_mpc):
                    uc = env.step(uc, a_c[:, hk], forcing_params=_fp_at(fp, sc_t + hk))
                    step_c = env.compute_step_cost(uc, a_c[:, hk], objective=obj_mode, target_state=goal_phys if obj_mode == "goal_phys" else None)
                    if hk == 0:
                        j_step1_mat[:, ci] = step_c
                    jc = jc + step_c
                j_true_mat[:, ci] = jc
            gt_cache[r_name] = {"step": sc_t, "j_true": j_true_mat, "j_step1": j_step1_mat, "j_zero1": j_zero1}

    energy_scale = 0.5 if is_2d else 1.0
    summary_by_method: Dict[str, Any] = {}
    fig3_scatter: Dict[str, Any] = {}

    for method, mod in loaded_models.items():
        by_regime: Dict[str, Any] = {}
        all_reg, all_sp, all_t5 = [], [], []
        # Compute deployed online beliefs for this model along identical shared observation histories
        with torch.no_grad():
            for p_name, pack in (("clean", clean_pack), ("blk", blk_pack)):
                if p_name == "blk" and blk_pack is clean_pack:
                    pack["_mu_" + method] = clean_pack["_mu_" + method]
                    pack["_w_" + method] = clean_pack["_w_" + method]
                    continue
                if getattr(mod, "use_disturbance_port", False):
                    mus, _, ws = mod.filter_sparse_sequence(pack["y_seq"], pack["m_seq"], pack["a_seq"], return_disturbance=True)
                else:
                    mus, _ = mod.filter_sparse_sequence(pack["y_seq"], pack["m_seq"], pack["a_seq"])
                    ws = None
                pack["_mu_" + method] = mus
                pack["_w_" + method] = ws

        with torch.no_grad():
            for r_name, _, pack, obj_mode in regimes:
                sc_t = gt_cache[r_name]["step"]
                j_true_mat = gt_cache[r_name]["j_true"]
                j_step1_mat = gt_cache[r_name]["j_step1"]
                j_zero1 = gt_cache[r_name]["j_zero1"]

                b_modes = ["deployed", "oracle"] if method == "res_ph_cayley" else ["deployed"]
                for bm in b_modes:
                    if bm == "oracle":
                        z_st = mod.encode_privileged(pack["u_seq"][:, sc_t])
                        w_st = None
                    else:
                        z_st = pack["_mu_" + method][:, sc_t]
                        w_st = pack["_w_" + method][:, sc_t] if pack["_w_" + method] is not None else None

                    j_hat_mat = torch.zeros(b_eval, n_cand, device=device)
                    for i in range(b_eval):
                        zi = z_st[i : i + 1].expand(n_cand, -1)
                        wi = w_st[i : i + 1].expand(n_cand, -1) if w_st is not None else None
                        z_tr = mod.rollout_latent(zi, cand_master, w_dist=wi)
                        act_pen = 0.01 * cand_master.square().mean(dim=(-2, -1))
                        if obj_mode == "goal_phys":
                            u_dec = mod.decode(z_tr.reshape(n_cand * h_mpc, -1)).reshape(n_cand, h_mpc, -1)
                            tgt_i = goal_phys[i : i + 1].reshape(1, 1, -1)
                            sc_hat = (u_dec - tgt_i).square().mean(dim=(-2, -1))
                        elif getattr(mod, "pod_anchored", False) and getattr(mod, "decoder", None) is None:
                            sc_hat = (energy_scale * z_tr.square().sum(dim=-1)).mean(dim=-1)
                        else:
                            q_p = mod.predict_observables(z_tr.reshape(n_cand * h_mpc, -1)).view(n_cand, h_mpc, -1)
                            sc_hat = q_p[..., 0].mean(dim=-1)
                        j_hat_mat[i] = (sc_hat + act_pen) * float(h_mpc)

                    regs_pct, regs_abs, sps, t5s, imp1s = [], [], [], [], []
                    for i in range(b_eval):
                        jh = j_hat_mat[i]
                        jt = j_true_mat[i]
                        ih = int(torch.argmin(jh).item())
                        io = int(torch.argmin(jt).item())
                        ra = float((jt[ih] - jt[io]).item())
                        rp = float(100.0 * ra / max(float(jt[io].item()), 1e-6))
                        regs_abs.append(ra)
                        regs_pct.append(rp)
                        sps.append(_spearman(jh, jt))
                        th = set(torch.topk(jh, 5, largest=False).indices.tolist())
                        to = set(torch.topk(jt, 5, largest=False).indices.tolist())
                        t5s.append(float(len(th & to)) / 5.0)
                        imp1s.append(float(100.0 * (j_zero1[i] - j_step1_mat[i, ih]) / max(float(j_zero1[i].item()), 1e-6)))

                    rec_k = f"{r_name}__{bm}"
                    rec_v = {
                        "regret_pct_mean": float(sum(regs_pct) / len(regs_pct)),
                        "regret_abs_mean": float(sum(regs_abs) / len(regs_abs)),
                        "spearman_rank_corr": float(sum(sps) / len(sps)),
                        "top5_recall": float(sum(t5s) / len(t5s)),
                        "one_step_true_improvement_pct": float(sum(imp1s) / len(imp1s)),
                    }
                    by_regime[rec_k] = rec_v
                    if obj_mode == "stabilize" and bm == "deployed":
                        all_reg.append(rec_v["regret_pct_mean"])
                        all_sp.append(rec_v["spearman_rank_corr"])
                        all_t5.append(rec_v["top5_recall"])
                    if r_name in ("early", "mid", "blackout") and bm == "deployed":
                        fig3_scatter[f"{method}__{r_name}"] = {
                            "j_hat_traj0_2": j_hat_mat[:2].detach().cpu().tolist(),
                            "j_true_traj0_2": j_true_mat[:2].detach().cpu().tolist(),
                        }

        # Fixed Full-Sequence [B, H, A] Deployed Gradient Audit with True Future Forcing
        mpc_g = GradientHybridLatentMPC(
            action_dim=env.action_dim, horizon=6, cem_samples=0, cem_iters=0, cem_elites=1, grad_steps=20, grad_lr=0.15, action_bound=1.2
        )
        grad_fixed: Dict[str, Any] = {}
        t_samples = [1, max(1, H // 2), max(1, H - 3)]
        u_aud = torch.cat([clean_pack["u_seq"][:, ts] for ts in t_samples], dim=0)
        mu_aud = torch.cat([clean_pack["_mu_" + method][:, ts] for ts in t_samples], dim=0)
        w_aud = torch.cat([clean_pack["_w_" + method][:, ts] for ts in t_samples], dim=0) if clean_pack["_w_" + method] is not None else None
        fp_aud = torch.cat([_fp_seq_slice(fp, ts, 6) for ts in t_samples], dim=0) if fp is not None else None
        with torch.enable_grad():
            rfn_g = (lambda zi, ai: mod.rollout_latent(zi, ai, w_dist=w_aud)) if w_aud is not None else mod.rollout_latent
            fc_g = (
                (lambda z_tr: (energy_scale * z_tr.square().sum(dim=-1)).mean(dim=-1))
                if (getattr(mod, "pod_anchored", False) and getattr(mod, "decoder", None) is None)
                else None
            )
            _, _, full_aseq = mpc_g.plan_step(mu_aud, rollout_fn=rfn_g, readout_fn=mod.predict_observables, field_cost_fn=fc_g, objective="stabilize", return_seq=True)
            for h_aud in (1, 3, 6):
                fp_h = fp_aud[:, :h_aud] if fp_aud is not None else None
                grad_fixed[f"h{h_aud}"] = audit_action_gradients(
                    env,
                    u_aud,
                    full_aseq[:, :h_aud],
                    _make_horizon_cost_fn(env, mod, h_aud, latent_override=mu_aud, w_dist_override=w_aud, include_action_penalty=True, planner_cost="decode"),
                    horizon=h_aud,
                    objective="stabilize",
                    forcing_params=fp_h,
                    include_action_penalty=True,
                )

        agg = {
            "regret_pct_mean": float(sum(all_reg) / max(1, len(all_reg))),
            "spearman_rank_corr": float(sum(all_sp) / max(1, len(all_sp))),
            "top5_recall": float(sum(all_t5) / max(1, len(all_t5))),
        }
        print(
            f"[E6 {args.env} seed={args.seed}] {method:18s} | regret={agg['regret_pct_mean']:6.2f}% | "
            f"spearman={agg['spearman_rank_corr']:.3f} | top5={agg['top5_recall']:.3f} | h6_cos={grad_fixed['h6']['per_state_cosine']:.3f}",
            flush=True,
        )
        summary_by_method[method] = {
            "aggregate_stabilize_deployed": agg,
            "by_regime": by_regime,
            "full_seq_grad_true_fp": grad_fixed,
        }

    (args.out_dir / "e6_regret_summary.json").write_text(
        json.dumps({"env": args.env, "seed": args.seed, "methods": summary_by_method}, indent=2), encoding="utf-8"
    )
    (args.out_dir / "figure3_regret_scatter.json").write_text(
        json.dumps({"env": args.env, "seed": args.seed, "scatter": fig3_scatter}, indent=2), encoding="utf-8"
    )
    print(f"Saved -> {args.out_dir / 'e6_regret_summary.json'}", flush=True)
    return 0


def _measure_full_e2e_batch1_step(
    env,
    model: PortHamiltonianPDEWorldModel,
    u_samp: torch.Tensor,
    num_sensors: int,
    noise_std: float,
    grad_steps: int,
    mpc_mode: str,
    n_warmup: int = 20,
    n_iters: int = 200,
) -> Dict[str, float]:
    device = u_samp.device
    s1 = u_samp[:1]
    if mpc_mode == "grad":
        mpc = GradientHybridLatentMPC(
            action_dim=env.action_dim, horizon=6, cem_samples=0, cem_iters=0, cem_elites=1, grad_steps=grad_steps, grad_lr=0.15, action_bound=1.2
        )
    else:
        mpc = GradientHybridLatentMPC(
            action_dim=env.action_dim, horizon=6, cem_samples=48, cem_iters=2, cem_elites=8, grad_steps=4, grad_lr=0.06, action_bound=1.2
        )
    energy_scale = 0.5 if int(getattr(env, "spatial_dim", 1)) == 2 else 1.0
    cost_fn = lambda z_traj: (energy_scale * z_traj.square().sum(dim=-1)).mean(dim=-1)

    y0, m0 = env.observe_sparse(s1, num_sensors=num_sensors, noise_std=noise_std)
    with torch.no_grad():
        mu, state_b, w_b = model.belief_init_online(y0, m0)
    prev_act = torch.zeros(1, env.action_dim, device=device)
    warm = None
    times: List[float] = []
    for it in range(n_warmup + n_iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            yk, mk = env.observe_sparse(s1, num_sensors=num_sensors, noise_std=noise_std)
            mu_step, state_step, w_step = model.belief_step_online(mu, state_b, prev_act, yk, mk, w_prev=w_b)
        rfn = (lambda zi, ai, _w=w_step: model.rollout_latent(zi, ai, w_dist=_w)) if (w_step is not None and getattr(model, "use_disturbance_port", False)) else model.rollout_latent
        act, _, a_seq = mpc.plan_step(mu_step, rollout_fn=rfn, field_cost_fn=cost_fn, objective="stabilize", return_seq=True, warm_start=warm)
        warm = torch.cat([a_seq[:, 1:], a_seq.new_zeros((1, 1, env.action_dim))], dim=1)
        prev_act = act
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if it >= n_warmup:
            times.append(dt_ms)
    t_t = torch.tensor(times, dtype=torch.float64)
    return {
        "e2e_p50_ms": float(torch.quantile(t_t, 0.50).item()),
        "e2e_p95_ms": float(torch.quantile(t_t, 0.95).item()),
        "e2e_mean_ms": float(t_t.mean().item()),
        "n_iters": int(n_iters),
    }


def _run_mode_latency(args: argparse.Namespace, device: torch.device) -> int:
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = args.env in ("ns2d_turb_switch", "ns2d_jets_switch")
    env = build_env(args.env, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    test_id = data["test_id"]
    n_test = 8 if args.smoke else min(64, int(test_id["u"].shape[0]))
    id_u0 = test_id["u"][:n_test, 0].to(device)
    id_fp = test_id["forcing_params"][:n_test].to(device) if test_id.get("forcing_params") is not None else None
    id_noise = test_id.get("eval_noise")

    n_warmup = 4 if args.smoke else 20
    n_iters = 20 if args.smoke else 200
    budgets = [2, 4, 6, 10, 20]

    rows: List[Dict[str, Any]] = []
    # Classical DMDc_KF_LQR CPU step timing + ID gain
    dmdc = _fit_dmdc_lqr_controller(env, args.env, data["train_100"], meta)
    with torch.no_grad():
        st1 = id_u0[:1]
        mean1 = dmdc["init_mean"].expand(1, dmdc["d"]).clone()
        p1 = dmdc["prior"].expand(1, dmdc["d"], dmdc["d"]).clone()
        m_ones = torch.ones(1, dmdc["C"].shape[0], dtype=torch.float64)
        r_diag = torch.diag(dmdc["var"])
        d_times = []
        for it in range(n_warmup + n_iters):
            t0 = time.perf_counter()
            yk, _ = env.observe_sparse(st1, num_sensors=M, noise_std=noise_std)
            yk_c = yk.cpu().double()
            pc = p1 @ dmdc["C"].unsqueeze(0).transpose(1, 2)
            l_kf = torch.linalg.solve(dmdc["C"].unsqueeze(0) @ pc + r_diag, pc.transpose(1, 2)).transpose(1, 2)
            m_up = mean1 + ((yk_c - mean1 @ dmdc["C"].T)[:, None, :] @ l_kf.transpose(1, 2)).squeeze(1)
            _ = (-(m_up @ dmdc["K0"].T + dmdc["bias0"])).clamp(-1.2, 1.2)
            d_times.append((time.perf_counter() - t0) * 1000.0)
        d_t = torch.tensor(d_times[n_warmup:], dtype=torch.float64)
    j_unc = torch.zeros(n_test, device=device)
    uu = id_u0.clone()
    za = torch.zeros(n_test, env.action_dim, device=device)
    with torch.no_grad():
        for k in range(H):
            uu = env.step(uu, za, forcing_params=_fp_at(id_fp, k))
            j_unc = j_unc + env.compute_step_cost(uu, za)
    dmdc_eval = _eval_dmdc_long(env, dmdc, id_u0, id_fp, id_noise[:n_test].to(device), {H: j_unc}, H, [H])
    rows.append(
        {
            "method": "DMDc_KF_LQR",
            "budget": "LQR_cpu",
            "e2e_p50_ms": float(torch.quantile(d_t, 0.50).item()),
            "e2e_p95_ms": float(torch.quantile(d_t, 0.95).item()),
            "e2e_mean_ms": float(d_t.mean().item()),
            "id_gain_pct": dmdc_eval["gains_by_step"][str(H)]["paired_gain_pct"],
            "n_iters": int(n_iters),
        }
    )

    for m in args.methods:
        use_seed = 42 if m in ("res_linear_exact", "res_zero_exp_sat", "res_zero_imp_nosat") else args.seed
        cp = args.ckpt_dir / f"{args.env}__{m}__seed{use_seed}" / "checkpoint.pt"
        if not cp.exists():
            print(f"[WARN] Missing checkpoint {cp}, skipping {m}", flush=True)
            continue
        mod, _, _ = _load_ckpt(cp, device)
        b_list = budgets if m in ("res_ph_cayley", "res_linear_exact") else [20]
        for gs in b_list:
            lat = _measure_full_e2e_batch1_step(env, mod, id_u0, M, noise_std, gs, "grad", n_warmup=n_warmup, n_iters=n_iters)
            ev = evaluate_closed_loop_control(
                env, mod, m, id_u0, H, M, noise_std, objective="stabilize", forcing_params=id_fp, eval_noise=id_noise,
                cem_seed=args.seed * 100 + 1, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=gs,
            )
            rec = {"method": m, "budget": f"grad_{gs}", **lat, "id_gain_pct": float(ev["paired_gain_pct"]), "worst_10pct_gain_pct": float(ev["worst_10pct_gain_pct"])}
            rows.append(rec)
            print(f"[E12 {args.env}] {m:16s} grad={gs:2d} | p50={lat['e2e_p50_ms']:6.2f}ms | ID={ev['paired_gain_pct']:6.2f}%", flush=True)

        if m == "res_ph_cayley":
            lat_hy = _measure_full_e2e_batch1_step(env, mod, id_u0, M, noise_std, 4, "hybrid", n_warmup=n_warmup, n_iters=n_iters)
            ev_hy = evaluate_closed_loop_control(
                env, mod, m, id_u0, H, M, noise_std, objective="stabilize", forcing_params=id_fp, eval_noise=id_noise,
                cem_seed=args.seed * 100 + 1, planner_cost="decode", mpc_mode="hybrid", plan_horizon=6, grad_steps=4,
            )
            rows.append({"method": m, "budget": "hybrid_cem48_g4", **lat_hy, "id_gain_pct": float(ev_hy["paired_gain_pct"]), "worst_10pct_gain_pct": float(ev_hy["worst_10pct_gain_pct"])})

    (args.out_dir / "e12_latency_pareto.json").write_text(
        json.dumps({"env": args.env, "seed": args.seed, "rows": rows}, indent=2), encoding="utf-8"
    )
    print(f"Saved -> {args.out_dir / 'e12_latency_pareto.json'}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-9 E6 Regret & E12 End-to-End Budget Pareto.")
    parser.add_argument("--mode", required=True, choices=["regret", "latency"])
    parser.add_argument("--env", required=True, choices=["ns2d_turb_switch", "ns2d_jets_switch", "ks1d_burnin"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/wave9_p0_attrib"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["res_ph_cayley", "res_linear_exact", "res_free_exp_sat", "res_free_exp_nosat", "res_free_lowrank", "res_gru_rssm"],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "regret":
        return _run_mode_regret(args, device)
    return _run_mode_latency(args, device)


if __name__ == "__main__":
    raise SystemExit(main())
