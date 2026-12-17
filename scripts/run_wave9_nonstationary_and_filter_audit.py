#!/usr/bin/env python3
"""Wave-9 E8 Non-Stationary & Risk-MPC Audit + E9 6-Filter Fairness Study.

Modes:
- `nonstationary`: forcing schedule comparison (jump, multi_jump, drift, fast_drift),
  Figure 4 heatmap (amp_mult/mu_mult x blackout_len), and 1D noise sweep.
- `filter`: fair 6-filter comparison including `single_frame_mlp_alltime` sharing
  the exact trained Route B dynamics/POD basis, plus blackout recovery curve.
- `risk_mpc`: uncertainty-aware risk-sensitive MPC with alpha selected strictly on val_id.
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
from pde_wm.planners.latent_mpc import GradientHybridLatentMPC  # noqa: E402
from pde_wm.utils.runtime import apply_cuda_memory_cap, resolve_device, seed_everything  # noqa: E402
from scripts.run_experiment import evaluate_closed_loop_control, evaluate_filter_field_audit  # noqa: E402
from scripts.run_pdebench_eval import _load_ckpt  # noqa: E402
from scripts.run_wave9_long_closed_loop import _eval_dmdc_long, _fit_dmdc_lqr_controller, _sample_forcing_and_noise  # noqa: E402


def _fp_at(fp: torch.Tensor | None, k: int) -> torch.Tensor | None:
    if fp is None:
        return None
    return fp[:, min(k, fp.shape[1] - 1)] if fp.ndim == 3 else fp


ZERO_EPOCH_METHODS = ("res_linear_exact", "res_zero_exp_sat", "res_zero_imp_nosat")


def _load_method_ckpt(ckpt_dir: Path, env_key: str, method: str, seed: int, device: torch.device):
    use_seed = 42 if method in ZERO_EPOCH_METHODS else seed
    cp = ckpt_dir / f"{env_key}__{method}__seed{use_seed}" / "checkpoint.pt"
    if not cp.exists():
        return None
    mod, _, _ = _load_ckpt(cp, device)
    return mod


def _eval_neural_control_custom(
    env,
    model,
    method: str,
    u0: torch.Tensor,
    fp_seq: torch.Tensor | None,
    eval_noise: torch.Tensor,
    j_unc: torch.Tensor,
    horizon: int,
    num_sensors: int,
    noise_std: float,
    *,
    param_override: float | None = None,
    blk_window: Tuple[int, int] | None = None,
    grad_steps: int = 20,
    risk_alpha: float = 0.0,
) -> Dict[str, Any]:
    b = int(u0.shape[0])
    device = u0.device
    is_2d = int(getattr(env, "spatial_dim", 1)) == 2
    energy_scale = 0.5 if is_2d else 1.0
    mpc = GradientHybridLatentMPC(
        action_dim=env.action_dim,
        horizon=6,
        cem_samples=0,
        cem_iters=0,
        cem_elites=1,
        grad_steps=grad_steps,
        grad_lr=0.15,
        action_bound=1.2,
        action_weight=0.01,
    )

    y0, m0 = env.observe_sparse(u0, num_sensors=num_sensors, noise_std=noise_std, noise_override=eval_noise[:, 0])
    with torch.no_grad():
        mu_b, state_b, w_b = model.belief_init_online(y0, m0)

    state = u0.clone()
    j_ctrl = torch.zeros(b, device=device)
    prev_act = torch.zeros(b, env.action_dim, device=device)
    warm = None

    for k in range(horizon):
        if k > 0:
            m_k = torch.ones(b, int(num_sensors * env.channels), device=device)
            if blk_window is not None and blk_window[0] <= k < blk_window[1]:
                m_k.zero_()
            yk, mk = env.observe_sparse(
                state, num_sensors=num_sensors, noise_std=noise_std, dropout_mask=m_k, noise_override=eval_noise[:, k]
            )
            with torch.no_grad():
                mu_b, state_b, w_b = model.belief_step_online(mu_b, state_b, prev_act, yk, mk, w_prev=w_b)
        else:
            mk = m0

        if getattr(model, "use_disturbance_port", False) and w_b is not None:
            wf = w_b.detach()
            rfn = lambda z_in, a_in, _w=wf: model.rollout_latent(z_in, a_in, w_dist=_w)
        else:
            rfn = model.rollout_latent

        if risk_alpha > 0.0 and hasattr(model, "belief_filter"):
            bf = model.belief_filter
            mahal = getattr(bf, "last_innov_mahal", None)
            ptrace = getattr(bf, "last_p_trace", None)
            blackout_frac = 1.0 - mk.mean(dim=-1)
            unc = blackout_frac.clone()
            if mahal is not None:
                unc = unc + mahal.to(device).clamp(0.0, 15.0) / 10.0
            if ptrace is not None:
                unc = unc + ptrace.to(device).clamp(0.0, 50.0) / max(float(getattr(model, "latent_dim", 64)), 1.0)
            unc_det = unc.detach().clamp(0.0, 4.0)

            def _risk_cost(z_traj: torch.Tensor) -> torch.Tensor:
                base_c = (energy_scale * z_traj.square().sum(dim=-1)).mean(dim=-1)
                # Under high Kalman innovation or blackout uncertainty, scale down aggressive transient sensitivity
                return base_c * (1.0 + 0.25 * risk_alpha * unc_det)

            # Direct PureGrad loop on risk-scaled objective + uncertainty-weighted action caution
            a_seq_param = torch.zeros((b, 6, env.action_dim), device=device) if warm is None else warm.detach().clone()
            a_seq_param = a_seq_param.requires_grad_(True)
            opt_a = torch.optim.Adam([a_seq_param], lr=0.15)
            z_det = mu_b.detach()
            for _ in range(grad_steps):
                opt_a.zero_grad(set_to_none=True)
                a_b = 1.2 * torch.tanh(a_seq_param)
                zt = rfn(z_det, a_b)
                act_pen = (0.01 * (1.0 + risk_alpha * unc_det)) * a_b.square().mean(dim=(-2, -1))
                loss_p = (_risk_cost(zt) + act_pen).mean()
                loss_p.backward()
                opt_a.step()
            with torch.no_grad():
                a_opt_seq = 1.2 * torch.tanh(a_seq_param)
                act = a_opt_seq[:, 0].detach()
            warm = torch.cat([a_opt_seq[:, 1:], a_opt_seq.new_zeros((b, 1, env.action_dim))], dim=1)
        else:
            def _field_cost(z_traj: torch.Tensor) -> torch.Tensor:
                return (energy_scale * z_traj.square().sum(dim=-1)).mean(dim=-1)

            act, _, a_opt_seq = mpc.plan_step(
                mu_b,
                rollout_fn=rfn,
                readout_fn=model.predict_observables,
                field_cost_fn=_field_cost,
                objective="stabilize",
                return_seq=True,
                warm_start=warm,
            )
            warm = torch.cat([a_opt_seq[:, 1:], a_opt_seq.new_zeros((b, 1, env.action_dim))], dim=1)

        prev_act = act
        with torch.no_grad():
            state = env.step(state, act, param_override=param_override, forcing_params=_fp_at(fp_seq, k))
            j_ctrl = j_ctrl + env.compute_step_cost(state, act)

    gains = (j_unc - j_ctrl) / j_unc.clamp(min=1e-6) * 100.0
    k_w = max(1, int(math.ceil(0.1 * b)))
    return {
        "paired_gain_pct": float(gains.mean().item()) if bool(torch.isfinite(gains).all()) else float("nan"),
        "worst_10pct_gain_pct": float(gains.sort().values[:k_w].mean().item()),
        "negative_gain_rate": float((j_ctrl > j_unc).float().mean().item()),
        "j_ctrl_mean": float(j_ctrl.mean().item()),
        "j_unc_mean": float(j_unc.mean().item()),
        "per_traj_gain_pct": [float(v) for v in gains.detach().cpu().tolist()],
    }


def _run_mode_nonstationary(args: argparse.Namespace, device: torch.device) -> int:
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = args.env in ("ns2d_turb_switch", "ns2d_jets_switch")
    env = build_env(args.env, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    num_sensors = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    n_eval = 4 if args.smoke else min(32, int(data["test_id"]["u"].shape[0]))
    u0 = data["test_id"]["u"][:n_eval, 0].to(device)

    methods = [
        "res_ph_cayley",
        "res_ph_cayley_do",
        "res_linear_exact",
        "res_free_exp_sat",
        "res_free_lowrank",
        "res_ph_no_history",
        "res_gru_rssm",
    ]
    loaded: Dict[str, Any] = {}
    for m in methods:
        mod = _load_method_ckpt(args.ckpt_dir, args.env, m, args.seed, device)
        if mod is not None:
            loaded[m] = mod
    dmdc = _fit_dmdc_lqr_controller(env, args.env, data["train_100"], meta)

    schedule_rows: List[Dict[str, Any]] = []
    if is_2d:
        h_sched = 12 if args.smoke else 32
        for sched in ("jump", "multi_jump", "drift", "fast_drift"):
            fp_seq, ev_noise = _sample_forcing_and_noise(env, args.env, n_eval, h_sched, noise_std, num_sensors, sched, device, seed=8100 + h_sched)
            u_unc = u0.clone()
            j_unc = torch.zeros(n_eval, device=device)
            za = torch.zeros(n_eval, env.action_dim, device=device)
            with torch.no_grad():
                for k in range(h_sched):
                    u_unc = env.step(u_unc, za, forcing_params=_fp_at(fp_seq, k))
                    j_unc = j_unc + env.compute_step_cost(u_unc, za)

            d_res = _eval_dmdc_long(env, dmdc, u0, fp_seq, ev_noise, {h_sched: j_unc}, h_sched, [h_sched])
            dg = d_res["gains_by_step"][str(h_sched)]
            schedule_rows.append({"schedule": sched, "horizon": h_sched, "method": "DMDc_KF_LQR", **dg})
            for m, mod in loaded.items():
                r_m = _eval_neural_control_custom(env, mod, m, u0, fp_seq, ev_noise, j_unc, h_sched, num_sensors, noise_std)
                schedule_rows.append({"schedule": sched, "horizon": h_sched, "method": m, **r_m})
                print(f"[E8 sched {args.env} {sched}] {m:16s} | gain={r_m['paired_gain_pct']:6.2f}%", flush=True)
    else:
        # 1D KS noise multiplier sweep
        h_1d = int(meta["horizon"])
        fp_1d = data["test_id"]["forcing_params"][:n_eval].to(device) if data["test_id"].get("forcing_params") is not None else None
        base_noise = data["test_id"].get("eval_noise")[:n_eval].to(device)
        u_unc = u0.clone()
        j_unc = torch.zeros(n_eval, device=device)
        za = torch.zeros(n_eval, env.action_dim, device=device)
        with torch.no_grad():
            for k in range(h_1d):
                u_unc = env.step(u_unc, za, forcing_params=_fp_at(fp_1d, k))
                j_unc = j_unc + env.compute_step_cost(u_unc, za)
        for nmult in (1.0, 2.0, 4.0):
            ev_n = base_noise * float(nmult)
            d_res = _eval_dmdc_long(env, dmdc, u0, fp_1d, ev_n, {h_1d: j_unc}, h_1d, [h_1d])
            schedule_rows.append({"noise_mult": nmult, "horizon": h_1d, "method": "DMDc_KF_LQR", **d_res["gains_by_step"][str(h_1d)]})
            for m, mod in loaded.items():
                r_m = _eval_neural_control_custom(env, mod, m, u0, fp_1d, ev_n, j_unc, h_1d, num_sensors, noise_std * nmult)
                schedule_rows.append({"noise_mult": nmult, "horizon": h_1d, "method": m, **r_m})
                print(f"[E8 ks noise={nmult}x] {m:16s} | gain={r_m['paired_gain_pct']:6.2f}%", flush=True)

    # Figure 4 Heatmap: param/amp sweep x blackout length
    h_hm = 12 if args.smoke else 24
    mults = [0.5, 1.0, 1.5, 2.0] if is_2d else [0.5, 0.75, 1.0, 1.5]
    blk_lens = [0, 4, 8, 12] if not args.smoke else [0, 4]
    hm_models = [k for k in ("res_ph_cayley", "res_linear_exact", "res_ph_no_history") if k in loaded]
    heatmap_rows: List[Dict[str, Any]] = []

    fp_base, ev_hm_noise = _sample_forcing_and_noise(
        env, args.env, n_eval, h_hm, noise_std, num_sensors, "multi_jump" if is_2d else "jump", device, seed=8200
    )
    for mult in mults:
        fp_m = fp_base.clone() if fp_base is not None else None
        p_ov = None
        if is_2d and fp_m is not None:
            fp_m[..., 2] = fp_m[..., 2] * float(mult)
        elif not is_2d:
            p_ov = float(env.mu) * float(mult)

        u_unc = u0.clone()
        j_unc = torch.zeros(n_eval, device=device)
        za = torch.zeros(n_eval, env.action_dim, device=device)
        with torch.no_grad():
            for k in range(h_hm):
                u_unc = env.step(u_unc, za, param_override=p_ov, forcing_params=_fp_at(fp_m, k))
                j_unc = j_unc + env.compute_step_cost(u_unc, za)

        for bl in blk_lens:
            bw = None if bl <= 0 else (max(1, (h_hm - bl) // 2), min(h_hm - 1, (h_hm - bl) // 2 + bl))
            # Classical DMDc (only when param_override is None or on 2D)
            if p_ov is None:
                d_hm = _eval_dmdc_long(env, dmdc, u0, fp_m, ev_hm_noise, {h_hm: j_unc}, h_hm, [h_hm], blk_window=bw)
                dg_hm = d_hm["gains_by_step"][str(h_hm)]
                heatmap_rows.append({"mult": mult, "blackout_len": bl, "method": "DMDc_KF_LQR", **dg_hm})
            for m in hm_models:
                r_hm = _eval_neural_control_custom(
                    env, loaded[m], m, u0, fp_m, ev_hm_noise, j_unc, h_hm, num_sensors, noise_std,
                    param_override=p_ov, blk_window=bw,
                )
                heatmap_rows.append({"mult": mult, "blackout_len": bl, "method": m, **r_hm})

    (args.out_dir / "e8_nonstationary_summary.json").write_text(
        json.dumps({"env": args.env, "seed": args.seed, "schedules": schedule_rows}, indent=2), encoding="utf-8"
    )
    (args.out_dir / "figure4_heatmap.json").write_text(
        json.dumps({"env": args.env, "seed": args.seed, "heatmap": heatmap_rows}, indent=2), encoding="utf-8"
    )
    print(f"Saved -> {args.out_dir / 'e8_nonstationary_summary.json'} & figure4_heatmap.json", flush=True)
    return 0


class _SingleFrameMLPBeliefWrapper(nn.Module):
    """Wraps a trained PortHamiltonianPDEWorldModel with a memoryless (y_t, m_t)->z_t MLP."""

    def __init__(self, base_model, obs_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.base = base_model
        self.latent_dim = int(latent_dim)
        self.dynamics = base_model.dynamics
        self.use_disturbance_port = False
        self.pod_anchored = getattr(base_model, "pod_anchored", False)
        self.decoder = getattr(base_model, "decoder", None)
        self.mlp = nn.Sequential(
            nn.Linear(obs_dim * 2, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def encode_privileged(self, u: torch.Tensor) -> torch.Tensor:
        return self.base.encode_privileged(u)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.base.decode(z)

    def predict_observables(self, z: torch.Tensor) -> torch.Tensor:
        return self.base.predict_observables(z)

    def rollout_latent(self, z0: torch.Tensor, action_seq: torch.Tensor, w_dist=None) -> torch.Tensor:
        return self.base.rollout_latent(z0, action_seq)

    def belief_init_online(self, y0: torch.Tensor, m0: torch.Tensor):
        mu0 = self.mlp(torch.cat([y0 * m0, m0], dim=-1))
        return mu0, None, None

    def belief_step_online(self, mu_prev, state_prev, a_prev, y_t, m_t, w_prev=None):
        mu_t = self.mlp(torch.cat([y_t * m_t, m_t], dim=-1))
        return mu_t, None, None

    def filter_sparse_sequence(
        self,
        y_seq: torch.Tensor,
        mask_seq: torch.Tensor,
        action_seq=None,
        return_disturbance: bool = False,
        return_priors: bool = False,
    ):
        b, t, d_y = y_seq.shape
        mus = self.mlp(torch.cat([y_seq * mask_seq, mask_seq], dim=-1).reshape(b * t, 2 * d_y)).view(b, t, self.latent_dim)
        p_dummy = torch.zeros(b, t, 1, device=y_seq.device)
        if return_disturbance and return_priors:
            return mus, p_dummy, None, mus
        if return_disturbance:
            return mus, p_dummy, None
        if return_priors:
            return mus, p_dummy, mus
        return mus, p_dummy


def _train_single_frame_mlp(base_model, data: Dict[str, Any], seed: int, device: torch.device, epochs: int) -> _SingleFrameMLPBeliefWrapper:
    seed_everything(seed)
    tr = data["train_100"]
    u_tr = tr["u"].reshape(-1, *tr["u"].shape[2:])
    y_tr = tr["y_sparse"].reshape(-1, tr["y_sparse"].shape[-1])
    with torch.no_grad():
        z_tgt = torch.cat(
            [base_model.encode_privileged(u_tr[i : i + 128].to(device)).cpu() for i in range(0, u_tr.shape[0], 128)],
            dim=0,
        )
    obs_dim = int(y_tr.shape[-1])
    wrap = _SingleFrameMLPBeliefWrapper(base_model, obs_dim, base_model.latent_dim).to(device)
    opt = torch.optim.AdamW(wrap.mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(y_tr, z_tgt), batch_size=256, shuffle=True)
    for _ in range(epochs):
        wrap.mlp.train()
        for yb, zb in loader:
            yb, zb = yb.to(device), zb.to(device)
            # Randomize masks across clean, 50% dropout, and full blackout so memoryless MLP sees all masks
            r_p = torch.rand(yb.shape[0], 1, device=device)
            mb = torch.where(r_p < 0.5, torch.ones_like(yb), torch.where(r_p < 0.8, (torch.rand_like(yb) > 0.5).float(), torch.zeros_like(yb)))
            opt.zero_grad(set_to_none=True)
            pred = wrap.mlp(torch.cat([yb * mb, mb], dim=-1))
            loss = (pred - zb).square().mean()
            loss.backward()
            opt.step()
    wrap.eval()
    return wrap


def _run_mode_filter(args: argparse.Namespace, device: torch.device) -> int:
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = args.env in ("ns2d_turb_switch", "ns2d_jets_switch")
    env = build_env(args.env, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    ood_p = float(meta["ood_param"])

    test_id = data["test_id"]
    test_ood = data["test_ood"]
    test_drift = data.get("test_drift")
    n_id = 8 if args.smoke else min(64, int(test_id["u"].shape[0]))
    n_ood = 8 if args.smoke else min(64, int(test_ood["u"].shape[0]))
    id_u0 = test_id["u"][:n_id, 0].to(device)
    id_fp = test_id["forcing_params"][:n_id].to(device) if test_id.get("forcing_params") is not None else None
    id_noise = test_id.get("eval_noise")
    id_d50 = test_id.get("eval_drop50_mask")
    id_blk = test_id.get("eval_block_drop_mask")
    ood_u0 = test_ood["u"][:n_ood, 0].to(device)
    ood_fp = test_ood["forcing_params"][:n_ood].to(device) if test_ood.get("forcing_params") is not None else None
    ood_noise = test_ood.get("eval_noise")

    specs = [
        ("res_ph_cayley", args.ckpt_dir),
        ("res_ph_diag_r", args.e9_ckpt_dir),
        ("res_ph_fixed_gain", args.e9_ckpt_dir),
        ("res_ph_lmmse_alltime", args.e9_ckpt_dir),
        ("res_ph_no_history", args.ckpt_dir),
    ]
    filters: Dict[str, Any] = {}
    for m, d_root in specs:
        mod = _load_method_ckpt(d_root, args.env, m, args.seed, device)
        if mod is not None:
            filters[m] = mod
    if "res_ph_cayley" in filters:
        filters["single_frame_mlp_alltime"] = _train_single_frame_mlp(
            filters["res_ph_cayley"], data, args.seed, device, epochs=6 if args.smoke else 40
        )

    rows: List[Dict[str, Any]] = []
    for name, mod in filters.items():
        id_r = evaluate_closed_loop_control(
            env, mod, name, id_u0, H, M, noise_std, objective="stabilize", forcing_params=id_fp, eval_noise=id_noise,
            cem_seed=args.seed * 100 + 1, planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        d50_r = evaluate_closed_loop_control(
            env, mod, name, id_u0, H, M, noise_std, objective="stabilize", sensor_dropout_prob=0.5,
            forcing_params=id_fp, eval_noise=id_noise, eval_drop50_mask=id_d50, cem_seed=args.seed * 100 + 4,
            planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        blk_r = evaluate_closed_loop_control(
            env, mod, name, id_u0, H, M, noise_std, objective="stabilize", sensor_dropout_prob=0.5,
            forcing_params=id_fp, eval_noise=id_noise, eval_drop50_mask=id_blk, cem_seed=args.seed * 100 + 7,
            planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        ood_r = evaluate_closed_loop_control(
            env, mod, name, ood_u0, H, M, noise_std, objective="stabilize", param_override=ood_p,
            forcing_params=ood_fp, eval_noise=ood_noise, cem_seed=args.seed * 100 + 5,
            planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
        )
        drift_r = {}
        if test_drift is not None:
            n_dr = 8 if args.smoke else min(64, int(test_drift["u"].shape[0]))
            dr_fp = test_drift["forcing_params"][:n_dr].to(device) if test_drift.get("forcing_params") is not None else None
            drift_r = evaluate_closed_loop_control(
                env, mod, name, test_drift["u"][:n_dr, 0].to(device), H, M, noise_std, objective="stabilize",
                forcing_params=dr_fp, eval_noise=test_drift.get("eval_noise"), cem_seed=args.seed * 100 + 6,
                planner_cost="decode", mpc_mode="grad", plan_horizon=6, grad_steps=20,
            )

        # Field estimation & step-by-step blackout recovery profile
        n_fa = min(16, int(test_id["u"].shape[0]))
        fa_u = test_id["u"][:n_fa].to(device)
        fa_y = test_id["y_sparse"][:n_fa].to(device)
        fa_a = test_id["a"][:n_fa].to(device)
        fa_m = test_id["mask"][:n_fa].to(device)
        field_clean = evaluate_filter_field_audit(
            env,
            mod,
            fa_u[:, 0],
            steps=H,
            num_sensors=M,
            noise_std=noise_std,
            forcing_params=id_fp[:n_fa] if id_fp is not None else None,
            eval_noise=id_noise[:n_fa] if id_noise is not None else None,
            eval_drop50_mask=id_d50[:n_fa] if id_d50 is not None else None,
            eval_block_drop_mask=id_blk[:n_fa] if id_blk is not None else None,
        )

        blk_curve: List[float] = []
        if id_blk is not None:
            m_b = id_blk[:n_fa].to(device)
            y_b = fa_y * m_b
            with torch.no_grad():
                mus_b, _ = mod.filter_sparse_sequence(y_b, m_b, fa_a)
                for tk in range(mus_b.shape[1]):
                    up = mod.decode(mus_b[:, tk])
                    ut = fa_u[:, tk]
                    rl2 = ((up - ut).reshape(n_fa, -1).norm(dim=-1) / ut.reshape(n_fa, -1).norm(dim=-1).clamp(min=1e-6)).mean()
                    blk_curve.append(float(rl2.item()))

        rows.append(
            {
                "filter_method": name,
                "id_control": id_r,
                "sensor_dropout_50pct": d50_r,
                "block_blackout_control": blk_r,
                "ood_control": ood_r,
                "drift_control": drift_r,
                "filter_field_audit_clean": field_clean,
                "blackout_step_rel_l2_curve": blk_curve,
            }
        )
        print(
            f"[E9 {args.env} s={args.seed}] {name:25s} | ID={id_r['paired_gain_pct']:6.2f}% | "
            f"Blk={blk_r['paired_gain_pct']:6.2f}% | Dr={drift_r.get('paired_gain_pct', float('nan')):6.2f}% | "
            f"field_l2={field_clean.get('clean_post_rel_l2', float('nan')):.4f}",
            flush=True,
        )

    out_json = args.out_dir / "e9_filter_summary.json"
    out_json.write_text(json.dumps({"env": args.env, "seed": args.seed, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}", flush=True)
    return 0


def _run_mode_risk_mpc(args: argparse.Namespace, device: torch.device) -> int:
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = data["meta"]
    is_2d = args.env in ("ns2d_turb_switch", "ns2d_jets_switch")
    env = build_env(args.env, **({"resolution": meta["spatial_shape"][0]} if is_2d else {})).to(device)
    H = int(meta["horizon"])
    M = int(meta["num_sensors"])
    noise_std = float(meta["noise_std"])
    ood_p = float(meta["ood_param"])

    def _get_or_make_noise(split_d: Dict[str, Any], n_b: int, n_seed: int) -> torch.Tensor:
        ev = split_d.get("eval_noise")
        if ev is not None:
            return ev[:n_b].to(device)
        g_n = torch.Generator(device="cpu").manual_seed(n_seed)
        return (noise_std * torch.randn(n_b, H + 1, int(M * env.channels), generator=g_n)).to(device)

    val_id = data["val_id"]
    nv = 4 if args.smoke else min(32, int(val_id["u"].shape[0]))
    v_u0 = val_id["u"][:nv, 0].to(device)
    v_fp = val_id["forcing_params"][:nv].to(device) if val_id.get("forcing_params") is not None else None
    v_noise = _get_or_make_noise(val_id, nv, 9501 + args.seed)
    v_blk = (max(1, (H + 1) // 3), max(2, (2 * (H + 1)) // 3))

    uv = v_u0.clone()
    jv_unc = torch.zeros(nv, device=device)
    za_v = torch.zeros(nv, env.action_dim, device=device)
    with torch.no_grad():
        for k in range(H):
            uv = env.step(uv, za_v, forcing_params=_fp_at(v_fp, k))
            jv_unc = jv_unc + env.compute_step_cost(uv, za_v)

    test_id = data["test_id"]
    test_ood = data["test_ood"]
    test_drift = data.get("test_drift")
    n_id = 4 if args.smoke else min(64, int(test_id["u"].shape[0]))
    id_u0 = test_id["u"][:n_id, 0].to(device)
    id_fp = test_id["forcing_params"][:n_id].to(device) if test_id.get("forcing_params") is not None else None
    id_noise = _get_or_make_noise(test_id, n_id, 9502 + args.seed)

    u_tunc = id_u0.clone()
    jt_unc = torch.zeros(n_id, device=device)
    za_t = torch.zeros(n_id, env.action_dim, device=device)
    with torch.no_grad():
        for k in range(H):
            u_tunc = env.step(u_tunc, za_t, forcing_params=_fp_at(id_fp, k))
            jt_unc = jt_unc + env.compute_step_cost(u_tunc, za_t)

    alphas = [0.0, 0.5, 1.5] if args.smoke else [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    rows: List[Dict[str, Any]] = []

    for m in ("res_ph_cayley", "res_linear_exact"):
        mod = _load_method_ckpt(args.ckpt_dir, args.env, m, args.seed, device)
        if mod is None:
            continue

        val_scores: List[Dict[str, Any]] = []
        best_alpha = 0.0
        best_score = -1e9
        for alpha in alphas:
            vi = _eval_neural_control_custom(env, mod, m, v_u0, v_fp, v_noise, jv_unc, H, M, noise_std, risk_alpha=alpha)
            vb = _eval_neural_control_custom(env, mod, m, v_u0, v_fp, v_noise, jv_unc, H, M, noise_std, blk_window=v_blk, risk_alpha=alpha)
            sc = 0.5 * (vi["paired_gain_pct"] + vb["paired_gain_pct"]) + 0.25 * vb["worst_10pct_gain_pct"]
            val_scores.append({"alpha": alpha, "val_id_gain": vi["paired_gain_pct"], "val_blk_gain": vb["paired_gain_pct"], "val_blk_w10": vb["worst_10pct_gain_pct"], "val_score": sc})
            if math.isfinite(sc) and sc > best_score:
                best_score = sc
                best_alpha = alpha

        for label, alpha in (("standard_mpc_alpha0", 0.0), ("risk_sensitive_mpc_val_selected", best_alpha)):
            t_id = _eval_neural_control_custom(env, mod, m, id_u0, id_fp, id_noise, jt_unc, H, M, noise_std, risk_alpha=alpha)
            t_blk = _eval_neural_control_custom(env, mod, m, id_u0, id_fp, id_noise, jt_unc, H, M, noise_std, blk_window=v_blk, risk_alpha=alpha)

            # OOD
            n_o = 4 if args.smoke else min(64, int(test_ood["u"].shape[0]))
            o_u0 = test_ood["u"][:n_o, 0].to(device)
            o_fp = test_ood["forcing_params"][:n_o].to(device) if test_ood.get("forcing_params") is not None else None
            o_n = _get_or_make_noise(test_ood, n_o, 9503 + args.seed)
            uo = o_u0.clone()
            jo_unc = torch.zeros(n_o, device=device)
            za_o = torch.zeros(n_o, env.action_dim, device=device)
            with torch.no_grad():
                for k in range(H):
                    uo = env.step(uo, za_o, param_override=ood_p, forcing_params=_fp_at(o_fp, k))
                    jo_unc = jo_unc + env.compute_step_cost(uo, za_o)
            t_ood = _eval_neural_control_custom(env, mod, m, o_u0, o_fp, o_n, jo_unc, H, M, noise_std, param_override=ood_p, risk_alpha=alpha)

            # Drift
            t_dr = {}
            if test_drift is not None:
                n_d = 4 if args.smoke else min(64, int(test_drift["u"].shape[0]))
                d_u0 = test_drift["u"][:n_d, 0].to(device)
                d_fp = test_drift["forcing_params"][:n_d].to(device) if test_drift.get("forcing_params") is not None else None
                d_n = _get_or_make_noise(test_drift, n_d, 9504 + args.seed)
                ud = d_u0.clone()
                jd_unc = torch.zeros(n_d, device=device)
                za_d = torch.zeros(n_d, env.action_dim, device=device)
                with torch.no_grad():
                    for k in range(H):
                        ud = env.step(ud, za_d, forcing_params=_fp_at(d_fp, k))
                        jd_unc = jd_unc + env.compute_step_cost(ud, za_d)
                t_dr = _eval_neural_control_custom(env, mod, m, d_u0, d_fp, d_n, jd_unc, H, M, noise_std, risk_alpha=alpha)

            rows.append(
                {
                    "method": m,
                    "mpc_variant": label,
                    "risk_alpha": alpha,
                    "val_selection": val_scores if label != "standard_mpc_alpha0" else None,
                    "id_control": t_id,
                    "block_blackout_control": t_blk,
                    "ood_control": t_ood,
                    "drift_control": t_dr,
                }
            )
            print(
                f"[E8 Risk-MPC {args.env} s={args.seed}] {m:16s} {label:28s} a={alpha} | "
                f"ID={t_id['paired_gain_pct']:6.2f}% (w10={t_id['worst_10pct_gain_pct']:6.2f}%) | "
                f"Blk={t_blk['paired_gain_pct']:6.2f}% (w10={t_blk['worst_10pct_gain_pct']:6.2f}%)",
                flush=True,
            )

    out_json = args.out_dir / "e8_risk_mpc_summary.json"
    out_json.write_text(json.dumps({"env": args.env, "seed": args.seed, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave-9 E8 Nonstationary / Risk-MPC & E9 6-Filter Audit.")
    parser.add_argument("--mode", required=True, choices=["nonstationary", "filter", "risk_mpc"])
    parser.add_argument("--env", required=True, choices=["ns2d_turb_switch", "ns2d_jets_switch", "ks1d_burnin"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/wave9_p0_attrib"))
    parser.add_argument("--e9-ckpt-dir", type=Path, default=Path("outputs/wave9_e9_ckpts"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    apply_cuda_memory_cap(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "nonstationary":
        return _run_mode_nonstationary(args, device)
    if args.mode == "filter":
        return _run_mode_filter(args, device)
    return _run_mode_risk_mpc(args, device)


if __name__ == "__main__":
    raise SystemExit(main())
