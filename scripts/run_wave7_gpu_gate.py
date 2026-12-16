#!/usr/bin/env python3
"""Wave-7 GPU Gate (7a-7d): runs end-to-end verification on an exclusive GPU before Wave-7 launch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.models.route_b_ph_wm import PortHamiltonianPDEWorldModel
from scripts.run_experiment import build_method, evaluate_closed_loop_control, evaluate_filter_field_audit


def _run(cmd: list[str]) -> None:
    print("[GATE CMD]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Gate command failed (rc={proc.returncode}): {' '.join(cmd)}")


def gate_7a_cuda_grad_isolation(device: torch.device) -> None:
    torch.manual_seed(1103)
    u = torch.randn(6, 5, 1, 128, device=device)
    a = torch.randn(6, 4, 4, device=device)
    q = torch.rand(6, 5, 3, device=device)
    y_base = torch.randn(6, 5, 8, device=device)
    mask = torch.ones_like(y_base)

    for use_do in (False, True):
        model = PortHamiltonianPDEWorldModel(
            1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, grad_isolation=True, use_disturbance_port=use_do
        ).to(device)

        def _grads(y_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            torch.manual_seed(1103)
            torch.cuda.manual_seed_all(1103)
            model.train()
            model.zero_grad(set_to_none=True)
            loss, _ = model.compute_training_loss(u, a, y_in, mask, q)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.core_parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(model.assimilation_parameters(), 1.0)
            full_core = torch.cat(
                [
                    p.grad.detach().flatten().clone()
                    for n, p in model.named_parameters()
                    if n.split(".")[0] in ("decoder", "dynamics", "priv_encoder", "readout_head") and p.grad is not None
                ]
            )
            det_core = torch.cat(
                [
                    p.grad.detach().flatten().clone()
                    for n, p in model.named_parameters()
                    if n.split(".")[0] in ("dynamics", "readout_head") and p.grad is not None
                ]
            )
            return full_core, det_core

        g1_full, g1_det = _grads(y_base)
        g1b_full, _ = _grads(y_base)
        cuda_atomic_noise = ((g1b_full - g1_full).norm() / g1_full.norm().clamp(min=1e-12)).item()
        print(f"[Gate 7a] use_do={use_do} repeat1_cuda_atomic_noise={cuda_atomic_noise:.3e}", flush=True)
        for scale in (2.0, 10.0):
            gs_full, gs_det = _grads(y_base * scale)
            rel_full = ((gs_full - g1_full).norm() / g1_full.norm().clamp(min=1e-12)).item()
            rel_det = ((gs_det - g1_det).norm() / g1_det.norm().clamp(min=1e-12)).item()
            print(
                f"[Gate 7a] use_do={use_do} scale={scale} post_clip_core_diff={rel_full:.3e} "
                f"(dynamics+readout_diff={rel_det:.3e})",
                flush=True,
            )
            assert rel_det < 1e-7, f"Gate 7a failed deterministic core: use_do={use_do} scale={scale} rel_det={rel_det}"
            assert rel_full < 1e-6, f"Gate 7a failed full core: use_do={use_do} scale={scale} rel_full={rel_full}"


def gate_7b_cuda_causal_no_history(device: torch.device) -> None:
    torch.manual_seed(77)
    env = build_env("ks1d_burnin").to(device)
    meta = {"spatial_dim": 1, "spatial_shape": [128], "action_dim": env.action_dim, "observable_dim": 3, "channels": 1, "num_sensors": 8}
    model = build_method("ph_wm_no_history", meta, device)
    model.eval()
    u0 = env.sample_initial_state(4, device)
    r_n = evaluate_closed_loop_control(env, model, "ph_wm_no_history", u0, horizon=6, num_sensors=8, noise_std=0.0, shuffle_history=False, cem_seed=11)
    r_s = evaluate_closed_loop_control(env, model, "ph_wm_no_history", u0, horizon=6, num_sensors=8, noise_std=0.0, shuffle_history=True, cem_seed=11)
    ctrl_diff = abs(float(r_n["paired_gain_pct"]) - float(r_s["paired_gain_pct"]))
    fa = evaluate_filter_field_audit(env, model, u0, steps=6, num_sensors=8, noise_std=0.0)
    f_diff = abs(fa["clean_post_rel_l2"] - fa["clean_shuffled_rel_l2"]) + abs(fa["drop50_post_rel_l2"] - fa["drop50_shuffled_rel_l2"])
    print(f"[Gate 7b] no_history ctrl_diff={ctrl_diff:.3e} field_audit_diff={f_diff:.3e}", flush=True)
    assert ctrl_diff == 0.0 and f_diff < 1e-6, f"Gate 7b failed: ctrl_diff={ctrl_diff} f_diff={f_diff}"


def gate_7c_cuda_params_woodbury_and_dist_bound(device: torch.device) -> None:
    m_ph = PortHamiltonianPDEWorldModel(1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, dynamics_structure="ph").to(device)
    m_fl = PortHamiltonianPDEWorldModel(1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, dynamics_structure="free_lowrank").to(device)
    np_ph = sum(p.numel() for p in m_ph.parameters())
    np_fl = sum(p.numel() for p in m_fl.parameters())
    assert np_ph == np_fl, f"Param mismatch: {np_ph} vs {np_fl}"

    cell = m_ph.dynamics.eval()

    def _mv(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (m @ x.unsqueeze(-1)).squeeze(-1)

    def _dense(z: torch.Tensor, a: torch.Tensor, h: float) -> torch.Tensor:
        j, r, g, f = cell._operators(z)
        anchor = z + h * 0.5 * (_mv(j - r, z) + _mv(g, a) + f)
        j, r, g, f = cell._operators(anchor)
        mat = (h * 0.5) * (j - r)
        return torch.linalg.solve(cell.eye_d - mat, (z + _mv(mat, z) + h * (_mv(g, a) + f)).unsqueeze(-1)).squeeze(-1)

    max_wb_err = 0.0
    for h in (0.05, 0.2, 2.0, 16.0):
        z = torch.randn(16, 64, device=device)
        a = torch.randn(16, 4, device=device).clamp(-1.2, 1.2)
        x, _ = cell.forward_step(z, a, h)
        y = _dense(z, a, h)
        err = ((x - y).norm() / y.norm().clamp(min=1e-12)).item()
        max_wb_err = max(max_wb_err, err)
        assert err < 1e-5, f"Woodbury error at dt={h}: {err}"

    m_do = PortHamiltonianPDEWorldModel(1, (128,), 4, 8, rank=8, filter_v2=True, route_b_v3=True, use_disturbance_port=True, delta_max=2.0).to(device)
    mu_p = torch.randn(8, 64, device=device)
    mu_post, _, w_post = m_do.belief_filter.assimilate_step(
        mu_p, torch.zeros_like(mu_p), torch.randn(8, 4, device=device), torch.randn(8, 8, device=device) * 1e4, torch.ones(8, 8, device=device),
        y_prior_hat=torch.zeros(8, 8, device=device), w_prev=torch.zeros(8, 8, device=device), return_disturbance=True
    )
    max_delta = (mu_post - mu_p).norm(dim=-1).amax().item()
    print(f"[Gate 7c] matched_params={np_ph} max_woodbury_err={max_wb_err:.3e} max_delta_z={max_delta:.4f} max_abs_w={w_post.abs().amax().item():.4f}", flush=True)
    assert max_delta <= 2.0 + 1e-5


def gate_7d_end_to_end_gpu_smoke() -> None:
    gate_dir = REPO_ROOT / "outputs/wave7_gate"
    data_dir = gate_dir / "data"
    runs_dir = gate_dir / "runs"
    runs_b_dir = gate_dir / "runs_b"
    py = sys.executable

    _run([py, "scripts/generate_datasets.py", "--env", "ns2d_jets_switch", "--out-dir", str(data_dir), "--total-trajs", "12", "--horizon", "6", "--resolution", "16", "--num-sensors", "16", "--val-trajs", "4", "--test-trajs", "4", "--audit-states", "8", "--seed", "42"])
    _run([py, "scripts/generate_datasets.py", "--env", "ks1d_burnin", "--out-dir", str(data_dir), "--total-trajs", "12", "--horizon", "6", "--burnin-steps", "10", "--num-sensors", "8", "--val-trajs", "4", "--test-trajs", "4", "--audit-states", "8", "--seed", "42"])
    _run([py, "scripts/generate_datasets.py", "--env", "burgers1d", "--out-dir", str(data_dir), "--total-trajs", "12", "--horizon", "6", "--num-sensors", "8", "--val-trajs", "4", "--test-trajs", "4", "--audit-states", "8", "--seed", "42"])

    _run([py, "scripts/run_experiment.py", "--dataset", str(data_dir / "ns2d_jets_switch_dataset.pt"), "--method", "ph_wm_cayley_do", "--epochs", "2", "--warmup-epochs", "1", "--batch-size", "4", "--seed", "42", "--out-dir", str(runs_dir)])
    _run([py, "scripts/run_experiment.py", "--dataset", str(data_dir / "ks1d_burnin_dataset.pt"), "--method", "ph_wm_free_lowrank", "--epochs", "2", "--warmup-epochs", "1", "--batch-size", "4", "--seed", "42", "--out-dir", str(runs_dir)])
    _run([py, "scripts/run_experiment.py", "--dataset", str(data_dir / "burgers1d_dataset.pt"), "--method", "ph_wm_cayley_do", "--epochs", "2", "--warmup-epochs", "1", "--batch-size", "4", "--seed", "42", "--out-dir", str(runs_b_dir)])

    sw_sum = json.loads((runs_dir / "ns2d_jets_switch__ph_wm_cayley_do__seed42/summary.json").read_text(encoding="utf-8"))
    for k in ("block_blackout_control", "drift_control", "zero_shot_goal_phys_control", "action_gradient_audit_deployed"):
        assert sw_sum[k], f"Missing {k} in switch summary"
    assert sw_sum["grad_isolation"] is True and sw_sum["use_barrier"] is False and sw_sum["use_disturbance_port"] is True

    _run([py, "scripts/run_p0_replay_audit.py", "--datasets", str(data_dir / "ns2d_jets_switch_dataset.pt"), str(data_dir / "ks1d_burnin_dataset.pt"), "--out-dir", str(gate_dir / "p0"), "--run-ref500"])
    _run([py, "scripts/run_controlgym_v2_benchmark.py", "--env", "allen_cahn", "--smoke", "--out-dir", str(gate_dir / "cg_ac"), "--cache-path", str(gate_dir / "cg_ac.pt"), "--methods", "ph_wm_cayley_do", "ph_wm_free_lowrank"])
    _run([py, "scripts/run_controlgym_v2_benchmark.py", "--env", "kuramoto_sivashinsky", "--smoke", "--sensor-mode", "partial4", "--out-dir", str(gate_dir / "cg_ks"), "--cache-path", str(gate_dir / "cg_ks.pt"), "--methods", "ph_wm_cayley_do", "ph_wm_free_lowrank"])
    _run([py, "scripts/run_pdebench_eval.py", "--runs-dir", str(runs_b_dir), "--fit-dataset", str(data_dir / "burgers1d_dataset.pt"), "--out-dir", str(gate_dir / "pb"), "--cache-dir", str(REPO_ROOT / "data/pdebench_cache"), "--smoke"])
    _run([py, "scripts/run_candidate_regret_audit.py", "--runs-dir", str(runs_dir), "--dataset", str(data_dir / "ns2d_jets_switch_dataset.pt"), "--out-dir", str(gate_dir / "p4"), "--run-d5", "--smoke"])


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required for Wave-7 GPU Gate"
    device = torch.device("cuda:0")
    print(f"[Gate] Running Wave-7 GPU Gate on {torch.cuda.get_device_name(device)}", flush=True)
    gate_7a_cuda_grad_isolation(device)
    gate_7b_cuda_causal_no_history(device)
    gate_7c_cuda_params_woodbury_and_dist_bound(device)
    gate_7d_end_to_end_gpu_smoke()
    print("=== WAVE-7 GPU GATE PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
