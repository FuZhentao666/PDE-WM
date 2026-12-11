#!/usr/bin/env python3
"""Pure-stdlib Wave-3 comprehensive analyzer comparing Wave-2 -> Wave-3,
component ablations, 80-epoch convergence, stiff-step stability, 64->128 transfer,
and external ControlGym / PDEBench benchmarks.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

FULL_FIELD_METHODS = ("act_jepa", "lewm_pde", "pdejepa_act", "fno_mpc")
SPARSE_SENSOR_METHODS = ("ph_wm_cayley", "ph_dreamer_rk4", "unconstrained_rssm", "platent_reactive")
ALL_MAIN_METHODS = FULL_FIELD_METHODS + SPARSE_SENSOR_METHODS


def _mean(vals: Iterable[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(xs) / len(xs)) if xs else None


def _mean_std(vals: Iterable[float | None], digits: int = 2) -> str:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return "N/A"
    m = sum(xs) / len(xs)
    if len(xs) == 1:
        return f"{m:.{digits}f}"
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return f"{m:.{digits}f} ± {math.sqrt(var):.{digits}f}"


def _mean_std_sci(vals: Iterable[float | None]) -> str:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return "N/A"
    m = sum(xs) / len(xs)
    if len(xs) == 1:
        return f"{m:.2e}"
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return f"{m:.2e} ± {math.sqrt(var):.1e}"


def _render_md_table(headers: List[str], rows: List[List[str]]) -> List[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _load_runs(runs_dir: Path) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    if not runs_dir.exists():
        return grouped
    for sp in sorted(runs_dir.glob("*/summary.json")):
        rec = json.loads(sp.read_text(encoding="utf-8"))
        tl = sp.parent / "train_log.jsonl"
        epochs: List[Dict[str, Any]] = []
        if tl.exists():
            for line in tl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    epochs.append(json.loads(line))
        rec["_epochs"] = epochs
        grouped[(rec["env"], rec["method"])].append(rec)
    return grouped


def _avg_epoch_metric(recs: List[Dict[str, Any]], epoch_num: int, key: str) -> float | None:
    vals: List[float] = []
    for r in recs:
        match = [row for row in r.get("_epochs", []) if int(row.get("epoch", -1)) == epoch_num]
        if match and key in match[0] and match[0][key] is not None:
            v = float(match[0][key])
            if math.isfinite(v):
                vals.append(v)
    return (sum(vals) / len(vals)) if vals else None


def _classify_convergence_80(d60_80: float | None, d70_80: float | None) -> str:
    if d60_80 is None or d70_80 is None:
        return "Unknown"
    if d70_80 > 5.0 or d60_80 > 10.0:
        return "Late Drift (Best-Val Protected)"
    if abs(d60_80) <= 5.0 and abs(d70_80) <= 2.5:
        return "Converged"
    if d60_80 < -10.0 or abs(d70_80) > 2.5:
        return "Still Decreasing"
    return "Mostly Converged"


def _build_main_rows(
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]],
    method_filter: Tuple[str, ...] | None = None,
) -> List[List[str]]:
    rows: List[List[str]] = []
    for (env, method), recs in sorted(grouped.items()):
        if method_filter is not None and method not in method_filter:
            continue
        params_list = [r.get("num_params") for r in recs if r.get("num_params") is not None]
        params_str = f"{int(params_list[0]):,}" if params_list else "-"
        best_eps = [r.get("best_epoch") for r in recs if r.get("best_epoch") is not None]
        best_ep_str = f"{_mean(best_eps):.1f}" if best_eps else "-"
        rows.append([
            env,
            f"`{method}`",
            str(len(recs)),
            params_str,
            best_ep_str,
            _mean_std([r["id_control"]["paired_gain_pct"] for r in recs]),
            _mean_std([r["zero_shot_energy_control"]["paired_gain_pct"] for r in recs]),
            _mean_std([r["zero_shot_goal_control"]["paired_gain_pct"] for r in recs]),
            _mean_std([r["sensor_dropout_50pct"]["paired_gain_pct"] for r in recs]),
            _mean_std([r["ood_control"]["paired_gain_pct"] for r in recs]),
            _mean_std([r["action_gradient_audit"]["per_state_cosine"] for r in recs], digits=3),
            _mean_std([r["action_gradient_audit"]["pooled_pearson"] for r in recs], digits=3),
            _mean_std([r["long_rollout_100step"]["blowup_rate"] for r in recs], digits=3),
            _mean_std([r["id_control"]["plan_ms_per_step"] for r in recs], digits=1),
        ])
    return rows


def generate_report(results_dir: Path, out_path: Path) -> Path:
    w2 = _load_runs(results_dir / "wave2_runs")
    w3_main = _load_runs(results_dir / "wave3_main")
    w3_abl = _load_runs(results_dir / "wave3_ablations")
    w3_stiff = _load_runs(results_dir / "wave3_stiff_train")

    stiff_json = results_dir / "wave3_stress" / "stiff_dt_summary.json"
    superres_json = results_dir / "wave3_stress" / "superres_128_summary.json"
    cg_json = results_dir / "wave3_controlgym" / "summary_table.json"
    pb_json = results_dir / "wave3_pdebench" / "pdebench_summary.json"

    lines: List[str] = [
        "# Wave-3 Comprehensive Hardening Report (Route A `ActPDE-JEPA` vs Route B `pH-PDE-WM`)",
        "",
        f"- **Wave-3 Main runs**: `{sum(len(v) for v in w3_main.values())}` across `{len(w3_main)}` `(env, method)` pairs (80 epochs, 5-ep warmup, best-val ckpt)",
        f"- **Wave-3 Ablation runs**: `{sum(len(v) for v in w3_abl.values())}` across `{len(w3_abl)}` `(env, method)` pairs (80 epochs, 2 seeds)",
        f"- **Wave-3 Native Stiff `dt=2.0` runs**: `{sum(len(v) for v in w3_stiff.values())}` (60 epochs)",
        f"- **Wave-2 Reference runs**: `{sum(len(v) for v in w2.values())}` across `{len(w2)}` `(env, method)` pairs (40 epochs)",
        "",
    ]

    # Section 1: Wave-3 Main 3-Seed Tables + W2->W3 delta
    main_headers = [
        "env", "method", "seeds", "params", "best_ep",
        "id_gain%", "zs_energy%", "zs_goal%", "drop50%", "ood_gain%",
        "grad_cos", "grad_pearson", "blowup_100", "ms/step",
    ]
    lines.append("## 1. Wave-3 Main 3-Seed Results & Fairness Parity")
    lines.append("")
    lines.append("### 1A. Regime I — Full-Field Models (Observing `u_t`; Sparse-Interpolated under `drop50%`)")
    lines.append("")
    lines.extend(_render_md_table(main_headers, _build_main_rows(w3_main, FULL_FIELD_METHODS)))
    lines.append("")
    lines.append("### 1B. Regime II — Sparse-Sensor Belief Models (Assimilating 8–16 Noisy Probes `y_t = C u_t + eps`)")
    lines.append("")
    lines.extend(_render_md_table(main_headers, _build_main_rows(w3_main, SPARSE_SENSOR_METHODS)))
    lines.append("")
    lines.append("### 1C. Full Unified Main Table (All 8 Methods × 3 PDEs)")
    lines.append("")
    lines.extend(_render_md_table(main_headers, _build_main_rows(w3_main)))
    lines.append("")

    # 1D. Wave-2 -> Wave-3 Progression
    lines.append("### 1D. Wave-2 -> Wave-3 Delta Table (Warmup, 80 Epochs, Coordinate `ActionFNO`, Imagination `platent_reactive`, Interpolated `drop50`)")
    lines.append("")
    delta_rows: List[List[str]] = []
    for env in ("burgers1d", "ks1d", "ns2d_turb"):
        for method in ALL_MAIN_METHODS:
            r2 = w2.get((env, method), [])
            r3 = w3_main.get((env, method), [])
            if not r2 or not r3:
                continue
            id2 = _mean([x["id_control"]["paired_gain_pct"] for x in r2])
            id3 = _mean([x["id_control"]["paired_gain_pct"] for x in r3])
            dp2 = _mean([x["sensor_dropout_50pct"]["paired_gain_pct"] for x in r2])
            dp3 = _mean([x["sensor_dropout_50pct"]["paired_gain_pct"] for x in r3])
            gc2 = _mean([x["action_gradient_audit"]["per_state_cosine"] for x in r2])
            gc3 = _mean([x["action_gradient_audit"]["per_state_cosine"] for x in r3])
            d_id = (id3 - id2) if (id2 is not None and id3 is not None) else 0.0
            d_dp = (dp3 - dp2) if (dp2 is not None and dp3 is not None) else 0.0
            delta_rows.append([
                env,
                f"`{method}`",
                _mean_std([x["id_control"]["paired_gain_pct"] for x in r2]),
                _mean_std([x["id_control"]["paired_gain_pct"] for x in r3]),
                f"{d_id:+.2f}",
                _mean_std([x["sensor_dropout_50pct"]["paired_gain_pct"] for x in r2]),
                _mean_std([x["sensor_dropout_50pct"]["paired_gain_pct"] for x in r3]),
                f"{d_dp:+.2f}",
                f"{gc2:.3f}" if gc2 is not None else "-",
                f"{gc3:.3f}" if gc3 is not None else "-",
            ])
    lines.extend(_render_md_table(
        ["env", "method", "W2 id%", "W3 id%", "Δ id%", "W2 drop50%", "W3 drop50%", "Δ drop50%", "W2 cos", "W3 cos"],
        delta_rows,
    ))
    lines.append("")

    # 1E. 100-Step Rollout & Physics Consistency
    lines.append("### 1E. Physics Conservation, Tangent Alignment & 100-Step Long-Rollout Fidelity (Wave-3)")
    lines.append("")
    phys_rows: List[List[str]] = []
    for (env, method), recs in sorted(w3_main.items()):
        lr = [r["long_rollout_100step"] for r in recs]
        l2_vals = [x.get("long_rel_l2", x.get("long_latent_rel_l2")) for x in lr]
        l2_str = _mean_std(l2_vals, digits=3) + (" (latent)" if "long_latent_rel_l2" in lr[0] else " (field)")
        spec_str = _mean_std([x["spectral_log_err"] for x in lr if "spectral_log_err" in x], digits=3) if "spectral_log_err" in lr[0] else "-"
        ol_blow = _mean_std([x["open_loop_blowup_rate"] for x in lr if "open_loop_blowup_rate" in x], digits=3) if "open_loop_blowup_rate" in lr[0] else "-"
        ol_hmax = _mean_std([x["open_loop_max_hamiltonian"] for x in lr if "open_loop_max_hamiltonian" in x], digits=2) if "open_loop_max_hamiltonian" in lr[0] else "-"
        pow_res = _mean_std_sci([r["_epochs"][-1]["power_res"] for r in recs if r.get("_epochs")]) if method == "ph_wm_cayley" else "-"
        tan_cos = _mean_std([r["_epochs"][-1]["tangent_cos"] for r in recs if r.get("_epochs")], digits=4) if method == "act_jepa" else "-"
        phys_rows.append([env, f"`{method}`", l2_str, spec_str, ol_blow, ol_hmax, pow_res, tan_cos])
    lines.extend(_render_md_table(
        ["env", "method", "long_100_rel_l2", "spec_log_err", "open_loop_blowup", "open_loop_Hmax", "power_res (E80)", "tangent_cos (E80)"],
        phys_rows,
    ))
    lines.append("")

    # Section 2: 80-Epoch Convergence & Best-Val Diagnostics
    lines.append("## 2. 80-Epoch Convergence & Validation-Best Checkpoint Diagnostics")
    lines.append("")
    conv_rows: List[List[str]] = []
    for (env, method), recs in sorted(w3_main.items()):
        e1 = _avg_epoch_metric(recs, 1, "loss")
        e20 = _avg_epoch_metric(recs, 20, "loss")
        e40 = _avg_epoch_metric(recs, 40, "loss")
        e60 = _avg_epoch_metric(recs, 60, "loss")
        e70 = _avg_epoch_metric(recs, 70, "loss")
        e80 = _avg_epoch_metric(recs, 80, "loss")
        d60 = ((e80 - e60) / max(abs(e60), 1e-8) * 100.0) if (e60 is not None and e80 is not None) else None
        d70 = ((e80 - e70) / max(abs(e70), 1e-8) * 100.0) if (e70 is not None and e80 is not None) else None
        best_eps = [r.get("best_epoch") for r in recs if r.get("best_epoch") is not None]
        best_vals = [r.get("best_val_loss") for r in recs if r.get("best_val_loss") is not None]
        conv_rows.append([
            env,
            f"`{method}`",
            f"{e1:.4f}" if e1 is not None else "-",
            f"{e20:.4f}" if e20 is not None else "-",
            f"{e40:.4f}" if e40 is not None else "-",
            f"{e60:.4f}" if e60 is not None else "-",
            f"{e80:.4f}" if e80 is not None else "-",
            f"{d60:+.1f}%" if d60 is not None else "-",
            _mean_std(best_eps, digits=1) if best_eps else "-",
            _mean_std(best_vals, digits=4) if best_vals else "-",
            _classify_convergence_80(d60, d70),
        ])
    lines.extend(_render_md_table(
        ["env", "method", "E1", "E20", "E40", "E60", "E80", "Δ(E60->E80)", "best_epoch", "best_val_loss", "status"],
        conv_rows,
    ))
    lines.append("")

    # Section 3: Component Ablations
    lines.append("## 3. Component Ablation Tables (80 Epochs: 2-Seed Ablations vs 3-Seed Flagships)")
    lines.append("")
    lines.append("### 3A. Route A (`ActPDE-JEPA`) Ablations")
    lines.append("")
    route_a_list = ("act_jepa", "act_jepa_no_sens", "act_jepa_no_idm", "act_jepa_no_bands")
    ra_rows: List[List[str]] = []
    for env in ("burgers1d", "ks1d", "ns2d_turb"):
        base = w3_main.get((env, "act_jepa"), [])
        base_id = _mean([r["id_control"]["paired_gain_pct"] for r in base])
        for m in route_a_list:
            recs = base if m == "act_jepa" else w3_abl.get((env, m), [])
            if not recs:
                continue
            mid = _mean([r["id_control"]["paired_gain_pct"] for r in recs])
            delta_s = f"{(mid - base_id):+.2f}" if (mid is not None and base_id is not None and m != "act_jepa") else "0.00 (Ref)"
            ra_rows.append([
                env, f"`{m}`", str(len(recs)),
                _mean_std([r["id_control"]["paired_gain_pct"] for r in recs]),
                delta_s,
                _mean_std([r["zero_shot_energy_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["zero_shot_goal_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["sensor_dropout_50pct"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["ood_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["action_gradient_audit"]["per_state_cosine"] for r in recs], digits=3),
            ])
    lines.extend(_render_md_table(
        ["env", "variant", "seeds", "id_gain%", "Δ vs Full", "zs_energy%", "zs_goal%", "drop50%", "ood_gain%", "grad_cos"],
        ra_rows,
    ))
    lines.append("")

    lines.append("### 3B. Route B (`pH-PDE-WM`) Ablations")
    lines.append("")
    route_b_list = ("ph_wm_cayley", "ph_wm_no_fenv", "ph_wm_no_barrier", "ph_wm_no_kalman")
    rb_rows: List[List[str]] = []
    for env in ("burgers1d", "ks1d", "ns2d_turb"):
        base = w3_main.get((env, "ph_wm_cayley"), [])
        base_id = _mean([r["id_control"]["paired_gain_pct"] for r in base])
        for m in route_b_list:
            recs = base if m == "ph_wm_cayley" else w3_abl.get((env, m), [])
            if not recs:
                continue
            mid = _mean([r["id_control"]["paired_gain_pct"] for r in recs])
            delta_s = f"{(mid - base_id):+.2f}" if (mid is not None and base_id is not None and m != "ph_wm_cayley") else "0.00 (Ref)"
            rb_rows.append([
                env, f"`{m}`", str(len(recs)),
                _mean_std([r["id_control"]["paired_gain_pct"] for r in recs]),
                delta_s,
                _mean_std([r["zero_shot_energy_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["zero_shot_goal_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["sensor_dropout_50pct"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["ood_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["action_gradient_audit"]["per_state_cosine"] for r in recs], digits=3),
                _mean_std([r["long_rollout_100step"].get("open_loop_max_hamiltonian") for r in recs], digits=2),
            ])
    lines.extend(_render_md_table(
        ["env", "variant", "seeds", "id_gain%", "Δ vs Full", "zs_energy%", "zs_goal%", "drop50%", "ood_gain%", "grad_cos", "openloop_Hmax"],
        rb_rows,
    ))
    lines.append("")

    # Section 4: Stiff-Step, 500-Step, and Native dt=2.0 Training
    lines.append("## 4. Stiff-Step (`dt ∈ [0.2..4.0]`), 500-Step Rollout & Native `dt=2.0` Training")
    lines.append("")
    if stiff_json.exists():
        stiff_data = json.loads(stiff_json.read_text(encoding="utf-8"))
        agg = stiff_data.get("aggregated", [])
        lines.append("### 4A. Ultra-Long 500-Step Open-Loop Stability (`dt=0.2`)")
        lines.append("")
        l500_rows = []
        for row in agg:
            if row["regime"] != "long_500":
                continue
            l500_rows.append([
                row["env"], f"`{row['method']}`", str(row["n_seeds"]),
                f"{row['blowup_rate_mean']:.3f}" if row["blowup_rate_mean"] is not None else "N/A",
                f"{row['max_hamiltonian_mean']:.2f}" if row["max_hamiltonian_mean"] is not None else "N/A",
                f"{row['final_hamiltonian_mean']:.2f}" if row["final_hamiltonian_mean"] is not None else "N/A",
                f"{row['spec_err_mean']:.3f}" if row["spec_err_mean"] is not None else "INF/N/A",
                f"{row['rel_l2_mean']:.3f}" if row["rel_l2_mean"] is not None else "INF/N/A",
            ])
        lines.extend(_render_md_table(
            ["env", "method", "seeds", "blowup_500", "max_H(z)", "final_H(z)", "spec_log_err", "rel_l2"],
            l500_rows,
        ))
        lines.append("")

        lines.append("### 4B. Stiff Step-Size Sweep (`dt ∈ {0.2, 0.5, 1.0, 2.0, 4.0}`, 100-Step Open-Loop)")
        lines.append("")
        sw_rows = []
        for row in agg:
            if row["regime"] != "stiff_100":
                continue
            sw_rows.append([
                row["suite"], row["env"], f"`{row['method']}`", f"{row['dt']:.2f}", str(row["n_seeds"]),
                f"{row['blowup_rate_mean']:.3f}" if row["blowup_rate_mean"] is not None else "N/A",
                f"{row['max_hamiltonian_mean']:.2f}" if row["max_hamiltonian_mean"] is not None else "N/A",
                f"{row['final_hamiltonian_mean']:.2f}" if row["final_hamiltonian_mean"] is not None else "N/A",
                f"{row['spec_err_mean']:.3f}" if row["spec_err_mean"] is not None else "INF/N/A",
            ])
        lines.extend(_render_md_table(
            ["suite", "env", "method", "dt", "seeds", "blowup_100", "max_H(z)", "final_H(z)", "spec_log_err"],
            sw_rows,
        ))
        lines.append("")

    if w3_stiff:
        lines.append("### 4C. Native Stiff `dt=2.0` Closed-Loop Training (`outputs/wave3_stiff_train`, 60 Epochs, Seed 42)")
        lines.append("")
        stiff_tr_rows = []
        for (env, method), recs in sorted(w3_stiff.items()):
            r = recs[0]
            stiff_tr_rows.append([
                env, f"`{method}`", f"{r['dt']:.1f}", str(r.get("best_epoch", "-")),
                f"{r['id_control']['paired_gain_pct']:.2f}",
                f"{r['zero_shot_energy_control']['paired_gain_pct']:.2f}",
                f"{r['zero_shot_goal_control']['paired_gain_pct']:.2f}",
                f"{r['sensor_dropout_50pct']['paired_gain_pct']:.2f}",
                f"{r['ood_control']['paired_gain_pct']:.2f}",
                f"{r['action_gradient_audit']['per_state_cosine']:.3f}",
                f"{r['long_rollout_100step'].get('open_loop_max_hamiltonian', float('nan')):.2f}",
                f"{r['id_control']['plan_ms_per_step']:.1f}",
            ])
        lines.extend(_render_md_table(
            ["env", "method", "dt", "best_ep", "id_gain%", "zs_energy%", "zs_goal%", "drop50%", "ood_gain%", "grad_cos", "openloop_Hmax", "ms/step"],
            stiff_tr_rows,
        ))
        lines.append("")

    # Section 5: Zero-Shot 64x64 -> 128x128 Super-Res
    lines.append("## 5. Zero-Shot NS2D Resolution Transfer (`64×64 → 128×128`)")
    lines.append("")
    if superres_json.exists():
        sr_data = json.loads(superres_json.read_text(encoding="utf-8"))
        sr_rows = []
        for row in sr_data.get("aggregated", []):
            recs_m = [x for x in sr_data.get("records", []) if x["method"] == row["method"]]
            lat_l2 = _mean([x.get("long_latent_rel_l2") for x in recs_m])
            sr_rows.append([
                f"`{row['method']}`",
                str(row["n_seeds"]),
                f"{row['id_gain_mean']:.2f} ± {row['id_gain_std']:.2f}" if row["id_gain_mean"] is not None else "N/A",
                f"{row['zs_energy_gain_mean']:.2f}" if row["zs_energy_gain_mean"] is not None else "N/A",
                f"{row['drop50_gain_mean']:.2f}" if row["drop50_gain_mean"] is not None else "N/A",
                f"{row['grad_cosine_mean']:.3f}" if row["grad_cosine_mean"] is not None else "N/A",
                f"{row['long_blowup_mean']:.3f}" if row["long_blowup_mean"] is not None else "N/A",
                f"{row['long_spec_err_mean']:.3f}" if row["long_spec_err_mean"] is not None else "N/A",
                f"{lat_l2:.3f}" if lat_l2 is not None else "-",
            ])
        lines.extend(_render_md_table(
            ["method", "seeds", "128_id_gain%", "128_zs_energy%", "128_drop50%", "128_grad_cos", "100step_blowup", "100step_spec_err", "100step_lat_rel_l2"],
            sr_rows,
        ))
        lines.append("")

    # Section 6: External Benchmarks
    lines.append("## 6. External Benchmarks: ControlGym (`allen_cahn`) & PDEBench (`Burgers Nu=0.01`)")
    lines.append("")
    lines.append("### 6A. ControlGym `allen_cahn` (Matched Budget: `240×20` Solver Steps, 60 Epochs, 2 Seeds)")
    lines.append("")
    if cg_json.exists():
        cg_data = json.loads(cg_json.read_text(encoding="utf-8"))
        cg_rows = []
        for r in cg_data.get("rows", []):
            cg_rows.append([
                f"`{r['method']}`",
                str(r["n_seeds"]),
                f"{r['num_params']:,}",
                f"{r['id_gain_mean']:.2f} ± {r['id_gain_std']:.2f}",
                f"{r['drop50_gain_mean']:.2f} ± {r['drop50_gain_std']:.2f}",
                f"{r['grad_cos_mean']:.3f}",
            ])
        lines.extend(_render_md_table(
            ["method", "seeds", "params", "id_gain%", "drop50%", "action_grad_cos"],
            cg_rows,
        ))
        lines.append("")

    lines.append("### 6B. External PDEBench `1D_Burgers_Sols_Nu0.01.hdf5` (`(32, 41, 1, 128)`, `effective_dt=0.05`, Zero-Shot Transfer)")
    lines.append("")
    if pb_json.exists():
        pb_data = json.loads(pb_json.read_text(encoding="utf-8"))
        pb_rows = []
        for r in pb_data.get("aggregated", []):
            pb_rows.append([
                f"`{r['method']}`",
                str(r["n_seeds"]),
                f"{r['openloop_rel_l2_mean']:.4f}" if r["openloop_rel_l2_mean"] is not None else "—",
                f"{r['openloop_spec_err_mean']:.3f}" if r["openloop_spec_err_mean"] is not None else "—",
                f"{r['sparse_assim_rel_l2_mean']:.4f}" if r["sparse_assim_rel_l2_mean"] is not None else "—",
                f"{r['sparse_assim_spec_err_mean']:.3f}" if r["sparse_assim_spec_err_mean"] is not None else "—",
                f"{r['openloop_latent_rel_l2_mean']:.4f}" if r["openloop_latent_rel_l2_mean"] is not None else "—",
                f"{r['sparse_10pct_latent_rel_l2_mean']:.4f}" if r["sparse_10pct_latent_rel_l2_mean"] is not None else "—",
                f"{r['blowup_rate_mean']:.3f}" if r["blowup_rate_mean"] is not None else "N/A",
            ])
        lines.extend(_render_md_table(
            ["method", "seeds", "openloop_rel_l2", "openloop_spec_err", "sparse_assim_rel_l2", "sparse_assim_spec_err", "latent_rel_l2", "sparse10_lat_rel_l2", "blowup"],
            pb_rows,
        ))
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Wave-3 full suite and Wave-2 comparison.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/wave3_analysis_report.md"))
    args = parser.parse_args()

    out = generate_report(args.results_dir, args.out)
    print(f"Wrote Wave-3 comprehensive report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
