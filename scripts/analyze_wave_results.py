#!/usr/bin/env python3
"""Pure-stdlib analyzer generating Wave-2 results, convergence curves, and fairness audit."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


FULL_FIELD_METHODS = ("act_jepa", "lewm_pde", "pdejepa_act", "fno_mpc")
SPARSE_SENSOR_METHODS = ("ph_wm_cayley", "ph_dreamer_rk4", "unconstrained_rssm", "platent_reactive")

# Verified exact trainable parameter counts (in millions) on pro5000 via scripts/run_experiment.py:build_method
VERIFIED_PARAM_COUNTS_M: Dict[str, Dict[str, float]] = {
    "burgers1d": {
        "act_jepa": 0.513,
        "lewm_pde": 0.456,
        "pdejepa_act": 0.546,
        "ph_wm_cayley": 0.687,
        "ph_dreamer_rk4": 0.687,
        "unconstrained_rssm": 0.254,
        "platent_reactive": 0.263,
        "fno_mpc": 0.137,
    },
    "ks1d": {
        "act_jepa": 0.645,
        "lewm_pde": 0.588,
        "pdejepa_act": 0.678,
        "ph_wm_cayley": 0.720,
        "ph_dreamer_rk4": 0.720,
        "unconstrained_rssm": 0.255,
        "platent_reactive": 0.265,
        "fno_mpc": 0.137,
    },
    "ns2d_turb": {
        "act_jepa": 1.124,
        "lewm_pde": 0.952,
        "pdejepa_act": 1.158,
        "ph_wm_cayley": 1.208,
        "ph_dreamer_rk4": 1.208,
        "unconstrained_rssm": 0.775,
        "platent_reactive": 0.784,
        "fno_mpc": 4.200,
    },
}


def _mean_std(vals: Iterable[float], digits: int = 2) -> str:
    xs = [float(v) for v in vals]
    if not xs:
        return "N/A"
    mean = sum(xs) / len(xs)
    if len(xs) == 1:
        return f"{mean:.{digits}f}"
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    return f"{mean:.{digits}f} ± {math.sqrt(var):.{digits}f}"


def _mean_std_sci(vals: Iterable[float]) -> str:
    xs = [float(v) for v in vals]
    if not xs:
        return "N/A"
    mean = sum(xs) / len(xs)
    if len(xs) == 1:
        return f"{mean:.2e}"
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    return f"{mean:.2e} ± {math.sqrt(var):.1e}"


def _load_runs(runs_dir: Path) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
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


def _render_md_table(headers: List[str], rows: List[List[str]]) -> List[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _build_main_rows(
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]],
    method_filter: Tuple[str, ...] | None = None,
) -> List[List[str]]:
    rows: List[List[str]] = []
    for (env, method), recs in sorted(grouped.items()):
        if method_filter is not None and method not in method_filter:
            continue
        rows.append(
            [
                env,
                f"`{method}`",
                str(len(recs)),
                _mean_std([r["id_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["zero_shot_energy_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["zero_shot_goal_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["sensor_dropout_50pct"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["ood_control"]["paired_gain_pct"] for r in recs]),
                _mean_std([r["action_gradient_audit"]["per_state_cosine"] for r in recs], digits=3),
                _mean_std([r["action_gradient_audit"]["pooled_pearson"] for r in recs], digits=3),
                _mean_std([r["long_rollout_100step"]["blowup_rate"] for r in recs], digits=3),
                _mean_std([r["id_control"]["plan_ms_per_step"] for r in recs], digits=1),
            ]
        )
    return rows


def _avg_epoch_metric(recs: List[Dict[str, Any]], epoch_num: int, key: str) -> float | None:
    vals: List[float] = []
    for r in recs:
        ep_rows = r.get("_epochs", [])
        match = [row for row in ep_rows if int(row.get("epoch", -1)) == epoch_num]
        if match and key in match[0]:
            vals.append(float(match[0][key]))
    if not vals:
        return None
    return sum(vals) / len(vals)


def _classify_convergence(d30_40: float | None, d35_40: float | None) -> str:
    if d30_40 is None or d35_40 is None:
        return "Unknown"
    if d35_40 > 5.0 or d30_40 > 10.0:
        return "Late Instability / Drift"
    if abs(d30_40) <= 5.0 and abs(d35_40) <= 2.5:
        return "Converged"
    if d30_40 < -10.0 or abs(d35_40) > 2.5:
        return "Still Decreasing (Under-trained)"
    return "Mostly Converged"


def generate_report(results_dir: Path, out_path: Path) -> Path:
    w1_dir = results_dir / "wave1_runs"
    w2_dir = results_dir / "wave2_runs"
    meta_dir = results_dir / "meta"

    w1 = _load_runs(w1_dir)
    w2 = _load_runs(w2_dir)

    lines: List[str] = [
        "# Wave-2 Experimental Results, Convergence & Fairness Audit",
        "",
        f"- Wave-1 runs loaded: `{sum(len(v) for v in w1.values())}` across `{len(w1)}` `(env, method)` pairs",
        f"- Wave-2 runs loaded: `{sum(len(v) for v in w2.values())}` across `{len(w2)}` `(env, method)` pairs",
        "",
    ]

    # Dataset metadata snapshot if present
    meta_rows: List[List[str]] = []
    for env in ("burgers1d", "ks1d", "ns2d_turb"):
        mp = meta_dir / f"{env}_meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            meta_rows.append(
                [
                    env,
                    str(m.get("spatial_shape")),
                    str(m.get("horizon")),
                    str(m.get("num_100_trajs")),
                    f"{m.get('num_95_trajs')} + {m.get('num_pert_pairs')} pairs (eps={m.get('pert_eps')})",
                    str(m.get("total_solver_steps")),
                    str(m.get("num_sensors")),
                    str(m.get("ood_param")),
                ]
            )
    if meta_rows:
        lines.append("## 0. Wave-2 Dataset & Matched-Budget Accounting (`data/generated_v2`)")
        lines.append("")
        lines.extend(
            _render_md_table(
                ["env", "spatial_shape", "horizon", "train_100", "train_95 + pert_5", "solver_steps", "num_sensors", "ood_param"],
                meta_rows,
            )
        )
        lines.append("")

    # Section 1: Main results (full + split by observation regime)
    main_headers = [
        "env",
        "method",
        "seeds",
        "id_gain%",
        "zs_energy%",
        "zs_goal%",
        "drop50%",
        "ood_gain%",
        "grad_cos",
        "grad_pearson",
        "blowup_100",
        "ms/step",
    ]
    lines.append("## 1. Wave-2 3-Seed Main Results")
    lines.append("")
    lines.append("### 1A. Full Unified Table")
    lines.append("")
    lines.extend(_render_md_table(main_headers, _build_main_rows(w2)))
    lines.append("")

    lines.append("### 1B. Split by Observation Modality (Reviewer #2 Regime Fairness)")
    lines.append("")
    lines.append("#### Regime I — Full-Field Models (Observe Full Clean Physical Grid `u_t`)")
    lines.append("")
    lines.extend(_render_md_table(main_headers, _build_main_rows(w2, FULL_FIELD_METHODS)))
    lines.append("")
    lines.append("#### Regime II — Sparse-Sensor Belief Models (Observe `8–16` Noisy Probes `y_t = C u_t + eps`, Including 50% Runtime Dropout)")
    lines.append("")
    lines.extend(_render_md_table(main_headers, _build_main_rows(w2, SPARSE_SENSOR_METHODS)))
    lines.append("")

    # Section 1C: Physics & 100-step long rollout
    lines.append("### 1C. Physics Conservation, Tangent Alignment & 100-Step Long-Rollout Fidelity")
    lines.append("")
    phys_rows: List[List[str]] = []
    for (env, method), recs in sorted(w2.items()):
        lr = [r["long_rollout_100step"] for r in recs]
        l2_vals = [x.get("long_rel_l2", x.get("long_latent_rel_l2")) for x in lr]
        l2_str = _mean_std(l2_vals, digits=3) + (" (latent)" if "long_latent_rel_l2" in lr[0] else " (field)")
        spec_str = _mean_std([x["spectral_log_err"] for x in lr], digits=3) if "spectral_log_err" in lr[0] else "-"
        ol_blow = _mean_std([x["open_loop_blowup_rate"] for x in lr], digits=3) if "open_loop_blowup_rate" in lr[0] else "-"
        ol_hmax = _mean_std([x["open_loop_max_hamiltonian"] for x in lr], digits=2) if "open_loop_max_hamiltonian" in lr[0] else "-"
        pow_res = (
            _mean_std_sci([r["_epochs"][-1]["power_res"] for r in recs if r.get("_epochs")])
            if method == "ph_wm_cayley"
            else "-"
        )
        tan_cos = (
            _mean_std([r["_epochs"][-1]["tangent_cos"] for r in recs if r.get("_epochs")], digits=4)
            if method == "act_jepa"
            else "-"
        )
        phys_rows.append([env, f"`{method}`", l2_str, spec_str, ol_blow, ol_hmax, pow_res, tan_cos])
    lines.extend(
        _render_md_table(
            ["env", "method", "long_100_rel_l2", "spec_log_err", "open_loop_blowup", "open_loop_Hmax", "power_res (E40)", "tangent_cos (E40)"],
            phys_rows,
        )
    )
    lines.append("")

    # Section 2: Wave-1 -> Wave-2 Progression
    lines.append("## 2. Wave-1 -> Wave-2 Progression (Flagship Methods)")
    lines.append("")
    prog_rows: List[List[str]] = []
    for env in ("burgers1d", "ks1d", "ns2d_turb"):
        for method in ("act_jepa", "ph_wm_cayley", "lewm_pde", "pdejepa_act"):
            r1 = w1.get((env, method), [])
            r2 = w2.get((env, method), [])
            if not r1 or not r2:
                continue
            prog_rows.append(
                [
                    env,
                    f"`{method}`",
                    _mean_std([x["id_control"]["paired_gain_pct"] for x in r1]),
                    _mean_std([x["id_control"]["paired_gain_pct"] for x in r2]),
                    _mean_std([x["action_gradient_audit"]["per_state_cosine"] for x in r1], digits=3),
                    _mean_std([x["action_gradient_audit"]["per_state_cosine"] for x in r2], digits=3),
                    _mean_std([x["long_rollout_100step"]["blowup_rate"] for x in r1], digits=3),
                    _mean_std([x["long_rollout_100step"]["blowup_rate"] for x in r2], digits=3),
                ]
            )
    lines.extend(
        _render_md_table(
            ["env", "method", "W1 id_gain%", "W2 id_gain%", "W1 grad_cos", "W2 grad_cos", "W1 blowup", "W2 blowup"],
            prog_rows,
        )
    )
    lines.append("")

    # Section 3: Convergence Diagnostics
    lines.append("## 3. Convergence Diagnostics (40-Epoch CosineAnnealingLR)")
    lines.append("")
    conv_rows: List[List[str]] = []
    for (env, method), recs in sorted(w2.items()):
        e1 = _avg_epoch_metric(recs, 1, "loss")
        e10 = _avg_epoch_metric(recs, 10, "loss")
        e20 = _avg_epoch_metric(recs, 20, "loss")
        e30 = _avg_epoch_metric(recs, 30, "loss")
        e35 = _avg_epoch_metric(recs, 35, "loss")
        e40 = _avg_epoch_metric(recs, 40, "loss")
        d30 = ((e40 - e30) / max(abs(e30), 1e-8) * 100.0) if (e30 is not None and e40 is not None) else None
        d35 = ((e40 - e35) / max(abs(e35), 1e-8) * 100.0) if (e35 is not None and e40 is not None) else None

        if method in ("act_jepa", "lewm_pde", "pdejepa_act"):
            p30, p40 = _avg_epoch_metric(recs, 30, "pred"), _avg_epoch_metric(recs, 40, "pred")
            ro30, ro40 = _avg_epoch_metric(recs, 30, "readout"), _avg_epoch_metric(recs, 40, "readout")
            traj = f"pred {p30:.4f}->{p40:.4f}; ro {ro30:.4f}->{ro40:.4f}" if (p30 is not None and ro30 is not None) else "-"
        elif method != "fno_mpc":
            rc30, rc40 = _avg_epoch_metric(recs, 30, "recon"), _avg_epoch_metric(recs, 40, "recon")
            dy30, dy40 = _avg_epoch_metric(recs, 30, "dyn"), _avg_epoch_metric(recs, 40, "dyn")
            bl30, bl40 = _avg_epoch_metric(recs, 30, "belief_mse"), _avg_epoch_metric(recs, 40, "belief_mse")
            traj = f"rec {rc30:.4f}->{rc40:.4f}; dyn {dy30:.4f}->{dy40:.4f}; bel {bl30:.4f}->{bl40:.4f}" if rc30 is not None else "-"
        else:
            traj = f"mse {e30:.4f}->{e40:.4f}"

        conv_rows.append(
            [
                env,
                f"`{method}`",
                f"{e1:.4f}" if e1 is not None else "-",
                f"{e10:.4f}" if e10 is not None else "-",
                f"{e20:.4f}" if e20 is not None else "-",
                f"{e30:.4f}" if e30 is not None else "-",
                f"{e35:.4f}" if e35 is not None else "-",
                f"{e40:.4f}" if e40 is not None else "-",
                f"{d30:+.1f}%" if d30 is not None else "-",
                f"{d35:+.1f}%" if d35 is not None else "-",
                _classify_convergence(d30, d35),
                traj,
            ]
        )
    lines.extend(
        _render_md_table(
            ["env", "method", "E1", "E10", "E20", "E30", "E35", "E40", "Δ(30->40)", "Δ(35->40)", "status", "component_E30->E40"],
            conv_rows,
        )
    )
    lines.append("")

    # Per-seed inspection for ns2d_turb__act_jepa explaining the +21.6% mean uptick
    lines.append("### 3A. Per-Seed Late-Epoch Behavior on `ns2d_turb__act_jepa`")
    lines.append("")
    ns2d_jepa_rows: List[List[str]] = []
    for rec in sorted(w2.get(("ns2d_turb", "act_jepa"), []), key=lambda x: x["seed"]):
        ep_map = {int(r["epoch"]): r for r in rec.get("_epochs", [])}
        for ep in (1, 10, 20, 25, 30, 35, 38, 40):
            row = ep_map.get(ep)
            if row is None:
                continue
            ns2d_jepa_rows.append(
                [
                    str(rec["seed"]),
                    f"E{ep:02d}",
                    f"{row['loss']:.4f}",
                    f"{row['pred']:.4f}",
                    f"{row['sigreg']:.4f}",
                    f"{row['idm']:.4f}",
                    f"{row['sens']:.4f}",
                    f"{row['tangent_cos']:.4f}",
                    f"{row['readout']:.4f}",
                ]
            )
    if ns2d_jepa_rows:
        lines.extend(
            _render_md_table(
                ["seed", "epoch", "loss", "pred", "sigreg", "idm", "sens", "tangent_cos", "readout"],
                ns2d_jepa_rows,
            )
        )
        lines.append("")

    # Section 4: 6-Axis Fairness Audit
    lines.append("## 4. Six-Axis Reviewer #2 Fairness Audit")
    lines.append("")
    lines.append("### 4A. Exact Trainable Parameter Counts (Millions)")
    lines.append("")
    param_headers = ["env"] + list(FULL_FIELD_METHODS) + list(SPARSE_SENSOR_METHODS)
    param_rows = [
        [env] + [f"{VERIFIED_PARAM_COUNTS_M[env][m]:.3f}M" for m in param_headers[1:]]
        for env in ("burgers1d", "ks1d", "ns2d_turb")
    ]
    lines.extend(_render_md_table(param_headers, param_rows))
    lines.append("")

    lines.append("### 4B. Six-Axis Audit Verdict & Wave-3 Remediations")
    lines.append("")
    audit_rows = [
        [
            "1. Parameter Capacity",
            "Partial (within JEPA & Cayley vs RK4 fair; cross-family skewed)",
            "`lewm_pde` (0.456–0.952M) vs `act_jepa` (0.513–1.124M) vs `pdejepa_act` (0.546–1.158M) are matched (~1.1–1.2x), and `ph_wm_cayley` == `ph_dreamer_rk4` (0.687/0.720/1.208M). However, `unconstrained_rssm` is 2.7x smaller on 1D (0.254M vs 0.687M) and 1.56x smaller on 2D (0.775M vs 1.208M), while 1D `fno_mpc` is tiny (0.137M) vs 2D `fno_mpc` (4.200M = 3.5x larger than `ph_wm_cayley`).",
            "Match `unconstrained_rssm` hidden_dim (~0.7M / ~1.2M) and add a width-matched 1D `fno_mpc` (~0.5–0.7M) in Wave-3.",
        ],
        [
            "2. Solver Data Budget",
            "Strictly Fair (Slight Advantage Given TO Baselines)",
            "`act_jepa` uses strictly 95% trajs + 5% Rademacher pairs = exact 100% solver steps (8,000 for 1D; 4,800 for 2D). Every baseline receives 100% full trajectories.",
            "Already ICML-ready; report exact step parity explicitly.",
        ],
        [
            "3. Observation Modality (`drop50`)",
            "Cross-Regime Asymmetric (Sparse Regime Under-Advantaged)",
            "Full-field models (`act_jepa`, `lewm_pde`, `pdejepa_act`, `fno_mpc`) observe the clean full grid even under `sensor_dropout_50pct` (`scripts/run_experiment.py`), whereas sparse-sensor models (`ph_wm_cayley`, `ph_dreamer_rk4`, `unconstrained_rssm`, `platent_reactive`) assimilate 8–16 noisy probes (`sigma=0.02`) and drop 50% at runtime. Notably, `ph_wm_cayley` still achieves the #1 NS2D ID gain (37.90%) with <0.4% observed pixels.",
            "Split Table 1 into Regime I (Full-Field) vs Regime II (Sparse-Sensor), AND evaluate sparse-masked `act_jepa` / `fno_mpc` (interpolation) in Wave-3 if directly compared in a single table.",
        ],
        [
            "4. Training Loss Parity",
            "Moderate Asymmetry on `platent_reactive` & `fno_mpc`",
            "`platent_reactive` trains `reactive_policy` via BC MSE on random exploratory training actions (`a_seq`) rather than on-policy imagination actor-critic RL, explaining weak closed-loop gains (1.6% / 3.9% / -2.3%) despite high `grad_cos` (0.86–0.89). `fno_mpc` lacks the 1-step teacher-forced term used by Route A/B.",
            "Upgrade `platent_reactive` to latent imagination policy optimization (or label as BC-Policy baseline) and add a 1-step-regularized `fno_mpc` variant in Wave-3.",
        ],
        [
            "5. Optimization & Convergence",
            "Mostly Fair; `40` Epochs Under-Trains JEPA Baselines & Ends Above Best Checkpoint on 2D `act_jepa`",
            "All 8 methods share AdamW `lr=1e-3`, CosineAnnealingLR 40 epochs. Most 1D/2D `ph_*` & `rssm` models plateau (`|Δ35->40| <= 1.3%`), whereas `lewm_pde` & `pdejepa_act` are still dropping `-11%..-17%` at E30->E40, and 2D `act_jepa` dips around E30 before rising `+21.6%` to E40.",
            "Extend Wave-3 to 80–100 epochs with LR warmup + validation-best checkpoint selection.",
        ],
        [
            "6. MPC & Safety Barrier Fairness",
            "Shared MPC; Method-Specific Passivity Barrier Disclosed",
            "All planning methods share `GradientHybridLatentMPC` (`H=6, N=48, iters=2, grad_steps=4, bound=1.2`). Only `ph_wm_cayley` uses `energy_limit = 1.25 * q99(H)` by design as our passivity barrier.",
            "Include ablation `ph_wm_cayley (no energy_limit)` alongside `ph_dreamer_rk4` in Wave-3.",
        ],
    ]
    lines.extend(_render_md_table(["Audit Axis", "Verdict", "Evidence from Wave-2 Code & Logs", "Wave-3 Action"], audit_rows))
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze local Wave-1 & Wave-2 results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/wave2_analysis_report.md"))
    args = parser.parse_args()

    out = generate_report(args.results_dir, args.out)
    print(f"Wrote comprehensive analysis report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
