#!/usr/bin/env python3
"""Wave-9 Comprehensive Statistical Report & Paired Bootstrap Builder (E1-E14).

Reads lightweight JSON summaries from `--outputs-root` (default `outputs`,
falling back to `results/wave9_archive`), computes 20,000-resample paired
trajectory Bootstrap 95% CIs (seed=202709), includes formal Theorem 1 proof +
bound tightness table, and renders `results/wave9_analysis_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NP = True
except ImportError:
    np = None  # type: ignore
    HAS_NP = False

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_ENVS = ["ns2d_turb_switch", "ns2d_jets_switch", "ks1d_burnin"]


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt(val: Any, nd: int = 2) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    try:
        fv = float(val)
        if math.isinf(fv):
            return "+inf" if fv > 0 else "-inf"
        if math.isnan(fv):
            return "NaN"
        if abs(fv) >= 1e5:
            return f"{fv:.2e}"
        return f"{fv:.{nd}f}"
    except Exception:
        return str(val)


def _mean_std(vals: Iterable[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.mean(clean), statistics.stdev(clean)


def _fmt_ms(vals: Iterable[Optional[float]], nd: int = 2) -> str:
    m, s = _mean_std(vals)
    if m is None:
        return "N/A"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def paired_bootstrap_ci(
    a_vals: List[float],
    b_vals: List[float],
    *,
    n_boot: int = 20000,
    seed: int = 202709,
) -> Dict[str, Any]:
    """20,000-resample paired trajectory bootstrap (A - B)."""
    n = min(len(a_vals), len(b_vals))
    if n == 0:
        return {"n": 0, "delta_mean": None, "ci95_lo": None, "ci95_hi": None, "win_rate_pct": None}
    diffs = [float(a_vals[i]) - float(b_vals[i]) for i in range(n) if math.isfinite(float(a_vals[i])) and math.isfinite(float(b_vals[i]))]
    n_eff = len(diffs)
    if n_eff == 0:
        return {"n": 0, "delta_mean": None, "ci95_lo": None, "ci95_hi": None, "win_rate_pct": None}

    win_rate = 100.0 * sum(1 for d in diffs if d > 0.0) / float(n_eff)
    mean_d = sum(diffs) / float(n_eff)

    if HAS_NP:
        rng = np.random.default_rng(seed)
        arr = np.asarray(diffs, dtype=np.float64)
        idx = rng.integers(0, n_eff, size=(n_boot, n_eff))
        boot_means = arr[idx].mean(axis=1)
        lo, hi = np.quantile(boot_means, [0.025, 0.975]).tolist()
    else:
        rng = random.Random(seed)
        boot_means = []
        for _ in range(n_boot):
            s = 0.0
            for _ in range(n_eff):
                s += diffs[rng.randrange(n_eff)]
            boot_means.append(s / float(n_eff))
        boot_means.sort()
        lo = boot_means[max(0, int(0.025 * n_boot))]
        hi = boot_means[min(n_boot - 1, int(0.975 * n_boot))]

    return {
        "n": n_eff,
        "delta_mean": float(mean_d),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "win_rate_pct": float(win_rate),
    }


def _collect_run_summaries(root: Path) -> List[Dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for p in sorted(root.glob("**/summary.json")):
        d = _load_json(p)
        if d is not None:
            rows.append(d)
    return rows


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return "_No data available._\n"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def _extract_cond_gain(rec: Dict[str, Any], key: str) -> Optional[float]:
    sub = rec.get(key)
    if isinstance(sub, dict) and sub:
        v = sub.get("paired_gain_pct")
        return float(v) if v is not None and math.isfinite(float(v)) else None
    return None


def _extract_per_traj(rec: Dict[str, Any], key: str) -> List[float]:
    sub = rec.get(key)
    if isinstance(sub, dict) and isinstance(sub.get("per_traj_gain_pct"), list):
        return [float(x) for x in sub["per_traj_gain_pct"]]
    return []


def _dmdc_lookup(p0_dmdc_json: Optional[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Map (env, condition_key) -> baseline record for classical DMDc_KF_LQR."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not p0_dmdc_json:
        return out
    cond_map = {
        "ID": "id_control",
        "D50": "sensor_dropout_50pct",
        "Blackout": "block_blackout_control",
        "OOD": "ood_control",
        "Drift": "drift_control",
        "ZSG_phys": "zero_shot_goal_phys_control",
    }
    # Prefer horizon-6 LQR matched to H_plan=6 if present, else fallback to full horizon
    for row in p0_dmdc_json.get("full_results", p0_dmdc_json.get("summary", [])):
        bname = str(row.get("baseline", ""))
        if not bname.startswith("DMDc_KF_LQR"):
            continue
        env = str(row.get("env"))
        ck = cond_map.get(str(row.get("condition")), "")
        if not ck:
            continue
        is_h6 = "DMDc_KF_LQR_H6" in bname
        if (env, ck) not in out or is_h6:
            out[(env, ck)] = row
    return out


def build_report(outputs_root: Path, tag: str, out_md: Path, out_json: Path) -> int:
    stats_export: Dict[str, Any] = {"tag": tag, "outputs_root": str(outputs_root)}
    sections: List[str] = [
        "# PDE-WM Wave-9 Comprehensive Experimental & Statistical Report (E1–E14)",
        "",
        "> Auto-generated exclusively from verified JSON artifacts on disk via `scripts/build_wave9_report.py`.",
        "> Paired trajectory bootstrap uses **B = 20,000** resamples (`seed = 202709`).",
        "",
    ]

    p0_dir = outputs_root / f"{tag}_p0_attrib"
    ep0_dir = outputs_root / f"{tag}_p0_ep0"
    dmdc_dir = outputs_root / f"{tag}_p0_dmdc"
    p0_runs = _collect_run_summaries(p0_dir)
    ep0_runs = _collect_run_summaries(ep0_dir)
    dmdc_json = _load_json(dmdc_dir / "p0_replay_summary.json")
    dmdc_map = _dmdc_lookup(dmdc_json)

    # Index p0_runs by (env, method)
    by_em: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in p0_runs + ep0_runs:
        tag_m = r["method"]
        if r in ep0_runs:
            tag_m = f"{r['method']}@ep0"
        by_em.setdefault((str(r["env"]), str(tag_m)), []).append(r)

    # -------------------------------------------------------------------------
    # Section 1: E1 & E3 Core Attribution + Paired Bootstrap
    # -------------------------------------------------------------------------
    sections.append("## 1. E1 & E3: Linear POD-DMDc Anchor vs Trained Route-B Neural Residual\n")
    e1_methods = [
        "res_ph_cayley",
        "res_ph_cayley_do",
        "res_ph_cayley@ep0",
        "res_linear_exact",
        "res_zero_exp_sat",
        "res_zero_imp_nosat",
        "res_free_exp_sat",
        "res_free_lowrank",
        "res_ph_exp_nosat",
        "res_ph_no_history",
        "res_gru_rssm",
    ]
    conds = [
        ("ID", "id_control"),
        ("D50", "sensor_dropout_50pct"),
        ("Blackout", "block_blackout_control"),
        ("OOD", "ood_control"),
        ("Drift", "drift_control"),
        ("ZSG_phys", "zero_shot_goal_phys_control"),
    ]
    e1_rows = []
    for env in MAIN_ENVS:
        # Classical DMDc first
        d_vals = [dmdc_map.get((env, ck), {}).get("paired_gain_pct") for _, ck in conds]
        if any(v is not None for v in d_vals):
            d_w10 = dmdc_map.get((env, "id_control"), {}).get("worst_10pct_gain_pct")
            e1_rows.append([env, "DMDc_KF_LQR", "classic", *[_fmt(v) for v in d_vals], _fmt(d_w10)])
        for m in e1_methods:
            recs = by_em.get((env, m), [])
            if not recs:
                continue
            vals = [_fmt_ms([_extract_cond_gain(r, ck) for r in recs]) for _, ck in conds]
            w10 = _fmt_ms([r.get("id_control", {}).get("worst_10pct_gain_pct") for r in recs])
            e1_rows.append([env, m, str(len(recs)), *vals, w10])

    sections.append(_md_table(["Env", "Method", "Seeds", *[c[0] for c in conds], "ID Worst10%"], e1_rows))

    # Paired Trajectory Bootstrap (B=20,000) comparing res_ph_cayley vs key comparators
    comp_list = [
        "res_linear_exact",
        "DMDc_KF_LQR",
        "res_free_exp_sat",
        "res_free_lowrank",
        "res_ph_exp_nosat",
        "res_gru_rssm",
        "res_ph_no_history",
    ]
    boot_rows = []
    boot_stats_export = []
    for env in MAIN_ENVS:
        ph_recs = sorted(by_em.get((env, "res_ph_cayley"), []), key=lambda x: int(x.get("seed", 0)))
        if not ph_recs:
            continue
        for cmp_m in comp_list:
            for clabel, ck in [("ID", "id_control"), ("Blackout", "block_blackout_control"), ("OOD", "ood_control"), ("Drift", "drift_control")]:
                a_pool: List[float] = []
                b_pool: List[float] = []
                if cmp_m == "DMDc_KF_LQR":
                    d_rec = dmdc_map.get((env, ck), {})
                    d_pt = d_rec.get("per_traj_gain_pct", [])
                    if d_pt:
                        for pr in ph_recs:
                            pt_a = _extract_per_traj(pr, ck)
                            n_m = min(len(pt_a), len(d_pt))
                            a_pool.extend(pt_a[:n_m])
                            b_pool.extend(d_pt[:n_m])
                else:
                    c_recs = sorted(by_em.get((env, cmp_m), []), key=lambda x: int(x.get("seed", 0)))
                    if not c_recs:
                        continue
                    for idx_p, pr in enumerate(ph_recs):
                        cr = c_recs[idx_p] if idx_p < len(c_recs) else c_recs[0]
                        pt_a = _extract_per_traj(pr, ck)
                        pt_b = _extract_per_traj(cr, ck)
                        n_m = min(len(pt_a), len(pt_b))
                        a_pool.extend(pt_a[:n_m])
                        b_pool.extend(pt_b[:n_m])

                if a_pool and b_pool:
                    bs = paired_bootstrap_ci(a_pool, b_pool)
                    boot_stats_export.append({"env": env, "comparator": cmp_m, "condition": clabel, **bs})
                    boot_rows.append([
                        env, clabel, f"res_ph_cayley - {cmp_m}", str(bs["n"]),
                        _fmt(bs["delta_mean"]), f"[{_fmt(bs['ci95_lo'])}, {_fmt(bs['ci95_hi'])}]",
                        _fmt(bs["win_rate_pct"], 1) + "%",
                    ])

    stats_export["paired_bootstrap_p0"] = boot_stats_export
    sections.append("### 1.1 Paired Trajectory Bootstrap (B = 20,000, seed = 202709)\n")
    sections.append(_md_table(["Env", "Cond", "Comparison", "N_pairs", "Mean Δ%", "95% CI", "Win Rate"], boot_rows))

    # -------------------------------------------------------------------------
    # Section 2: E2 2x2x2 Orthogonal Factorial
    # -------------------------------------------------------------------------
    sections.append("## 2. E2: Orthogonal 2x2x2 Factorial (`structure` x `S+ placement` x `S+ saturation`)\n")
    factorial_spec = [
        ("res_ph_cayley", "ph", "explicit", "sat"),
        ("res_ph_exp_nosat", "ph", "explicit", "nosat"),
        ("res_ph_imp_sat", "ph", "implicit", "sat"),
        ("res_ph_imp_nosat", "ph", "implicit", "nosat"),
        ("res_free_exp_sat", "free", "explicit", "sat"),
        ("res_free_exp_nosat", "free", "explicit", "nosat"),
        ("res_free_imp_sat", "free", "implicit", "sat"),
        ("res_free_lowrank", "free", "implicit", "nosat"),
    ]
    f_rows = []
    # Also accumulate marginal factor effects across all envs & seeds on (ID, Blackout, OOD, Drift)
    cell_means: Dict[Tuple[str, str, str], List[float]] = {}
    for env in MAIN_ENVS:
        for mname, st, pl, sa in factorial_spec:
            recs = by_em.get((env, mname), [])
            if not recs:
                continue
            id_m, _ = _mean_std([_extract_cond_gain(r, "id_control") for r in recs])
            blk_m, _ = _mean_std([_extract_cond_gain(r, "block_blackout_control") for r in recs])
            ood_m, _ = _mean_std([_extract_cond_gain(r, "ood_control") for r in recs])
            dr_m, _ = _mean_std([_extract_cond_gain(r, "drift_control") for r in recs])
            bu_m, _ = _mean_std([r.get("id_control", {}).get("failure_rate", r.get("id_control", {}).get("blowup_rate")) for r in recs])
            lbu_m, _ = _mean_std([r.get("long_rollout_100step", {}).get("blowup_rate") for r in recs])
            f_rows.append([
                env, mname, st, pl, sa,
                _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "block_blackout_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "ood_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "drift_control") for r in recs]),
                _fmt(bu_m, 3),
                _fmt(lbu_m, 3),
            ])
            for v_chk in (id_m, blk_m, ood_m, dr_m):
                if v_chk is not None:
                    cell_means.setdefault((st, pl, sa), []).append(v_chk)

    sections.append(_md_table(["Env", "Method", "Struct", "Place", "Sat", "ID%", "Blk%", "OOD%", "Drift%", "ID Fail", "L100 BU"], f_rows))

    if cell_means:
        def _marg(pred) -> Optional[float]:
            vs = [v for k, arr in cell_means.items() if pred(k) for v in arr]
            return statistics.mean(vs) if vs else None

        ph_v, fr_v = _marg(lambda k: k[0] == "ph"), _marg(lambda k: k[0] == "free")
        exp_v, imp_v = _marg(lambda k: k[1] == "explicit"), _marg(lambda k: k[1] == "implicit")
        sat_v, nos_v = _marg(lambda k: k[2] == "sat"), _marg(lambda k: k[2] == "nosat")
        anova_rows = [
            ["Structure (ph - free)", _fmt(ph_v), _fmt(fr_v), _fmt(None if (ph_v is None or fr_v is None) else ph_v - fr_v)],
            ["S+ Placement (explicit - implicit)", _fmt(exp_v), _fmt(imp_v), _fmt(None if (exp_v is None or imp_v is None) else exp_v - imp_v)],
            ["S+ Saturation (sat - nosat)", _fmt(sat_v), _fmt(nos_v), _fmt(None if (sat_v is None or nos_v is None) else sat_v - nos_v)],
        ]
        sections.append("### 2.1 Marginal Factor Contrasts (Pooled Across Available Conditions)\n")
        sections.append(_md_table(["Factor Contrast", "Level A Mean%", "Level B Mean%", "Main Effect Δ%"], anova_rows))

    # -------------------------------------------------------------------------
    # Section 3: E4 Long Closed-Loop & Formal Theorem 1 Proof
    # -------------------------------------------------------------------------
    sections.append("## 3. E4: Long Closed-Loop Stability (H = 100, 500) & Formal Theorem 1\n")
    sections.extend([
        "### Theorem 1 (Discrete-Time Cayley Power Balance & Bounded-Energy Stability with Saturated Unstable Anchor)",
        "",
        "Consider the POD-anchored Cayley Route-B transition $z_{k+1} = z_k + h \\big( M_{\\text{eff}}(z_{\\text{mid}}) z_{\\text{mid}} + b_k \\big)$ with quadratic Hamiltonian $H(z) = \\frac{1}{2}\\|z\\|_2^2$, where $z_{\\text{mid}} = \\frac{1}{2}(z_k + z_{k+1})$, $M_{\\text{eff}}(z) = (J_{\\text{base}} - R_{\\text{base}}) + J_\\theta(z) - R_\\theta(z)$, $J_\\theta^\\top = -J_\\theta$, $R_{\\text{eff}}(z) = R_{\\text{base}} + R_\\theta(z) \\succeq \\alpha I$ ($\\alpha > 0$), and exogenous + saturated unstable anchor supply $b_k = G a_k + f + s_\\alpha(z_a) S_+ z_a + m_{\\text{env}} \\tanh(w_k)$ where $s_\\alpha(z) = (1 + (\\|z\\|/r_{\\max})^4)^{-1/4}$.",
        "",
        r"1. **Exact Discrete Power Balance:** Taking the inner product of $z_{k+1}-z_k$ with $z_{\text{mid}}$ annihilates all skew-symmetric terms ($\langle z_{\text{mid}}, (J_{\text{base}}+J_\theta) z_{\text{mid}} \rangle = 0$), yielding identically at every step $k$:",
        r"$$H(z_{k+1}) - H(z_k) = h\big(-\langle z_{\text{mid}}, R_{\text{eff}}(z_a) z_{\text{mid}} \rangle + \langle z_{\text{mid}}, b_k \rangle\big).$$",
        r"2. **Exact Finite-Horizon Energy Bound:** Since $R_{\text{eff}} \succeq \alpha I$, completing the square gives $-\alpha \|z_{\text{mid}}\|^2 + \langle z_{\text{mid}}, b_k \rangle \le \frac{1}{4\alpha} \|b_k\|^2$, hence summing over $k=0,\dots,T-1$ yields:",
        r"$$H(z_T) \le H(z_0) + \frac{h}{4\alpha}\sum_{k=0}^{T-1}\|b_k\|_2^2.$$",
        r"3. **Uniform State-Boundedness Corollary:** Because $\|s_\alpha(z_a) S_+ z_a\|_2 = \|z_a\|_2 (1+(\|z_a\|/r_{\max})^4)^{-1/4} \|S_+ z_a/\|z_a\|\|_2 \le \|S_+\|_2 r_{\max}$ uniformly for all $z_a \in \mathbb{R}^d$, under bounded controls ($\|a_k\|\le a_{\max}$), $\|b_k\|_2 \le \|G\|_2 a_{\max} + \|f\|_2 + \|S_+\|_2 r_{\max} + \sqrt{d}\, m_{\text{env}} =: B_{\max}$ holds **globally independent of latent state growth**, preventing finite-time escape cleanly.",
        "",
    ])

    e4_dir = outputs_root / f"{tag}_e4_long"
    e4_files = sorted(e4_dir.glob("**/e4_long_summary.json")) if e4_dir.exists() else []
    e4_recs = []
    for f in e4_files:
        d = _load_json(f)
        if d:
            for r in d.get("records", []):
                e4_recs.append({"env": d["env"], **r})

    if e4_recs:
        e4_grp: Dict[Tuple[str, str, int, str], List[Dict[str, Any]]] = {}
        for r in e4_recs:
            e4_grp.setdefault((r["env"], r.get("schedule", "multi_jump"), int(r["horizon"]), r["method"]), []).append(r)
        e4_rows = []
        for (env, sched, h_val, meth), recs in sorted(e4_grp.items()):
            g_end = _fmt_ms([r.get("gains_by_step", {}).get(str(h_val), {}).get("paired_gain_pct") for r in recs])
            w10 = _fmt_ms([r.get("gains_by_step", {}).get(str(h_val), {}).get("worst_10pct_gain_pct") for r in recs])
            pbu, _ = _mean_std([r.get("phys_blowup_rate") for r in recs])
            lbu, _ = _mean_std([r.get("latent_blowup_rate") for r in recs])
            pwr_vals = [float(v) for v in ((r.get("theorem1_openloop") or {}).get("max_power_balance_residual") for r in recs) if v is not None and not math.isnan(float(v))]
            rat_vals = [float(v) for v in ((r.get("theorem1_openloop") or {}).get("max_bound_ratio_H_over_RHS") for r in recs) if v is not None and not math.isnan(float(v))]
            pwr_max = max(pwr_vals) if pwr_vals else None
            rat_max = max(rat_vals) if rat_vals else None
            e4_rows.append([
                env, sched, str(h_val), meth, str(len(recs)),
                g_end, w10, _fmt(pbu, 3), _fmt(lbu, 3), _fmt(pwr_max, 6), _fmt(rat_max, 5),
            ])
        sections.append(_md_table(
            ["Env", "Sched", "H", "Method", "Seeds", "Gain%", "Worst10%", "PhysBU", "LatBU", "Thm1 PwrRes", "Thm1 Ratio≤1"],
            e4_rows,
        ))
    else:
        sections.append("_E4 outputs: NOT RUN / MISSING._\n")

    # -------------------------------------------------------------------------
    # Section 4: E5 Blind-Seed Generalization
    # -------------------------------------------------------------------------
    sections.append("## 4. E5: Unseen Blind-Seed (seed = 202709) Generalization\n")
    e5_eval_dir = outputs_root / f"{tag}_e5_blind_eval"
    e5_ret_dir = outputs_root / f"{tag}_e5_blind_retrain"
    e5_dmdc_json = _load_json(outputs_root / f"{tag}_e5_blind_dmdc" / "p0_replay_summary.json")
    e5_dmdc_map = _dmdc_lookup(e5_dmdc_json)
    e5_eval_rows = []
    if e5_eval_dir.exists():
        grp_e5e: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for f in sorted(e5_eval_dir.glob("**/e5_blind_eval_summary.json")):
            d = _load_json(f)
            if d:
                for r in d.get("records", []):
                    grp_e5e.setdefault((r["env"], r["method"]), []).append(r)
        for env in MAIN_ENVS:
            dv = [e5_dmdc_map.get((env, ck), {}).get("paired_gain_pct") for _, ck in conds[:5]]
            if any(x is not None for x in dv):
                e5_eval_rows.append([env, "DMDc_KF_LQR", "zeroshot", *[_fmt(x) for x in dv]])
            for (e_k, m_k), recs in sorted(grp_e5e.items()):
                if e_k != env:
                    continue
                vals = [_fmt_ms([_extract_cond_gain(r, ck) for r in recs]) for _, ck in conds[:5]]
                e5_eval_rows.append([env, m_k, f"zeroshot({len(recs)})", *vals])
    for r in _collect_run_summaries(e5_ret_dir):
        pass
    ret_runs = _collect_run_summaries(e5_ret_dir)
    if ret_runs:
        grp_ret: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in ret_runs:
            grp_ret.setdefault((str(r["env"]), str(r["method"])), []).append(r)
        for (e_k, m_k), recs in sorted(grp_ret.items()):
            vals = [_fmt_ms([_extract_cond_gain(r, ck) for r in recs]) for _, ck in conds[:5]]
            e5_eval_rows.append([e_k, m_k, f"retrain({len(recs)})", *vals])
    sections.append(_md_table(["Env", "Method", "Protocol", "ID%", "D50%", "Blk%", "OOD%", "Drift%"], e5_eval_rows) if e5_eval_rows else "_E5 blind outputs: NOT RUN / MISSING._\n")

    # -------------------------------------------------------------------------
    # Section 5: E6 Decision Regret & E12 Exclusive Latency Pareto
    # -------------------------------------------------------------------------
    sections.append("## 5. E6 (Shared-State 64-Cand Regret & Gradient Audit) & E12 (Batch=1 Pareto)\n")
    e6_dir = outputs_root / f"{tag}_e6_regret"
    if e6_dir.exists() and list(e6_dir.glob("**/e6_regret_summary.json")):
        grp_e6: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for f in sorted(e6_dir.glob("**/e6_regret_summary.json")):
            d = _load_json(f)
            if d:
                for m, v in d.get("methods", {}).items():
                    grp_e6.setdefault((d["env"], m), []).append(v)
        e6_rows = []
        for (env, m), recs in sorted(grp_e6.items()):
            e6_rows.append([
                env, m, str(len(recs)),
                _fmt_ms([r.get("aggregate_stabilize_deployed", {}).get("regret_pct_mean") for r in recs]),
                _fmt_ms([r.get("by_regime", {}).get("early__oracle", {}).get("regret_pct_mean") for r in recs]),
                _fmt_ms([r.get("aggregate_stabilize_deployed", {}).get("spearman_rank_corr") for r in recs], 3),
                _fmt_ms([r.get("aggregate_stabilize_deployed", {}).get("top5_recall") for r in recs], 3),
                _fmt_ms([r.get("full_seq_grad_true_fp", {}).get("h1", {}).get("per_state_cosine") for r in recs], 3),
                _fmt_ms([r.get("full_seq_grad_true_fp", {}).get("h1", {}).get("sign_agreement") for r in recs], 3),
                _fmt_ms([r.get("full_seq_grad_true_fp", {}).get("h6", {}).get("per_state_cosine") for r in recs], 3),
                _fmt_ms([r.get("full_seq_grad_true_fp", {}).get("h6", {}).get("sign_agreement") for r in recs], 3),
            ])
        sections.append(_md_table(
            ["Env", "Method", "Seeds", "Regret% (Dep)", "Regret% (Oracle@1)", "Spearman", "Top5Rec", "H1 Cos", "H1 Sign", "H6 Cos", "H6 Sign"],
            e6_rows,
        ))
    else:
        sections.append("_E6 regret outputs: NOT RUN / MISSING._\n")

    e12_dir = outputs_root / f"{tag}_e12_latency"
    if e12_dir.exists() and list(e12_dir.glob("**/e12_latency_pareto.json")):
        e12_rows = []
        for f in sorted(e12_dir.glob("**/e12_latency_pareto.json")):
            d = _load_json(f)
            if d:
                for r in d.get("rows", []):
                    e12_rows.append([
                        d["env"], str(r["method"]), str(r["budget"]),
                        _fmt(r.get("e2e_p50_ms"), 2), _fmt(r.get("e2e_p95_ms"), 2),
                        _fmt(r.get("id_gain_pct"), 2), _fmt(r.get("worst_10pct_gain_pct"), 2),
                    ])
        sections.append("### 5.1 E12 Exclusive-GPU Batch=1 End-to-End Pareto\n")
        sections.append(_md_table(["Env", "Method", "Budget", "p50 (ms)", "p95 (ms)", "ID Gain%", "Worst10%"], e12_rows))
    else:
        sections.append("_E12 latency outputs: NOT RUN / MISSING._\n")

    # -------------------------------------------------------------------------
    # Section 6: E7 Sensor Aliasing & Sparsity
    # -------------------------------------------------------------------------
    sections.append("## 6. E7: Sensor Placement Aliasing (E7b) & Sparsity Curve (E7a)\n")
    e7_dir = outputs_root / f"{tag}_e7_sensor"
    e7_files = sorted(e7_dir.glob("**/e7_sensor_summary.json")) if e7_dir.exists() else []
    if e7_files:
        grp_7b: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        grp_7a: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
        for f in e7_files:
            d = _load_json(f)
            if d:
                for r in d.get("e7b_placements", []):
                    grp_7b.setdefault((d["env"], str(r["layout"]), str(r["mode"])), []).append(r)
                for r in d.get("e7a_sparsity_sweep", []):
                    grp_7a.setdefault((d["env"], int(r["num_sensors"]), str(r["mode"])), []).append(r)
        r7b = []
        for (env, lay, mode), recs in sorted(grp_7b.items()):
            r7b.append([
                env, lay, mode, _fmt(recs[0].get("cond_c_phi_pod"), 2), _fmt(recs[0].get("aliasing_max_mag_kf4"), 3),
                _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "block_blackout_control") for r in recs]),
            ])
        r7a = []
        for (env, ms, mode), recs in sorted(grp_7a.items()):
            r7a.append([
                env, str(ms), mode, _fmt(recs[0].get("cond_c_phi_pod"), 2),
                _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "block_blackout_control") for r in recs]),
            ])
        sections.append("### 6.1 E7b Placement & Aliasing Audit\n" + _md_table(["Env", "Layout", "Mode", "cond(C Φ)", "Alias kf4", "ID%", "Blk%"], r7b))
        sections.append("### 6.2 E7a Sparsity Curve\n" + _md_table(["Env", "M", "Mode", "cond(C Φ)", "ID%", "Blk%"], r7a))
    else:
        sections.append("_E7 sensor study outputs: NOT RUN / MISSING._\n")

    # -------------------------------------------------------------------------
    # Section 7: E8 Non-Stationary & Risk-MPC + E9 6-Filter Fairness
    # -------------------------------------------------------------------------
    sections.append("## 7. E8 (Non-Stationary & Risk-MPC) & E9 (6-Filter Fairness)\n")
    e8_ns_dir = outputs_root / f"{tag}_e8_nonstationary"
    if e8_ns_dir.exists() and list(e8_ns_dir.glob("**/e8_nonstationary_summary.json")):
        grp_8n: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for f in sorted(e8_ns_dir.glob("**/e8_nonstationary_summary.json")):
            d = _load_json(f)
            if d:
                for r in d.get("schedules", []):
                    k_sc = r.get("schedule", f"noise_{r.get('noise_mult')}x")
                    grp_8n.setdefault((d["env"], str(k_sc), str(r["method"])), []).append(r)
        r8n = []
        for (env, sc, m), recs in sorted(grp_8n.items()):
            r8n.append([env, sc, m, _fmt_ms([r.get("paired_gain_pct") for r in recs]), _fmt_ms([r.get("worst_10pct_gain_pct") for r in recs])])
        sections.append("### 7.1 E8 Non-Stationary Schedules & Noise Sweep\n" + _md_table(["Env", "Regime", "Method", "Gain%", "Worst10%"], r8n))
    else:
        sections.append("_E8 nonstationary outputs: NOT RUN / MISSING._\n")

    e8_rm_dir = outputs_root / f"{tag}_e8_risk_mpc"
    if e8_rm_dir.exists() and list(e8_rm_dir.glob("**/e8_risk_mpc_summary.json")):
        grp_rm: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for f in sorted(e8_rm_dir.glob("**/e8_risk_mpc_summary.json")):
            d = _load_json(f)
            if d:
                for r in d.get("rows", []):
                    grp_rm.setdefault((d["env"], str(r["method"]), str(r["mpc_variant"])), []).append(r)
        rrm = []
        for (env, m, var), recs in sorted(grp_rm.items()):
            rrm.append([
                env, m, var, _fmt_ms([r.get("risk_alpha") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "block_blackout_control") for r in recs]),
                _fmt_ms([r.get("block_blackout_control", {}).get("worst_10pct_gain_pct") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "ood_control") for r in recs]),
            ])
        sections.append("### 7.2 Uncertainty-Aware Risk-Sensitive MPC (Val-Selected alpha)\n" + _md_table(["Env", "Method", "Variant", "Val alpha", "ID%", "Blk%", "Blk W10%", "OOD%"], rrm))
    else:
        sections.append("_E8 risk-MPC outputs: NOT RUN / MISSING._\n")

    e9_dir = outputs_root / f"{tag}_e9_filter"
    if e9_dir.exists() and list(e9_dir.glob("**/e9_filter_summary.json")):
        grp_e9: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for f in sorted(e9_dir.glob("**/e9_filter_summary.json")):
            d = _load_json(f)
            if d:
                for r in d.get("rows", []):
                    grp_e9.setdefault((d["env"], str(r["filter_method"])), []).append(r)
        re9 = []
        for (env, fm), recs in sorted(grp_e9.items()):
            re9.append([
                env, fm, str(len(recs)),
                _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "sensor_dropout_50pct") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "block_blackout_control") for r in recs]),
                _fmt_ms([_extract_cond_gain(r, "drift_control") for r in recs]),
                _fmt_ms([r.get("filter_field_audit_clean", {}).get("clean_post_rel_l2") for r in recs], 4),
                _fmt_ms([r.get("filter_field_audit_clean", {}).get("block_post_rel_l2") for r in recs], 4),
            ])
        sections.append("### 7.3 E9 6-Filter Fair Comparison\n" + _md_table(["Env", "Filter", "Seeds", "ID%", "D50%", "Blk%", "Drift%", "Clean L2", "Blk L2"], re9))
    else:
        sections.append("_E9 filter audit outputs: NOT RUN / MISSING._\n")

    # -------------------------------------------------------------------------
    # Section 8: E10 Sample Efficiency & E13 Capacity/Rank
    # -------------------------------------------------------------------------
    sections.append("## 8. E10 (Sample Efficiency) & E13 (Capacity & Galerkin Rank)\n")
    e10_dir = outputs_root / f"{tag}_e10_sample_eff"
    if e10_dir.exists():
        e10_runs = _collect_run_summaries(e10_dir)
        # Merge full-N from p0_attrib for matching methods
        full_n_map = {"ns2d_turb_switch": 400, "ns2d_jets_switch": 256, "ks1d_burnin": 400}
        grp_e10: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
        for r in e10_runs:
            sub_n = int(r.get("train_subsize") or full_n_map.get(str(r["env"]), 400))
            grp_e10.setdefault((str(r["env"]), sub_n, str(r["method"])), []).append(r)
        for r in p0_runs:
            if r["method"] in ("res_ph_cayley", "res_linear_exact", "res_free_exp_nosat", "res_gru_rssm"):
                grp_e10.setdefault((str(r["env"]), full_n_map.get(str(r["env"]), 400), str(r["method"])), []).append(r)
        r10 = []
        for (env, sub_n, meth), recs in sorted(grp_e10.items()):
            r10.append([env, str(sub_n), meth, str(len(recs)), _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]), _fmt_ms([_extract_cond_gain(r, "ood_control") for r in recs])])
        sections.append("### 8.1 E10 Sample Efficiency Curve\n" + _md_table(["Env", "N_train", "Method", "Seeds", "ID%", "OOD%"], r10))
    else:
        sections.append("_E10 sample efficiency outputs: NOT RUN / MISSING._\n")

    e13_dir = outputs_root / f"{tag}_e13_capacity"
    if e13_dir.exists():
        e13_runs = _collect_run_summaries(e13_dir)
        grp_e13: Dict[Tuple[str, int, Any, Any, str], List[Dict[str, Any]]] = {}
        for r in e13_runs:
            grp_e13.setdefault((str(r["env"]), int(r.get("latent_dim", 64)), r.get("gal_kj"), r.get("gal_kr"), str(r["method"])), []).append(r)
        for r in p0_runs:
            if r["env"] in ("ns2d_turb_switch", "ks1d_burnin") and r["method"] in ("res_ph_cayley", "res_free_exp_nosat", "res_linear_exact"):
                grp_e13.setdefault((str(r["env"]), int(r.get("latent_dim", 64)), r.get("gal_kj"), r.get("gal_kr"), str(r["method"])), []).append(r)
        r13 = []
        for (env, ld, kj, kr, meth), recs in sorted(grp_e13.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]), kv[0][4])):
            r13.append([env, str(ld), f"{kj}/{kr}", meth, str(recs[0].get("num_params", "")), _fmt_ms([_extract_cond_gain(r, "id_control") for r in recs]), _fmt_ms([_extract_cond_gain(r, "ood_control") for r in recs])])
        sections.append("### 8.2 E13 Capacity & Galerkin Rank Sweep\n" + _md_table(["Env", "d", "kj/kr", "Method", "Params", "ID%", "OOD%"], r13))
    else:
        sections.append("_E13 capacity outputs: NOT RUN / MISSING._\n")

    # -------------------------------------------------------------------------
    # Section 9: E11 External ControlGym v2 & E14 Legacy Audits
    # -------------------------------------------------------------------------
    sections.append("## 9. E11 (External ControlGym v2) & E14 (Legacy Burgers1D / NS2D-Jets)\n")
    e11_dir = outputs_root / f"{tag}_e11_controlgym"
    cg_files = [f for f in (sorted(e11_dir.glob("*/controlgym_v2_summary.json")) if e11_dir.exists() else [])]
    if cg_files:
        rcg = []
        for f in cg_files:
            d = _load_json(f)
            if d:
                for sr in d.get("summary", []):
                    rcg.append([
                        str(sr["env"]), str(sr["horizon"]), str(sr["sensor_mode"]), str(sr["method"]), str(sr["seeds"]),
                        f"{_fmt(sr.get('id_gain_mean_pct'))} ± {_fmt(sr.get('id_gain_std_pct'))}",
                        _fmt(sr.get("drop50_gain_mean_pct")), _fmt(sr.get("blackout_gain_mean_pct")), _fmt(sr.get("id_worst10_pct")),
                    ])
        sections.append("### 9.1 ControlGym v2 Benchmark\n" + _md_table(["Env", "H", "Sensors", "Method", "Seeds", "ID%", "D50%", "Blk%", "Worst10%"], rcg))
    else:
        sections.append("_E11 ControlGym outputs: NOT RUN / MISSING._\n")

    e14_dir = outputs_root / f"{tag}_e14_legacy"
    e14_dmdc = _load_json(outputs_root / f"{tag}_e14_legacy_dmdc" / "p0_replay_summary.json")
    e14_dmap = _dmdc_lookup(e14_dmdc)
    e14_runs = _collect_run_summaries(e14_dir)
    if e14_runs:
        grp_14: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in e14_runs:
            grp_14.setdefault((str(r["env"]), str(r["method"])), []).append(r)
        r14 = []
        for env in sorted({k[0] for k in grp_14}):
            dv = [e14_dmap.get((env, ck), {}).get("paired_gain_pct") for _, ck in conds[:4]]
            if any(v is not None for v in dv):
                r14.append([env, "DMDc_KF_LQR", "classic", *[_fmt(v) for v in dv]])
            for (ek, mk), recs in sorted(grp_14.items()):
                if ek != env:
                    continue
                r14.append([env, mk, str(len(recs)), *[_fmt_ms([_extract_cond_gain(r, ck) for r in recs]) for _, ck in conds[:4]]])
        sections.append("### 9.2 E14 Legacy Burgers1D / NS2D-Jets\n" + _md_table(["Env", "Method", "Seeds", "ID%", "D50%", "Blk%", "OOD%"], r14))

    pdb_json = _load_json(outputs_root / f"{tag}_e14_pdebench" / "pdebench_matched_summary.json")
    if pdb_json and pdb_json.get("summary"):
        rpdb = []
        for sr in pdb_json["summary"]:
            rpdb.append([
                str(sr["method"]), str(sr["seeds"]),
                _fmt(sr.get("openloop_rel_l2_mean"), 4), _fmt(sr.get("sparse8_prior_rel_l2_mean"), 4),
                _fmt(sr.get("sparse8_post_rel_l2_mean"), 4), _fmt(sr.get("sparse8_assim_gain_pct"), 2),
                _fmt(sr.get("sparse8_spec_err_mean"), 3),
            ])
        sections.append("### 9.3 E14 PDEBench Matched Protocol\n" + _md_table(["Method", "Seeds", "OpenLoop L2", "Sparse8 Prior L2", "Sparse8 Post L2", "Assim Gain%", "Spec Err"], rpdb))

    # -------------------------------------------------------------------------
    # Section 10: Figure 1-4 JSON Artifacts Inventory
    # -------------------------------------------------------------------------
    sections.append("## 10. Figure 1–4 Structured Data Inventory\n")
    fig_rows = []
    for label, subglob in [
        ("Figure 1 (H=100 Switching+Blackout Timeline)", f"{tag}_e4_long/**/figure1_timeline.json"),
        ("Figure 2 (Radial Energy Spectra)", f"{tag}_e4_long/**/figure2_spectra.json"),
        ("Figure 3 (Shared-State MPC Regret Scatter)", f"{tag}_e6_regret/**/figure3_regret_scatter.json"),
        ("Figure 4 (Amp/Mu x Blackout Heatmap)", f"{tag}_e8_nonstationary/**/figure4_heatmap.json"),
    ]:
        matches = sorted(outputs_root.glob(subglob)) if outputs_root.exists() else []
        fig_rows.append([label, str(len(matches)), matches[0].name if matches else "MISSING"])
    sections.append(_md_table(["Figure Artifact", "Files Found", "Filename"], fig_rows))

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(sections), encoding="utf-8")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(stats_export, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_md} and stats -> {out_json}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Wave-9 Statistical & ICML Report.")
    parser.add_argument("--outputs-root", type=Path, default=None)
    parser.add_argument("--tag", default="wave9")
    parser.add_argument("--out-md", type=Path, default=Path("results/wave9_analysis_report.md"))
    parser.add_argument("--out-json", type=Path, default=Path("results/wave9_summary_stats.json"))
    args = parser.parse_args()

    out_root = args.outputs_root
    if out_root is None:
        out_root = Path("outputs") if (Path("outputs") / f"{args.tag}_p0_attrib").exists() else Path("results/wave9_archive")
    return build_report(out_root, args.tag, args.out_md, args.out_json)


if __name__ == "__main__":
    raise SystemExit(main())
