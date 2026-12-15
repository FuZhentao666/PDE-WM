# Wave-6 Final Experimental Report & Dual-Track Audit Summary

All Wave-6 workloads completed cleanly on `pro5000` (`30/30` 1D Route B v3 runs on `burgers1d` / `ks1d`, 3-seed ControlGym `allen_cahn` at `noise_std ∈ {0.05, 0.5}`, matched-protocol PDEBench Burgers1D, `1000`-trajectory `ns2d_jets` generation in `data/generated_v6`, `39/39` dual-track `ns2d_jets` runs across `13` methods × `3` seeds, and unified `D1–D6` diagnostics on both `ns2d_jets` and 1D).

Compact archived deliverables live in `results/wave6_archive/`:
- `route_b_1d_summary.{csv,md}`
- `ns2d_jets_summary.{csv,md}`
- `controlgym_n005_summary.{json,md}`, `controlgym_n050_summary.{json,md}`
- `pdebench_matched_summary.{json,md}`
- `diagnostics_jets.{json,md}`, `diagnostics_1d.{json,md}`
- `wave6_per_seed_summary.json` (all `30 + 39 = 69` per-seed `summary.json` records)

---

## 1. Route B v3 Architectural Fixes & GPU Gate Verification

Building on the Wave-5 root-cause diagnosis (`results/wave5_analysis_report.md`), Wave-6 introduces **Route B v3** (`route_b_v3=True` in `pde_wm/models/route_b_ph_wm.py` while preserving backward compatibility for Wave-4 v1 and Wave-5 v2 checkpoints via `"route_b_version"`):
1. **Strict Physics-Core vs. Assimilation Gradient Isolation**:
   - `filter_sparse_sequence(..., detach_dynamics_params=True)` and `obs_pred_head(z_priv_all.detach())` prevent corrupted noisy/dropped sparse sensor gradients from polluting `self.dynamics` and `self.priv_encoder`.
   - Full-trajectory `obs_encoder` supervision (`+ 0.25 * mse(init_all, target_priv)` when `filter_mode != "no_history"`) gives `t=0` state initialization `~21x` more supervision targets while keeping `val_loss_clean` unbiased.
   - **Surgical `readout_head` Isolation (`ro_priv` only)**: Cross-swap diagnostics on ControlGym `noise_std=0.5` revealed that `0.5 * ro_filt` shifted `readout_head` weights by `48.6%` (`rel_diff = 0.48564`, while `priv_encoder`/`decoder`/`dynamics` differed by only `1.3%–2.3%`), degrading `ph_wm_cayley` action `grad_cos` from `0.9238 -> 0.8559` and oracle `z_priv` gain from `11.280% -> 9.675%`. Restricting `readout_head` to `ro_priv` alone completes strict separation across all four core physics modules (`priv_encoder`, `decoder`, `dynamics`, `readout_head`).
   - Verified Gate 6a on GPU: belief/obs isolation backward gives `dyn_grad = 0.000e+00`, `enc_grad = 0.000e+00`, `readout_grad = 0.000e+00`, `filter_grad = 7.225e-02`, `obs_head_grad = 5.287e-02`.
2. **Stabilized Readout & Huber-Clamped Adaptive Kalman Gain**:
   - `z_sq = z^2 / (1 + 0.1 * z^2)`, `F.softplus(readout_head(...), beta=2.0)^2`, `readout_head[-1].bias = -0.5`, and `smooth_l1_loss` with `q_scale.clamp(min=0.1)` eliminate Epoch-1 `z^4` readout explosions (`burgers1d s43` Ep1 readout dropped `21.24 -> 0.3774`; `ns2d_jets` Ep1 dropped `16,187.88 -> 0.8750`).
   - Huber-clamped innovation `innov / (1 + 0.25 * |innov|)`, `innov_linear / sqrt(obs_dim)`, `gain_net[-2].bias = -1.0`, and per-batch fresh sensor noise resampling in `scripts/run_controlgym_benchmark.py`.

---

## 2. Verified Wave-6 Results (`results/wave6_archive/`)

### A. 1D Route B v3 (`burgers1d`, `ks1d`, 3 seeds `[42, 43, 44]`, 80 epochs)

| env | method | id_gain% | agg_id% | zs_energy_agg% | zs_goal% | drop50% | ood_gain% | shuf_ctrl% | clean_rel_l2 (prior -> post / shuf) | drop50_rel_l2 (prior -> post / shuf) | grad_cos (h1 -> h6) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| burgers1d | `ph_wm_cayley` | **53.154 +/- 0.177** | 54.819 | 73.089 | **15.788** | **50.838 +/- 0.161** | 54.192 | 52.00 | `0.272 -> 0.269 / 0.306` | `0.332 -> 0.316 / 0.362` | `0.969 -> 0.971` |
| burgers1d | `ph_dreamer_rk4` | 53.184 +/- 0.169 | 54.857 | 73.231 | 15.776 | 50.835 +/- 0.168 | 54.203 | 52.02 | `0.271 -> 0.269 / 0.306` | `0.331 -> 0.315 / 0.362` | `0.970 -> 0.971` |
| burgers1d | `ph_wm_fixed_gain` | 53.269 +/- 0.063 | 54.924 | 73.670 | 15.617 | 48.557 +/- 0.157 | 54.286 | 52.04 | `0.275 -> 0.273 / 0.302` | `0.392 -> 0.376 / 0.408` | `0.971 -> 0.973` |
| burgers1d | `ph_wm_no_history` | 52.281 +/- 0.345 | 54.082 | 55.103 | 10.453 | 46.391 +/- 0.474 | 53.450 | 50.32 | `0.327 -> 0.331 / 0.354` | `0.590 -> 0.589 / 0.593` | `0.969 -> 0.971` |
| burgers1d | `unconstrained_rssm` | 48.701 +/- 0.471 | 51.167 | 49.737 | 1.887 | 46.828 +/- 0.134 | 49.899 | 48.05 | `0.322 -> 0.319 / 0.356` | `0.383 -> 0.360 / 0.391` | `-0.017 -> 0.360` |
| ks1d | `ph_wm_cayley` | **87.401 +/- 2.335** | 89.625 | 98.513 | **64.276** | **83.066 +/- 2.855** | **77.266** | 74.99 | `0.192 -> 0.176 / 0.675` | `0.286 -> 0.261 / 0.550` | `0.959 -> 0.974` |
| ks1d | `ph_dreamer_rk4` | 87.610 +/- 2.018 | 89.787 | 98.552 | 64.433 | 83.192 +/- 2.585 | 77.628 | 75.26 | `0.190 -> 0.175 / 0.664` | `0.286 -> 0.261 / 0.548` | `0.959 -> 0.974` |
| ks1d | `ph_wm_fixed_gain` | 86.795 +/- 2.683 | 89.187 | 98.371 | 63.569 | 79.086 +/- 3.113 | 75.315 | 71.37 | `0.217 -> 0.204 / 0.492` | `0.356 -> 0.332 / 0.496` | `0.960 -> 0.974` |
| ks1d | `ph_wm_no_history` | 84.568 +/- 3.024 | 87.556 | 98.561 | 49.534 | 58.063 +/- 5.114 | 70.598 | 72.56 | `0.304 -> 0.300 / 0.603` | `0.630 -> 0.625 / 0.775` | `0.959 -> 0.974` |
| ks1d | `unconstrained_rssm` | 80.875 +/- 3.081 | 85.019 | 96.627 | 62.879 | 77.448 +/- 2.517 | 66.519 | 70.20 | `0.268 -> 0.254 / 0.790` | `0.347 -> 0.319 / 0.632` | `0.665 -> 0.869` |

**Key Takeaways**:
- Route B v3 completely cured the Wave-5 `burgers1d` instability (`24.361 +/- 47.607% -> 53.154 +/- 0.177%`, `best_ep=[80, 75, 80]`), beating `ph_wm_no_history` across every metric (`+4.45 pp` Drop50, `+18.0 pp` ZS-Energy Agg, `+5.34 pp` ZS-Goal) and `unconstrained_rssm` (`+4.45 pp` ID, `+13.9 pp` ZS-Goal, `grad_cos 0.969 vs -0.017`).
- On `ks1d`, `ph_wm_cayley` maintains a **`+25.0 pp` Drop50 gain** over `no_history` (`83.07%` vs `58.06%`), **`+14.7 pp` ZS-Goal**, **`-58.2%` Drop50 field Rel-L2** (`0.261` vs `0.625`), and beats `unconstrained_rssm` across ID (`+6.5 pp`), Drop50 (`+5.6 pp`), OOD (`+10.7 pp`), and clean/drop50 field Rel-L2 (`0.176/0.261` vs `0.254/0.319`).

---

### B. Matched-Protocol PDEBench Burgers1D & ControlGym Allen-Cahn (3 Seeds)

1. **PDEBench Burgers1D Zero-Shot (`32 trajs x 40 steps, 8 sensors, noise=0.02`, [pdebench_matched_summary.md](wave6_archive/pdebench_matched_summary.md))**:
   - **Massive Route B v3 Gain**: `ph_wm_cayley` sparse8 Rel-L2 improved dramatically from **`1.0028` (Wave-4) -> `0.8225` (Wave-5) -> `0.5768 +/- 0.0402` (Wave-6)**, decisively beating `ph_wm_fixed_gain` (`0.6885`), `ph_wm_no_history` (`0.7531`), and its own pre-update prior (`0.5960`), with `0.0000` blowup.
   - **Comparison with `unconstrained_rssm`**: `unconstrained_rssm` gets lower `sparse8_rel_l2` (`0.4700`), but suffers **`1.7191` open-loop Rel-L2** (`1.2738` latent) vs `ph_wm_cayley`'s **`1.1014`** (`0.6280` latent), showing stronger 40-step unforced pH dynamics.
2. **ControlGym Allen-Cahn ([controlgym_n005_summary.md](wave6_archive/controlgym_n005_summary.md), [controlgym_n050_summary.md](wave6_archive/controlgym_n050_summary.md))**:
   - **`noise_std = 0.05`**: `ph_wm_cayley` **`10.346 +/- 1.161%`** ID (`10.206%` Drop50), matching `fno_mpc` (`10.324%` ID, `8.892%` Drop50), approaching `ph_wm_no_history` (`10.656%`), and far ahead of `unconstrained_rssm` (`0.576%` ID, `1.256%` Drop50) and `act_jepa` (`3.053%`).
   - **`noise_std = 0.50` (official `cov=0.25`)**: `ph_wm_cayley` jumped from Wave-5's `6.378% / 7.343%` -> **`9.175 +/- 0.597%` ID / `9.610 +/- 0.249%` Drop50**, beating `fno_mpc` (`8.858% / 6.879%`), `act_jepa` (`3.574% / 2.179%`), and `unconstrained_rssm` (`1.913% / 1.995%`), though still trailing memoryless `ph_wm_no_history` (`10.423% / 10.384%`) slightly (`-1.25 pp` ID / `-0.77 pp` Drop50).

---

### C. `ns2d_jets` (`1000` Trajectories, 8 Multi-Scale Jets, 36 Sparse Sensors, 3 Seeds, 80 Epochs)

Full 13-method table from [ns2d_jets_summary.md](wave6_archive/ns2d_jets_summary.md):

| Track | method | id_gain% | zs_energy_agg% | zs_goal% | drop50% | ood_gain% | grad_cos (h1 -> h6) | deployed_cos (h1 / h6) | ms/step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Route A | `act_jepa` | **4.797 +/- 7.358** | +7.303 | -3.319 | -51.459 | **+8.919 +/- 8.257** | `0.818 -> 0.832` | `0.304 / 0.636` | 33.9 |
| Route A abl | `act_jepa_endpoints_only` | -5.407 +/- 6.941 | -24.703 | -4.833 | -57.144 | -0.544 | `0.771 -> 0.762` | `-0.043 / 0.676` | 40.5 |
| Route A abl | `act_jepa_no_bands` | -9.179 +/- 11.244 | -36.044 | -23.582 | -38.269 | -9.442 | `0.709 -> 0.745` | `0.043 / 0.637` | 38.5 |
| Route A abl | `act_jepa_no_idm` | -33.366 +/- 11.299 | -154.509 | -9.970 | -61.430 | -33.841 | `0.786 -> 0.743` | `-0.348 / 0.438` | 44.1 |
| Baseline | `lewm_pde` | -101.905 | -508.645 | -136.579 | -71.189 | -95.305 | `0.445 -> 0.421` | `-0.476 / 0.213` | 44.9 |
| Baseline | `pdejepa_act` | -138.764 | -685.876 | -137.365 | -62.874 | -116.878 | `0.382 -> 0.385` | `-0.660 / -0.209` | 39.7 |
| Baseline | `fno_mpc` | -67.074 | -278.449 | -40.214 | -35.822 | -70.678 | `0.364 -> 0.272` | `-0.292 / 0.128` | 4361.5 |
| Baseline | `fno_hist_mpc` | -106.392 | -585.962 | -67.165 | -41.632 | -103.816 | `0.347 -> 0.240` | `-0.313 / -0.096` | 3409.4 |
| Route B | `ph_wm_cayley` | **+5.207 +/- 1.364** | +3.923 | **+1.388** | **+6.349 +/- 0.829** | **+8.122 +/- 1.655** | **`0.852 -> 0.822`** | **`0.593 / 0.660`** | 228.7 |
| Route B | `ph_dreamer_rk4` | +5.030 +/- 1.109 | +2.892 | +0.737 | +6.051 | +8.294 | `0.847 -> 0.818` | `0.608 / 0.639` | 141.1 |
| Route B | `ph_wm_fixed_gain` | +4.931 +/- 0.836 | +2.564 | **+2.041** | **+6.916** | +8.284 | `0.858 -> 0.829` | `0.595 / 0.666` | 180.9 |
| Route B abl | `ph_wm_no_history` | -21.170 +/- 2.392 | -66.982 | -92.427 | -8.910 | -19.000 | `0.851 -> 0.821` | `0.199 / 0.641` | 170.5 |
| Baseline | `unconstrained_rssm` | **+6.341 +/- 0.446** | **+11.668** | -20.914 | +6.755 | **+9.936 +/- 0.768** | `0.618 -> 0.626` | `0.136 / 0.539` | 26.1 |

**Unified Diagnostics (`D1–D6`) on `ns2d_jets` (`1000`-traj) & 1D**:
- **`D1` Analytic Feedback Proof**: `zero_action = 0.00%`, `best_constant_action = 0.00%`, `proportional_modal_feedback = +19.25%` (ID) / `+21.66%` (OOD).
- **`D2` 500-Step Physical Rollout**: `fno_mpc` & `fno_hist_mpc` hit **`100%` blowup**; all `act_jepa` and `ph_wm_*` models preserve **`0.0%` blowup**.
- **`D3` Frozen-Weight Stiffness Scaling**: Holding trained weights fixed (`s=16`): at `dt=1.0` `rk4_frozen` explodes **`100%`** on `ns2d_jets` (`maxH=3.89e11`) and `12.5%` on `ks1d` (`maxH=2.81e5`); at `dt=2.0` `rk4_frozen` explodes **`100%`** on both (`maxH=8.86e10` / `6.14e6`), whereas **`cayley_frozen` has `0.0%` blowup across every `(s, dt)` cell** (`maxH <= 614` / `1034`).
- **`D4` Same-Checkpoint Safety Barrier Toggle**: On `1D` `1.8x` high energy (`burgers1d`/`ks1d`), Barrier ON preserves final violation `0.0%` with minimal/zero gain penalty (`83.03% -> 83.19%` on `ks1d`); on `ns2d_jets` `1.8x` (`e_safe = 3.097`), Barrier ON improves all `3/3` seeds (`-1.740% -> -0.817%`, trigger `33.3%`), though initial states start above `e_safe` (`viol = 99.87%`).
- **`D5` Synchronized `batch=1` Pareto**: At standard budget on `ns2d_jets`, `act_jepa` (`28.26 ms`, `+10.94%`) and `ph_wm_cayley` (`81.06 ms`, `+3.57%`) strictly dominate `fno_mpc` (`128.10 ms`, `-71.57%`) and `fno_hist_mpc` (`132.82 ms`, `-184.78%`).
- **`D6` 64x64 -> 128x128 Super-Resolution (`ns2d_jets`)**: Reference solver `0.0%` blowup; **`ph_wm_cayley` ranks #1 across all methods at `+13.79%` control gain** (`0%` blowup), ahead of `ph_dreamer_rk4` (`+13.33%`), `unconstrained_rssm` (`+7.80%`), `act_jepa` (`+1.23%`), `fno_mpc` (`-78.06%`), and `fno_hist_mpc` (`-180.42%`).

---

## 3. Honest Critical Self-Audit & Open Gaps for Review

1. **Route B Structural Gains vs. `unconstrained_rssm` Trade-Off**:
   - On `ns2d_jets`, scaling to `1000` trajs raised `unconstrained_rssm` ID/OOD stabilize gain (`+6.34%` / `+9.94%`) slightly above `ph_wm_cayley` (`+5.21%` / `+8.12%`). However, `ph_wm_cayley` strongly outperforms `unconstrained_rssm` on **sparse field reconstruction** (`clean post=0.443 vs 0.557`, `drop50 post=0.566 vs 0.712`), **zero-shot goal tracking** (`+1.39% vs -20.91%`), **deployed action gradient fidelity** (`h1 cos 0.593 vs 0.136`, `heldout 0.852 vs 0.618`), **`128x128` transfer** (`+13.79% vs +7.80%`), **`ControlGym`** (`9.18–10.35% vs 0.58–1.91%`), **`ks1d`** (`87.40% vs 80.88%`), **`burgers1d`** (`grad_cos 0.969 vs -0.017`), and **`PDEBench` 40-step open-loop** (`1.101 vs 1.719`). Moreover, `ph_wm_cayley` beats `ph_wm_no_history` by **`+26.38 pp` ID, `+93.8 pp` ZS-Goal, and `+15.26 pp` Drop50** on `ns2d_jets`, confirming genuine temporal assimilation.
2. **Route A `ns2d_jets` Overfitting & Early-Stopping Variance**:
   - Even at `1000` trajectories, `act_jepa` on `ns2d_jets` stops at `best_ep = [5, 10, 10]`, giving `4.797 +/- 7.358%` ID (`per-seed = [10.90, 6.87, -3.37]%`) and `+8.919 +/- 8.257%` OOD, though it still beats `act_jepa_endpoints_only` (`+10.20 pp` ID, `+9.46 pp` OOD), `act_jepa_no_bands`, `act_jepa_no_idm`, `lewm_pde`, `pdejepa_act`, and `fno_mpc` cleanly on mean gain. By contrast, on **`ns2d_phase` (5 seeds)** Route A is rock-solid (`39.31 +/- 0.80%` ID, `17.40 +/- 0.48%` ZSG, `+6.65 pp` ZSG / 4.5x–7.6x tighter std than `endpoints_only`).
3. **Smooth 1D Allen-Cahn (`ControlGym`) vs. Memoryless Baseline**:
   - While Route B v3 (`9.18%` / `10.35%`) eliminated the large Wave-4/5 deficit against `fno_mpc` (`8.86%` / `10.32%`), memoryless `ph_wm_no_history` (`10.42%` / `10.66%`) remains competitive on 10-sensor dissipative 1D Allen-Cahn because 10 sensors over `[0, 25, ..., 225]` nearly pin down smooth low-mode profiles instantaneously. Thus **Route B's decisive value lies in chaotic (`ks1d`) and multi-scale 2D (`ns2d_jets`) regimes plus external generalization (`PDEBench` / `ControlGym`)**.
