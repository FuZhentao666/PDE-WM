# Wave-4 Benchmark & Reviewer-Hardening Report

All Wave-4 runs (`90/90` training + evaluation runs across `burgers1d`, `ks1d`, `ns2d_phase` × 10 methods × 3 seeds `[42, 43, 44]`, `6/6` unified diagnostics, ControlGym `allen_cahn` at `noise_std ∈ {0.05, 0.5}`, and matched-protocol PDEBench Burgers1D) completed cleanly with strict disjoint `val_id` (checkpoint selection only) vs. `test_id`/`test_ood` (`64` paired trajectories).

Archived artifacts under `results/wave4_archive/`:
- `summary_table.md`, `summary_table.csv`, `wave4_main_aggregated.json`
- `wave4_diagnostics.json`, `wave4_diagnostics.md`
- `controlgym_n005_summary.{json,md}`, `controlgym_n050_summary.{json,md}`
- `pdebench_matched_summary.{json,md}`

---

## 1. Key Scientific & Benchmark Verifications Established by Wave-4

1. **Analytic Feedback Necessity (`D1 analytic_feedback_proof`)**:
   - On `test_id` (`64` trajs) and `test_ood` (`64` trajs), `zero_action` and `best_constant_action` both score **`0.00%`** gain across all 3 PDEs (`burgers1d`, `ks1d`, `ns2d_phase`), whereas analytic `proportional_modal_feedback` achieves **`35.18% / 36.56%`** (`burgers1d`), **`82.31% / 82.79%`** (`ks1d`), and **`28.53% / 29.12%`** (`ns2d_phase`).
   - Unlike Wave-3's `ns2d_turb`, no open-loop constant action can solve any Wave-4 environment.
2. **Route A (`ActPDE-JEPA`) Dominance on Feedback-Mandatory 2D Vorticity (`ns2d_phase`)**:
   - **`act_jepa` ID Gain = `+39.75% +/- 0.73%`**, **ZS-Energy = `+73.45% +/- 1.07%`**, **ZS-Goal = `+17.44% +/- 0.43%`**, **OOD (`Re=250`) = `+38.91% +/- 0.92%`**, **`batch=1` p50 latency ≈ `24.90 ms`**.
   - **Matched-Budget Baselines Fail on `ns2d_phase`**: `lewm_pde` (`+2.08%`), `pdejepa_act` (`+6.29%`), `fno_mpc` (`-50.69%`, `25%` 100-step blowup, `~2283 ms/step`), `ph_wm_cayley` (`+11.85%`), `unconstrained_rssm` (`+12.65%`).
   - **Same-Endpoints Tangent Supervision (`act_jepa` vs. `act_jepa_endpoints_only`)**: Across 192 paired trajectories (64×3 seeds) on `ns2d_phase`, adding tangent JVP strictly on identical `pert_5` endpoints improves `id_control` by **`+2.80 pp`**, `zero_shot_energy_control` by **`+3.82 pp`**, `zero_shot_goal_control` by **`+8.11 pp` (79.7% win rate)**, and `ood_control` by **`+4.35 pp`**.
   - **Zero-Shot `64×64 -> 128×128` Super-Resolution (`D6`)**: CFL reference solver blowup dropped from Wave-3's `2/8` to **`0.0`**; `act_jepa` transfers cleanly with **`+36.46%` control gain** and `0%` failure/blowup vs. `fno_mpc` **`-53.22%`**.
3. **Frozen-Vector-Field Stiffness Proof (`D3`, `T=4.0`)**:
   - Using the **exact same frozen `ph_wm_cayley` checkpoint weights** on `ks1d` and `ns2d_phase`, scaling stiffness `s ∈ {1, 4, 8, 16}` across `dt ∈ [0.05, 2.0]`:
     - **`rk4_frozen`** explodes at stiff step sizes (`s=16, dt=1.0 -> maxH=4270 / 30117`; `s=16, dt=2.0 -> 38% blowup, maxH=1.98e6` on `ks1d` and **`100%` blowup, `maxH=6.04e8`** on `ns2d_phase`).
     - **`cayley_frozen`** preserves **`0.0%` blowup across every `(s, dt)` cell** with bounded latent energy (`maxH <= 366`).
4. **Unified 500-Step Physical Rollout (`D2`)**:
   - On `ns2d_phase` 500-step unforced rollout: `fno_mpc` suffers **`100%` blowup**, while all `ph_wm_*` models maintain **`0.0%` blowup**. On `ks1d`: `fno_mpc` has `8.3%` blowup (`phys_l2=233.2`), all `ph_*` have `0.0%` blowup (`phys_l2 ~ 1.12–1.56`).

---

## 2. Specific Weaknesses Uncovered by Wave-4 (Direct Targets for Wave-5)

### Route B (`pH-PDE-WM`) Gaps
1. **Belief-Filter Bottleneck on Sparse Sequences & External Benchmarks**:
   - Across `controlgym` (`noise_std=0.05, 0.5`), `pdebench_matched_sparse_8`, and `ns2d_phase`, `ph_wm_cayley` lags behind `ph_wm_no_history` (`ControlGym 0.5`: `8.57%` vs `10.71%`; `PDEBench sparse8 Rel-L2`: `1.003` vs `0.727`) and `ph_wm_fixed_gain` on `ns2d_phase` (`11.85%` vs `15.53%`).
   - Root cause in Wave-4 `NeuralKalmanBeliefFilter` & training:
     - `filter_sparse_sequence` uses `z_obs = obs_encoder([y, mask])` interpolation rather than physical **innovation residuals `y_curr - h_obs(mu_prior)`**.
     - Heteroscedastic `belief_nll` on `val_id` triggers premature best-ckpt stopping (`best_ep = 20–35` on ControlGym & `ns2d_phase`).
     - `readout_head` was trained ONLY on `z_priv.detach()`, never on filtered belief `mu_seq.detach()`.
2. **Dense `d×d` Cayley Linear Solve Overhead (`D5`)**:
   - Dense `torch.linalg.solve` on `64×64` makes `ph_wm_cayley` `batch=1` latency **`79.1 ms` vs `act_jepa` `24.9 ms`** (`~3.2×` slower). Low-rank Woodbury (`3r × 3r`, `r=8`) eliminates dense `d×d` solves without changing exact Cayley math.
3. **Weak Barrier Trigger Calibration (`D4`)**:
   - Because `energy_limit = 1.25 * quantile(H, 0.99)` was overly loose, at `1.8×` initial energy the barrier triggered only `16.2%` on `burgers1d`, `0.0%` on `ks1d`, and `0.5%` on `ns2d_phase`, masking its physical protection effect.
4. **Zero-Shot Energy Ratio Explosion on `burgers1d`**:
   - Per-trajectory ratio average `mean((J_unc - J_ctrl)/J_unc)` explodes negatively (`-181.8% +/- 329.6%` for `ph_wm_cayley` seed 43) on trajectories where `j_uncontrolled ≈ 0.03` already sits near the target `0.25`, even though **aggregate cost reduction** is **`+64.79%`** (`j_unc=0.2287 -> j_ctrl=0.0603` on s42, `0.0632` on s44) and median trajectory gain is **`+66.67%`**. Both aggregate cost reduction and median gain must be reported alongside ratio mean.

### Route A (`ActPDE-JEPA`) Gaps
1. **Unexplained `fno_mpc` Collapse Mechanism & Multi-Scale Isolation**:
   - On 1D (`burgers1d`, `ks1d`), single-step `fno_mpc` beats `act_jepa` slightly (`54.6%` vs `51.9%`, `93.5%` vs `92.1%`), and `act_jepa` ≈ `act_jepa_endpoints_only` because `burgers1d`/`ks1d` actuators concentrate in smooth low modes and Markov 1-step state already captures dynamics.
   - On 2D `ns2d_phase`, `fno_mpc` overfits to noisy 2-step rollout (`best_ep=5`, `val_loss=1.80`, `-50.69%` gain). Adding `fno_hist_mpc` (`history_len=2`) tests a stronger historical FNO baseline, while `ns2d_jets` (`8` spatially localized vortex jet actuators excited across all 4 dyadic frequency bands, `36` sensors = `0.88%`) creates a decisive 2D multi-scale testbed for both Route A (`num_bands=4` + tangent JVP) and Route B (`36` ultra-sparse probes).
