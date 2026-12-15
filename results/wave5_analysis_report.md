# Wave-5 Experimental Report & Wave-6 Closing Analysis

All scheduled Wave-5 workloads completed cleanly on `pro5000` (`30/30` Route B v2 1D runs, `13/13` `ns2d_phase` extension/ablation runs, `39/39` `ns2d_jets` dual-track runs, 3-seed ControlGym `allen_cahn` at `noise_std ∈ {0.05, 0.5}`, matched PDEBench Burgers1D, and unified `D1–D6` diagnostics on both `ns2d_jets` and 1D).

Compact archived deliverables live in `results/wave5_archive/`:
- `route_b_1d_summary.{csv,md}`
- `ns2d_phase_ext_summary.{csv,md}`
- `ns2d_jets_summary.{csv,md}`
- `controlgym_n005_summary.{json,md}`, `controlgym_n050_summary.{json,md}`
- `pdebench_matched_summary.{json,md}`
- `diagnostics_jets.{json,md}`, `diagnostics_1d.{json,md}`
- `wave5_per_seed_summary.json`

---

## 1. Verified Wave-5 Breakthroughs

### A. `ns2d_phase` Full Ablation & 5-Seed Statistical Completion
1. **Seeds `[45, 46]` Extension Confirming Route A Stability**:
   - `act_jepa` (`s45, s46`): ID = **`38.641% +/- 0.088%`**, ZS-Energy = **`72.086% +/- 0.269%`**, ZS-Goal = **`17.353% +/- 0.745%`**, OOD (`Re=250`) = **`38.794% +/- 0.112%`** (consistent with Wave-4 seeds `[42–44]`: `39.75%`, `73.45%`, `17.44%`, `38.91%`).
   - `act_jepa_endpoints_only` (`s45, s46`): ID = `35.255% +/- 5.375%`, ZS-Goal = `12.889% +/- 1.876%`, OOD = `35.238% +/- 3.389%`.
2. **Causal Component Ablations (`ns2d_phase`, seeds `[42, 43, 44]`)**:
   - **`act_jepa_no_bands`** drops sharply to **`28.488% +/- 7.255%`** ID (`-11.3 pp` vs Wave-4 `act_jepa`), **`-2.261% +/- 6.590%`** ZS-Goal, and **`-43.511%`** Drop50, proving dyadic spectral band stratification is essential.
   - **`act_jepa_no_idm`** drops to `36.761% +/- 0.610%` ID, `14.297% +/- 1.559%` ZS-Goal, `33.777% +/- 1.785%` OOD.
3. **`fno_hist_mpc` (`history_len=2`) Still Fails on `ns2d_phase`**:
   - Giving ActionFNO 2-frame history still collapses (`best_ep=5`), yielding **`-53.957% +/- 5.529%`** ID, `-277.174%` ZS-Energy, `-82.203%` ZS-Goal, `~2597 ms/step` latency, and `0.042` 100-step blowup (`D2` 500-step blowup `1.0` on 2D), ruling out Markov-order insufficiency as the sole reason for FNO's MPC collapse.

### B. New Multi-Scale 2D Vortex-Jet Environment (`ns2d_jets`, 8 Jets, 36 Sparse Sensors)
1. **Strict Feedback Necessity (`D1`)**: On `test_id` / `test_ood` (`64` trajs), `zero_action` and `best_constant_action` both score **`0.00%`**, whereas `proportional_modal_feedback` achieves **`20.65%`** (ID) and **`17.69%`** (OOD).
2. **Route A Ranking & Gradient Audit**:
   - `act_jepa` is the **#1 controller** on 64×64 (`+7.052% +/- 2.094%` ID, `+10.239%` ZS-Energy, `+1.800%` OOD, `grad_cos = 0.823`, `28.8 ms/step`), beating `act_jepa_endpoints_only` (`-1.655%`), `act_jepa_no_idm` (`-9.837%`), `act_jepa_no_bands` (`-32.754%`), `lewm_pde` (`-88.443%`), `pdejepa_act` (`-96.950%`), `fno_mpc` (`-220.107%`), and `fno_hist_mpc` (`-189.332%`).
   - Why `act_jepa` hits `+7.05%` instead of `+39%` (as on `ns2d_phase`): at 400 trajs in 8D jet space it stops at `best_ep = 5–10` (`train loss 0.40 -> 0.11`, `val loss 0.45 -> 0.56`) due to training overfitting.
3. **Route B v2 (`filter_v2`) Causal Win Over No-History & Fixed-Gain on `ns2d_jets` (`36` ultra-sparse sensors)**:
   - `ph_wm_cayley` (`+2.273% +/- 0.904%` ID, `+2.032%` Drop50, `grad_cos=0.825`, `filter post=0.523 < prior=0.534`) outperforms **`ph_wm_no_history` (`-86.064% +/- 7.934%`) by `+88.3 pp`**, `ph_wm_fixed_gain` (`-3.067%`), and `unconstrained_rssm` (`-2.322%`), proving adaptive innovation-residual assimilation is decisive under sparse partial observability.
4. **Calibrated Safe Barrier (`D4` on `ns2d_jets` at `1.8×` High-Energy OOD)**:
   - With `e_safe = 3.097` and tight calibrated `h_safe ∈ [21.7, 25.5]`: Barrier OFF gives `+0.773%` gain (`0%` triggers), whereas **Barrier ON boosts control gain to `+7.109%` (`92.9%` triggers) and improves 3/3 seeds** (`+1.03% -> +6.40%`, `+3.93% -> +8.13%`, `-2.64% -> +6.80%`).
5. **128×128 Super-Resolution (`D6` on `ns2d_jets`) & 500-Step (`D2`) & Stiffness (`D3`)**:
   - `D6`: Reference solver blowup `0.0`; `ph_wm_cayley` achieves **`+12.15%` 128×128 control gain (#1 across all models)** with `0.0` blowup vs `fno_mpc` (`-168.98%`) and `fno_hist_mpc` (`-166.67%`, `0.125` rollout blowup).
   - `D2`: `fno_mpc` and `fno_hist_mpc` suffer **`100%` 500-step blowup**, while all `ph_wm_*` models maintain **`0.0%`**.
   - `D3` (`s=16, dt=2.0`): `rk4_frozen` explodes **`100%`** (`maxH = 9.66e10` on `ns2d_jets`, `9.46e13` on `ks1d`), while `cayley_frozen` maintains **`0.0%` blowup** (`maxH = 977` / `10,484`).
   - `D5`: Woodbury `r=8` lowers standard-budget `batch=1` p50 latency to `63.84 ms` on `ns2d_jets` (fast `31.73 ms`) and `75.86 ms` on `ks1d` (fast `37.56 ms`).

### C. 1D Route B v2 (`ks1d` & Partial `burgers1d`)
- On **`ks1d`**, `ph_wm_cayley` v2 achieves **`90.458% +/- 0.935%`** ID (`91.767%` agg), **`98.043%`** ZS-Energy Agg, **`85.287% +/- 0.665%`** Drop50 (`+32.64 pp` over `ph_wm_no_history`'s `52.645%`), **`84.363%`** OOD (`+36.54 pp` over `no_history`'s `47.828%`), and shuffled-history drop (`~90.5% -> ~76.5%`), with filter `post (0.190–0.211) < prior (0.202–0.217) << shuf (0.80–0.88)`.
- On **`pdebench_matched_sparse_8`**, `ph_wm_cayley` improved over Wave-4 (`1.003 -> 0.823`, seed 44 hit `0.698`), though still trailing `ph_wm_no_history` (`0.769`) slightly on 3-seed average.

---

## 2. Three Root Causes Diagnosed for Wave-6 Closing Fixes

1. **Epoch-1 `z^4` Readout Head Explosion (`readout_head` receives `[z, z^2]` without bounded activation/SmoothL1)**:
   - On `burgers1d` `ph_wm_cayley` seed 43, epoch-1 `ro=21.24` (and seed 44 `ro=115.03`), trapping seed 43 in a high-val-loss (`0.8419` vs `0.3943` on s42) bad readout local minimum (`id=-30.61%`, pulling 3-seed mean down from `~51.8%` to `24.36%`). On `ns2d_jets`, epoch-1 `readout=16,187.88`!
2. **Gradient Leakage from Noisy Sparse Filtering into Clean Latent Physics**:
   - Passing gradients through `filter_sparse_sequence` into `self.dynamics` and `obs_loss` into `self.priv_encoder` under heavy sensor dropout (`0–60%`) and ControlGym `noise_std=0.5` corrupted the learned dynamics & canonical coordinates:
     - Burgers1D open-loop rollout error degraded from `0.104` (`ph_wm_no_history`) to `0.174` (`ph_wm_cayley`), and PDEBench open-loop degraded `0.568 -> 0.993` (`0.769 -> 0.645` normalized).
     - On ControlGym `allen_cahn` (`noise_std=0.5`), `ph_wm_cayley` (`6.378%`) lagged `ph_wm_no_history` (`10.470%`) and `best_ep` stopped early (`30–45`).
3. **400-Trajectory Overfitting in 8D `ns2d_jets`**:
   - Only `380` training trajectories with `8` localized actuators (`action_dim=8`) caused `act_jepa` to peak at `ep=5–10` and `ph_wm_cayley` to suffer a `4.8×` train/val gap (`0.51` train vs `2.44` val). Wave-6 scales `data/generated_v6/ns2d_jets_dataset.pt` to **`1000` trajectories** (`val=64`, `test=64`) and pairs it with **Route B v3** (gradient-isolated filter/obs heads, Huber-clamped innovation, conservative gain init `b=-1.0`, and bounded `z^2.clamp(max=25)` + `softplus` + `smooth_l1_loss` readout).
