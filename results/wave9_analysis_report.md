# PDE-WM Wave-9 Comprehensive Experimental & Statistical Report (E1–E14)

> Auto-generated exclusively from verified JSON artifacts on disk via `scripts/build_wave9_report.py`.
> Paired trajectory bootstrap uses **B = 20,000** resamples (`seed = 202709`).

## 1. E1 & E3: Linear POD-DMDc Anchor vs Trained Route-B Neural Residual

| Env | Method | Seeds | ID | D50 | Blackout | OOD | Drift | ZSG_phys | ID Worst10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ns2d_turb_switch | DMDc_KF_LQR | classic | 2.35 | 2.49 | 1.94 | 1.18 | 2.01 | 1.19 | -16.70 |
| ns2d_turb_switch | res_ph_cayley | 3 | 3.24 ± 0.06 | 3.09 ± 0.07 | 2.98 ± 0.05 | 2.43 ± 0.05 | 2.39 ± 0.06 | 0.92 ± 0.52 | -14.12 ± 0.44 |
| ns2d_turb_switch | res_ph_cayley_do | 3 | 1.11 ± 0.56 | 2.46 ± 0.25 | 0.55 ± 0.51 | 0.66 ± 0.32 | -0.93 ± 0.46 | -2.61 ± 0.33 | -23.73 ± 2.13 |
| ns2d_turb_switch | res_ph_cayley@ep0 | 1 | 2.68 ± 0.00 | 2.59 ± 0.00 | 2.48 ± 0.00 | 1.79 ± 0.00 | 1.63 ± 0.00 | 1.58 ± 0.00 | -15.09 ± 0.00 |
| ns2d_turb_switch | res_linear_exact | 1 | 2.53 ± 0.00 | 2.51 ± 0.00 | 2.37 ± 0.00 | 1.66 ± 0.00 | 1.66 ± 0.00 | 1.60 ± 0.00 | -15.48 ± 0.00 |
| ns2d_turb_switch | res_zero_exp_sat | 1 | 2.54 ± 0.00 | 2.51 ± 0.00 | 2.37 ± 0.00 | 1.66 ± 0.00 | 1.67 ± 0.00 | 1.61 ± 0.00 | -15.48 ± 0.00 |
| ns2d_turb_switch | res_zero_imp_nosat | 1 | 2.53 ± 0.00 | 2.51 ± 0.00 | 2.37 ± 0.00 | 1.66 ± 0.00 | 1.67 ± 0.00 | 1.60 ± 0.00 | -15.48 ± 0.00 |
| ns2d_turb_switch | res_free_exp_sat | 3 | 2.28 ± 0.51 | 2.41 ± 0.39 | 2.19 ± 0.30 | 1.09 ± 0.29 | 1.63 ± 0.12 | 1.39 ± 0.65 | -15.20 ± 2.39 |
| ns2d_turb_switch | res_free_lowrank | 3 | 2.27 ± 0.51 | 2.42 ± 0.39 | 2.19 ± 0.30 | 1.09 ± 0.27 | 1.62 ± 0.12 | 1.39 ± 0.66 | -15.21 ± 2.36 |
| ns2d_turb_switch | res_ph_exp_nosat | 3 | 3.25 ± 0.07 | 3.08 ± 0.07 | 2.98 ± 0.05 | 2.43 ± 0.06 | 2.38 ± 0.06 | 0.92 ± 0.53 | -14.13 ± 0.45 |
| ns2d_turb_switch | res_ph_no_history | 3 | -90.06 ± 1.37 | -38.78 ± 0.86 | -42.97 ± 0.95 | -95.98 ± 1.10 | -84.68 ± 0.91 | -54.52 ± 1.07 | -173.19 ± 4.37 |
| ns2d_turb_switch | res_gru_rssm | 3 | -3.60 ± 0.64 | -2.42 ± 0.45 | -2.81 ± 0.54 | -4.58 ± 0.71 | -4.93 ± 0.22 | 0.05 ± 0.74 | -26.87 ± 2.21 |
| ns2d_jets_switch | DMDc_KF_LQR | classic | 20.97 | 20.12 | 18.11 | 18.45 | 20.29 | 17.06 | 7.66 |
| ns2d_jets_switch | res_ph_cayley | 3 | 21.05 ± 0.06 | 19.99 ± 0.05 | 17.82 ± 0.08 | 18.29 ± 0.18 | 20.00 ± 0.19 | 17.83 ± 0.34 | 9.69 ± 0.14 |
| ns2d_jets_switch | res_ph_cayley_do | 3 | 20.97 ± 0.20 | 20.59 ± 0.10 | 16.89 ± 0.69 | 17.96 ± 0.34 | 19.72 ± 0.16 | 17.13 ± 0.17 | 7.40 ± 0.80 |
| ns2d_jets_switch | res_ph_cayley@ep0 | 1 | 20.84 ± 0.00 | 19.77 ± 0.00 | 17.53 ± 0.00 | 18.35 ± 0.00 | 20.09 ± 0.00 | 17.13 ± 0.00 | 9.73 ± 0.00 |
| ns2d_jets_switch | res_linear_exact | 1 | 20.84 ± 0.00 | 19.77 ± 0.00 | 17.52 ± 0.00 | 18.34 ± 0.00 | 20.08 ± 0.00 | 17.14 ± 0.00 | 9.70 ± 0.00 |
| ns2d_jets_switch | res_zero_exp_sat | 1 | 20.84 ± 0.00 | 19.77 ± 0.00 | 17.52 ± 0.00 | 18.34 ± 0.00 | 20.09 ± 0.00 | 17.14 ± 0.00 | 9.71 ± 0.00 |
| ns2d_jets_switch | res_zero_imp_nosat | 1 | 20.84 ± 0.00 | 19.77 ± 0.00 | 17.52 ± 0.00 | 18.34 ± 0.00 | 20.08 ± 0.00 | 17.14 ± 0.00 | 9.71 ± 0.00 |
| ns2d_jets_switch | res_free_exp_sat | 3 | 20.46 ± 0.45 | 19.41 ± 0.38 | 17.22 ± 0.34 | 17.95 ± 0.52 | 19.54 ± 0.40 | 17.54 ± 0.45 | 8.28 ± 0.83 |
| ns2d_jets_switch | res_free_lowrank | 3 | 20.44 ± 0.45 | 19.39 ± 0.38 | 17.20 ± 0.35 | 17.93 ± 0.52 | 19.52 ± 0.42 | 17.51 ± 0.44 | 8.20 ± 0.83 |
| ns2d_jets_switch | res_ph_exp_nosat | 3 | 21.05 ± 0.06 | 19.98 ± 0.05 | 17.82 ± 0.08 | 18.30 ± 0.18 | 20.00 ± 0.19 | 17.83 ± 0.34 | 9.70 ± 0.12 |
| ns2d_jets_switch | res_ph_no_history | 3 | -125.40 ± 2.09 | -63.33 ± 0.40 | -40.15 ± 0.43 | -122.25 ± 2.48 | -106.65 ± 2.09 | -122.49 ± 6.90 | -253.83 ± 9.19 |
| ns2d_jets_switch | res_gru_rssm | 3 | 20.13 ± 0.71 | 19.07 ± 0.66 | 16.75 ± 0.73 | 17.65 ± 0.66 | 19.48 ± 0.70 | 17.29 ± 0.19 | 8.79 ± 0.91 |
| ks1d_burnin | DMDc_KF_LQR | classic | 69.91 | 67.16 | 61.87 | 47.34 | N/A | 74.85 | 61.96 |
| ks1d_burnin | res_ph_cayley | 3 | 75.59 ± 0.05 | 73.56 ± 0.14 | 69.71 ± 0.16 | 46.79 ± 0.41 | N/A | 78.94 ± 0.51 | 66.04 ± 0.68 |
| ks1d_burnin | res_ph_cayley_do | 3 | 76.10 ± 0.14 | 75.39 ± 0.22 | 71.33 ± 0.41 | 49.37 ± 2.21 | N/A | 79.90 ± 0.13 | 72.01 ± 0.43 |
| ks1d_burnin | res_ph_cayley@ep0 | 1 | 72.40 ± 0.00 | 69.51 ± 0.00 | 64.83 ± 0.00 | 37.26 ± 0.00 | N/A | 77.13 ± 0.00 | 62.17 ± 0.00 |
| ks1d_burnin | res_linear_exact | 1 | 72.41 ± 0.00 | 69.61 ± 0.00 | 64.92 ± 0.00 | 35.05 ± 0.00 | N/A | 77.32 ± 0.00 | 62.15 ± 0.00 |
| ks1d_burnin | res_zero_exp_sat | 1 | 72.39 ± 0.00 | 69.51 ± 0.00 | 64.83 ± 0.00 | 37.27 ± 0.00 | N/A | 77.12 ± 0.00 | 62.16 ± 0.00 |
| ks1d_burnin | res_zero_imp_nosat | 1 | 72.41 ± 0.00 | 69.61 ± 0.00 | 64.92 ± 0.00 | 35.05 ± 0.00 | N/A | 77.32 ± 0.00 | 62.15 ± 0.00 |
| ks1d_burnin | res_free_exp_sat | 3 | 75.47 ± 0.55 | 73.77 ± 0.74 | 70.21 ± 0.78 | 47.71 ± 5.85 | N/A | 79.11 ± 0.23 | 67.38 ± 0.99 |
| ks1d_burnin | res_free_lowrank | 3 | 75.35 ± 0.10 | 74.08 ± 0.26 | 71.23 ± 0.42 | 51.88 ± 5.59 | N/A | 78.92 ± 0.08 | 66.72 ± 1.18 |
| ks1d_burnin | res_ph_exp_nosat | 3 | 75.46 ± 0.33 | 73.54 ± 0.46 | 69.69 ± 0.39 | 45.44 ± 2.17 | N/A | 78.68 ± 0.68 | 65.73 ± 1.33 |
| ks1d_burnin | res_ph_no_history | 3 | 50.55 ± 0.76 | 62.86 ± 0.34 | 44.89 ± 2.39 | -2.08 ± 6.35 | N/A | -67.64 ± 9.58 | 20.82 ± 2.50 |
| ks1d_burnin | res_gru_rssm | 3 | 76.13 ± 0.54 | 76.12 ± 0.60 | 74.31 ± 1.35 | 60.78 ± 2.48 | N/A | 79.06 ± 0.10 | 72.16 ± 1.16 |

### 1.1 Paired Trajectory Bootstrap (B = 20,000, seed = 202709)

| Env | Cond | Comparison | N_pairs | Mean Δ% | 95% CI | Win Rate |
| --- | --- | --- | --- | --- | --- | --- |
| ns2d_turb_switch | ID | res_ph_cayley - res_linear_exact | 192 | 0.71 | [0.47, 0.95] | 67.7% |
| ns2d_turb_switch | Blackout | res_ph_cayley - res_linear_exact | 192 | 0.61 | [0.42, 0.79] | 69.3% |
| ns2d_turb_switch | OOD | res_ph_cayley - res_linear_exact | 192 | 0.77 | [0.50, 1.06] | 57.3% |
| ns2d_turb_switch | Drift | res_ph_cayley - res_linear_exact | 192 | 0.72 | [0.50, 0.95] | 67.7% |
| ns2d_turb_switch | ID | res_ph_cayley - DMDc_KF_LQR | 192 | 0.90 | [0.44, 1.36] | 64.1% |
| ns2d_turb_switch | Blackout | res_ph_cayley - DMDc_KF_LQR | 192 | 1.03 | [0.62, 1.45] | 67.2% |
| ns2d_turb_switch | OOD | res_ph_cayley - DMDc_KF_LQR | 192 | 1.25 | [0.67, 1.84] | 52.1% |
| ns2d_turb_switch | Drift | res_ph_cayley - DMDc_KF_LQR | 192 | 0.38 | [-0.05, 0.80] | 59.9% |
| ns2d_turb_switch | ID | res_ph_cayley - res_free_exp_sat | 192 | 0.97 | [0.64, 1.30] | 68.2% |
| ns2d_turb_switch | Blackout | res_ph_cayley - res_free_exp_sat | 192 | 0.78 | [0.50, 1.06] | 66.1% |
| ns2d_turb_switch | OOD | res_ph_cayley - res_free_exp_sat | 192 | 1.34 | [0.91, 1.79] | 68.2% |
| ns2d_turb_switch | Drift | res_ph_cayley - res_free_exp_sat | 192 | 0.75 | [0.40, 1.10] | 63.0% |
| ns2d_turb_switch | ID | res_ph_cayley - res_free_lowrank | 192 | 0.98 | [0.64, 1.31] | 67.7% |
| ns2d_turb_switch | Blackout | res_ph_cayley - res_free_lowrank | 192 | 0.79 | [0.51, 1.07] | 66.1% |
| ns2d_turb_switch | OOD | res_ph_cayley - res_free_lowrank | 192 | 1.34 | [0.91, 1.79] | 68.2% |
| ns2d_turb_switch | Drift | res_ph_cayley - res_free_lowrank | 192 | 0.77 | [0.41, 1.11] | 64.1% |
| ns2d_turb_switch | ID | res_ph_cayley - res_ph_exp_nosat | 192 | -0.00 | [-0.01, 0.01] | 52.6% |
| ns2d_turb_switch | Blackout | res_ph_cayley - res_ph_exp_nosat | 192 | -0.00 | [-0.01, 0.01] | 47.9% |
| ns2d_turb_switch | OOD | res_ph_cayley - res_ph_exp_nosat | 192 | -0.00 | [-0.01, 0.01] | 50.0% |
| ns2d_turb_switch | Drift | res_ph_cayley - res_ph_exp_nosat | 192 | 0.01 | [-0.00, 0.02] | 54.2% |
| ns2d_turb_switch | ID | res_ph_cayley - res_gru_rssm | 192 | 6.84 | [5.78, 7.95] | 85.9% |
| ns2d_turb_switch | Blackout | res_ph_cayley - res_gru_rssm | 192 | 5.79 | [4.74, 6.87] | 80.2% |
| ns2d_turb_switch | OOD | res_ph_cayley - res_gru_rssm | 192 | 7.01 | [5.81, 8.28] | 81.8% |
| ns2d_turb_switch | Drift | res_ph_cayley - res_gru_rssm | 192 | 7.32 | [6.26, 8.43] | 85.9% |
| ns2d_turb_switch | ID | res_ph_cayley - res_ph_no_history | 192 | 93.30 | [87.59, 99.25] | 100.0% |
| ns2d_turb_switch | Blackout | res_ph_cayley - res_ph_no_history | 192 | 45.95 | [41.60, 50.42] | 100.0% |
| ns2d_turb_switch | OOD | res_ph_cayley - res_ph_no_history | 192 | 98.41 | [92.42, 104.75] | 100.0% |
| ns2d_turb_switch | Drift | res_ph_cayley - res_ph_no_history | 192 | 87.07 | [81.94, 92.30] | 100.0% |
| ns2d_jets_switch | ID | res_ph_cayley - res_linear_exact | 192 | 0.21 | [0.08, 0.34] | 55.2% |
| ns2d_jets_switch | Blackout | res_ph_cayley - res_linear_exact | 192 | 0.30 | [0.16, 0.45] | 60.9% |
| ns2d_jets_switch | OOD | res_ph_cayley - res_linear_exact | 192 | -0.05 | [-0.19, 0.10] | 46.9% |
| ns2d_jets_switch | Drift | res_ph_cayley - res_linear_exact | 192 | -0.08 | [-0.22, 0.05] | 46.9% |
| ns2d_jets_switch | ID | res_ph_cayley - DMDc_KF_LQR | 192 | 0.08 | [-0.16, 0.34] | 51.6% |
| ns2d_jets_switch | Blackout | res_ph_cayley - DMDc_KF_LQR | 192 | -0.29 | [-0.81, 0.24] | 47.4% |
| ns2d_jets_switch | OOD | res_ph_cayley - DMDc_KF_LQR | 192 | -0.16 | [-0.39, 0.08] | 44.3% |
| ns2d_jets_switch | Drift | res_ph_cayley - DMDc_KF_LQR | 192 | -0.29 | [-0.53, -0.04] | 40.6% |
| ns2d_jets_switch | ID | res_ph_cayley - res_free_exp_sat | 192 | 0.59 | [0.42, 0.77] | 70.3% |
| ns2d_jets_switch | Blackout | res_ph_cayley - res_free_exp_sat | 192 | 0.60 | [0.42, 0.79] | 69.3% |
| ns2d_jets_switch | OOD | res_ph_cayley - res_free_exp_sat | 192 | 0.34 | [0.14, 0.55] | 58.3% |
| ns2d_jets_switch | Drift | res_ph_cayley - res_free_exp_sat | 192 | 0.46 | [0.28, 0.65] | 65.1% |
| ns2d_jets_switch | ID | res_ph_cayley - res_free_lowrank | 192 | 0.61 | [0.44, 0.79] | 72.4% |
| ns2d_jets_switch | Blackout | res_ph_cayley - res_free_lowrank | 192 | 0.62 | [0.44, 0.81] | 70.8% |
| ns2d_jets_switch | OOD | res_ph_cayley - res_free_lowrank | 192 | 0.36 | [0.15, 0.58] | 57.3% |
| ns2d_jets_switch | Drift | res_ph_cayley - res_free_lowrank | 192 | 0.48 | [0.29, 0.67] | 64.1% |
| ns2d_jets_switch | ID | res_ph_cayley - res_ph_exp_nosat | 192 | 0.00 | [-0.00, 0.01] | 54.2% |
| ns2d_jets_switch | Blackout | res_ph_cayley - res_ph_exp_nosat | 192 | 0.00 | [-0.00, 0.01] | 47.4% |
| ns2d_jets_switch | OOD | res_ph_cayley - res_ph_exp_nosat | 192 | -0.00 | [-0.01, 0.00] | 47.9% |
| ns2d_jets_switch | Drift | res_ph_cayley - res_ph_exp_nosat | 192 | -0.00 | [-0.00, 0.00] | 51.6% |
| ns2d_jets_switch | ID | res_ph_cayley - res_gru_rssm | 192 | 0.92 | [0.72, 1.13] | 72.9% |
| ns2d_jets_switch | Blackout | res_ph_cayley - res_gru_rssm | 192 | 1.07 | [0.80, 1.35] | 72.4% |
| ns2d_jets_switch | OOD | res_ph_cayley - res_gru_rssm | 192 | 0.65 | [0.43, 0.87] | 66.7% |
| ns2d_jets_switch | Drift | res_ph_cayley - res_gru_rssm | 192 | 0.52 | [0.31, 0.74] | 60.9% |
| ns2d_jets_switch | ID | res_ph_cayley - res_ph_no_history | 192 | 146.45 | [136.06, 157.10] | 100.0% |
| ns2d_jets_switch | Blackout | res_ph_cayley - res_ph_no_history | 192 | 57.97 | [52.59, 63.62] | 100.0% |
| ns2d_jets_switch | OOD | res_ph_cayley - res_ph_no_history | 192 | 140.55 | [128.30, 153.33] | 100.0% |
| ns2d_jets_switch | Drift | res_ph_cayley - res_ph_no_history | 192 | 126.65 | [117.20, 136.35] | 100.0% |
| ks1d_burnin | ID | res_ph_cayley - res_linear_exact | 192 | 3.18 | [2.71, 3.66] | 85.4% |
| ks1d_burnin | Blackout | res_ph_cayley - res_linear_exact | 192 | 4.79 | [4.39, 5.19] | 98.4% |
| ks1d_burnin | OOD | res_ph_cayley - res_linear_exact | 192 | 11.74 | [6.81, 17.21] | 71.9% |
| ks1d_burnin | ID | res_ph_cayley - DMDc_KF_LQR | 192 | 5.68 | [5.09, 6.26] | 95.8% |
| ks1d_burnin | Blackout | res_ph_cayley - DMDc_KF_LQR | 192 | 7.84 | [7.31, 8.37] | 99.0% |
| ks1d_burnin | OOD | res_ph_cayley - DMDc_KF_LQR | 192 | -0.55 | [-5.54, 3.71] | 54.7% |
| ks1d_burnin | ID | res_ph_cayley - res_free_exp_sat | 192 | 0.12 | [-0.10, 0.33] | 52.1% |
| ks1d_burnin | Blackout | res_ph_cayley - res_free_exp_sat | 192 | -0.50 | [-0.76, -0.25] | 35.4% |
| ks1d_burnin | OOD | res_ph_cayley - res_free_exp_sat | 192 | -0.92 | [-6.02, 3.89] | 62.5% |
| ks1d_burnin | ID | res_ph_cayley - res_free_lowrank | 192 | 0.24 | [0.05, 0.42] | 59.4% |
| ks1d_burnin | Blackout | res_ph_cayley - res_free_lowrank | 192 | -1.52 | [-1.74, -1.29] | 12.0% |
| ks1d_burnin | OOD | res_ph_cayley - res_free_lowrank | 192 | -5.09 | [-11.66, 0.66] | 55.7% |
| ks1d_burnin | ID | res_ph_cayley - res_ph_exp_nosat | 192 | 0.13 | [0.02, 0.24] | 57.3% |
| ks1d_burnin | Blackout | res_ph_cayley - res_ph_exp_nosat | 192 | 0.02 | [-0.11, 0.15] | 46.4% |
| ks1d_burnin | OOD | res_ph_cayley - res_ph_exp_nosat | 192 | 1.35 | [-1.83, 4.22] | 68.8% |
| ks1d_burnin | ID | res_ph_cayley - res_gru_rssm | 192 | -0.54 | [-1.11, 0.01] | 51.0% |
| ks1d_burnin | Blackout | res_ph_cayley - res_gru_rssm | 192 | -4.60 | [-5.29, -3.89] | 15.1% |
| ks1d_burnin | OOD | res_ph_cayley - res_gru_rssm | 192 | -13.99 | [-22.32, -6.96] | 42.7% |
| ks1d_burnin | ID | res_ph_cayley - res_ph_no_history | 192 | 25.04 | [22.98, 27.16] | 98.4% |
| ks1d_burnin | Blackout | res_ph_cayley - res_ph_no_history | 192 | 24.82 | [23.22, 26.44] | 100.0% |
| ks1d_burnin | OOD | res_ph_cayley - res_ph_no_history | 192 | 48.87 | [43.26, 54.26] | 97.9% |

## 2. E2: Orthogonal 2x2x2 Factorial (`structure` x `S+ placement` x `S+ saturation`)

| Env | Method | Struct | Place | Sat | ID% | Blk% | OOD% | Drift% | ID Fail | L100 BU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ns2d_turb_switch | res_ph_cayley | ph | explicit | sat | 3.24 ± 0.06 | 2.98 ± 0.05 | 2.43 ± 0.05 | 2.39 ± 0.06 | 0.000 | 0.000 |
| ns2d_turb_switch | res_ph_exp_nosat | ph | explicit | nosat | 3.25 ± 0.07 | 2.98 ± 0.05 | 2.43 ± 0.06 | 2.38 ± 0.06 | 0.000 | 0.000 |
| ns2d_turb_switch | res_ph_imp_sat | ph | implicit | sat | 3.25 ± 0.06 | 2.98 ± 0.05 | 2.43 ± 0.05 | 2.39 ± 0.07 | 0.000 | 0.000 |
| ns2d_turb_switch | res_ph_imp_nosat | ph | implicit | nosat | 3.25 ± 0.06 | 2.98 ± 0.05 | 2.43 ± 0.05 | 2.38 ± 0.06 | 0.000 | 0.000 |
| ns2d_turb_switch | res_free_exp_sat | free | explicit | sat | 2.28 ± 0.51 | 2.19 ± 0.30 | 1.09 ± 0.29 | 1.63 ± 0.12 | 0.000 | 0.417 |
| ns2d_turb_switch | res_free_exp_nosat | free | explicit | nosat | 2.28 ± 0.50 | 2.20 ± 0.31 | 1.09 ± 0.28 | 1.63 ± 0.12 | 0.000 | 0.458 |
| ns2d_turb_switch | res_free_imp_sat | free | implicit | sat | 2.28 ± 0.50 | 2.20 ± 0.30 | 1.09 ± 0.27 | 1.63 ± 0.11 | 0.000 | 0.542 |
| ns2d_turb_switch | res_free_lowrank | free | implicit | nosat | 2.27 ± 0.51 | 2.19 ± 0.30 | 1.09 ± 0.27 | 1.62 ± 0.12 | 0.000 | 0.500 |
| ns2d_jets_switch | res_ph_cayley | ph | explicit | sat | 21.05 ± 0.06 | 17.82 ± 0.08 | 18.29 ± 0.18 | 20.00 ± 0.19 | 0.000 | 0.000 |
| ns2d_jets_switch | res_ph_exp_nosat | ph | explicit | nosat | 21.05 ± 0.06 | 17.82 ± 0.08 | 18.30 ± 0.18 | 20.00 ± 0.19 | 0.000 | 0.000 |
| ns2d_jets_switch | res_ph_imp_sat | ph | implicit | sat | 21.03 ± 0.07 | 17.82 ± 0.08 | 18.29 ± 0.17 | 19.99 ± 0.20 | 0.000 | 0.000 |
| ns2d_jets_switch | res_ph_imp_nosat | ph | implicit | nosat | 21.04 ± 0.07 | 17.81 ± 0.08 | 18.29 ± 0.17 | 19.99 ± 0.20 | 0.000 | 0.000 |
| ns2d_jets_switch | res_free_exp_sat | free | explicit | sat | 20.46 ± 0.45 | 17.22 ± 0.34 | 17.95 ± 0.52 | 19.54 ± 0.40 | 0.000 | 0.500 |
| ns2d_jets_switch | res_free_exp_nosat | free | explicit | nosat | 20.46 ± 0.44 | 17.21 ± 0.34 | 17.95 ± 0.53 | 19.54 ± 0.40 | 0.000 | 0.500 |
| ns2d_jets_switch | res_free_imp_sat | free | implicit | sat | 20.44 ± 0.44 | 17.20 ± 0.34 | 17.93 ± 0.52 | 19.52 ± 0.42 | 0.000 | 0.500 |
| ns2d_jets_switch | res_free_lowrank | free | implicit | nosat | 20.44 ± 0.45 | 17.20 ± 0.35 | 17.93 ± 0.52 | 19.52 ± 0.42 | 0.000 | 0.500 |
| ks1d_burnin | res_ph_cayley | ph | explicit | sat | 75.59 ± 0.05 | 69.71 ± 0.16 | 46.79 ± 0.41 | N/A | 0.000 | 0.000 |
| ks1d_burnin | res_ph_exp_nosat | ph | explicit | nosat | 75.46 ± 0.33 | 69.69 ± 0.39 | 45.44 ± 2.17 | N/A | 0.000 | 0.000 |
| ks1d_burnin | res_ph_imp_sat | ph | implicit | sat | 73.49 ± 0.52 | 67.18 ± 0.75 | 41.67 ± 2.96 | N/A | 0.000 | 0.000 |
| ks1d_burnin | res_ph_imp_nosat | ph | implicit | nosat | 75.06 ± 0.42 | 70.58 ± 0.82 | 59.42 ± 1.71 | N/A | 0.000 | 0.000 |
| ks1d_burnin | res_free_exp_sat | free | explicit | sat | 75.47 ± 0.55 | 70.21 ± 0.78 | 47.71 ± 5.85 | N/A | 0.000 | 0.000 |
| ks1d_burnin | res_free_exp_nosat | free | explicit | nosat | 75.94 ± 0.53 | 70.91 ± 0.64 | 46.04 ± 6.55 | N/A | 0.000 | 0.083 |
| ks1d_burnin | res_free_imp_sat | free | implicit | sat | 72.67 ± 0.57 | 66.92 ± 0.49 | 44.44 ± 3.67 | N/A | 0.000 | 0.000 |
| ks1d_burnin | res_free_lowrank | free | implicit | nosat | 75.35 ± 0.10 | 71.23 ± 0.42 | 51.88 ± 5.59 | N/A | 0.000 | 0.000 |

### 2.1 Marginal Factor Contrasts (Pooled Across Available Conditions)

| Factor Contrast | Level A Mean% | Level B Mean% | Main Effect Δ% |
| --- | --- | --- | --- |
| Structure (ph - free) | 25.52 | 24.96 | 0.56 |
| S+ Placement (explicit - implicit) | 25.23 | 25.24 | -0.02 |
| S+ Saturation (sat - nosat) | 24.84 | 25.64 | -0.80 |

## 3. E4: Long Closed-Loop Stability (H = 100, 500) & Formal Theorem 1

### Theorem 1 (Discrete-Time Cayley Power Balance & Bounded-Energy Stability with Saturated Unstable Anchor)

Consider the POD-anchored Cayley Route-B transition $z_{k+1} = z_k + h \big( M_{\text{eff}}(z_{\text{mid}}) z_{\text{mid}} + b_k \big)$ with quadratic Hamiltonian $H(z) = \frac{1}{2}\|z\|_2^2$, where $z_{\text{mid}} = \frac{1}{2}(z_k + z_{k+1})$, $M_{\text{eff}}(z) = (J_{\text{base}} - R_{\text{base}}) + J_\theta(z) - R_\theta(z)$, $J_\theta^\top = -J_\theta$, $R_{\text{eff}}(z) = R_{\text{base}} + R_\theta(z) \succeq \alpha I$ ($\alpha > 0$), and exogenous + saturated unstable anchor supply $b_k = G a_k + f + s_\alpha(z_a) S_+ z_a + m_{\text{env}} \tanh(w_k)$ where $s_\alpha(z) = (1 + (\|z\|/r_{\max})^4)^{-1/4}$.

1. **Exact Discrete Power Balance:** Taking the inner product of $z_{k+1}-z_k$ with $z_{\text{mid}}$ annihilates all skew-symmetric terms ($\langle z_{\text{mid}}, (J_{\text{base}}+J_\theta) z_{\text{mid}} \rangle = 0$), yielding identically at every step $k$:
$$H(z_{k+1}) - H(z_k) = h\big(-\langle z_{\text{mid}}, R_{\text{eff}}(z_a) z_{\text{mid}} \rangle + \langle z_{\text{mid}}, b_k \rangle\big).$$
2. **Exact Finite-Horizon Energy Bound:** Since $R_{\text{eff}} \succeq \alpha I$, completing the square gives $-\alpha \|z_{\text{mid}}\|^2 + \langle z_{\text{mid}}, b_k \rangle \le \frac{1}{4\alpha} \|b_k\|^2$, hence summing over $k=0,\dots,T-1$ yields:
$$H(z_T) \le H(z_0) + \frac{h}{4\alpha}\sum_{k=0}^{T-1}\|b_k\|_2^2.$$
3. **Uniform State-Boundedness Corollary:** Because $\|s_\alpha(z_a) S_+ z_a\|_2 = \|z_a\|_2 (1+(\|z_a\|/r_{\max})^4)^{-1/4} \|S_+ z_a/\|z_a\|\|_2 \le \|S_+\|_2 r_{\max}$ uniformly for all $z_a \in \mathbb{R}^d$, under bounded controls ($\|a_k\|\le a_{\max}$), $\|b_k\|_2 \le \|G\|_2 a_{\max} + \|f\|_2 + \|S_+\|_2 r_{\max} + \sqrt{d}\, m_{\text{env}} =: B_{\max}$ holds **globally independent of latent state growth**, preventing finite-time escape cleanly.

| Env | Sched | H | Method | Seeds | Gain% | Worst10% | PhysBU | LatBU | Thm1 PwrRes | Thm1 Ratio≤1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | stationary | 100 | DMDc_KF_LQR | 3 | 69.53 ± 0.00 | 56.92 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ks1d_burnin | stationary | 100 | res_free_exp_nosat | 3 | N/A | -28.71 ± 39.91 | 0.375 | 0.693 | 3.40e+25 | +inf |
| ks1d_burnin | stationary | 100 | res_free_exp_sat | 3 | 21.55 ± 7.46 | 1.88 ± 11.50 | 0.000 | 0.010 | 5.42e+16 | 1.17e+12 |
| ks1d_burnin | stationary | 100 | res_free_lowrank | 3 | 21.32 ± 1.77 | -10.84 ± 16.21 | 0.109 | 0.333 | 8.40e+27 | +inf |
| ks1d_burnin | stationary | 100 | res_gru_rssm | 3 | 76.64 ± 5.52 | 69.82 ± 7.41 | 0.000 | 0.000 | N/A | N/A |
| ks1d_burnin | stationary | 100 | res_linear_exact | 3 | 20.51 ± 0.00 | 4.81 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ks1d_burnin | stationary | 100 | res_ph_cayley | 3 | 10.04 ± 14.85 | -17.62 ± 15.61 | 0.000 | 0.000 | 0.000003 | 0.00066 |
| ks1d_burnin | stationary | 100 | res_ph_exp_nosat | 3 | 12.67 ± 28.65 | -27.13 ± 28.96 | 0.000 | 0.260 | 0.041576 | 0.00066 |
| ks1d_burnin | stationary | 500 | DMDc_KF_LQR | 3 | 65.99 ± 0.00 | 38.53 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ks1d_burnin | stationary | 500 | res_free_exp_nosat | 3 | N/A | -62.61 ± 0.00 | 0.906 | 0.906 | 1.99e+25 | +inf |
| ks1d_burnin | stationary | 500 | res_free_exp_sat | 3 | -33.04 ± 0.00 | -70.82 ± 1.87 | 0.365 | 0.375 | 1.48e+27 | +inf |
| ks1d_burnin | stationary | 500 | res_free_lowrank | 3 | N/A | -144.33 ± 0.00 | 0.771 | 0.802 | 2.10e+26 | +inf |
| ks1d_burnin | stationary | 500 | res_gru_rssm | 3 | 73.10 ± 12.99 | 68.83 ± 16.69 | 0.000 | 0.000 | N/A | N/A |
| ks1d_burnin | stationary | 500 | res_linear_exact | 3 | -14.85 ± 0.00 | -18.37 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ks1d_burnin | stationary | 500 | res_ph_cayley | 3 | -47.34 ± 10.32 | -77.71 ± 9.06 | 0.000 | 0.000 | 0.000004 | 0.00065 |
| ks1d_burnin | stationary | 500 | res_ph_exp_nosat | 3 | -220.43 ± 174.54 | -745.17 ± 428.30 | 0.000 | 0.844 | 0.091424 | 0.00065 |
| ns2d_jets_switch | drift | 100 | DMDc_KF_LQR | 3 | 37.81 ± 0.28 | 8.14 ± 0.40 | 0.000 | 0.000 | N/A | N/A |
| ns2d_jets_switch | drift | 100 | res_free_exp_nosat | 3 | 32.30 ± 6.93 | -16.46 ± 19.60 | 0.000 | 0.000 | 1.60e+27 | +inf |
| ns2d_jets_switch | drift | 100 | res_free_exp_sat | 3 | 32.36 ± 6.91 | -16.14 ± 19.41 | 0.000 | 0.000 | 5.91e+27 | +inf |
| ns2d_jets_switch | drift | 100 | res_free_lowrank | 3 | 32.00 ± 7.33 | -18.78 ± 22.62 | 0.000 | 0.000 | 8.17e+26 | +inf |
| ns2d_jets_switch | drift | 100 | res_gru_rssm | 3 | 38.53 ± 0.41 | 1.66 ± 2.49 | 0.000 | 0.000 | N/A | N/A |
| ns2d_jets_switch | drift | 100 | res_linear_exact | 3 | 38.89 ± 0.00 | 0.79 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ns2d_jets_switch | drift | 100 | res_ph_cayley | 3 | 25.96 ± 7.65 | -30.66 ± 25.22 | 0.000 | 0.000 | 0.000002 | 0.29042 |
| ns2d_jets_switch | drift | 100 | res_ph_exp_nosat | 3 | 26.03 ± 7.57 | -29.75 ± 24.31 | 0.000 | 0.000 | 0.000002 | 0.29046 |
| ns2d_jets_switch | drift | 500 | DMDc_KF_LQR | 3 | N/A | -73.86 ± 31.05 | 0.219 | 0.219 | N/A | N/A |
| ns2d_jets_switch | drift | 500 | res_free_exp_nosat | 3 | N/A | 3.92 ± 10.12 | 0.760 | 0.760 | 1.34e+28 | +inf |
| ns2d_jets_switch | drift | 500 | res_free_exp_sat | 3 | N/A | 14.71 ± 10.21 | 0.771 | 0.771 | 1.45e+26 | +inf |
| ns2d_jets_switch | drift | 500 | res_free_lowrank | 3 | N/A | 12.35 ± 14.79 | 0.802 | 0.802 | 1.61e+27 | +inf |
| ns2d_jets_switch | drift | 500 | res_gru_rssm | 3 | N/A | -68.95 ± 50.36 | 0.146 | 0.135 | N/A | N/A |
| ns2d_jets_switch | drift | 500 | res_linear_exact | 3 | N/A | -63.76 ± 0.00 | 0.094 | 0.094 | N/A | N/A |
| ns2d_jets_switch | drift | 500 | res_ph_cayley | 3 | N/A | -27.10 ± 0.00 | 0.948 | 0.948 | 0.000003 | +inf |
| ns2d_jets_switch | drift | 500 | res_ph_exp_nosat | 3 | N/A | 15.13 ± 0.00 | 0.948 | 0.948 | 0.000004 | +inf |
| ns2d_jets_switch | multi_jump | 100 | DMDc_KF_LQR | 3 | 25.48 ± 0.34 | -4.93 ± 1.73 | 0.000 | 0.000 | N/A | N/A |
| ns2d_jets_switch | multi_jump | 100 | res_free_exp_nosat | 3 | 20.34 ± 9.01 | -21.29 ± 23.20 | 0.000 | 0.000 | 6.37e+26 | +inf |
| ns2d_jets_switch | multi_jump | 100 | res_free_exp_sat | 3 | 20.41 ± 8.89 | -20.88 ± 22.36 | 0.000 | 0.000 | 1.39e+26 | +inf |
| ns2d_jets_switch | multi_jump | 100 | res_free_lowrank | 3 | 20.26 ± 9.29 | -21.91 ± 24.17 | 0.000 | 0.000 | 2.57e+27 | +inf |
| ns2d_jets_switch | multi_jump | 100 | res_gru_rssm | 3 | 28.99 ± 0.32 | 1.13 ± 1.27 | 0.000 | 0.000 | N/A | N/A |
| ns2d_jets_switch | multi_jump | 100 | res_linear_exact | 3 | 29.48 ± 0.00 | 1.83 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ns2d_jets_switch | multi_jump | 100 | res_ph_cayley | 3 | N/A | -41.31 ± 26.32 | 0.021 | 0.021 | 0.000002 | +inf |
| ns2d_jets_switch | multi_jump | 100 | res_ph_exp_nosat | 3 | N/A | -43.17 ± 28.28 | 0.021 | 0.021 | 0.000002 | +inf |
| ns2d_jets_switch | multi_jump | 500 | DMDc_KF_LQR | 3 | N/A | -63.56 ± 5.88 | 0.427 | 0.417 | N/A | N/A |
| ns2d_jets_switch | multi_jump | 500 | res_free_exp_nosat | 3 | N/A | N/A | 0.958 | 0.948 | 2.20e+26 | +inf |
| ns2d_jets_switch | multi_jump | 500 | res_free_exp_sat | 3 | N/A | N/A | 0.969 | 0.969 | 4.22e+28 | +inf |
| ns2d_jets_switch | multi_jump | 500 | res_free_lowrank | 3 | N/A | -6.32 ± 0.00 | 0.948 | 0.948 | 1.08e+28 | +inf |
| ns2d_jets_switch | multi_jump | 500 | res_gru_rssm | 3 | N/A | -44.20 ± 10.21 | 0.365 | 0.365 | N/A | N/A |
| ns2d_jets_switch | multi_jump | 500 | res_linear_exact | 3 | N/A | -32.22 ± 0.00 | 0.438 | 0.438 | N/A | N/A |
| ns2d_jets_switch | multi_jump | 500 | res_ph_cayley | 3 | N/A | N/A | 0.990 | 0.990 | 0.000003 | +inf |
| ns2d_jets_switch | multi_jump | 500 | res_ph_exp_nosat | 3 | N/A | N/A | 0.990 | 0.990 | 0.000004 | +inf |
| ns2d_turb_switch | drift | 100 | DMDc_KF_LQR | 3 | -22.31 ± 0.79 | -55.85 ± 3.98 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | drift | 100 | res_free_exp_nosat | 3 | -33.56 ± 0.56 | -79.11 ± 5.04 | 0.000 | 0.000 | 1.16e+25 | +inf |
| ns2d_turb_switch | drift | 100 | res_free_exp_sat | 3 | -35.33 ± 0.65 | -81.82 ± 5.96 | 0.000 | 0.000 | 2.16e+11 | 2.23e+10 |
| ns2d_turb_switch | drift | 100 | res_free_lowrank | 3 | -35.80 ± 0.97 | -87.16 ± 3.66 | 0.000 | 0.000 | 2.13e+09 | 1.35e+08 |
| ns2d_turb_switch | drift | 100 | res_gru_rssm | 3 | -45.99 ± 3.56 | -89.61 ± 3.81 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | drift | 100 | res_linear_exact | 3 | -21.05 ± 0.00 | -57.22 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | drift | 100 | res_ph_cayley | 3 | -23.22 ± 1.21 | -59.86 ± 4.66 | 0.000 | 0.000 | 0.000000 | 0.33427 |
| ns2d_turb_switch | drift | 100 | res_ph_exp_nosat | 3 | -23.50 ± 1.24 | -57.73 ± 2.36 | 0.000 | 0.000 | 0.000000 | 0.33429 |
| ns2d_turb_switch | drift | 500 | DMDc_KF_LQR | 3 | -44.06 ± 1.88 | -76.35 ± 7.69 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | drift | 500 | res_free_exp_nosat | 3 | -65.64 ± 4.49 | -115.05 ± 6.27 | 0.000 | 0.000 | 1.87e+26 | +inf |
| ns2d_turb_switch | drift | 500 | res_free_exp_sat | 3 | -67.82 ± 0.00 | -110.35 ± 11.56 | 0.021 | 0.021 | 1.97e+29 | +inf |
| ns2d_turb_switch | drift | 500 | res_free_lowrank | 3 | -61.67 ± 5.65 | -101.89 ± 2.01 | 0.042 | 0.042 | 1.01e+26 | +inf |
| ns2d_turb_switch | drift | 500 | res_gru_rssm | 3 | -67.62 ± 4.22 | -106.46 ± 11.92 | 0.010 | 0.010 | N/A | N/A |
| ns2d_turb_switch | drift | 500 | res_linear_exact | 3 | -38.89 ± 0.00 | -62.71 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | drift | 500 | res_ph_cayley | 3 | -41.66 ± 1.12 | -72.73 ± 8.06 | 0.000 | 0.000 | 0.000001 | 0.33235 |
| ns2d_turb_switch | drift | 500 | res_ph_exp_nosat | 3 | -41.15 ± 4.22 | -75.63 ± 16.15 | 0.000 | 0.000 | 0.000001 | 0.33237 |
| ns2d_turb_switch | multi_jump | 100 | DMDc_KF_LQR | 3 | -22.97 ± 0.49 | -57.72 ± 2.42 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | multi_jump | 100 | res_free_exp_nosat | 3 | -30.80 ± 1.67 | -69.53 ± 3.93 | 0.000 | 0.000 | 6.80e+08 | 1.30e+07 |
| ns2d_turb_switch | multi_jump | 100 | res_free_exp_sat | 3 | -32.91 ± 0.64 | -71.41 ± 3.21 | 0.000 | 0.000 | 5.82e+14 | 6.24e+13 |
| ns2d_turb_switch | multi_jump | 100 | res_free_lowrank | 3 | -32.00 ± 0.40 | -78.07 ± 1.94 | 0.000 | 0.000 | 5.70e+25 | +inf |
| ns2d_turb_switch | multi_jump | 100 | res_gru_rssm | 3 | -43.65 ± 1.32 | -91.25 ± 13.04 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | multi_jump | 100 | res_linear_exact | 3 | -18.97 ± 0.00 | -54.27 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | multi_jump | 100 | res_ph_cayley | 3 | -22.08 ± 1.78 | -58.26 ± 4.21 | 0.000 | 0.000 | 0.000000 | 0.33427 |
| ns2d_turb_switch | multi_jump | 100 | res_ph_exp_nosat | 3 | -22.22 ± 2.17 | -57.78 ± 6.70 | 0.000 | 0.000 | 0.000000 | 0.33429 |
| ns2d_turb_switch | multi_jump | 500 | DMDc_KF_LQR | 3 | -41.81 ± 2.76 | -69.91 ± 7.66 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | multi_jump | 500 | res_free_exp_nosat | 3 | -64.04 ± 5.25 | -101.67 ± 10.86 | 0.000 | 0.000 | 2.76e+27 | +inf |
| ns2d_turb_switch | multi_jump | 500 | res_free_exp_sat | 3 | -67.65 ± 7.03 | -105.64 ± 16.18 | 0.000 | 0.000 | 4.47e+26 | +inf |
| ns2d_turb_switch | multi_jump | 500 | res_free_lowrank | 3 | -62.47 ± 3.52 | -95.19 ± 4.34 | 0.000 | 0.000 | 6.14e+27 | +inf |
| ns2d_turb_switch | multi_jump | 500 | res_gru_rssm | 3 | -67.35 ± 1.45 | -96.70 ± 7.56 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | multi_jump | 500 | res_linear_exact | 3 | -40.20 ± 0.00 | -74.84 ± 0.00 | 0.000 | 0.000 | N/A | N/A |
| ns2d_turb_switch | multi_jump | 500 | res_ph_cayley | 3 | -40.28 ± 0.42 | -66.95 ± 6.05 | 0.000 | 0.000 | 0.000001 | 0.33235 |
| ns2d_turb_switch | multi_jump | 500 | res_ph_exp_nosat | 3 | -39.16 ± 1.34 | -64.08 ± 4.56 | 0.000 | 0.000 | 0.000001 | 0.33237 |

## 4. E5: Unseen Blind-Seed (seed = 202709) Generalization

| Env | Method | Protocol | ID% | D50% | Blk% | OOD% | Drift% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ns2d_turb_switch | DMDc_KF_LQR | zeroshot | -0.80 | 0.38 | -1.20 | 2.41 | 1.35 |
| ns2d_turb_switch | res_free_exp_sat | zeroshot(3) | -0.42 ± 0.12 | 0.99 ± 0.19 | -0.15 ± 0.05 | 1.90 ± 0.43 | 0.87 ± 0.68 |
| ns2d_turb_switch | res_free_lowrank | zeroshot(3) | -0.42 ± 0.09 | 0.98 ± 0.19 | -0.15 ± 0.06 | 1.89 ± 0.44 | 0.87 ± 0.67 |
| ns2d_turb_switch | res_gru_rssm | zeroshot(3) | -7.76 ± 0.89 | -5.05 ± 0.36 | -6.38 ± 0.71 | -4.13 ± 0.47 | -7.23 ± 1.65 |
| ns2d_turb_switch | res_linear_exact | zeroshot(3) | -0.29 ± 0.00 | 0.89 ± 0.00 | -0.36 ± 0.00 | 2.01 ± 0.00 | 1.35 ± 0.00 |
| ns2d_turb_switch | res_ph_cayley | zeroshot(3) | 0.62 ± 0.18 | 1.48 ± 0.05 | 0.41 ± 0.11 | 2.94 ± 0.11 | 2.05 ± 0.26 |
| ns2d_turb_switch | res_ph_exp_nosat | zeroshot(3) | 0.62 ± 0.17 | 1.48 ± 0.06 | 0.41 ± 0.11 | 2.94 ± 0.11 | 2.05 ± 0.26 |
| ns2d_turb_switch | res_ph_no_history | zeroshot(3) | -95.42 ± 1.10 | -49.90 ± 0.75 | -41.14 ± 0.60 | -94.69 ± 0.33 | -104.82 ± 0.24 |
| ns2d_jets_switch | DMDc_KF_LQR | zeroshot | 19.30 | 18.20 | 15.60 | 21.75 | 21.63 |
| ns2d_jets_switch | res_free_exp_sat | zeroshot(3) | 18.52 ± 0.31 | 17.41 ± 0.23 | 15.43 ± 0.13 | 20.82 ± 0.52 | 21.16 ± 0.34 |
| ns2d_jets_switch | res_free_lowrank | zeroshot(3) | 18.51 ± 0.30 | 17.40 ± 0.22 | 15.43 ± 0.12 | 20.79 ± 0.52 | 21.13 ± 0.35 |
| ns2d_jets_switch | res_gru_rssm | zeroshot(3) | 18.16 ± 0.81 | 16.98 ± 0.75 | 15.14 ± 0.69 | 20.81 ± 0.75 | 21.20 ± 0.71 |
| ns2d_jets_switch | res_linear_exact | zeroshot(3) | 18.99 ± 0.00 | 17.78 ± 0.00 | 15.85 ± 0.00 | 21.53 ± 0.00 | 21.80 ± 0.00 |
| ns2d_jets_switch | res_ph_cayley | zeroshot(3) | 19.08 ± 0.08 | 18.01 ± 0.05 | 16.11 ± 0.05 | 21.56 ± 0.12 | 21.78 ± 0.10 |
| ns2d_jets_switch | res_ph_exp_nosat | zeroshot(3) | 19.08 ± 0.08 | 18.01 ± 0.05 | 16.12 ± 0.04 | 21.56 ± 0.12 | 21.78 ± 0.10 |
| ns2d_jets_switch | res_ph_no_history | zeroshot(3) | -120.07 ± 1.33 | -57.11 ± 0.26 | -42.69 ± 0.53 | -116.60 ± 2.46 | -106.64 ± 1.02 |
| ks1d_burnin | DMDc_KF_LQR | zeroshot | 76.54 | 75.10 | 66.37 | 54.82 | N/A |
| ks1d_burnin | res_free_exp_sat | zeroshot(3) | 75.15 ± 0.50 | 73.24 ± 0.76 | 69.66 ± 0.83 | 52.91 ± 7.00 | N/A |
| ks1d_burnin | res_free_lowrank | zeroshot(3) | 75.23 ± 0.06 | 73.79 ± 0.27 | 70.78 ± 0.40 | 55.20 ± 5.65 | N/A |
| ks1d_burnin | res_gru_rssm | zeroshot(3) | 76.32 ± 0.35 | 76.26 ± 0.40 | 74.11 ± 1.21 | 64.06 ± 2.00 | N/A |
| ks1d_burnin | res_linear_exact | zeroshot(3) | 72.47 ± 0.00 | 69.38 ± 0.00 | 64.51 ± 0.00 | 45.74 ± 0.00 | N/A |
| ks1d_burnin | res_ph_cayley | zeroshot(3) | 75.34 ± 0.03 | 73.13 ± 0.25 | 69.27 ± 0.18 | 55.74 ± 5.46 | N/A |
| ks1d_burnin | res_ph_exp_nosat | zeroshot(3) | 75.23 ± 0.39 | 73.14 ± 0.47 | 69.31 ± 0.32 | 52.52 ± 3.36 | N/A |
| ks1d_burnin | res_ph_no_history | zeroshot(3) | 51.59 ± 1.41 | 63.79 ± 0.13 | 40.71 ± 2.36 | 7.66 ± 6.40 | N/A |
| ks1d_burnin | res_free_exp_sat | retrain(3) | 76.84 ± 0.20 | 76.15 ± 0.18 | 72.55 ± 0.40 | 58.56 ± 3.69 | N/A |
| ks1d_burnin | res_free_lowrank | retrain(3) | 76.79 ± 0.16 | 76.15 ± 0.15 | 72.55 ± 0.26 | 60.16 ± 1.50 | N/A |
| ks1d_burnin | res_gru_rssm | retrain(3) | 77.81 ± 0.30 | 76.75 ± 0.28 | 74.61 ± 0.23 | 69.94 ± 1.98 | N/A |
| ks1d_burnin | res_linear_exact | retrain(1) | 75.99 ± 0.00 | 74.78 ± 0.00 | 68.01 ± 0.00 | 50.77 ± 0.00 | N/A |
| ks1d_burnin | res_ph_cayley | retrain(3) | 76.59 ± 0.18 | 75.82 ± 0.04 | 71.30 ± 0.24 | 56.64 ± 0.80 | N/A |
| ns2d_jets_switch | res_free_exp_sat | retrain(3) | 18.40 ± 0.29 | 17.34 ± 0.24 | 15.31 ± 0.13 | 21.03 ± 0.05 | 20.89 ± 0.36 |
| ns2d_jets_switch | res_free_lowrank | retrain(3) | 18.37 ± 0.29 | 17.33 ± 0.24 | 15.30 ± 0.12 | 21.01 ± 0.05 | 20.86 ± 0.35 |
| ns2d_jets_switch | res_gru_rssm | retrain(3) | 18.86 ± 0.01 | 17.83 ± 0.00 | 15.78 ± 0.01 | 21.39 ± 0.02 | 21.75 ± 0.01 |
| ns2d_jets_switch | res_linear_exact | retrain(1) | 18.85 ± 0.00 | 17.82 ± 0.00 | 15.77 ± 0.00 | 21.40 ± 0.00 | 21.72 ± 0.00 |
| ns2d_jets_switch | res_ph_cayley | retrain(3) | 18.87 ± 0.12 | 17.89 ± 0.08 | 15.96 ± 0.11 | 21.46 ± 0.05 | 21.39 ± 0.18 |
| ns2d_turb_switch | res_free_exp_sat | retrain(3) | -0.51 ± 0.48 | 0.80 ± 0.34 | -0.32 ± 0.34 | 2.44 ± 0.47 | 1.64 ± 0.27 |
| ns2d_turb_switch | res_free_lowrank | retrain(3) | -0.51 ± 0.47 | 0.80 ± 0.35 | -0.31 ± 0.35 | 2.45 ± 0.47 | 1.63 ± 0.28 |
| ns2d_turb_switch | res_gru_rssm | retrain(3) | -8.38 ± 0.23 | -6.66 ± 0.38 | -8.01 ± 0.13 | -4.49 ± 0.97 | -7.74 ± 0.72 |
| ns2d_turb_switch | res_linear_exact | retrain(1) | -0.61 ± 0.00 | 0.69 ± 0.00 | -0.62 ± 0.00 | 2.53 ± 0.00 | 1.83 ± 0.00 |
| ns2d_turb_switch | res_ph_cayley | retrain(3) | 0.58 ± 0.27 | 1.34 ± 0.19 | 0.25 ± 0.18 | 3.71 ± 0.22 | 2.61 ± 0.20 |

## 5. E6 (Shared-State 64-Cand Regret & Gradient Audit) & E12 (Batch=1 Pareto)

| Env | Method | Seeds | Regret% (Dep) | Regret% (Oracle@1) | Spearman | Top5Rec | H1 Cos | H1 Sign | H6 Cos | H6 Sign |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | res_free_exp_nosat | 3 | 32.70 ± 9.28 | N/A | 0.605 ± 0.080 | 0.460 ± 0.035 | 0.816 ± 0.005 | 0.831 ± 0.012 | 0.384 ± 0.051 | 0.589 ± 0.029 |
| ks1d_burnin | res_free_exp_sat | 3 | 41.59 ± 11.43 | N/A | 0.567 ± 0.063 | 0.433 ± 0.041 | 0.802 ± 0.008 | 0.810 ± 0.016 | 0.370 ± 0.037 | 0.576 ± 0.010 |
| ks1d_burnin | res_free_lowrank | 3 | 38.39 ± 3.76 | N/A | 0.553 ± 0.002 | 0.413 ± 0.036 | 0.781 ± 0.011 | 0.815 ± 0.019 | 0.356 ± 0.038 | 0.583 ± 0.019 |
| ks1d_burnin | res_gru_rssm | 3 | 9.25 ± 3.05 | N/A | 0.742 ± 0.013 | 0.636 ± 0.033 | 0.793 ± 0.027 | 0.798 ± 0.019 | 0.495 ± 0.015 | 0.682 ± 0.011 |
| ks1d_burnin | res_linear_exact | 3 | 65.48 ± 3.21 | N/A | 0.345 ± 0.028 | 0.271 ± 0.011 | 0.561 ± 0.011 | 0.780 ± 0.014 | 0.307 ± 0.016 | 0.597 ± 0.007 |
| ks1d_burnin | res_ph_cayley | 3 | 49.97 ± 4.24 | 0.20 ± 0.07 | 0.528 ± 0.026 | 0.400 ± 0.024 | 0.819 ± 0.012 | 0.840 ± 0.016 | 0.323 ± 0.023 | 0.564 ± 0.006 |
| ns2d_jets_switch | res_free_exp_nosat | 3 | 9.59 ± 0.34 | N/A | 0.641 ± 0.011 | 0.201 ± 0.010 | 0.228 ± 0.031 | 0.565 ± 0.014 | 0.050 ± 0.036 | 0.514 ± 0.003 |
| ns2d_jets_switch | res_free_exp_sat | 3 | 9.59 ± 0.34 | N/A | 0.641 ± 0.011 | 0.201 ± 0.010 | 0.228 ± 0.031 | 0.564 ± 0.015 | 0.049 ± 0.036 | 0.514 ± 0.002 |
| ns2d_jets_switch | res_free_lowrank | 3 | 9.55 ± 0.30 | N/A | 0.641 ± 0.011 | 0.201 ± 0.008 | 0.232 ± 0.028 | 0.567 ± 0.013 | 0.054 ± 0.027 | 0.517 ± 0.008 |
| ns2d_jets_switch | res_gru_rssm | 3 | 9.78 ± 0.28 | N/A | 0.645 ± 0.006 | 0.202 ± 0.015 | 0.188 ± 0.036 | 0.565 ± 0.009 | 0.040 ± 0.040 | 0.505 ± 0.012 |
| ns2d_jets_switch | res_linear_exact | 3 | 9.33 ± 0.38 | N/A | 0.652 ± 0.011 | 0.198 ± 0.013 | 0.151 ± 0.009 | 0.553 ± 0.005 | -0.017 ± 0.029 | 0.496 ± 0.003 |
| ns2d_jets_switch | res_ph_cayley | 3 | 10.00 ± 0.67 | 6.07 ± 0.30 | 0.642 ± 0.017 | 0.208 ± 0.020 | 0.190 ± 0.066 | 0.535 ± 0.025 | -0.010 ± 0.086 | 0.489 ± 0.032 |
| ns2d_turb_switch | res_free_exp_nosat | 3 | 5.42 ± 0.24 | N/A | 0.717 ± 0.005 | 0.342 ± 0.013 | 0.209 ± 0.041 | 0.571 ± 0.014 | 0.066 ± 0.008 | 0.535 ± 0.004 |
| ns2d_turb_switch | res_free_exp_sat | 3 | 5.42 ± 0.24 | N/A | 0.717 ± 0.005 | 0.342 ± 0.013 | 0.209 ± 0.041 | 0.574 ± 0.019 | 0.066 ± 0.011 | 0.535 ± 0.003 |
| ns2d_turb_switch | res_free_lowrank | 3 | 5.42 ± 0.24 | N/A | 0.717 ± 0.005 | 0.342 ± 0.013 | 0.210 ± 0.042 | 0.570 ± 0.019 | 0.067 ± 0.014 | 0.534 ± 0.005 |
| ns2d_turb_switch | res_gru_rssm | 3 | 15.19 ± 1.61 | N/A | 0.454 ± 0.013 | 0.119 ± 0.000 | 0.356 ± 0.040 | 0.635 ± 0.003 | 0.089 ± 0.050 | 0.550 ± 0.014 |
| ns2d_turb_switch | res_linear_exact | 3 | 5.52 ± 0.14 | N/A | 0.721 ± 0.003 | 0.357 ± 0.019 | 0.179 ± 0.008 | 0.555 ± 0.011 | 0.105 ± 0.008 | 0.552 ± 0.007 |
| ns2d_turb_switch | res_ph_cayley | 3 | 5.32 ± 0.65 | 3.99 ± 1.15 | 0.725 ± 0.004 | 0.346 ± 0.013 | 0.167 ± 0.012 | 0.556 ± 0.011 | 0.094 ± 0.007 | 0.549 ± 0.009 |

### 5.1 E12 Exclusive-GPU Batch=1 End-to-End Pareto

| Env | Method | Budget | p50 (ms) | p95 (ms) | ID Gain% | Worst10% |
| --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | DMDc_KF_LQR | LQR_cpu | 0.11 | 0.14 | 69.91 | N/A |
| ks1d_burnin | res_ph_cayley | grad_2 | 18.36 | 18.52 | 67.81 | 59.90 |
| ks1d_burnin | res_ph_cayley | grad_4 | 30.26 | 30.82 | 72.85 | 64.25 |
| ks1d_burnin | res_ph_cayley | grad_6 | 44.92 | 45.42 | 74.34 | 65.69 |
| ks1d_burnin | res_ph_cayley | grad_10 | 74.08 | 74.88 | 75.57 | 66.83 |
| ks1d_burnin | res_ph_cayley | grad_20 | 152.06 | 164.92 | 75.64 | 66.82 |
| ks1d_burnin | res_ph_cayley | hybrid_cem48_g4 | 38.42 | 38.86 | 72.26 | 63.55 |
| ks1d_burnin | res_linear_exact | grad_2 | 2.82 | 3.08 | 64.38 | 55.45 |
| ks1d_burnin | res_linear_exact | grad_4 | 4.77 | 5.09 | 69.52 | 59.55 |
| ks1d_burnin | res_linear_exact | grad_6 | 6.73 | 7.09 | 71.06 | 60.96 |
| ks1d_burnin | res_linear_exact | grad_10 | 10.73 | 11.17 | 72.31 | 62.04 |
| ks1d_burnin | res_linear_exact | grad_20 | 20.58 | 21.15 | 72.41 | 62.15 |
| ks1d_burnin | res_free_exp_sat | grad_20 | 134.25 | 135.45 | 74.94 | 66.60 |
| ks1d_burnin | res_free_exp_nosat | grad_20 | 116.82 | 118.18 | 75.66 | 68.15 |
| ks1d_burnin | res_free_lowrank | grad_20 | 114.44 | 115.74 | 75.41 | 67.56 |
| ks1d_burnin | res_gru_rssm | grad_20 | 55.87 | 57.00 | 75.50 | 71.04 |
| ns2d_jets_switch | DMDc_KF_LQR | LQR_cpu | 0.18 | 0.22 | 20.97 | N/A |
| ns2d_jets_switch | res_ph_cayley | grad_2 | 17.53 | 17.94 | 19.93 | 9.23 |
| ns2d_jets_switch | res_ph_cayley | grad_4 | 34.11 | 35.48 | 20.37 | 9.43 |
| ns2d_jets_switch | res_ph_cayley | grad_6 | 49.26 | 50.07 | 20.50 | 9.78 |
| ns2d_jets_switch | res_ph_cayley | grad_10 | 81.95 | 83.30 | 20.96 | 9.72 |
| ns2d_jets_switch | res_ph_cayley | grad_20 | 161.09 | 172.39 | 21.02 | 9.58 |
| ns2d_jets_switch | res_ph_cayley | hybrid_cem48_g4 | 46.48 | 50.15 | 19.97 | 9.18 |
| ns2d_jets_switch | res_linear_exact | grad_2 | 2.89 | 3.03 | 19.74 | 9.31 |
| ns2d_jets_switch | res_linear_exact | grad_4 | 4.92 | 5.18 | 20.13 | 9.58 |
| ns2d_jets_switch | res_linear_exact | grad_6 | 6.90 | 7.22 | 20.17 | 9.71 |
| ns2d_jets_switch | res_linear_exact | grad_10 | 11.31 | 11.82 | 20.75 | 9.68 |
| ns2d_jets_switch | res_linear_exact | grad_20 | 21.55 | 22.35 | 20.84 | 9.70 |
| ns2d_jets_switch | res_free_exp_sat | grad_20 | 126.94 | 153.25 | 19.94 | 7.35 |
| ns2d_jets_switch | res_free_exp_nosat | grad_20 | 119.48 | 120.36 | 19.95 | 7.35 |
| ns2d_jets_switch | res_free_lowrank | grad_20 | 117.45 | 118.46 | 19.92 | 7.27 |
| ns2d_jets_switch | res_gru_rssm | grad_20 | 58.10 | 59.14 | 19.40 | 7.88 |
| ns2d_turb_switch | DMDc_KF_LQR | LQR_cpu | 0.16 | 0.20 | 2.28 | N/A |
| ns2d_turb_switch | res_ph_cayley | grad_2 | 17.34 | 17.63 | 4.37 | -10.00 |
| ns2d_turb_switch | res_ph_cayley | grad_4 | 33.50 | 34.04 | 4.12 | -10.48 |
| ns2d_turb_switch | res_ph_cayley | grad_6 | 45.22 | 50.10 | 4.16 | -11.43 |
| ns2d_turb_switch | res_ph_cayley | grad_10 | 83.03 | 85.89 | 3.53 | -13.62 |
| ns2d_turb_switch | res_ph_cayley | grad_20 | 146.56 | 163.20 | 3.19 | -14.31 |
| ns2d_turb_switch | res_ph_cayley | hybrid_cem48_g4 | 44.64 | 46.11 | 3.08 | -12.88 |
| ns2d_turb_switch | res_linear_exact | grad_2 | 2.75 | 2.83 | 4.04 | -10.71 |
| ns2d_turb_switch | res_linear_exact | grad_4 | 4.67 | 4.97 | 3.29 | -13.55 |
| ns2d_turb_switch | res_linear_exact | grad_6 | 6.58 | 6.80 | 3.71 | -12.51 |
| ns2d_turb_switch | res_linear_exact | grad_10 | 10.36 | 10.54 | 2.90 | -14.87 |
| ns2d_turb_switch | res_linear_exact | grad_20 | 19.76 | 20.11 | 2.53 | -15.48 |
| ns2d_turb_switch | res_free_exp_sat | grad_20 | 130.99 | 132.14 | 2.76 | -12.87 |
| ns2d_turb_switch | res_free_exp_nosat | grad_20 | 115.00 | 118.70 | 2.76 | -12.85 |
| ns2d_turb_switch | res_free_lowrank | grad_20 | 123.07 | 125.23 | 2.75 | -12.88 |
| ns2d_turb_switch | res_gru_rssm | grad_20 | 54.06 | 63.50 | -3.55 | -26.12 |

## 6. E7: Sensor Placement Aliasing (E7b) & Sparsity Curve (E7a)

### 6.1 E7b Placement & Aliasing Audit
| Env | Layout | Mode | cond(C Φ) | Alias kf4 | ID% | Blk% |
| --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | jittered_0 | DMDc_KF_LQR | 15.99 | 0.142 | 67.81 ± 0.00 | 67.98 ± 0.00 |
| ks1d_burnin | jittered_0 | res_linear_exact | 15.99 | 0.142 | 63.08 ± 0.00 | 63.55 ± 0.00 |
| ks1d_burnin | jittered_0 | res_ph_cayley_matched | 15.99 | 0.142 | 67.17 ± 1.16 | 68.39 ± 0.47 |
| ks1d_burnin | jittered_0 | res_ph_cayley_zeroshot_transfer | 15.99 | 0.142 | -20.12 ± 9.15 | -25.69 ± 3.68 |
| ks1d_burnin | jittered_1 | DMDc_KF_LQR | 6.71 | 0.163 | 75.79 ± 0.00 | 71.95 ± 0.00 |
| ks1d_burnin | jittered_1 | res_linear_exact | 6.71 | 0.163 | 74.49 ± 0.00 | 72.35 ± 0.00 |
| ks1d_burnin | jittered_1 | res_ph_cayley_matched | 6.71 | 0.163 | 75.03 ± 0.14 | 74.37 ± 0.48 |
| ks1d_burnin | jittered_1 | res_ph_cayley_zeroshot_transfer | 6.71 | 0.163 | -36.30 ± 7.30 | -31.47 ± 4.85 |
| ks1d_burnin | jittered_2 | DMDc_KF_LQR | 13.06 | 0.408 | 70.13 ± 0.00 | 68.46 ± 0.00 |
| ks1d_burnin | jittered_2 | res_linear_exact | 13.06 | 0.408 | 66.84 ± 0.00 | 66.85 ± 0.00 |
| ks1d_burnin | jittered_2 | res_ph_cayley_matched | 13.06 | 0.408 | 71.43 ± 1.02 | 72.82 ± 0.68 |
| ks1d_burnin | jittered_2 | res_ph_cayley_zeroshot_transfer | 13.06 | 0.408 | -31.25 ± 2.68 | -36.86 ± 14.83 |
| ks1d_burnin | jittered_3 | DMDc_KF_LQR | 12.13 | 0.112 | 71.85 ± 0.00 | 69.54 ± 0.00 |
| ks1d_burnin | jittered_3 | res_linear_exact | 12.13 | 0.112 | 69.65 ± 0.00 | 66.69 ± 0.00 |
| ks1d_burnin | jittered_3 | res_ph_cayley_zeroshot_transfer | 12.13 | 0.112 | -43.32 ± 9.95 | -36.15 ± 6.83 |
| ks1d_burnin | jittered_4 | DMDc_KF_LQR | 4.58 | 0.311 | 75.14 ± 0.00 | 71.51 ± 0.00 |
| ks1d_burnin | jittered_4 | res_linear_exact | 4.58 | 0.311 | 73.47 ± 0.00 | 71.54 ± 0.00 |
| ks1d_burnin | jittered_4 | res_ph_cayley_zeroshot_transfer | 4.58 | 0.311 | -13.24 ± 9.86 | -24.99 ± 1.45 |
| ks1d_burnin | periodic_uniform | DMDc_KF_LQR | 73.92 | 0.000 | 43.36 ± 0.00 | 50.99 ± 0.00 |
| ks1d_burnin | periodic_uniform | res_linear_exact | 73.92 | 0.000 | 49.26 ± 0.00 | 53.16 ± 0.00 |
| ks1d_burnin | periodic_uniform | res_ph_cayley_matched | 73.92 | 0.000 | 68.29 ± 2.34 | 68.87 ± 1.56 |
| ks1d_burnin | periodic_uniform | res_ph_cayley_zeroshot_transfer | 73.92 | 0.000 | -22.17 ± 13.03 | -28.35 ± 1.87 |
| ks1d_burnin | pod_qr | DMDc_KF_LQR | 2.34 | 0.333 | 77.98 ± 0.00 | 73.45 ± 0.00 |
| ks1d_burnin | pod_qr | res_linear_exact | 2.34 | 0.333 | 77.74 ± 0.00 | 73.89 ± 0.00 |
| ks1d_burnin | pod_qr | res_ph_cayley_matched | 2.34 | 0.333 | 78.39 ± 0.03 | 76.03 ± 0.13 |
| ks1d_burnin | pod_qr | res_ph_cayley_zeroshot_transfer | 2.34 | 0.333 | -42.14 ± 10.73 | -48.12 ± 9.43 |
| ks1d_burnin | uniform_legacy | DMDc_KF_LQR | 61.50 | 0.132 | 69.89 ± 0.00 | 66.43 ± 0.00 |
| ks1d_burnin | uniform_legacy | res_linear_exact | 61.50 | 0.132 | 72.15 ± 0.00 | 68.66 ± 0.00 |
| ks1d_burnin | uniform_legacy | res_ph_cayley_matched | 61.50 | 0.132 | 75.47 ± 0.66 | 73.80 ± 0.35 |
| ks1d_burnin | uniform_legacy | res_ph_cayley_zeroshot_transfer | 61.50 | 0.132 | 75.47 ± 0.05 | 73.03 ± 0.05 |
| ns2d_jets_switch | jittered_0 | DMDc_KF_LQR | 9.49 | 0.380 | 17.24 ± 0.02 | 16.09 ± 0.02 |
| ns2d_jets_switch | jittered_0 | res_linear_exact | 9.49 | 0.380 | 17.61 ± 0.01 | 15.15 ± 0.02 |
| ns2d_jets_switch | jittered_0 | res_ph_cayley_matched | 9.49 | 0.380 | 17.63 ± 0.11 | 15.19 ± 0.07 |
| ns2d_jets_switch | jittered_1 | DMDc_KF_LQR | 47.41 | 0.482 | 16.76 ± 0.02 | 15.86 ± 0.01 |
| ns2d_jets_switch | jittered_1 | res_linear_exact | 47.41 | 0.482 | 17.67 ± 0.00 | 15.46 ± 0.00 |
| ns2d_jets_switch | jittered_1 | res_ph_cayley_matched | 47.41 | 0.482 | 17.86 ± 0.11 | 15.67 ± 0.06 |
| ns2d_jets_switch | jittered_2 | DMDc_KF_LQR | 29.38 | 0.533 | 18.25 ± 0.04 | 17.18 ± 0.04 |
| ns2d_jets_switch | jittered_2 | res_linear_exact | 29.38 | 0.533 | 18.67 ± 0.01 | 16.06 ± 0.01 |
| ns2d_jets_switch | jittered_2 | res_ph_cayley_matched | 29.38 | 0.533 | 18.79 ± 0.06 | 16.07 ± 0.07 |
| ns2d_jets_switch | jittered_3 | DMDc_KF_LQR | 29.77 | 0.403 | 16.17 ± 0.06 | 15.37 ± 0.05 |
| ns2d_jets_switch | jittered_3 | res_linear_exact | 29.77 | 0.403 | 16.74 ± 0.00 | 14.74 ± 0.00 |
| ns2d_jets_switch | jittered_4 | DMDc_KF_LQR | 21.25 | 0.546 | 17.57 ± 0.01 | 16.65 ± 0.01 |
| ns2d_jets_switch | jittered_4 | res_linear_exact | 21.25 | 0.546 | 18.03 ± 0.01 | 15.90 ± 0.02 |
| ns2d_jets_switch | periodic_uniform | DMDc_KF_LQR | 57.48 | 1.000 | 19.10 ± 0.03 | 18.61 ± 0.02 |
| ns2d_jets_switch | periodic_uniform | res_linear_exact | 57.48 | 1.000 | 19.83 ± 0.01 | 18.26 ± 0.01 |
| ns2d_jets_switch | periodic_uniform | res_ph_cayley_matched | 57.48 | 1.000 | 19.78 ± 0.04 | 18.31 ± 0.03 |
| ns2d_jets_switch | pod_qr | DMDc_KF_LQR | 4.38 | 0.413 | 19.83 ± 0.01 | 18.66 ± 0.00 |
| ns2d_jets_switch | pod_qr | res_linear_exact | 4.38 | 0.413 | 19.94 ± 0.02 | 17.40 ± 0.01 |
| ns2d_jets_switch | pod_qr | res_ph_cayley_matched | 4.38 | 0.413 | 19.83 ± 0.02 | 17.33 ± 0.02 |
| ns2d_jets_switch | uniform_legacy | DMDc_KF_LQR | 2015.63 | 0.213 | 14.50 ± 0.04 | 13.65 ± 0.02 |
| ns2d_jets_switch | uniform_legacy | res_linear_exact | 2015.63 | 0.213 | 13.89 ± 0.01 | 11.50 ± 0.01 |
| ns2d_jets_switch | uniform_legacy | res_ph_cayley_matched | 2015.63 | 0.213 | 14.11 ± 0.11 | 11.62 ± 0.10 |
| ns2d_turb_switch | jittered_0 | DMDc_KF_LQR | 28.77 | 0.380 | 0.74 ± 0.18 | 1.00 ± 0.15 |
| ns2d_turb_switch | jittered_0 | res_linear_exact | 28.77 | 0.380 | 0.59 ± 0.05 | 0.73 ± 0.02 |
| ns2d_turb_switch | jittered_0 | res_ph_cayley_matched | 28.77 | 0.380 | 2.51 ± 0.08 | 2.47 ± 0.11 |
| ns2d_turb_switch | jittered_0 | res_ph_cayley_zeroshot_transfer | 28.77 | 0.380 | -40.22 ± 1.66 | -25.79 ± 0.72 |
| ns2d_turb_switch | jittered_1 | DMDc_KF_LQR | 16.31 | 0.482 | -0.96 ± 0.23 | 0.61 ± 0.17 |
| ns2d_turb_switch | jittered_1 | res_linear_exact | 16.31 | 0.482 | -0.43 ± 0.14 | 0.45 ± 0.11 |
| ns2d_turb_switch | jittered_1 | res_ph_cayley_matched | 16.31 | 0.482 | 1.85 ± 0.09 | 2.29 ± 0.14 |
| ns2d_turb_switch | jittered_1 | res_ph_cayley_zeroshot_transfer | 16.31 | 0.482 | -46.21 ± 1.63 | -25.94 ± 0.82 |
| ns2d_turb_switch | jittered_2 | DMDc_KF_LQR | 103.88 | 0.533 | 2.02 ± 0.09 | 2.00 ± 0.10 |
| ns2d_turb_switch | jittered_2 | res_linear_exact | 103.88 | 0.533 | 2.41 ± 0.10 | 2.04 ± 0.08 |
| ns2d_turb_switch | jittered_2 | res_ph_cayley_matched | 103.88 | 0.533 | 4.81 ± 0.03 | 4.28 ± 0.12 |
| ns2d_turb_switch | jittered_2 | res_ph_cayley_zeroshot_transfer | 103.88 | 0.533 | -32.66 ± 2.47 | -17.62 ± 0.71 |
| ns2d_turb_switch | jittered_3 | DMDc_KF_LQR | 18.92 | 0.403 | 0.76 ± 0.03 | 0.98 ± 0.03 |
| ns2d_turb_switch | jittered_3 | res_linear_exact | 18.92 | 0.403 | 0.82 ± 0.09 | 0.67 ± 0.10 |
| ns2d_turb_switch | jittered_3 | res_ph_cayley_zeroshot_transfer | 18.92 | 0.403 | -41.03 ± 0.30 | -23.20 ± 0.39 |
| ns2d_turb_switch | jittered_4 | DMDc_KF_LQR | 43.30 | 0.546 | 3.51 ± 0.12 | 3.93 ± 0.10 |
| ns2d_turb_switch | jittered_4 | res_linear_exact | 43.30 | 0.546 | 3.32 ± 0.06 | 3.48 ± 0.04 |
| ns2d_turb_switch | jittered_4 | res_ph_cayley_zeroshot_transfer | 43.30 | 0.546 | -35.18 ± 1.95 | -16.30 ± 0.32 |
| ns2d_turb_switch | periodic_uniform | DMDc_KF_LQR | 144.90 | 1.000 | 6.64 ± 0.15 | 6.83 ± 0.14 |
| ns2d_turb_switch | periodic_uniform | res_linear_exact | 144.90 | 1.000 | 7.19 ± 0.05 | 6.61 ± 0.05 |
| ns2d_turb_switch | periodic_uniform | res_ph_cayley_matched | 144.90 | 1.000 | 9.04 ± 0.06 | 8.12 ± 0.07 |
| ns2d_turb_switch | periodic_uniform | res_ph_cayley_zeroshot_transfer | 144.90 | 1.000 | -25.49 ± 0.92 | -11.53 ± 0.30 |
| ns2d_turb_switch | pod_qr | DMDc_KF_LQR | 4.21 | 0.362 | 6.19 ± 0.14 | 6.32 ± 0.13 |
| ns2d_turb_switch | pod_qr | res_linear_exact | 4.21 | 0.362 | 6.30 ± 0.14 | 5.78 ± 0.09 |
| ns2d_turb_switch | pod_qr | res_ph_cayley_matched | 4.21 | 0.362 | 7.83 ± 0.03 | 7.18 ± 0.10 |
| ns2d_turb_switch | pod_qr | res_ph_cayley_zeroshot_transfer | 4.21 | 0.362 | -96.86 ± 4.86 | -57.50 ± 0.32 |
| ns2d_turb_switch | uniform_legacy | DMDc_KF_LQR | 456.56 | 0.213 | 2.28 ± 0.09 | 2.40 ± 0.06 |
| ns2d_turb_switch | uniform_legacy | res_linear_exact | 456.56 | 0.213 | 2.64 ± 0.06 | 2.74 ± 0.09 |
| ns2d_turb_switch | uniform_legacy | res_ph_cayley_matched | 456.56 | 0.213 | 3.29 ± 0.07 | 3.42 ± 0.07 |
| ns2d_turb_switch | uniform_legacy | res_ph_cayley_zeroshot_transfer | 456.56 | 0.213 | 3.23 ± 0.07 | 3.29 ± 0.08 |

### 6.2 E7a Sparsity Curve
| Env | M | Mode | cond(C Φ) | ID% | Blk% |
| --- | --- | --- | --- | --- | --- |
| ks1d_burnin | 4 | DMDc_KF_LQR | 3.26 | 44.18 ± 0.00 | 48.78 ± 0.00 |
| ks1d_burnin | 4 | res_linear_exact | 3.26 | 51.78 ± 0.00 | 52.12 ± 0.00 |
| ks1d_burnin | 4 | res_ph_cayley | 3.26 | 60.74 ± 0.39 | 62.41 ± 0.40 |
| ks1d_burnin | 8 | DMDc_KF_LQR | 15.99 | 67.81 ± 0.00 | 67.98 ± 0.00 |
| ks1d_burnin | 8 | res_linear_exact | 15.99 | 63.08 ± 0.00 | 63.55 ± 0.00 |
| ks1d_burnin | 8 | res_ph_cayley | 15.99 | 67.17 ± 1.16 | 68.39 ± 0.47 |
| ks1d_burnin | 16 | DMDc_KF_LQR | 6.17 | 79.00 ± 0.00 | 73.81 ± 0.00 |
| ks1d_burnin | 16 | res_linear_exact | 6.17 | 79.24 ± 0.00 | 74.89 ± 0.00 |
| ks1d_burnin | 16 | res_ph_cayley | 6.17 | 79.49 ± 0.02 | 76.97 ± 0.12 |
| ks1d_burnin | 32 | DMDc_KF_LQR | 1.50 | 79.19 ± 0.00 | 74.25 ± 0.00 |
| ks1d_burnin | 32 | res_linear_exact | 1.50 | 79.36 ± 0.00 | 74.92 ± 0.00 |
| ks1d_burnin | 32 | res_ph_cayley | 1.50 | 79.61 ± 0.02 | 77.08 ± 0.11 |
| ns2d_jets_switch | 4 | DMDc_KF_LQR | 3.30 | 6.71 ± 0.07 | 5.80 ± 0.06 |
| ns2d_jets_switch | 4 | res_linear_exact | 3.30 | 7.39 ± 0.01 | 5.71 ± 0.02 |
| ns2d_jets_switch | 4 | res_ph_cayley | 3.30 | 7.37 ± 0.04 | 5.71 ± 0.02 |
| ns2d_jets_switch | 9 | DMDc_KF_LQR | 7.63 | 14.69 ± 0.02 | 13.61 ± 0.02 |
| ns2d_jets_switch | 9 | res_linear_exact | 7.63 | 15.16 ± 0.01 | 12.87 ± 0.01 |
| ns2d_jets_switch | 9 | res_ph_cayley | 7.63 | 15.17 ± 0.10 | 12.89 ± 0.07 |
| ns2d_jets_switch | 16 | DMDc_KF_LQR | 9.49 | 17.24 ± 0.02 | 16.09 ± 0.02 |
| ns2d_jets_switch | 16 | res_linear_exact | 9.49 | 17.61 ± 0.01 | 15.15 ± 0.02 |
| ns2d_jets_switch | 16 | res_ph_cayley | 9.49 | 17.63 ± 0.11 | 15.19 ± 0.07 |
| ns2d_jets_switch | 25 | DMDc_KF_LQR | 5.71 | 19.63 ± 0.02 | 18.65 ± 0.01 |
| ns2d_jets_switch | 25 | res_linear_exact | 5.71 | 20.06 ± 0.01 | 17.89 ± 0.01 |
| ns2d_jets_switch | 25 | res_ph_cayley | 5.71 | 20.32 ± 0.04 | 17.96 ± 0.05 |
| ns2d_jets_switch | 36 | DMDc_KF_LQR | 2.57 | 20.99 ± 0.02 | 20.54 ± 0.01 |
| ns2d_jets_switch | 36 | res_linear_exact | 2.57 | 22.00 ± 0.02 | 20.08 ± 0.02 |
| ns2d_jets_switch | 36 | res_ph_cayley | 2.57 | 22.13 ± 0.14 | 20.14 ± 0.08 |
| ns2d_jets_switch | 64 | DMDc_KF_LQR | 1.78 | 22.98 ± 0.01 | 22.53 ± 0.01 |
| ns2d_jets_switch | 64 | res_linear_exact | 1.78 | 23.73 ± 0.00 | 21.88 ± 0.01 |
| ns2d_jets_switch | 64 | res_ph_cayley | 1.78 | 23.72 ± 0.06 | 21.87 ± 0.05 |
| ns2d_turb_switch | 4 | DMDc_KF_LQR | 14.00 | 0.29 ± 0.03 | 0.48 ± 0.05 |
| ns2d_turb_switch | 4 | res_linear_exact | 14.00 | 0.34 ± 0.05 | 0.43 ± 0.03 |
| ns2d_turb_switch | 4 | res_ph_cayley | 14.00 | 0.58 ± 0.02 | 0.65 ± 0.03 |
| ns2d_turb_switch | 9 | DMDc_KF_LQR | 71.85 | 2.84 ± 0.01 | 3.06 ± 0.02 |
| ns2d_turb_switch | 9 | res_linear_exact | 71.85 | 2.82 ± 0.05 | 2.79 ± 0.03 |
| ns2d_turb_switch | 9 | res_ph_cayley | 71.85 | 3.66 ± 0.14 | 3.41 ± 0.11 |
| ns2d_turb_switch | 16 | DMDc_KF_LQR | 28.77 | 0.74 ± 0.18 | 1.00 ± 0.15 |
| ns2d_turb_switch | 16 | res_linear_exact | 28.77 | 0.59 ± 0.05 | 0.73 ± 0.02 |
| ns2d_turb_switch | 16 | res_ph_cayley | 28.77 | 2.51 ± 0.08 | 2.47 ± 0.11 |
| ns2d_turb_switch | 25 | DMDc_KF_LQR | 4.84 | 0.58 ± 0.19 | 0.83 ± 0.15 |
| ns2d_turb_switch | 25 | res_linear_exact | 4.84 | 0.74 ± 0.04 | 0.71 ± 0.05 |
| ns2d_turb_switch | 25 | res_ph_cayley | 4.84 | 4.22 ± 0.32 | 3.68 ± 0.17 |
| ns2d_turb_switch | 36 | DMDc_KF_LQR | 2.82 | 4.75 ± 0.04 | 4.31 ± 0.05 |
| ns2d_turb_switch | 36 | res_linear_exact | 2.82 | 4.74 ± 0.16 | 3.29 ± 0.12 |
| ns2d_turb_switch | 36 | res_ph_cayley | 2.82 | 8.15 ± 0.12 | 6.21 ± 0.13 |
| ns2d_turb_switch | 64 | DMDc_KF_LQR | 1.75 | 5.37 ± 0.13 | 5.19 ± 0.10 |
| ns2d_turb_switch | 64 | res_linear_exact | 1.75 | 5.64 ± 0.06 | 4.28 ± 0.02 |
| ns2d_turb_switch | 64 | res_ph_cayley | 1.75 | 10.53 ± 0.24 | 8.22 ± 0.24 |

## 7. E8 (Non-Stationary & Risk-MPC) & E9 (6-Filter Fairness)

### 7.1 E8 Non-Stationary Schedules & Noise Sweep
| Env | Regime | Method | Gain% | Worst10% |
| --- | --- | --- | --- | --- |
| ks1d_burnin | noise_1.0x | DMDc_KF_LQR | 68.70 ± 0.00 | 60.61 ± 0.00 |
| ks1d_burnin | noise_1.0x | res_free_exp_sat | 74.38 ± 0.71 | 67.36 ± 1.03 |
| ks1d_burnin | noise_1.0x | res_free_lowrank | 74.46 ± 0.10 | 67.02 ± 1.12 |
| ks1d_burnin | noise_1.0x | res_gru_rssm | 75.89 ± 0.45 | 72.19 ± 1.43 |
| ks1d_burnin | noise_1.0x | res_linear_exact | 70.78 ± 0.00 | 61.70 ± 0.00 |
| ks1d_burnin | noise_1.0x | res_ph_cayley | 74.76 ± 0.04 | 66.50 ± 0.72 |
| ks1d_burnin | noise_1.0x | res_ph_cayley_do | 75.88 ± 0.01 | 72.63 ± 0.22 |
| ks1d_burnin | noise_1.0x | res_ph_no_history | 49.70 ± 2.00 | 23.95 ± 2.17 |
| ks1d_burnin | noise_2.0x | DMDc_KF_LQR | 68.69 ± 0.00 | 60.51 ± 0.00 |
| ks1d_burnin | noise_2.0x | res_free_exp_sat | 74.16 ± 0.64 | 66.85 ± 0.81 |
| ks1d_burnin | noise_2.0x | res_free_lowrank | 74.26 ± 0.15 | 66.46 ± 1.31 |
| ks1d_burnin | noise_2.0x | res_gru_rssm | 75.79 ± 0.40 | 71.97 ± 0.99 |
| ks1d_burnin | noise_2.0x | res_linear_exact | 70.78 ± 0.00 | 61.06 ± 0.00 |
| ks1d_burnin | noise_2.0x | res_ph_cayley | 74.44 ± 0.04 | 66.07 ± 0.81 |
| ks1d_burnin | noise_2.0x | res_ph_cayley_do | 75.63 ± 0.02 | 72.26 ± 0.38 |
| ks1d_burnin | noise_2.0x | res_ph_no_history | 51.57 ± 2.50 | 27.73 ± 3.18 |
| ks1d_burnin | noise_4.0x | DMDc_KF_LQR | 68.49 ± 0.00 | 60.07 ± 0.00 |
| ks1d_burnin | noise_4.0x | res_free_exp_sat | 73.00 ± 0.53 | 65.17 ± 0.58 |
| ks1d_burnin | noise_4.0x | res_free_lowrank | 73.32 ± 0.28 | 64.82 ± 1.67 |
| ks1d_burnin | noise_4.0x | res_gru_rssm | 75.27 ± 0.44 | 71.20 ± 0.89 |
| ks1d_burnin | noise_4.0x | res_linear_exact | 70.23 ± 0.00 | 59.45 ± 0.00 |
| ks1d_burnin | noise_4.0x | res_ph_cayley | 73.12 ± 0.10 | 63.91 ± 0.93 |
| ks1d_burnin | noise_4.0x | res_ph_cayley_do | 74.65 ± 0.12 | 70.69 ± 0.72 |
| ks1d_burnin | noise_4.0x | res_ph_no_history | 57.40 ± 1.90 | 34.57 ± 2.76 |
| ns2d_jets_switch | drift | DMDc_KF_LQR | 30.19 ± 0.09 | 16.31 ± 0.14 |
| ns2d_jets_switch | drift | res_free_exp_sat | 28.89 ± 0.78 | 16.17 ± 1.23 |
| ns2d_jets_switch | drift | res_free_lowrank | 28.84 ± 0.78 | 16.10 ± 1.29 |
| ns2d_jets_switch | drift | res_gru_rssm | 30.02 ± 0.52 | 16.74 ± 0.95 |
| ns2d_jets_switch | drift | res_linear_exact | 30.32 ± 0.00 | 16.89 ± 0.00 |
| ns2d_jets_switch | drift | res_ph_cayley | 29.24 ± 0.73 | 15.80 ± 1.77 |
| ns2d_jets_switch | drift | res_ph_cayley_do | 26.38 ± 1.50 | 10.84 ± 3.83 |
| ns2d_jets_switch | drift | res_ph_no_history | -215.45 ± 10.53 | -489.55 ± 37.34 |
| ns2d_jets_switch | fast_drift | DMDc_KF_LQR | 19.15 ± 0.11 | 3.69 ± 0.27 |
| ns2d_jets_switch | fast_drift | res_free_exp_sat | 18.90 ± 0.70 | 5.06 ± 0.54 |
| ns2d_jets_switch | fast_drift | res_free_lowrank | 18.88 ± 0.70 | 5.08 ± 0.50 |
| ns2d_jets_switch | fast_drift | res_gru_rssm | 19.03 ± 0.70 | 4.66 ± 0.87 |
| ns2d_jets_switch | fast_drift | res_linear_exact | 19.83 ± 0.00 | 5.67 ± 0.00 |
| ns2d_jets_switch | fast_drift | res_ph_cayley | 19.02 ± 0.55 | 5.22 ± 0.17 |
| ns2d_jets_switch | fast_drift | res_ph_cayley_do | 15.43 ± 1.04 | 1.08 ± 2.25 |
| ns2d_jets_switch | fast_drift | res_ph_no_history | -257.62 ± 16.70 | -637.28 ± 19.44 |
| ns2d_jets_switch | jump | DMDc_KF_LQR | 24.86 ± 0.16 | -0.04 ± 0.39 |
| ns2d_jets_switch | jump | res_free_exp_sat | 24.51 ± 0.89 | 1.41 ± 1.12 |
| ns2d_jets_switch | jump | res_free_lowrank | 24.46 ± 0.91 | 1.25 ± 1.22 |
| ns2d_jets_switch | jump | res_gru_rssm | 24.49 ± 0.54 | 1.33 ± 1.66 |
| ns2d_jets_switch | jump | res_linear_exact | 24.87 ± 0.00 | 0.12 ± 0.00 |
| ns2d_jets_switch | jump | res_ph_cayley | 24.87 ± 1.27 | 0.32 ± 3.95 |
| ns2d_jets_switch | jump | res_ph_cayley_do | 20.94 ± 1.57 | -7.16 ± 7.48 |
| ns2d_jets_switch | jump | res_ph_no_history | -191.39 ± 2.08 | -340.06 ± 20.56 |
| ns2d_jets_switch | multi_jump | DMDc_KF_LQR | 25.25 ± 0.14 | 8.13 ± 0.46 |
| ns2d_jets_switch | multi_jump | res_free_exp_sat | 23.72 ± 1.18 | 7.14 ± 0.74 |
| ns2d_jets_switch | multi_jump | res_free_lowrank | 23.68 ± 1.17 | 6.94 ± 0.75 |
| ns2d_jets_switch | multi_jump | res_gru_rssm | 24.40 ± 0.64 | 8.11 ± 0.47 |
| ns2d_jets_switch | multi_jump | res_linear_exact | 25.02 ± 0.00 | 8.51 ± 0.00 |
| ns2d_jets_switch | multi_jump | res_ph_cayley | 24.51 ± 0.67 | 8.74 ± 1.08 |
| ns2d_jets_switch | multi_jump | res_ph_cayley_do | 20.98 ± 0.92 | -0.53 ± 3.60 |
| ns2d_jets_switch | multi_jump | res_ph_no_history | -228.59 ± 2.84 | -428.96 ± 25.77 |
| ns2d_turb_switch | drift | DMDc_KF_LQR | -2.52 ± 0.12 | -22.73 ± 1.35 |
| ns2d_turb_switch | drift | res_free_exp_sat | -5.06 ± 1.40 | -28.02 ± 3.58 |
| ns2d_turb_switch | drift | res_free_lowrank | -5.04 ± 1.43 | -27.99 ± 3.47 |
| ns2d_turb_switch | drift | res_gru_rssm | -12.93 ± 1.93 | -42.77 ± 3.50 |
| ns2d_turb_switch | drift | res_linear_exact | -3.31 ± 0.00 | -23.81 ± 0.00 |
| ns2d_turb_switch | drift | res_ph_cayley | -2.20 ± 0.65 | -22.45 ± 1.75 |
| ns2d_turb_switch | drift | res_ph_cayley_do | -10.99 ± 1.24 | -43.64 ± 3.46 |
| ns2d_turb_switch | drift | res_ph_no_history | -160.50 ± 1.71 | -286.38 ± 6.73 |
| ns2d_turb_switch | fast_drift | DMDc_KF_LQR | 3.07 ± 0.16 | -19.84 ± 0.52 |
| ns2d_turb_switch | fast_drift | res_free_exp_sat | 0.56 ± 0.77 | -24.29 ± 3.21 |
| ns2d_turb_switch | fast_drift | res_free_lowrank | 0.59 ± 0.74 | -24.30 ± 3.33 |
| ns2d_turb_switch | fast_drift | res_gru_rssm | -8.12 ± 1.06 | -45.26 ± 4.16 |
| ns2d_turb_switch | fast_drift | res_linear_exact | 2.28 ± 0.00 | -20.49 ± 0.00 |
| ns2d_turb_switch | fast_drift | res_ph_cayley | 2.72 ± 0.33 | -19.31 ± 1.00 |
| ns2d_turb_switch | fast_drift | res_ph_cayley_do | -4.00 ± 0.35 | -39.66 ± 2.00 |
| ns2d_turb_switch | fast_drift | res_ph_no_history | -168.32 ± 1.27 | -277.80 ± 9.49 |
| ns2d_turb_switch | jump | DMDc_KF_LQR | -4.96 ± 0.05 | -31.90 ± 0.55 |
| ns2d_turb_switch | jump | res_free_exp_sat | -7.89 ± 0.92 | -31.35 ± 2.19 |
| ns2d_turb_switch | jump | res_free_lowrank | -7.95 ± 0.93 | -31.38 ± 2.46 |
| ns2d_turb_switch | jump | res_gru_rssm | -17.30 ± 1.69 | -43.22 ± 5.60 |
| ns2d_turb_switch | jump | res_linear_exact | -6.23 ± 0.00 | -28.76 ± 0.00 |
| ns2d_turb_switch | jump | res_ph_cayley | -5.64 ± 0.52 | -26.96 ± 2.06 |
| ns2d_turb_switch | jump | res_ph_cayley_do | -11.79 ± 1.28 | -40.00 ± 7.23 |
| ns2d_turb_switch | jump | res_ph_no_history | -169.36 ± 0.74 | -279.66 ± 6.40 |
| ns2d_turb_switch | multi_jump | DMDc_KF_LQR | 0.22 ± 0.11 | -11.78 ± 0.47 |
| ns2d_turb_switch | multi_jump | res_free_exp_sat | -2.07 ± 0.93 | -18.55 ± 2.84 |
| ns2d_turb_switch | multi_jump | res_free_lowrank | -2.07 ± 0.90 | -18.65 ± 2.84 |
| ns2d_turb_switch | multi_jump | res_gru_rssm | -13.30 ± 1.79 | -37.30 ± 2.58 |
| ns2d_turb_switch | multi_jump | res_linear_exact | -0.92 ± 0.00 | -15.92 ± 0.00 |
| ns2d_turb_switch | multi_jump | res_ph_cayley | 0.11 ± 0.12 | -13.83 ± 0.43 |
| ns2d_turb_switch | multi_jump | res_ph_cayley_do | -6.59 ± 1.35 | -32.65 ± 3.03 |
| ns2d_turb_switch | multi_jump | res_ph_no_history | -168.93 ± 5.78 | -301.32 ± 4.89 |

### 7.2 Uncertainty-Aware Risk-Sensitive MPC (Val-Selected alpha)
| Env | Method | Variant | Val alpha | ID% | Blk% | Blk W10% | OOD% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | res_linear_exact | risk_sensitive_mpc_val_selected | 0.00 ± 0.00 | 72.41 ± 0.00 | 68.91 ± 0.00 | 61.17 ± 0.00 | 35.05 ± 0.00 |
| ks1d_burnin | res_linear_exact | standard_mpc_alpha0 | 0.00 ± 0.00 | 72.41 ± 0.00 | 68.91 ± 0.00 | 61.17 ± 0.00 | 35.05 ± 0.00 |
| ks1d_burnin | res_ph_cayley | risk_sensitive_mpc_val_selected | 0.00 ± 0.00 | 75.59 ± 0.05 | 73.14 ± 0.05 | 66.41 ± 0.72 | 46.79 ± 0.41 |
| ks1d_burnin | res_ph_cayley | standard_mpc_alpha0 | 0.00 ± 0.00 | 75.59 ± 0.05 | 73.14 ± 0.05 | 66.41 ± 0.72 | 46.79 ± 0.41 |
| ns2d_jets_switch | res_linear_exact | risk_sensitive_mpc_val_selected | 0.00 ± 0.00 | 20.84 ± 0.00 | 18.68 ± 0.00 | 9.30 ± 0.00 | 18.34 ± 0.00 |
| ns2d_jets_switch | res_linear_exact | standard_mpc_alpha0 | 0.00 ± 0.00 | 20.84 ± 0.00 | 18.68 ± 0.00 | 9.30 ± 0.00 | 18.34 ± 0.00 |
| ns2d_jets_switch | res_ph_cayley | risk_sensitive_mpc_val_selected | 0.00 ± 0.00 | 21.05 ± 0.06 | 18.77 ± 0.03 | 9.26 ± 0.07 | 18.29 ± 0.18 |
| ns2d_jets_switch | res_ph_cayley | standard_mpc_alpha0 | 0.00 ± 0.00 | 21.05 ± 0.06 | 18.77 ± 0.03 | 9.26 ± 0.07 | 18.29 ± 0.18 |
| ns2d_turb_switch | res_linear_exact | risk_sensitive_mpc_val_selected | 3.00 ± 1.73 | 2.56 ± 0.01 | 2.67 ± 0.01 | -13.20 ± 0.00 | 1.59 ± 0.02 |
| ns2d_turb_switch | res_linear_exact | standard_mpc_alpha0 | 0.00 ± 0.00 | 2.53 ± 0.00 | 2.67 ± 0.00 | -13.31 ± 0.00 | 1.66 ± 0.00 |
| ns2d_turb_switch | res_ph_cayley | risk_sensitive_mpc_val_selected | 2.00 ± 2.00 | 3.26 ± 0.08 | 3.31 ± 0.08 | -12.44 ± 0.52 | 2.43 ± 0.05 |
| ns2d_turb_switch | res_ph_cayley | standard_mpc_alpha0 | 0.00 ± 0.00 | 3.24 ± 0.06 | 3.30 ± 0.06 | -12.53 ± 0.49 | 2.43 ± 0.05 |

### 7.3 E9 6-Filter Fair Comparison
| Env | Filter | Seeds | ID% | D50% | Blk% | Drift% | Clean L2 | Blk L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | res_ph_cayley | 3 | 75.59 ± 0.05 | 73.56 ± 0.14 | 69.71 ± 0.16 | N/A | 0.0997 ± 0.0048 | 0.1234 ± 0.0022 |
| ks1d_burnin | res_ph_diag_r | 3 | 75.59 ± 0.05 | 73.56 ± 0.14 | 69.71 ± 0.16 | N/A | 0.0997 ± 0.0048 | 0.1234 ± 0.0022 |
| ks1d_burnin | res_ph_fixed_gain | 3 | 66.98 ± 0.95 | 65.68 ± 1.00 | 60.97 ± 0.91 | N/A | 0.3430 ± 0.0557 | 0.4155 ± 0.0697 |
| ks1d_burnin | res_ph_lmmse_alltime | 3 | 73.38 ± 0.18 | 64.03 ± 0.44 | 50.62 ± 0.77 | N/A | 0.1648 ± 0.0000 | 0.3965 ± 0.0000 |
| ks1d_burnin | res_ph_no_history | 3 | 50.55 ± 0.76 | 62.86 ± 0.34 | 44.89 ± 2.39 | N/A | 0.1473 ± 0.0000 | 0.3847 ± 0.0000 |
| ks1d_burnin | single_frame_mlp_alltime | 3 | 68.19 ± 6.62 | 64.20 ± 1.24 | 48.51 ± 2.57 | N/A | 0.1113 ± 0.0036 | 0.3628 ± 0.0027 |
| ns2d_jets_switch | res_ph_cayley | 3 | 21.05 ± 0.06 | 19.99 ± 0.05 | 17.82 ± 0.08 | 20.00 ± 0.19 | 0.5274 ± 0.0040 | 0.5596 ± 0.0035 |
| ns2d_jets_switch | res_ph_diag_r | 3 | 21.17 ± 0.10 | 20.07 ± 0.05 | 18.09 ± 0.06 | 20.35 ± 0.25 | 0.5422 ± 0.0032 | 0.5811 ± 0.0037 |
| ns2d_jets_switch | res_ph_fixed_gain | 3 | -0.07 ± 0.04 | -7.52 ± 1.62 | -0.71 ± 0.17 | -0.65 ± 0.53 | 1.0457 ± 0.0109 | 1.0572 ± 0.0108 |
| ns2d_jets_switch | res_ph_lmmse_alltime | 3 | -27.37 ± 0.35 | -18.61 ± 0.22 | -7.84 ± 0.16 | -38.54 ± 0.24 | 0.6775 ± 0.0001 | 0.8406 ± 0.0000 |
| ns2d_jets_switch | res_ph_no_history | 3 | -125.40 ± 2.09 | -63.33 ± 0.40 | -40.15 ± 0.43 | -106.65 ± 2.09 | 0.7782 ± 0.0001 | 0.8668 ± 0.0001 |
| ns2d_jets_switch | single_frame_mlp_alltime | 3 | -63.44 ± 2.85 | -27.25 ± 3.37 | -32.33 ± 2.38 | -78.09 ± 1.67 | 0.8383 ± 0.0175 | 0.9212 ± 0.0102 |
| ns2d_turb_switch | res_ph_cayley | 3 | 3.24 ± 0.06 | 3.09 ± 0.07 | 2.98 ± 0.05 | 2.39 ± 0.06 | 0.8062 ± 0.0017 | 0.8216 ± 0.0026 |
| ns2d_turb_switch | res_ph_diag_r | 3 | 2.59 ± 0.03 | 2.75 ± 0.07 | 2.33 ± 0.04 | 2.24 ± 0.05 | 0.8232 ± 0.0021 | 0.8374 ± 0.0031 |
| ns2d_turb_switch | res_ph_fixed_gain | 3 | 5.57 ± 0.05 | 4.55 ± 0.04 | 4.87 ± 0.05 | 5.15 ± 0.04 | 0.9163 ± 0.0017 | 0.9272 ± 0.0006 |
| ns2d_turb_switch | res_ph_lmmse_alltime | 3 | -62.56 ± 0.83 | -27.02 ± 0.54 | -29.75 ± 0.35 | -60.11 ± 0.40 | 0.8621 ± 0.0002 | 0.9241 ± 0.0002 |
| ns2d_turb_switch | res_ph_no_history | 3 | -90.06 ± 1.37 | -38.78 ± 0.86 | -42.97 ± 0.95 | -84.68 ± 0.91 | 0.8670 ± 0.0001 | 0.9249 ± 0.0001 |
| ns2d_turb_switch | single_frame_mlp_alltime | 3 | -94.69 ± 2.00 | -48.68 ± 0.89 | -54.60 ± 0.67 | -96.04 ± 1.41 | 0.9186 ± 0.0014 | 0.9528 ± 0.0004 |

## 8. E10 (Sample Efficiency) & E13 (Capacity & Galerkin Rank)

### 8.1 E10 Sample Efficiency Curve
| Env | N_train | Method | Seeds | ID% | OOD% |
| --- | --- | --- | --- | --- | --- |
| ks1d_burnin | 50 | res_free_exp_nosat | 3 | 74.68 ± 0.16 | 27.67 ± 2.59 |
| ks1d_burnin | 50 | res_gru_rssm | 3 | 75.80 ± 0.14 | 35.69 ± 8.87 |
| ks1d_burnin | 50 | res_linear_exact | 1 | 74.28 ± 0.00 | 21.18 ± 0.00 |
| ks1d_burnin | 50 | res_ph_cayley | 3 | 74.68 ± 0.06 | 28.38 ± 1.61 |
| ks1d_burnin | 100 | res_free_exp_nosat | 3 | 74.28 ± 0.32 | 39.84 ± 2.52 |
| ks1d_burnin | 100 | res_gru_rssm | 3 | 75.42 ± 0.30 | 43.18 ± 0.71 |
| ks1d_burnin | 100 | res_linear_exact | 1 | 74.11 ± 0.00 | 28.74 ± 0.00 |
| ks1d_burnin | 100 | res_ph_cayley | 3 | 74.04 ± 0.04 | 44.41 ± 1.96 |
| ks1d_burnin | 200 | res_free_exp_nosat | 3 | 73.59 ± 0.45 | 44.34 ± 3.52 |
| ks1d_burnin | 200 | res_gru_rssm | 3 | 77.09 ± 0.41 | 54.52 ± 3.90 |
| ks1d_burnin | 200 | res_linear_exact | 1 | 72.28 ± 0.00 | 30.78 ± 0.00 |
| ks1d_burnin | 200 | res_ph_cayley | 3 | 74.20 ± 0.26 | 38.94 ± 5.84 |
| ks1d_burnin | 400 | res_free_exp_nosat | 3 | 75.94 ± 0.53 | 46.04 ± 6.55 |
| ks1d_burnin | 400 | res_gru_rssm | 3 | 76.13 ± 0.54 | 60.78 ± 2.48 |
| ks1d_burnin | 400 | res_linear_exact | 1 | 72.41 ± 0.00 | 35.05 ± 0.00 |
| ks1d_burnin | 400 | res_ph_cayley | 3 | 75.59 ± 0.05 | 46.79 ± 0.41 |
| ns2d_jets_switch | 50 | res_free_exp_nosat | 3 | 7.86 ± 0.18 | 1.19 ± 0.12 |
| ns2d_jets_switch | 50 | res_gru_rssm | 3 | 6.60 ± 1.80 | 0.17 ± 2.06 |
| ns2d_jets_switch | 50 | res_linear_exact | 1 | 8.20 ± 0.00 | 2.25 ± 0.00 |
| ns2d_jets_switch | 50 | res_ph_cayley | 3 | 8.99 ± 0.61 | 3.14 ± 0.13 |
| ns2d_jets_switch | 100 | res_free_exp_nosat | 3 | 17.11 ± 0.67 | 14.04 ± 0.63 |
| ns2d_jets_switch | 100 | res_gru_rssm | 3 | 17.20 ± 0.29 | 14.29 ± 0.22 |
| ns2d_jets_switch | 100 | res_linear_exact | 1 | 17.49 ± 0.00 | 14.57 ± 0.00 |
| ns2d_jets_switch | 100 | res_ph_cayley | 3 | 17.75 ± 0.16 | 14.60 ± 0.10 |
| ns2d_jets_switch | 200 | res_free_exp_nosat | 3 | 19.94 ± 0.10 | 17.29 ± 0.08 |
| ns2d_jets_switch | 200 | res_gru_rssm | 3 | 19.57 ± 0.32 | 16.83 ± 0.40 |
| ns2d_jets_switch | 200 | res_linear_exact | 1 | 19.95 ± 0.00 | 17.27 ± 0.00 |
| ns2d_jets_switch | 200 | res_ph_cayley | 3 | 19.96 ± 0.19 | 16.90 ± 0.13 |
| ns2d_jets_switch | 256 | res_free_exp_nosat | 3 | 20.46 ± 0.44 | 17.95 ± 0.53 |
| ns2d_jets_switch | 256 | res_gru_rssm | 3 | 20.13 ± 0.71 | 17.65 ± 0.66 |
| ns2d_jets_switch | 256 | res_linear_exact | 1 | 20.84 ± 0.00 | 18.34 ± 0.00 |
| ns2d_jets_switch | 256 | res_ph_cayley | 3 | 21.05 ± 0.06 | 18.29 ± 0.18 |
| ns2d_turb_switch | 50 | res_free_exp_nosat | 3 | -0.00 ± 0.06 | -0.78 ± 0.27 |
| ns2d_turb_switch | 50 | res_gru_rssm | 3 | -4.96 ± 1.89 | -6.04 ± 1.94 |
| ns2d_turb_switch | 50 | res_linear_exact | 1 | 0.03 ± 0.00 | -0.59 ± 0.00 |
| ns2d_turb_switch | 50 | res_ph_cayley | 3 | 0.21 ± 0.10 | -0.50 ± 0.25 |
| ns2d_turb_switch | 100 | res_free_exp_nosat | 3 | 1.89 ± 0.07 | 0.74 ± 0.31 |
| ns2d_turb_switch | 100 | res_gru_rssm | 3 | -3.82 ± 0.65 | -5.77 ± 0.43 |
| ns2d_turb_switch | 100 | res_linear_exact | 1 | 2.42 ± 0.00 | 1.57 ± 0.00 |
| ns2d_turb_switch | 100 | res_ph_cayley | 3 | 2.58 ± 0.10 | 1.47 ± 0.15 |
| ns2d_turb_switch | 200 | res_free_exp_nosat | 3 | 1.52 ± 0.25 | 0.43 ± 0.13 |
| ns2d_turb_switch | 200 | res_gru_rssm | 3 | -4.25 ± 0.66 | -6.73 ± 0.35 |
| ns2d_turb_switch | 200 | res_linear_exact | 1 | 2.08 ± 0.00 | 1.00 ± 0.00 |
| ns2d_turb_switch | 200 | res_ph_cayley | 3 | 2.02 ± 0.16 | 1.64 ± 0.41 |
| ns2d_turb_switch | 400 | res_free_exp_nosat | 3 | 2.28 ± 0.50 | 1.09 ± 0.28 |
| ns2d_turb_switch | 400 | res_gru_rssm | 3 | -3.60 ± 0.64 | -4.58 ± 0.71 |
| ns2d_turb_switch | 400 | res_linear_exact | 1 | 2.53 ± 0.00 | 1.66 ± 0.00 |
| ns2d_turb_switch | 400 | res_ph_cayley | 3 | 3.24 ± 0.06 | 2.43 ± 0.05 |

### 8.2 E13 Capacity & Galerkin Rank Sweep
| Env | d | kj/kr | Method | Params | ID% | OOD% |
| --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | 32 | 128/32 | res_ph_cayley | 32131 | 75.92 ± 0.33 | 49.93 ± 1.04 |
| ks1d_burnin | 32 | 32/8 | res_ph_cayley | 20611 | 75.47 ± 0.25 | 47.09 ± 4.93 |
| ks1d_burnin | 32 | 48/24 | res_free_exp_nosat | 23683 | 75.94 ± 0.47 | 46.04 ± 5.86 |
| ks1d_burnin | 32 | 48/24 | res_ph_cayley | 23683 | 75.59 ± 0.04 | 46.79 ± 0.37 |
| ks1d_burnin | 32 | 96/24 | res_ph_cayley | 28291 | 75.61 ± 0.25 | 53.41 ± 0.51 |
| ks1d_burnin | 32 | None/None | res_linear_exact | 16771 | 72.41 ± 0.00 | 35.05 ± 0.00 |
| ks1d_burnin | 128 | 64/32 | res_free_exp_nosat | 78211 | 75.32 ± 0.07 | 52.66 ± 0.70 |
| ks1d_burnin | 128 | 64/32 | res_ph_cayley | 78211 | 75.18 ± 0.20 | 52.90 ± 3.55 |
| ks1d_burnin | 128 | None/None | res_linear_exact | 41347 | 72.13 ± 0.00 | 35.78 ± 0.00 |
| ns2d_turb_switch | 32 | 48/24 | res_free_exp_nosat | 23683 | -0.41 ± 0.45 | -1.87 ± 0.72 |
| ns2d_turb_switch | 32 | 48/24 | res_ph_cayley | 23683 | 0.28 ± 0.29 | -1.01 ± 0.54 |
| ns2d_turb_switch | 32 | None/None | res_linear_exact | 16771 | 0.40 ± 0.00 | -1.05 ± 0.00 |
| ns2d_turb_switch | 48 | 128/32 | res_ph_cayley | 43907 | 3.24 ± 0.14 | 2.55 ± 0.17 |
| ns2d_turb_switch | 48 | 32/8 | res_ph_cayley | 26627 | 3.06 ± 0.04 | 2.44 ± 0.24 |
| ns2d_turb_switch | 48 | 64/32 | res_free_exp_nosat | 34691 | 2.28 ± 0.50 | 1.09 ± 0.28 |
| ns2d_turb_switch | 48 | 64/32 | res_ph_cayley | 34691 | 3.24 ± 0.06 | 2.43 ± 0.05 |
| ns2d_turb_switch | 48 | 96/24 | res_ph_cayley | 38147 | 3.18 ± 0.03 | 2.36 ± 0.13 |
| ns2d_turb_switch | 48 | None/None | res_linear_exact | 20867 | 2.53 ± 0.00 | 1.66 ± 0.00 |
| ns2d_turb_switch | 128 | 64/32 | res_free_exp_nosat | 78211 | 3.78 ± 0.15 | 2.29 ± 0.22 |
| ns2d_turb_switch | 128 | 64/32 | res_ph_cayley | 78211 | 4.44 ± 0.03 | 3.59 ± 0.11 |
| ns2d_turb_switch | 128 | None/None | res_linear_exact | 41347 | 3.89 ± 0.00 | 2.76 ± 0.00 |

## 9. E11 (External ControlGym v2) & E14 (Legacy Burgers1D / NS2D-Jets)

### 9.1 ControlGym v2 Benchmark
| Env | H | Sensors | Method | Seeds | ID% | D50% | Blk% | Worst10% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 100 | partial4 | fixed_const | 1 | 8.53 ± 0.00 | 8.53 | 8.53 | -1.61 |
| allen_cahn | 100 | partial4 | train_fitted_const | 1 | 8.53 ± 0.00 | 8.53 | 8.53 | -1.61 |
| allen_cahn | 100 | partial4 | DMDc_KF_LQR_Hmatch | 1 | 18.95 ± 0.00 | 17.41 | 17.24 | 6.26 |
| allen_cahn | 100 | partial4 | DMDc_KF_LQR_Hfull | 1 | 18.05 ± 0.00 | 17.40 | 16.69 | 6.64 |
| allen_cahn | 100 | partial4 | res_linear_exact | 1 | 18.98 ± 0.00 | 17.59 | 17.62 | 6.74 |
| allen_cahn | 100 | partial4 | res_ph_cayley | 3 | 17.39 ± 0.09 | 16.23 | 15.90 | 3.86 |
| allen_cahn | 100 | partial4 | res_ph_exp_nosat | 3 | 17.39 ± 0.09 | 16.23 | 15.90 | 3.86 |
| allen_cahn | 100 | partial4 | res_free_exp_sat | 3 | 16.44 ± 0.19 | 15.56 | 14.82 | 1.98 |
| allen_cahn | 100 | partial4 | res_free_lowrank | 3 | 16.45 ± 0.18 | 15.56 | 14.82 | 1.98 |
| allen_cahn | 100 | partial4 | res_gru_rssm | 3 | 18.90 ± 0.26 | 17.52 | 17.46 | 6.67 |
| allen_cahn | 100 | partial4 | fno_mpc | 3 | -3.06 ± 4.04 | -1.04 | -1.66 | -18.07 |
| allen_cahn | 20 | full | fixed_const | 1 | 13.75 ± 0.00 | 13.75 | 13.75 | 4.86 |
| allen_cahn | 20 | full | train_fitted_const | 1 | 13.75 ± 0.00 | 13.75 | 13.75 | 4.86 |
| allen_cahn | 20 | full | DMDc_KF_LQR_Hmatch | 1 | 16.50 ± 0.00 | 15.87 | 16.10 | 11.61 |
| allen_cahn | 20 | full | DMDc_KF_LQR_Hfull | 1 | 16.31 ± 0.00 | 15.67 | 15.91 | 11.44 |
| allen_cahn | 20 | full | res_linear_exact | 1 | 16.45 ± 0.00 | 15.79 | 15.97 | 11.54 |
| allen_cahn | 20 | full | res_ph_cayley | 3 | 16.34 ± 0.04 | 15.69 | 15.87 | 11.09 |
| allen_cahn | 20 | full | res_ph_exp_nosat | 3 | 16.33 ± 0.05 | 15.69 | 15.87 | 11.08 |
| allen_cahn | 20 | full | res_free_exp_sat | 3 | 16.28 ± 0.03 | 15.65 | 15.82 | 10.97 |
| allen_cahn | 20 | full | res_free_lowrank | 3 | 16.28 ± 0.03 | 15.65 | 15.82 | 10.94 |
| allen_cahn | 20 | full | res_gru_rssm | 3 | 15.05 ± 1.52 | 14.26 | 14.50 | 9.97 |
| allen_cahn | 20 | full | fno_mpc | 3 | 10.36 ± 0.37 | 7.98 | 9.32 | 4.11 |
| allen_cahn_sym | 20 | full | fixed_const | 1 | -5.62 ± 0.00 | -5.62 | -5.62 | -29.33 |
| allen_cahn_sym | 20 | full | train_fitted_const | 1 | -0.99 ± 0.00 | -0.99 | -0.99 | -8.83 |
| allen_cahn_sym | 20 | full | DMDc_KF_LQR_Hmatch | 1 | 13.57 ± 0.00 | 12.27 | 13.25 | 7.67 |
| allen_cahn_sym | 20 | full | DMDc_KF_LQR_Hfull | 1 | 11.71 ± 0.00 | 10.96 | 11.41 | 6.38 |
| allen_cahn_sym | 20 | full | res_linear_exact | 1 | 16.67 ± 0.00 | 15.02 | 16.30 | 13.99 |
| allen_cahn_sym | 20 | full | res_ph_cayley | 3 | 16.72 ± 0.03 | 15.03 | 16.35 | 13.95 |
| allen_cahn_sym | 20 | full | res_ph_exp_nosat | 3 | 16.70 ± 0.01 | 15.02 | 16.33 | 13.75 |
| allen_cahn_sym | 20 | full | res_free_exp_sat | 3 | 16.73 ± 0.02 | 15.05 | 16.37 | 13.93 |
| allen_cahn_sym | 20 | full | res_free_lowrank | 3 | 16.72 ± 0.02 | 15.03 | 16.35 | 13.88 |
| allen_cahn_sym | 20 | full | res_gru_rssm | 3 | 12.59 ± 2.01 | 11.40 | 12.18 | 7.98 |
| allen_cahn_sym | 20 | full | fno_mpc | 3 | 5.52 ± 2.67 | 2.49 | 4.32 | -3.71 |
| burgers | 100 | full | fixed_const | 1 | -1234.62 ± 0.00 | -1234.62 | -1234.62 | -1891.70 |
| burgers | 100 | full | train_fitted_const | 1 | 0.00 ± 0.00 | 0.00 | 0.00 | 0.00 |
| burgers | 100 | full | DMDc_KF_LQR_Hmatch | 1 | 80.18 ± 0.00 | 75.69 | 79.40 | 74.13 |
| burgers | 100 | full | DMDc_KF_LQR_Hfull | 1 | 80.17 ± 0.00 | 75.69 | 79.39 | 74.12 |
| burgers | 100 | full | res_linear_exact | 1 | 80.19 ± 0.00 | 75.71 | 79.43 | 73.80 |
| burgers | 100 | full | res_ph_cayley | 3 | 81.20 ± 0.03 | 76.62 | 80.59 | 75.28 |
| burgers | 100 | full | res_ph_exp_nosat | 3 | 81.20 ± 0.03 | 76.62 | 80.59 | 75.28 |
| burgers | 100 | full | res_free_exp_sat | 3 | 81.11 ± 0.05 | 76.52 | 80.48 | 75.03 |
| burgers | 100 | full | res_free_lowrank | 3 | 81.11 ± 0.05 | 76.53 | 80.48 | 75.03 |
| burgers | 100 | full | res_gru_rssm | 3 | 79.46 ± 0.54 | 74.52 | 78.40 | 72.88 |
| burgers | 100 | full | fno_mpc | 3 | 41.06 ± 1.19 | 28.44 | 52.91 | 26.24 |
| burgers | 20 | full | fixed_const | 1 | -86.28 ± 0.00 | -86.28 | -86.28 | -185.08 |
| burgers | 20 | full | train_fitted_const | 1 | 0.00 ± 0.00 | 0.00 | 0.00 | 0.00 |
| burgers | 20 | full | DMDc_KF_LQR_Hmatch | 1 | 56.29 ± 0.00 | 47.65 | 52.69 | 40.89 |
| burgers | 20 | full | DMDc_KF_LQR_Hfull | 1 | 56.29 ± 0.00 | 47.65 | 52.69 | 40.89 |
| burgers | 20 | full | res_linear_exact | 1 | 56.36 ± 0.00 | 47.65 | 52.82 | 40.82 |
| burgers | 20 | full | res_ph_cayley | 3 | 57.75 ± 0.04 | 48.46 | 54.75 | 41.66 |
| burgers | 20 | full | res_ph_exp_nosat | 3 | 57.75 ± 0.03 | 48.46 | 54.75 | 41.66 |
| burgers | 20 | full | res_free_exp_sat | 3 | 57.72 ± 0.05 | 48.43 | 54.73 | 41.70 |
| burgers | 20 | full | res_free_lowrank | 3 | 57.72 ± 0.05 | 48.42 | 54.73 | 41.70 |
| burgers | 20 | full | res_gru_rssm | 3 | 52.80 ± 0.46 | 44.72 | 49.23 | 38.63 |
| burgers | 20 | full | fno_mpc | 3 | 38.28 ± 0.44 | 25.10 | 38.32 | 22.59 |
| kuramoto_sivashinsky | 100 | partial4 | fixed_const | 1 | -2899.06 ± 0.00 | -2899.06 | -2899.06 | -3142.35 |
| kuramoto_sivashinsky | 100 | partial4 | train_fitted_const | 1 | 0.00 ± 0.00 | 0.00 | 0.00 | 0.00 |
| kuramoto_sivashinsky | 100 | partial4 | DMDc_KF_LQR_Hmatch | 1 | -1.82 ± 0.00 | -1.91 | -2.25 | -14.03 |
| kuramoto_sivashinsky | 100 | partial4 | DMDc_KF_LQR_Hfull | 1 | -2.60 ± 0.00 | -1.68 | -2.71 | -15.78 |
| kuramoto_sivashinsky | 100 | partial4 | res_linear_exact | 1 | -2.73 ± 0.00 | -3.14 | -3.60 | -15.15 |
| kuramoto_sivashinsky | 100 | partial4 | res_ph_cayley | 3 | -2.67 ± 1.11 | -3.05 | -2.03 | -12.92 |
| kuramoto_sivashinsky | 100 | partial4 | res_ph_exp_nosat | 3 | -2.70 ± 0.85 | -3.12 | -1.90 | -12.94 |
| kuramoto_sivashinsky | 100 | partial4 | res_free_exp_sat | 3 | -2.27 ± 0.24 | -2.69 | -1.09 | -10.94 |
| kuramoto_sivashinsky | 100 | partial4 | res_free_lowrank | 3 | -2.29 ± 0.25 | -2.55 | -1.11 | -11.38 |
| kuramoto_sivashinsky | 100 | partial4 | res_gru_rssm | 3 | -2.53 ± 0.96 | -2.32 | -2.30 | -14.50 |
| kuramoto_sivashinsky | 100 | partial4 | fno_mpc | 3 | -112.21 ± 10.48 | -87.58 | -99.84 | -143.41 |
| kuramoto_sivashinsky | 20 | full | fixed_const | 1 | -409.28 ± 0.00 | -409.28 | -409.28 | -488.50 |
| kuramoto_sivashinsky | 20 | full | train_fitted_const | 1 | 0.00 ± 0.00 | 0.00 | 0.00 | 0.00 |
| kuramoto_sivashinsky | 20 | full | DMDc_KF_LQR_Hmatch | 1 | 0.18 ± 0.00 | 0.93 | 1.57 | -11.52 |
| kuramoto_sivashinsky | 20 | full | DMDc_KF_LQR_Hfull | 1 | 0.22 ± 0.00 | 0.96 | 1.61 | -11.45 |
| kuramoto_sivashinsky | 20 | full | res_linear_exact | 1 | 0.35 ± 0.00 | 0.11 | 0.60 | -4.83 |
| kuramoto_sivashinsky | 20 | full | res_ph_cayley | 3 | -3.79 ± 0.50 | -2.35 | -2.94 | -12.64 |
| kuramoto_sivashinsky | 20 | full | res_ph_exp_nosat | 3 | -3.83 ± 0.52 | -2.37 | -2.93 | -12.71 |
| kuramoto_sivashinsky | 20 | full | res_free_exp_sat | 3 | -5.13 ± 1.41 | -3.40 | -2.56 | -22.05 |
| kuramoto_sivashinsky | 20 | full | res_free_lowrank | 3 | -5.02 ± 1.43 | -3.31 | -2.65 | -21.89 |
| kuramoto_sivashinsky | 20 | full | res_gru_rssm | 3 | -4.32 ± 1.24 | -2.90 | -3.18 | -20.00 |
| kuramoto_sivashinsky | 20 | full | fno_mpc | 3 | -91.29 ± 30.68 | -82.10 | -103.66 | -141.03 |
| kuramoto_sivashinsky | 20 | partial4 | fixed_const | 1 | -409.28 ± 0.00 | -409.28 | -409.28 | -488.50 |
| kuramoto_sivashinsky | 20 | partial4 | train_fitted_const | 1 | 0.00 ± 0.00 | 0.00 | 0.00 | 0.00 |
| kuramoto_sivashinsky | 20 | partial4 | DMDc_KF_LQR_Hmatch | 1 | -0.20 ± 0.00 | 0.02 | 0.17 | -5.23 |
| kuramoto_sivashinsky | 20 | partial4 | DMDc_KF_LQR_Hfull | 1 | -0.18 ± 0.00 | 0.06 | 0.19 | -5.33 |
| kuramoto_sivashinsky | 20 | partial4 | res_linear_exact | 1 | -0.83 ± 0.00 | -0.68 | -0.51 | -4.11 |
| kuramoto_sivashinsky | 20 | partial4 | res_ph_cayley | 3 | -1.28 ± 0.29 | -1.14 | -0.96 | -6.68 |
| kuramoto_sivashinsky | 20 | partial4 | res_ph_exp_nosat | 3 | -1.28 ± 0.27 | -1.15 | -0.95 | -6.68 |
| kuramoto_sivashinsky | 20 | partial4 | res_free_exp_sat | 3 | -2.78 ± 0.57 | -2.28 | -1.74 | -9.52 |
| kuramoto_sivashinsky | 20 | partial4 | res_free_lowrank | 3 | -2.70 ± 0.45 | -2.31 | -1.76 | -9.44 |
| kuramoto_sivashinsky | 20 | partial4 | res_gru_rssm | 3 | -3.49 ± 0.76 | -3.15 | -2.66 | -12.13 |
| kuramoto_sivashinsky | 20 | partial4 | fno_mpc | 3 | -103.61 ± 18.28 | -75.79 | -95.54 | -187.33 |

### 9.2 E14 Legacy Burgers1D / NS2D-Jets
| Env | Method | Seeds | ID% | D50% | Blk% | OOD% |
| --- | --- | --- | --- | --- | --- | --- |
| burgers1d | DMDc_KF_LQR | classic | 58.19 | 57.44 | N/A | 59.78 |
| burgers1d | res_free_lowrank | 3 | 58.33 ± 0.00 | 57.63 ± 0.00 | N/A | 60.00 ± 0.01 |
| burgers1d | res_gru_rssm | 3 | 57.93 ± 0.00 | 57.30 ± 0.02 | N/A | 59.53 ± 0.04 |
| burgers1d | res_linear_exact | 1 | 58.26 ± 0.00 | 57.57 ± 0.00 | N/A | 59.92 ± 0.00 |
| burgers1d | res_ph_cayley | 3 | 58.31 ± 0.00 | 57.62 ± 0.00 | N/A | 59.99 ± 0.00 |
| ns2d_jets | DMDc_KF_LQR | classic | 21.69 | 21.03 | N/A | 24.36 |
| ns2d_jets | res_free_lowrank | 3 | 19.26 ± 0.50 | 18.04 ± 0.39 | N/A | 21.33 ± 0.66 |
| ns2d_jets | res_gru_rssm | 3 | 16.88 ± 0.34 | 15.58 ± 0.43 | N/A | 20.29 ± 0.30 |
| ns2d_jets | res_linear_exact | 1 | 19.79 ± 0.00 | 18.37 ± 0.00 | N/A | 21.79 ± 0.00 |
| ns2d_jets | res_ph_cayley | 3 | 20.38 ± 0.07 | 18.80 ± 0.06 | N/A | 22.43 ± 0.05 |

### 9.3 E14 PDEBench Matched Protocol
| Method | Seeds | OpenLoop L2 | Sparse8 Prior L2 | Sparse8 Post L2 | Assim Gain% | Spec Err |
| --- | --- | --- | --- | --- | --- | --- |
| POD_DMDc_KF | 1 | 1.4571 | 1.5625 | 1.5496 | 0.82 | 4.422 |
| frame_interp | 1 | 1.4065 | 0.2804 | 0.2541 | 9.38 | 3.153 |
| persistence | 1 | 1.4065 | 0.2570 | 0.2541 | 1.16 | 3.153 |
| res_free_lowrank | 3 | 1578.9720 | 9541.8780 | 9794.0776 | -2.64 | 15.767 |
| res_gru_rssm | 3 | 1.4537 | 2.5104 | 2.5291 | -0.74 | 6.441 |
| res_linear_exact | 1 | 1.5144 | 2.0616 | 2.0595 | 0.10 | 5.944 |
| res_ph_cayley | 3 | 1.7028 | 2.4140 | 2.4992 | -3.53 | 7.079 |
| zero_field | 1 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.177 |

## 10. Figure 1–4 Structured Data Inventory

| Figure Artifact | Files Found | Filename |
| --- | --- | --- |
| Figure 1 (H=100 Switching+Blackout Timeline) | 9 | figure1_timeline.json |
| Figure 2 (Radial Energy Spectra) | 9 | figure2_spectra.json |
| Figure 3 (Shared-State MPC Regret Scatter) | 9 | figure3_regret_scatter.json |
| Figure 4 (Amp/Mu x Blackout Heatmap) | 9 | figure4_heatmap.json |
