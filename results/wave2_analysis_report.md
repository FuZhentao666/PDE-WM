# Wave-2 Experimental Results, Convergence & Fairness Audit

- Wave-1 runs loaded: `48` across `24` `(env, method)` pairs
- Wave-2 runs loaded: `72` across `24` `(env, method)` pairs

## 0. Wave-2 Dataset & Matched-Budget Accounting (`data/generated_v2`)

| env | spatial_shape | horizon | train_100 | train_95 + pert_5 | solver_steps | num_sensors | ood_param |
| --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | [128] | 20 | 400 | 380 + 200 pairs (eps=0.05) | 8000 | 8 | 0.004 |
| ks1d | [128] | 20 | 400 | 380 + 200 pairs (eps=0.05) | 8000 | 8 | 0.121 |
| ns2d_turb | [64, 64] | 16 | 400 | 380 + 160 pairs (eps=0.05) | 6400 | 16 | 250.0 |

## 1. Wave-2 3-Seed Main Results

### 1A. Full Unified Table

| env | method | seeds | id_gain% | zs_energy% | zs_goal% | drop50% | ood_gain% | grad_cos | grad_pearson | blowup_100 | ms/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | `act_jepa` | 3 | 55.56 ± 0.52 | 74.45 ± 0.25 | 15.20 ± 0.73 | 55.53 ± 0.88 | 49.64 ± 0.89 | 0.901 ± 0.008 | 0.909 ± 0.007 | 0.000 ± 0.000 | 39.2 ± 4.7 |
| burgers1d | `fno_mpc` | 3 | -6.95 ± 1.40 | 20.32 ± 3.77 | -13.59 ± 5.17 | -6.91 ± 1.88 | -11.90 ± 0.84 | 0.119 ± 0.008 | 0.083 ± 0.005 | 0.000 ± 0.000 | 103.1 ± 15.3 |
| burgers1d | `lewm_pde` | 3 | 28.24 ± 10.82 | 54.10 ± 15.21 | -4.72 ± 6.70 | 28.29 ± 11.08 | 25.68 ± 8.42 | 0.692 ± 0.072 | 0.766 ± 0.034 | 0.000 ± 0.000 | 46.7 ± 4.4 |
| burgers1d | `pdejepa_act` | 3 | 32.59 ± 1.93 | -6.91 ± 15.38 | -226.02 ± 68.89 | 33.75 ± 1.85 | 25.96 ± 6.01 | 0.657 ± 0.025 | 0.705 ± 0.025 | 0.000 ± 0.000 | 39.7 ± 14.9 |
| burgers1d | `ph_dreamer_rk4` | 3 | 54.85 ± 1.26 | 15.60 ± 47.73 | -10.47 ± 4.16 | 45.45 ± 10.21 | 51.47 ± 0.89 | 0.985 ± 0.007 | 0.951 ± 0.022 | 0.000 ± 0.000 | 119.1 ± 4.9 |
| burgers1d | `ph_wm_cayley` | 3 | 54.36 ± 1.98 | 16.23 ± 46.63 | -11.35 ± 5.05 | 45.01 ± 11.55 | 51.18 ± 1.45 | 0.984 ± 0.009 | 0.954 ± 0.027 | 0.000 ± 0.000 | 124.5 ± 46.1 |
| burgers1d | `platent_reactive` | 3 | 1.63 ± 0.71 | -7.40 ± 4.02 | -4.26 ± 0.69 | 1.41 ± 0.44 | 1.53 ± 0.58 | 0.882 ± 0.021 | 0.903 ± 0.020 | 0.000 ± 0.000 | 0.1 ± 0.0 |
| burgers1d | `unconstrained_rssm` | 3 | 46.38 ± 2.34 | 57.62 ± 7.00 | 1.95 ± 0.18 | 41.60 ± 2.95 | 44.55 ± 1.96 | 0.884 ± 0.073 | 0.890 ± 0.044 | 0.000 ± 0.000 | 13.6 ± 1.7 |
| ks1d | `act_jepa` | 3 | 93.18 ± 0.43 | 97.34 ± 0.25 | 66.79 ± 0.40 | 93.38 ± 0.38 | 90.12 ± 0.09 | 0.876 ± 0.006 | 0.866 ± 0.008 | 0.000 ± 0.000 | 44.6 ± 16.5 |
| ks1d | `fno_mpc` | 3 | -219.58 ± 48.29 | -936.60 ± 370.46 | -108.91 ± 3.80 | -219.31 ± 46.67 | -247.19 ± 81.62 | -0.199 ± 0.069 | -0.226 ± 0.118 | 0.083 ± 0.144 | 156.5 ± 39.2 |
| ks1d | `lewm_pde` | 3 | 76.54 ± 2.23 | 88.07 ± 1.84 | 59.72 ± 2.04 | 76.47 ± 2.06 | 70.99 ± 2.82 | 0.725 ± 0.007 | 0.733 ± 0.004 | 0.000 ± 0.000 | 40.0 ± 8.9 |
| ks1d | `pdejepa_act` | 3 | 28.73 ± 51.10 | 77.06 ± 9.72 | -22.33 ± 22.21 | 29.48 ± 48.47 | 21.15 ± 51.93 | 0.581 ± 0.101 | 0.606 ± 0.058 | 0.000 ± 0.000 | 34.6 ± 6.5 |
| ks1d | `ph_dreamer_rk4` | 3 | 85.49 ± 0.98 | 92.98 ± 1.14 | 58.44 ± 0.73 | 74.39 ± 3.07 | 78.59 ± 2.52 | 0.969 ± 0.004 | 0.969 ± 0.003 | 0.000 ± 0.000 | 116.9 ± 20.7 |
| ks1d | `ph_wm_cayley` | 3 | 85.44 ± 1.07 | 92.93 ± 1.11 | 58.34 ± 0.89 | 74.32 ± 3.31 | 78.61 ± 2.56 | 0.970 ± 0.004 | 0.970 ± 0.003 | 0.000 ± 0.000 | 144.5 ± 25.2 |
| ks1d | `platent_reactive` | 3 | 3.88 ± 2.63 | 6.59 ± 5.70 | -1.12 ± 1.03 | 4.87 ± 1.53 | 3.09 ± 4.68 | 0.863 ± 0.013 | 0.887 ± 0.017 | 0.000 ± 0.000 | 0.1 ± 0.0 |
| ks1d | `unconstrained_rssm` | 3 | 65.40 ± 10.16 | 91.77 ± 1.38 | 53.35 ± 0.68 | 30.45 ± 17.73 | 39.25 ± 14.79 | 0.872 ± 0.021 | 0.891 ± 0.024 | 0.000 ± 0.000 | 13.6 ± 1.3 |
| ns2d_turb | `act_jepa` | 3 | 35.50 ± 2.08 | 68.97 ± 2.82 | 4.76 ± 8.47 | 35.64 ± 2.04 | 36.08 ± 2.57 | 0.795 ± 0.078 | 0.889 ± 0.017 | 0.000 ± 0.000 | 82.3 ± 4.7 |
| ns2d_turb | `fno_mpc` | 3 | 24.78 ± 1.77 | 51.92 ± 2.01 | -74.20 ± 11.98 | 25.93 ± 2.85 | 24.89 ± 2.12 | 0.874 ± 0.004 | 0.817 ± 0.002 | 0.875 ± 0.217 | 630.6 ± 9.3 |
| ns2d_turb | `lewm_pde` | 3 | -10.29 ± 5.31 | -51.66 ± 48.77 | -83.33 ± 11.37 | -11.61 ± 7.35 | -14.09 ± 2.68 | 0.691 ± 0.069 | 0.599 ± 0.031 | 0.000 ± 0.000 | 79.9 ± 12.0 |
| ns2d_turb | `pdejepa_act` | 3 | -17.59 ± 22.68 | -93.84 ± 94.68 | -111.15 ± 42.66 | -17.69 ± 21.59 | -28.63 ± 36.46 | 0.660 ± 0.186 | 0.573 ± 0.152 | 0.000 ± 0.000 | 72.3 ± 17.3 |
| ns2d_turb | `ph_dreamer_rk4` | 3 | 37.90 ± 0.22 | 71.86 ± 0.24 | 22.78 ± 0.29 | 37.72 ± 0.31 | 38.70 ± 0.28 | 0.947 ± 0.008 | 0.923 ± 0.015 | 0.000 ± 0.000 | 232.1 ± 21.2 |
| ns2d_turb | `ph_wm_cayley` | 3 | 37.90 ± 0.32 | 71.85 ± 0.38 | 22.79 ± 0.24 | 37.70 ± 0.58 | 38.72 ± 0.41 | 0.945 ± 0.009 | 0.917 ± 0.022 | 0.000 ± 0.000 | 151.5 ± 14.5 |
| ns2d_turb | `platent_reactive` | 3 | -2.29 ± 1.33 | -5.64 ± 2.94 | -4.82 ± 0.59 | -0.73 ± 0.80 | -1.91 ± 0.39 | 0.887 ± 0.013 | 0.817 ± 0.017 | 0.000 ± 0.000 | 0.1 ± 0.0 |
| ns2d_turb | `unconstrained_rssm` | 3 | 26.87 ± 0.72 | 55.07 ± 3.86 | 11.24 ± 2.60 | 28.77 ± 2.20 | 28.72 ± 2.18 | 0.879 ± 0.020 | 0.805 ± 0.032 | 0.000 ± 0.000 | 44.5 ± 4.1 |

### 1B. Split by Observation Modality (Reviewer #2 Regime Fairness)

#### Regime I — Full-Field Models (Observe Full Clean Physical Grid `u_t`)

| env | method | seeds | id_gain% | zs_energy% | zs_goal% | drop50% | ood_gain% | grad_cos | grad_pearson | blowup_100 | ms/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | `act_jepa` | 3 | 55.56 ± 0.52 | 74.45 ± 0.25 | 15.20 ± 0.73 | 55.53 ± 0.88 | 49.64 ± 0.89 | 0.901 ± 0.008 | 0.909 ± 0.007 | 0.000 ± 0.000 | 39.2 ± 4.7 |
| burgers1d | `fno_mpc` | 3 | -6.95 ± 1.40 | 20.32 ± 3.77 | -13.59 ± 5.17 | -6.91 ± 1.88 | -11.90 ± 0.84 | 0.119 ± 0.008 | 0.083 ± 0.005 | 0.000 ± 0.000 | 103.1 ± 15.3 |
| burgers1d | `lewm_pde` | 3 | 28.24 ± 10.82 | 54.10 ± 15.21 | -4.72 ± 6.70 | 28.29 ± 11.08 | 25.68 ± 8.42 | 0.692 ± 0.072 | 0.766 ± 0.034 | 0.000 ± 0.000 | 46.7 ± 4.4 |
| burgers1d | `pdejepa_act` | 3 | 32.59 ± 1.93 | -6.91 ± 15.38 | -226.02 ± 68.89 | 33.75 ± 1.85 | 25.96 ± 6.01 | 0.657 ± 0.025 | 0.705 ± 0.025 | 0.000 ± 0.000 | 39.7 ± 14.9 |
| ks1d | `act_jepa` | 3 | 93.18 ± 0.43 | 97.34 ± 0.25 | 66.79 ± 0.40 | 93.38 ± 0.38 | 90.12 ± 0.09 | 0.876 ± 0.006 | 0.866 ± 0.008 | 0.000 ± 0.000 | 44.6 ± 16.5 |
| ks1d | `fno_mpc` | 3 | -219.58 ± 48.29 | -936.60 ± 370.46 | -108.91 ± 3.80 | -219.31 ± 46.67 | -247.19 ± 81.62 | -0.199 ± 0.069 | -0.226 ± 0.118 | 0.083 ± 0.144 | 156.5 ± 39.2 |
| ks1d | `lewm_pde` | 3 | 76.54 ± 2.23 | 88.07 ± 1.84 | 59.72 ± 2.04 | 76.47 ± 2.06 | 70.99 ± 2.82 | 0.725 ± 0.007 | 0.733 ± 0.004 | 0.000 ± 0.000 | 40.0 ± 8.9 |
| ks1d | `pdejepa_act` | 3 | 28.73 ± 51.10 | 77.06 ± 9.72 | -22.33 ± 22.21 | 29.48 ± 48.47 | 21.15 ± 51.93 | 0.581 ± 0.101 | 0.606 ± 0.058 | 0.000 ± 0.000 | 34.6 ± 6.5 |
| ns2d_turb | `act_jepa` | 3 | 35.50 ± 2.08 | 68.97 ± 2.82 | 4.76 ± 8.47 | 35.64 ± 2.04 | 36.08 ± 2.57 | 0.795 ± 0.078 | 0.889 ± 0.017 | 0.000 ± 0.000 | 82.3 ± 4.7 |
| ns2d_turb | `fno_mpc` | 3 | 24.78 ± 1.77 | 51.92 ± 2.01 | -74.20 ± 11.98 | 25.93 ± 2.85 | 24.89 ± 2.12 | 0.874 ± 0.004 | 0.817 ± 0.002 | 0.875 ± 0.217 | 630.6 ± 9.3 |
| ns2d_turb | `lewm_pde` | 3 | -10.29 ± 5.31 | -51.66 ± 48.77 | -83.33 ± 11.37 | -11.61 ± 7.35 | -14.09 ± 2.68 | 0.691 ± 0.069 | 0.599 ± 0.031 | 0.000 ± 0.000 | 79.9 ± 12.0 |
| ns2d_turb | `pdejepa_act` | 3 | -17.59 ± 22.68 | -93.84 ± 94.68 | -111.15 ± 42.66 | -17.69 ± 21.59 | -28.63 ± 36.46 | 0.660 ± 0.186 | 0.573 ± 0.152 | 0.000 ± 0.000 | 72.3 ± 17.3 |

#### Regime II — Sparse-Sensor Belief Models (Observe `8–16` Noisy Probes `y_t = C u_t + eps`, Including 50% Runtime Dropout)

| env | method | seeds | id_gain% | zs_energy% | zs_goal% | drop50% | ood_gain% | grad_cos | grad_pearson | blowup_100 | ms/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | `ph_dreamer_rk4` | 3 | 54.85 ± 1.26 | 15.60 ± 47.73 | -10.47 ± 4.16 | 45.45 ± 10.21 | 51.47 ± 0.89 | 0.985 ± 0.007 | 0.951 ± 0.022 | 0.000 ± 0.000 | 119.1 ± 4.9 |
| burgers1d | `ph_wm_cayley` | 3 | 54.36 ± 1.98 | 16.23 ± 46.63 | -11.35 ± 5.05 | 45.01 ± 11.55 | 51.18 ± 1.45 | 0.984 ± 0.009 | 0.954 ± 0.027 | 0.000 ± 0.000 | 124.5 ± 46.1 |
| burgers1d | `platent_reactive` | 3 | 1.63 ± 0.71 | -7.40 ± 4.02 | -4.26 ± 0.69 | 1.41 ± 0.44 | 1.53 ± 0.58 | 0.882 ± 0.021 | 0.903 ± 0.020 | 0.000 ± 0.000 | 0.1 ± 0.0 |
| burgers1d | `unconstrained_rssm` | 3 | 46.38 ± 2.34 | 57.62 ± 7.00 | 1.95 ± 0.18 | 41.60 ± 2.95 | 44.55 ± 1.96 | 0.884 ± 0.073 | 0.890 ± 0.044 | 0.000 ± 0.000 | 13.6 ± 1.7 |
| ks1d | `ph_dreamer_rk4` | 3 | 85.49 ± 0.98 | 92.98 ± 1.14 | 58.44 ± 0.73 | 74.39 ± 3.07 | 78.59 ± 2.52 | 0.969 ± 0.004 | 0.969 ± 0.003 | 0.000 ± 0.000 | 116.9 ± 20.7 |
| ks1d | `ph_wm_cayley` | 3 | 85.44 ± 1.07 | 92.93 ± 1.11 | 58.34 ± 0.89 | 74.32 ± 3.31 | 78.61 ± 2.56 | 0.970 ± 0.004 | 0.970 ± 0.003 | 0.000 ± 0.000 | 144.5 ± 25.2 |
| ks1d | `platent_reactive` | 3 | 3.88 ± 2.63 | 6.59 ± 5.70 | -1.12 ± 1.03 | 4.87 ± 1.53 | 3.09 ± 4.68 | 0.863 ± 0.013 | 0.887 ± 0.017 | 0.000 ± 0.000 | 0.1 ± 0.0 |
| ks1d | `unconstrained_rssm` | 3 | 65.40 ± 10.16 | 91.77 ± 1.38 | 53.35 ± 0.68 | 30.45 ± 17.73 | 39.25 ± 14.79 | 0.872 ± 0.021 | 0.891 ± 0.024 | 0.000 ± 0.000 | 13.6 ± 1.3 |
| ns2d_turb | `ph_dreamer_rk4` | 3 | 37.90 ± 0.22 | 71.86 ± 0.24 | 22.78 ± 0.29 | 37.72 ± 0.31 | 38.70 ± 0.28 | 0.947 ± 0.008 | 0.923 ± 0.015 | 0.000 ± 0.000 | 232.1 ± 21.2 |
| ns2d_turb | `ph_wm_cayley` | 3 | 37.90 ± 0.32 | 71.85 ± 0.38 | 22.79 ± 0.24 | 37.70 ± 0.58 | 38.72 ± 0.41 | 0.945 ± 0.009 | 0.917 ± 0.022 | 0.000 ± 0.000 | 151.5 ± 14.5 |
| ns2d_turb | `platent_reactive` | 3 | -2.29 ± 1.33 | -5.64 ± 2.94 | -4.82 ± 0.59 | -0.73 ± 0.80 | -1.91 ± 0.39 | 0.887 ± 0.013 | 0.817 ± 0.017 | 0.000 ± 0.000 | 0.1 ± 0.0 |
| ns2d_turb | `unconstrained_rssm` | 3 | 26.87 ± 0.72 | 55.07 ± 3.86 | 11.24 ± 2.60 | 28.77 ± 2.20 | 28.72 ± 2.18 | 0.879 ± 0.020 | 0.805 ± 0.032 | 0.000 ± 0.000 | 44.5 ± 4.1 |

### 1C. Physics Conservation, Tangent Alignment & 100-Step Long-Rollout Fidelity

| env | method | long_100_rel_l2 | spec_log_err | open_loop_blowup | open_loop_Hmax | power_res (E40) | tangent_cos (E40) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | `act_jepa` | 0.525 ± 0.051 (latent) | - | - | - | - | 0.9875 ± 0.0019 |
| burgers1d | `fno_mpc` | 0.125 ± 0.029 (field) | 1.602 ± 0.071 | - | - | - | - |
| burgers1d | `lewm_pde` | 0.616 ± 0.073 (latent) | - | - | - | - | - |
| burgers1d | `pdejepa_act` | 2.852 ± 0.201 (latent) | - | - | - | - | - |
| burgers1d | `ph_dreamer_rk4` | 0.465 ± 0.015 (field) | 2.889 ± 0.073 | 0.000 ± 0.000 | 2.82 ± 0.49 | - | - |
| burgers1d | `ph_wm_cayley` | 0.468 ± 0.014 (field) | 2.864 ± 0.054 | 0.000 ± 0.000 | 3.20 ± 0.68 | 1.65e-07 ± 2.4e-08 | - |
| burgers1d | `platent_reactive` | 0.417 ± 0.009 (field) | 3.215 ± 0.135 | 0.000 ± 0.000 | 0.40 ± 0.10 | - | - |
| burgers1d | `unconstrained_rssm` | 0.416 ± 0.008 (field) | 3.266 ± 0.138 | 0.000 ± 0.000 | 0.37 ± 0.04 | - | - |
| ks1d | `act_jepa` | 1.069 ± 0.130 (latent) | - | - | - | - | 0.9931 ± 0.0005 |
| ks1d | `fno_mpc` | 1.807 ± 0.696 (field) | 6.079 ± 1.078 | - | - | - | - |
| ks1d | `lewm_pde` | 0.571 ± 0.025 (latent) | - | - | - | - | - |
| ks1d | `pdejepa_act` | 0.672 ± 0.091 (latent) | - | - | - | - | - |
| ks1d | `ph_dreamer_rk4` | 0.394 ± 0.019 (field) | 4.300 ± 0.346 | 0.000 ± 0.000 | 60.36 ± 10.44 | - | - |
| ks1d | `ph_wm_cayley` | 0.397 ± 0.017 (field) | 4.306 ± 0.356 | 0.000 ± 0.000 | 60.18 ± 10.65 | 3.22e-07 ± 1.9e-08 | - |
| ks1d | `platent_reactive` | 0.385 ± 0.009 (field) | 2.344 ± 0.104 | 0.000 ± 0.000 | 3.12 ± 0.35 | - | - |
| ks1d | `unconstrained_rssm` | 0.379 ± 0.002 (field) | 2.350 ± 0.080 | 0.000 ± 0.000 | 2.86 ± 0.39 | - | - |
| ns2d_turb | `act_jepa` | 1.095 ± 0.090 (latent) | - | - | - | - | 0.9372 ± 0.0560 |
| ns2d_turb | `fno_mpc` | 3641.650 ± 4976.334 (field) | 16.376 ± 8.109 | - | - | - | - |
| ns2d_turb | `lewm_pde` | 0.724 ± 0.042 (latent) | - | - | - | - | - |
| ns2d_turb | `pdejepa_act` | 0.544 ± 0.048 (latent) | - | - | - | - | - |
| ns2d_turb | `ph_dreamer_rk4` | 0.996 ± 0.030 (field) | 2.752 ± 0.356 | 0.000 ± 0.000 | 87.16 ± 9.23 | - | - |
| ns2d_turb | `ph_wm_cayley` | 0.998 ± 0.041 (field) | 2.806 ± 0.355 | 0.000 ± 0.000 | 83.30 ± 11.22 | 3.18e-07 ± 2.4e-08 | - |
| ns2d_turb | `platent_reactive` | 0.906 ± 0.006 (field) | 4.901 ± 0.253 | 0.000 ± 0.000 | 1.80 ± 0.28 | - | - |
| ns2d_turb | `unconstrained_rssm` | 0.905 ± 0.001 (field) | 5.085 ± 0.324 | 0.000 ± 0.000 | 2.04 ± 0.48 | - | - |

## 2. Wave-1 -> Wave-2 Progression (Flagship Methods)

| env | method | W1 id_gain% | W2 id_gain% | W1 grad_cos | W2 grad_cos | W1 blowup | W2 blowup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | `act_jepa` | -59.34 ± 76.08 | 55.56 ± 0.52 | 0.518 ± 0.389 | 0.901 ± 0.008 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| burgers1d | `ph_wm_cayley` | -189.50 ± 32.17 | 54.36 ± 1.98 | 0.080 ± 0.052 | 0.984 ± 0.009 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| burgers1d | `lewm_pde` | -37.11 ± 15.00 | 28.24 ± 10.82 | 0.631 ± 0.139 | 0.692 ± 0.072 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| burgers1d | `pdejepa_act` | 28.73 ± 12.72 | 32.59 ± 1.93 | 0.646 ± 0.158 | 0.657 ± 0.025 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ks1d | `act_jepa` | -1.41 ± 42.10 | 93.18 ± 0.43 | 0.498 ± 0.013 | 0.876 ± 0.006 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ks1d | `ph_wm_cayley` | -384.29 ± 187.87 | 85.44 ± 1.07 | -0.123 ± 0.261 | 0.970 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ks1d | `lewm_pde` | 32.77 ± 31.53 | 76.54 ± 2.23 | 0.814 ± 0.022 | 0.725 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ks1d | `pdejepa_act` | 58.98 ± 18.24 | 28.73 ± 51.10 | 0.705 ± 0.051 | 0.581 ± 0.101 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ns2d_turb | `act_jepa` | -113.80 ± 37.72 | 35.50 ± 2.08 | -0.057 ± 0.276 | 0.795 ± 0.078 | 0.500 ± 0.707 | 0.000 ± 0.000 |
| ns2d_turb | `ph_wm_cayley` | -101.50 ± 11.41 | 37.90 ± 0.32 | 0.542 ± 0.101 | 0.945 ± 0.009 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ns2d_turb | `lewm_pde` | -99.30 ± 9.54 | -10.29 ± 5.31 | 0.552 ± 0.051 | 0.691 ± 0.069 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ns2d_turb | `pdejepa_act` | -47.04 ± 2.81 | -17.59 ± 22.68 | 0.226 ± 0.030 | 0.660 ± 0.186 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## 3. Convergence Diagnostics (40-Epoch CosineAnnealingLR)

| env | method | E1 | E10 | E20 | E30 | E35 | E40 | Δ(30->40) | Δ(35->40) | status | component_E30->E40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | `act_jepa` | 2.1008 | 0.4100 | 0.2025 | 0.1580 | 0.1531 | 0.1515 | -4.1% | -1.1% | Converged | pred 0.0018->0.0015; ro 0.0254->0.0244 |
| burgers1d | `fno_mpc` | 0.4063 | 0.0043 | 0.0042 | 0.0040 | 0.0040 | 0.0040 | -0.0% | -0.1% | Converged | mse 0.0040->0.0040 |
| burgers1d | `lewm_pde` | 1.5891 | 0.3836 | 0.3572 | 0.2909 | 0.2660 | 0.2591 | -10.9% | -2.6% | Still Decreasing (Under-trained) | pred 0.0093->0.0080; ro 0.1311->0.1158 |
| burgers1d | `pdejepa_act` | 1.6335 | 0.1457 | 0.1132 | 0.1037 | 0.0958 | 0.1020 | -1.7% | +6.4% | Late Instability / Drift | pred 0.0276->0.0221; ro 0.0250->0.0276 |
| burgers1d | `ph_dreamer_rk4` | 2.1645 | 0.6401 | 0.5560 | 0.5177 | 0.5347 | 0.5291 | +2.2% | -1.0% | Converged | rec 0.0045->0.0042; dyn 0.0047->0.0042; bel 0.0049->0.0048 |
| burgers1d | `ph_wm_cayley` | 2.1645 | 0.6251 | 0.5585 | 0.5171 | 0.5338 | 0.5284 | +2.2% | -1.0% | Converged | rec 0.0044->0.0041; dyn 0.0047->0.0043; bel 0.0052->0.0051 |
| burgers1d | `platent_reactive` | 2.4456 | 1.0114 | 0.9212 | 0.9130 | 0.8934 | 0.8966 | -1.8% | +0.4% | Converged | rec 0.0050->0.0047; dyn 0.0288->0.0279; bel 0.0007->0.0007 |
| burgers1d | `unconstrained_rssm` | 2.0856 | 0.4805 | 0.4171 | 0.3752 | 0.3907 | 0.3854 | +2.7% | -1.3% | Converged | rec 0.0047->0.0045; dyn 0.0286->0.0277; bel 0.0007->0.0007 |
| ks1d | `act_jepa` | 2.8905 | 0.1124 | 0.0604 | 0.0424 | 0.0399 | 0.0389 | -8.4% | -2.7% | Still Decreasing (Under-trained) | pred 0.0042->0.0037; ro 0.0067->0.0064 |
| ks1d | `fno_mpc` | 1.4374 | 0.3503 | 0.3432 | 0.3375 | 0.3334 | 0.3334 | -1.2% | +0.0% | Converged | mse 0.3375->0.3334 |
| ks1d | `lewm_pde` | 1.2931 | 0.1429 | 0.0814 | 0.0526 | 0.0461 | 0.0450 | -14.4% | -2.3% | Still Decreasing (Under-trained) | pred 0.0285->0.0231; ro 0.0056->0.0050 |
| ks1d | `pdejepa_act` | 1.7734 | 0.2559 | 0.1695 | 0.1168 | 0.1128 | 0.1125 | -3.7% | -0.3% | Converged | pred 0.0530->0.0520; ro 0.0121->0.0115 |
| ks1d | `ph_dreamer_rk4` | 3.5632 | 0.1105 | 0.0907 | 0.0892 | 0.0898 | 0.0900 | +0.9% | +0.2% | Converged | rec 0.0012->0.0010; dyn 0.0036->0.0034; bel 0.0088->0.0092 |
| ks1d | `ph_wm_cayley` | 3.5628 | 0.1104 | 0.0909 | 0.0892 | 0.0897 | 0.0899 | +0.7% | +0.2% | Converged | rec 0.0012->0.0010; dyn 0.0036->0.0033; bel 0.0089->0.0093 |
| ks1d | `platent_reactive` | 3.7792 | 0.6057 | 0.4960 | 0.4583 | 0.4507 | 0.4497 | -1.9% | -0.2% | Converged | rec 0.0021->0.0018; dyn 0.0507->0.0457; bel 0.0016->0.0016 |
| ks1d | `unconstrained_rssm` | 3.4172 | 0.2711 | 0.1435 | 0.1125 | 0.1071 | 0.1057 | -6.0% | -1.3% | Mostly Converged | rec 0.0021->0.0017; dyn 0.0470->0.0430; bel 0.0016->0.0016 |
| ns2d_turb | `act_jepa` | 2.0130 | 0.2356 | 0.1890 | 0.1650 | 0.1734 | 0.2006 | +21.6% | +15.7% | Late Instability / Drift | pred 0.0698->0.0880; ro 0.0203->0.0205 |
| ns2d_turb | `fno_mpc` | 2.5651 | 1.0839 | 0.4299 | 0.3517 | 0.3407 | 0.3387 | -3.7% | -0.6% | Converged | mse 0.3517->0.3387 |
| ns2d_turb | `lewm_pde` | 1.9057 | 0.1885 | 0.1021 | 0.0647 | 0.0606 | 0.0600 | -7.3% | -1.0% | Mostly Converged | pred 0.0272->0.0289; ro 0.0044->0.0033 |
| ns2d_turb | `pdejepa_act` | 1.4862 | 0.2234 | 0.1473 | 0.1199 | 0.1025 | 0.1000 | -16.6% | -2.4% | Still Decreasing (Under-trained) | pred 0.0483->0.0387; ro 0.0075->0.0067 |
| ns2d_turb | `ph_dreamer_rk4` | 27.2369 | 1.0580 | 0.6627 | 0.5539 | 0.5365 | 0.5323 | -3.9% | -0.8% | Converged | rec 0.1682->0.1575; dyn 0.1388->0.1304; bel 0.0611->0.0599 |
| ns2d_turb | `ph_wm_cayley` | 29.3895 | 1.0290 | 0.6698 | 0.5541 | 0.5361 | 0.5319 | -4.0% | -0.8% | Converged | rec 0.1695->0.1584; dyn 0.1402->0.1316; bel 0.0592->0.0579 |
| ns2d_turb | `platent_reactive` | 8.1509 | 2.1270 | 1.7292 | 1.5596 | 1.5261 | 1.5198 | -2.6% | -0.4% | Converged | rec 0.2510->0.2321; dyn 0.8259->0.8079; bel 0.0105->0.0101 |
| ns2d_turb | `unconstrained_rssm` | 7.7284 | 1.7543 | 1.3839 | 1.2407 | 1.2099 | 1.2029 | -3.1% | -0.6% | Converged | rec 0.2580->0.2404; dyn 0.8502->0.8325; bel 0.0105->0.0099 |

### 3A. Per-Seed Late-Epoch Behavior on `ns2d_turb__act_jepa`

| seed | epoch | loss | pred | sigreg | idm | sens | tangent_cos | readout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | E01 | 2.0515 | 0.1428 | 0.6377 | 0.3432 | 0.7601 | 0.2672 | 0.6503 |
| 42 | E10 | 0.1943 | 0.0915 | 0.1548 | 0.1211 | 0.0441 | 0.9662 | 0.0089 |
| 42 | E20 | 0.1496 | 0.0739 | 0.1079 | 0.0999 | 0.0405 | 0.9705 | 0.0043 |
| 42 | E25 | 0.1736 | 0.0964 | 0.1007 | 0.0845 | 0.0501 | 0.9623 | 0.0050 |
| 42 | E30 | 0.1226 | 0.0643 | 0.0848 | 0.0602 | 0.0364 | 0.9747 | 0.0034 |
| 42 | E35 | 0.1218 | 0.0664 | 0.0753 | 0.0505 | 0.0392 | 0.9726 | 0.0035 |
| 42 | E38 | 0.1198 | 0.0653 | 0.0755 | 0.0487 | 0.0383 | 0.9731 | 0.0034 |
| 42 | E40 | 0.1200 | 0.0650 | 0.0729 | 0.0483 | 0.0407 | 0.9719 | 0.0034 |
| 43 | E01 | 1.9484 | 0.1441 | 0.6216 | 0.3439 | 0.7163 | 0.3111 | 0.6110 |
| 43 | E10 | 0.3084 | 0.0927 | 0.1985 | 0.1271 | 0.0513 | 0.9600 | 0.0575 |
| 43 | E20 | 0.2669 | 0.0847 | 0.1136 | 0.1030 | 0.0432 | 0.9678 | 0.0558 |
| 43 | E25 | 0.2743 | 0.0970 | 0.1022 | 0.0937 | 0.0464 | 0.9649 | 0.0549 |
| 43 | E30 | 0.2428 | 0.0759 | 0.0851 | 0.0783 | 0.0437 | 0.9675 | 0.0541 |
| 43 | E35 | 0.2335 | 0.0703 | 0.0808 | 0.0664 | 0.0443 | 0.9669 | 0.0538 |
| 43 | E38 | 0.2316 | 0.0705 | 0.0738 | 0.0643 | 0.0452 | 0.9663 | 0.0536 |
| 43 | E40 | 0.2317 | 0.0702 | 0.0768 | 0.0638 | 0.0445 | 0.9670 | 0.0536 |
| 44 | E01 | 2.0391 | 0.1453 | 0.5286 | 0.3549 | 0.8710 | 0.1531 | 0.6276 |
| 44 | E10 | 0.2040 | 0.0859 | 0.1938 | 0.1206 | 0.0573 | 0.9539 | 0.0085 |
| 44 | E20 | 0.1504 | 0.0747 | 0.1132 | 0.1013 | 0.0363 | 0.9735 | 0.0045 |
| 44 | E25 | 0.1361 | 0.0691 | 0.1004 | 0.0857 | 0.0337 | 0.9757 | 0.0040 |
| 44 | E30 | 0.1294 | 0.0692 | 0.0814 | 0.0657 | 0.0398 | 0.9715 | 0.0034 |
| 44 | E35 | 0.1650 | 0.0946 | 0.0761 | 0.0578 | 0.0641 | 0.9510 | 0.0039 |
| 44 | E38 | 0.2191 | 0.1194 | 0.0898 | 0.0678 | 0.1104 | 0.9098 | 0.0042 |
| 44 | E40 | 0.2502 | 0.1289 | 0.0866 | 0.0773 | 0.1508 | 0.8726 | 0.0044 |

## 4. Six-Axis Reviewer #2 Fairness Audit

### 4A. Exact Trainable Parameter Counts (Millions)

| env | act_jepa | lewm_pde | pdejepa_act | fno_mpc | ph_wm_cayley | ph_dreamer_rk4 | unconstrained_rssm | platent_reactive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers1d | 0.513M | 0.456M | 0.546M | 0.137M | 0.687M | 0.687M | 0.254M | 0.263M |
| ks1d | 0.645M | 0.588M | 0.678M | 0.137M | 0.720M | 0.720M | 0.255M | 0.265M |
| ns2d_turb | 1.124M | 0.952M | 1.158M | 4.200M | 1.208M | 1.208M | 0.775M | 0.784M |

### 4B. Six-Axis Audit Verdict & Wave-3 Remediations

| Audit Axis | Verdict | Evidence from Wave-2 Code & Logs | Wave-3 Action |
| --- | --- | --- | --- |
| 1. Parameter Capacity | Partial (within JEPA & Cayley vs RK4 fair; cross-family skewed) | `lewm_pde` (0.456–0.952M) vs `act_jepa` (0.513–1.124M) vs `pdejepa_act` (0.546–1.158M) are matched (~1.1–1.2x), and `ph_wm_cayley` == `ph_dreamer_rk4` (0.687/0.720/1.208M). However, `unconstrained_rssm` is 2.7x smaller on 1D (0.254M vs 0.687M) and 1.56x smaller on 2D (0.775M vs 1.208M), while 1D `fno_mpc` is tiny (0.137M) vs 2D `fno_mpc` (4.200M = 3.5x larger than `ph_wm_cayley`). | Match `unconstrained_rssm` hidden_dim (~0.7M / ~1.2M) and add a width-matched 1D `fno_mpc` (~0.5–0.7M) in Wave-3. |
| 2. Solver Data Budget | Strictly Fair (Slight Advantage Given TO Baselines) | `act_jepa` uses strictly 95% trajs + 5% Rademacher pairs = exact 100% solver steps (8,000 for 1D; 4,800 for 2D). Every baseline receives 100% full trajectories. | Already ICML-ready; report exact step parity explicitly. |
| 3. Observation Modality (`drop50`) | Cross-Regime Asymmetric (Sparse Regime Under-Advantaged) | Full-field models (`act_jepa`, `lewm_pde`, `pdejepa_act`, `fno_mpc`) observe the clean full grid even under `sensor_dropout_50pct` (`scripts/run_experiment.py`), whereas sparse-sensor models (`ph_wm_cayley`, `ph_dreamer_rk4`, `unconstrained_rssm`, `platent_reactive`) assimilate 8–16 noisy probes (`sigma=0.02`) and drop 50% at runtime. Notably, `ph_wm_cayley` still achieves the #1 NS2D ID gain (37.90%) with <0.4% observed pixels. | Split Table 1 into Regime I (Full-Field) vs Regime II (Sparse-Sensor), AND evaluate sparse-masked `act_jepa` / `fno_mpc` (interpolation) in Wave-3 if directly compared in a single table. |
| 4. Training Loss Parity | Moderate Asymmetry on `platent_reactive` & `fno_mpc` | `platent_reactive` trains `reactive_policy` via BC MSE on random exploratory training actions (`a_seq`) rather than on-policy imagination actor-critic RL, explaining weak closed-loop gains (1.6% / 3.9% / -2.3%) despite high `grad_cos` (0.86–0.89). `fno_mpc` lacks the 1-step teacher-forced term used by Route A/B. | Upgrade `platent_reactive` to latent imagination policy optimization (or label as BC-Policy baseline) and add a 1-step-regularized `fno_mpc` variant in Wave-3. |
| 5. Optimization & Convergence | Mostly Fair; `40` Epochs Under-Trains JEPA Baselines & Ends Above Best Checkpoint on 2D `act_jepa` | All 8 methods share AdamW `lr=1e-3`, CosineAnnealingLR 40 epochs. Most 1D/2D `ph_*` & `rssm` models plateau (`|Δ35->40| <= 1.3%`), whereas `lewm_pde` & `pdejepa_act` are still dropping `-11%..-17%` at E30->E40, and 2D `act_jepa` dips around E30 before rising `+21.6%` to E40. | Extend Wave-3 to 80–100 epochs with LR warmup + validation-best checkpoint selection. |
| 6. MPC & Safety Barrier Fairness | Shared MPC; Method-Specific Passivity Barrier Disclosed | All planning methods share `GradientHybridLatentMPC` (`H=6, N=48, iters=2, grad_steps=4, bound=1.2`). Only `ph_wm_cayley` uses `energy_limit = 1.25 * q99(H)` by design as our passivity barrier. | Include ablation `ph_wm_cayley (no energy_limit)` alongside `ph_dreamer_rk4` in Wave-3. |

