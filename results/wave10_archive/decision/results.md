# Common-state decision and optimizer results

These are development diagnostics. Closed-loop gains are evaluated separately. The four equally weighted phases are early, middle, late and blackout. The paired clean state is an additional mask-only comparison. Regret is the selected candidate's excess true cost over the best candidate, as a percentage of the same state's zero-plan cost. CVaR10 is the exact upper 10% mean of trajectory-averaged regret within each bundle. All other rates are fractions.

The pointwise 95% intervals use 20,000 crossed draws of model bundles and paired initial trajectories. Each bundle contains one learned checkpoint per family and one shared Linear checkpoint. Linear scores may still change when another family contributes different plans. A single bundle conditions on its training run. Undefined full-panel numbers are marked —. No testing correction is applied.

A gradient cosine compares the same sequence at the same state and future forcing. The projection oracle has privileged initialization only. The optimism gap is true minus predicted plan cost. Same-path prefix and independently optimized budgets have different learning-rate schedules. Timing is per instrumented batch, in milliseconds.

See [protocol](../../../docs/WAVE10_DECISION.md) for candidate membership, filtering, clocks, rank ties, masks and limitations.

![Projected Adam path costs](optimizer_paths.svg)


## Candidate validity

The denominator counts training labels × initial trajectories × four main phases. One invalid true cost invalidates the full-pool selection metric for that state. Counts by proposal source can overlap. The solver also receives any nonfinite plans, so an invalid true cost alone does not identify the initial failure mechanism.

| System | Data | Span | History | States | Any invalid truth | Invalid zero | Zero + random | Linear | Free | GRU | pH |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jets | 42 | 500 | dmdc | 64 | 13 | 5 | 5 | 5 | 13 | 5 | 5 |
| jets | 42 | 100 | zero | 768 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| jets | 42 | 500 | zero | 64 | 8 | 0 | 0 | 0 | 8 | 0 | 0 |
| jets | 202709 | 100 | zero | 768 | 2 | 0 | 0 | 0 | 2 | 0 | 0 |
| ks | 42 | 500 | dmdc | 64 | 32 | 0 | 0 | 0 | 32 | 0 | 0 |
| ks | 42 | 100 | zero | 768 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| ks | 42 | 500 | zero | 64 | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| ks | 202709 | 100 | zero | 768 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| turb | 42 | 500 | dmdc | 64 | 13 | 0 | 0 | 0 | 13 | 0 | 0 |
| turb | 42 | 100 | zero | 768 | 2 | 0 | 0 | 0 | 2 | 0 | 0 |
| turb | 42 | 500 | zero | 64 | 8 | 0 | 0 | 0 | 8 | 0 | 0 |
| turb | 202709 | 100 | zero | 768 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Finite cost extremes

Maximum finite predicted six-step cost on each adaptive optimizer path, including step zero. All finite extremes remain in the reported means. Missing entries are counted separately. Trajectory numbers are zero-based.

| System | Data | History | Span | Model | Maximum prediction | Truth at same point | Training label | Trajectory | Phase | Update | Undefined predictions |
|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| jets | 42 | dmdc | 500 | linear | 188.4 | 166.3 | 101 | 1 | middle | 0 | 205 |
| jets | 42 | dmdc | 500 | free | 9.493e+21 | 20.56 | 101 | 11 | middle | 27 | 451 |
| jets | 42 | dmdc | 500 | gru | 138 | 166.3 | 101 | 1 | middle | 0 | 205 |
| jets | 42 | dmdc | 500 | ph | 231.5 | 70.19 | 101 | 6 | late | 0 | 205 |
| jets | 42 | zero | 100 | linear | 63.76 | 27.79 | 101 | 34 | late | 0 | 0 |
| jets | 42 | zero | 100 | free | 9.359e+17 | 24.68 | 102 | 38 | late | 23 | 0 |
| jets | 42 | zero | 100 | gru | 64.24 | 27.79 | 103 | 34 | late | 0 | 0 |
| jets | 42 | zero | 100 | ph | 656 | 14.96 | 102 | 12 | late | 0 | 0 |
| jets | 42 | zero | 500 | linear | 70.51 | 17.26 | 101 | 11 | middle | 0 | 0 |
| jets | 42 | zero | 500 | free | 3.477e+17 | 25.23 | 101 | 15 | middle | 30 | 246 |
| jets | 42 | zero | 500 | gru | 63.04 | 17.26 | 101 | 11 | middle | 0 | 0 |
| jets | 42 | zero | 500 | ph | 256.8 | 25.57 | 101 | 13 | late | 0 | 0 |
| jets | 202709 | zero | 100 | linear | 77.54 | 21.6 | 101 | 31 | late | 0 | 0 |
| jets | 202709 | zero | 100 | free | 1.202e+25 | 18.8 | 103 | 23 | late | 29 | 41 |
| jets | 202709 | zero | 100 | gru | 79.15 | 22.71 | 103 | 33 | late | 0 | 0 |
| jets | 202709 | zero | 100 | ph | 283.2 | 11.93 | 103 | 21 | late | 0 | 0 |
| ks | 42 | dmdc | 500 | linear | 163.5 | 11.47 | 101 | 7 | late | 0 | 0 |
| ks | 42 | dmdc | 500 | free | 1.308e+22 | 4.197 | 101 | 4 | middle | 5 | 1271 |
| ks | 42 | dmdc | 500 | gru | 25.34 | 3.929 | 101 | 5 | late | 0 | 0 |
| ks | 42 | dmdc | 500 | ph | 59.57 | 16.05 | 101 | 7 | blackout | 0 | 0 |
| ks | 42 | zero | 100 | linear | 32 | 13.65 | 101 | 46 | blackout | 0 | 0 |
| ks | 42 | zero | 100 | free | 54.23 | 7.869 | 101 | 27 | late | 0 | 0 |
| ks | 42 | zero | 100 | gru | 63.31 | 13.64 | 103 | 47 | late | 0 | 0 |
| ks | 42 | zero | 100 | ph | 116.4 | 14.87 | 101 | 24 | late | 0 | 0 |
| ks | 42 | zero | 500 | linear | 25.28 | 13.61 | 101 | 1 | blackout | 0 | 0 |
| ks | 42 | zero | 500 | free | 20.84 | 15.52 | 101 | 9 | middle | 0 | 41 |
| ks | 42 | zero | 500 | gru | 36.92 | 14.09 | 101 | 3 | blackout | 0 | 0 |
| ks | 42 | zero | 500 | ph | 30.88 | 14.38 | 101 | 11 | blackout | 0 | 0 |
| ks | 202709 | zero | 100 | linear | 27.1 | 15.14 | 101 | 56 | middle | 0 | 0 |
| ks | 202709 | zero | 100 | free | 8.127e+20 | 14.44 | 102 | 28 | late | 0 | 0 |
| ks | 202709 | zero | 100 | gru | 25.04 | 10.84 | 101 | 0 | late | 0 | 0 |
| ks | 202709 | zero | 100 | ph | 29.79 | 7.596 | 102 | 22 | late | 0 | 0 |
| turb | 42 | dmdc | 500 | linear | 53.54 | 103.3 | 101 | 4 | late | 0 | 0 |
| turb | 42 | dmdc | 500 | free | 4.162e+26 | 104.6 | 101 | 13 | late | 27 | 205 |
| turb | 42 | dmdc | 500 | gru | 78.83 | 103.3 | 101 | 4 | late | 0 | 0 |
| turb | 42 | dmdc | 500 | ph | 49.11 | 103.3 | 101 | 4 | late | 0 | 0 |
| turb | 42 | zero | 100 | linear | 64.57 | 73.26 | 101 | 58 | late | 0 | 0 |
| turb | 42 | zero | 100 | free | 9.169e+28 | 84.04 | 101 | 58 | late | 12 | 69 |
| turb | 42 | zero | 100 | gru | 150 | 71.85 | 103 | 26 | late | 0 | 0 |
| turb | 42 | zero | 100 | ph | 58.94 | 71.85 | 101 | 26 | late | 0 | 0 |
| turb | 42 | zero | 500 | linear | 141.2 | 86.03 | 101 | 3 | late | 0 | 0 |
| turb | 42 | zero | 500 | free | 1.875e+12 | 97.61 | 101 | 1 | late | 8 | 246 |
| turb | 42 | zero | 500 | gru | 150 | 79.96 | 101 | 11 | late | 0 | 0 |
| turb | 42 | zero | 500 | ph | 69.18 | 86.03 | 101 | 3 | late | 0 | 0 |
| turb | 202709 | zero | 100 | linear | 45.65 | 57.96 | 101 | 30 | late | 0 | 0 |
| turb | 202709 | zero | 100 | free | 9.037e+19 | 70.59 | 102 | 21 | late | 6 | 0 |
| turb | 202709 | zero | 100 | gru | 102.4 | 69.7 | 101 | 46 | middle | 0 | 0 |
| turb | 202709 | zero | 100 | ph | 46.05 | 75.6 | 103 | 15 | middle | 0 | 0 |

## Cross-dataset comparisons

Within each environment, datasets are resampled, training labels are crossed over datasets, and initial trajectories are resampled within each sampled dataset. Two development datasets and three training labels limit generalization. A win is a smaller phase-averaged regret on a paired trajectory. Ties are reported separately.

| System | Paired difference or rate | Estimate [95% interval] | Undefined pairs |
|---|---|---:|---:|
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive rel_l2 | 0.2472 [0.2024, 0.3059] | 0 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive control_error | 0.5102 [0.4011, 0.6388] | 0 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive matched_random_error | 0.3676 [0.2643, 0.4977] | 0 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive regret_pct_zero | — | 2 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive win_rate | — | 2 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive tie_rate | — | 2 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive own_gain | -7.273 [-9.354, -5.437] | 0 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive cos_zero | -0.1946 [-0.2373, -0.155] | 0 |
| jets H100 zero (42,202709) | ph/fixed vs ph/adaptive random_regret_pct_zero | 1.242 [0.4181, 2.129] | 0 |
| jets H100 zero (42,202709) | ph/fixed regret cvar10_pct | — | 2 |
| jets H100 zero (42,202709) | ph/adaptive regret cvar10_pct | — | 2 |
| jets H100 zero (42,202709) | ph fixed worse reconstruction and lower regret | — | 2 |
| jets H100 zero (42,202709) | ph/fixed excess_over_projection | — | 2 |
| jets H100 zero (42,202709) | ph/adaptive excess_over_projection | — | 2 |
| jets H100 zero (42,202709) | ph/adaptive vs linear/adaptive regret_pct_zero | — | 2 |
| jets H100 zero (42,202709) | ph/adaptive vs free/adaptive regret_pct_zero | — | 2 |
| jets H100 zero (42,202709) | ph/adaptive vs gru/adaptive regret_pct_zero | — | 2 |
| jets H100 zero (42,202709) | linear path 40-1 pred | -1.803 [-2.013, -1.593] | 0 |
| jets H100 zero (42,202709) | linear path 40-1 true | 0.6738 [0.5074, 0.844] | 0 |
| jets H100 zero (42,202709) | free path 40-1 pred | — | 1 |
| jets H100 zero (42,202709) | free path 40-1 true | — | 1 |
| jets H100 zero (42,202709) | gru path 40-1 pred | -2.512 [-3.136, -1.95] | 0 |
| jets H100 zero (42,202709) | gru path 40-1 true | 0.826 [0.5488, 1.168] | 0 |
| jets H100 zero (42,202709) | ph path 40-1 pred | -2.202 [-2.408, -1.995] | 0 |
| jets H100 zero (42,202709) | ph path 40-1 true | 1.137 [0.8451, 1.443] | 0 |
| jets H100 zero (42,202709) | linear flip_rate | 0.3381 [0.3283, 0.348] | 0 |
| jets H100 zero (42,202709) | linear flip_from_1 | 0.5371 [0.4941, 0.5801] | 0 |
| jets H100 zero (42,202709) | free flip_rate | — | 1 |
| jets H100 zero (42,202709) | free flip_from_1 | — | 1 |
| jets H100 zero (42,202709) | gru flip_rate | 0.3727 [0.3569, 0.3938] | 0 |
| jets H100 zero (42,202709) | gru flip_from_1 | 0.5703 [0.5111, 0.6341] | 0 |
| jets H100 zero (42,202709) | ph flip_rate | 0.3754 [0.3653, 0.3854] | 0 |
| jets H100 zero (42,202709) | ph flip_from_1 | 0.6055 [0.5482, 0.6615] | 0 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive rel_l2 | 0.1051 [0.04592, 0.2489] | 0 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive control_error | 0.1079 [0.047, 0.2666] | 0 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive matched_random_error | 0.6825 [0.3005, 1.667] | 0 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive regret_pct_zero | — | 1 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive win_rate | — | 1 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive tie_rate | — | 1 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive own_gain | -2.234 [-6.087, -0.5798] | 0 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive cos_zero | -0.03834 [-0.1042, -0.009328] | 0 |
| ks H100 zero (42,202709) | ph/fixed vs ph/adaptive random_regret_pct_zero | 0.5594 [0.1262, 1.505] | 0 |
| ks H100 zero (42,202709) | ph/fixed regret cvar10_pct | — | 1 |
| ks H100 zero (42,202709) | ph/adaptive regret cvar10_pct | — | 1 |
| ks H100 zero (42,202709) | ph fixed worse reconstruction and lower regret | — | 1 |
| ks H100 zero (42,202709) | ph/fixed excess_over_projection | — | 1 |
| ks H100 zero (42,202709) | ph/adaptive excess_over_projection | — | 1 |
| ks H100 zero (42,202709) | ph/adaptive vs linear/adaptive regret_pct_zero | — | 1 |
| ks H100 zero (42,202709) | ph/adaptive vs free/adaptive regret_pct_zero | — | 1 |
| ks H100 zero (42,202709) | ph/adaptive vs gru/adaptive regret_pct_zero | — | 1 |
| ks H100 zero (42,202709) | linear path 40-1 pred | -5.602 [-5.718, -5.489] | 0 |
| ks H100 zero (42,202709) | linear path 40-1 true | -4.975 [-5.037, -4.916] | 0 |
| ks H100 zero (42,202709) | free path 40-1 pred | -6.067e+08 [-3.64e+09, -5.625] | 0 |
| ks H100 zero (42,202709) | free path 40-1 true | -5.096 [-5.16, -5.026] | 0 |
| ks H100 zero (42,202709) | gru path 40-1 pred | -5.661 [-5.825, -5.505] | 0 |
| ks H100 zero (42,202709) | gru path 40-1 true | -4.998 [-5.075, -4.916] | 0 |
| ks H100 zero (42,202709) | ph path 40-1 pred | -6.029 [-6.526, -5.583] | 0 |
| ks H100 zero (42,202709) | ph path 40-1 true | -4.913 [-5.113, -4.669] | 0 |
| ks H100 zero (42,202709) | linear flip_rate | 0.2503 [0.2372, 0.2637] | 0 |
| ks H100 zero (42,202709) | linear flip_from_1 | 0 [0, 0] | 0 |
| ks H100 zero (42,202709) | free flip_rate | 0.1853 [0.1738, 0.1966] | 0 |
| ks H100 zero (42,202709) | free flip_from_1 | 0.000651 [0, 0.003906] | 0 |
| ks H100 zero (42,202709) | gru flip_rate | 0.2317 [0.2018, 0.2589] | 0 |
| ks H100 zero (42,202709) | gru flip_from_1 | 0 [0, 0] | 0 |
| ks H100 zero (42,202709) | ph flip_rate | 0.2041 [0.1902, 0.2183] | 0 |
| ks H100 zero (42,202709) | ph flip_from_1 | 0.01107 [0, 0.0293] | 0 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive rel_l2 | 0.0401 [0.03549, 0.04513] | 0 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive control_error | 0.3161 [0.2604, 0.3711] | 0 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive matched_random_error | 0.1278 [0.09463, 0.1656] | 0 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive regret_pct_zero | — | 2 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive win_rate | — | 2 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive tie_rate | — | 2 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive own_gain | -0.006246 [-0.3876, 0.4053] | 0 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive cos_zero | -0.03404 [-0.0482, -0.01936] | 0 |
| turb H100 zero (42,202709) | ph/fixed vs ph/adaptive random_regret_pct_zero | -0.3621 [-0.7861, 0.04272] | 0 |
| turb H100 zero (42,202709) | ph/fixed regret cvar10_pct | — | 2 |
| turb H100 zero (42,202709) | ph/adaptive regret cvar10_pct | — | 2 |
| turb H100 zero (42,202709) | ph fixed worse reconstruction and lower regret | — | 2 |
| turb H100 zero (42,202709) | ph/fixed excess_over_projection | — | 2 |
| turb H100 zero (42,202709) | ph/adaptive excess_over_projection | — | 2 |
| turb H100 zero (42,202709) | ph/adaptive vs linear/adaptive regret_pct_zero | — | 2 |
| turb H100 zero (42,202709) | ph/adaptive vs free/adaptive regret_pct_zero | — | 2 |
| turb H100 zero (42,202709) | ph/adaptive vs gru/adaptive regret_pct_zero | — | 2 |
| turb H100 zero (42,202709) | linear path 40-1 pred | -2.519 [-2.722, -2.33] | 0 |
| turb H100 zero (42,202709) | linear path 40-1 true | 0.8437 [0.5159, 1.126] | 0 |
| turb H100 zero (42,202709) | free path 40-1 pred | — | 2 |
| turb H100 zero (42,202709) | free path 40-1 true | — | 2 |
| turb H100 zero (42,202709) | gru path 40-1 pred | -8.408 [-8.839, -8.016] | 0 |
| turb H100 zero (42,202709) | gru path 40-1 true | 5.953 [5.489, 6.435] | 0 |
| turb H100 zero (42,202709) | ph path 40-1 pred | -2.559 [-2.742, -2.387] | 0 |
| turb H100 zero (42,202709) | ph path 40-1 true | 0.7661 [0.467, 1.069] | 0 |
| turb H100 zero (42,202709) | linear flip_rate | 0.3315 [0.3167, 0.3452] | 0 |
| turb H100 zero (42,202709) | linear flip_from_1 | 0.584 [0.5312, 0.6348] | 0 |
| turb H100 zero (42,202709) | free flip_rate | — | 2 |
| turb H100 zero (42,202709) | free flip_from_1 | — | 2 |
| turb H100 zero (42,202709) | gru flip_rate | 0.4299 [0.422, 0.4378] | 0 |
| turb H100 zero (42,202709) | gru flip_from_1 | 0.8659 [0.8333, 0.8978] | 0 |
| turb H100 zero (42,202709) | ph flip_rate | 0.3338 [0.3246, 0.3423] | 0 |
| turb H100 zero (42,202709) | ph flip_from_1 | 0.5566 [0.502, 0.6061] | 0 |

### Post hoc sensitivity to proposal source

Repeat the comparison for four fixed subsets, removing one family's proposals at every state. All estimators and trajectories remain in the evaluation. Each subset has 54 plans. The columns compare pH estimators to the adaptive pH estimator on that exact subset. Estimates are regret differences in percentage points. The final column is the number of undefined fixed versus adaptive pairs.

| System | Omitted proposals | Fixed | Fixed initially | Adaptive initially | Half mix | True projection | Undefined pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| jets H100 | linear | — | — | — | — | — | 2 |
| jets H100 | free | 7.643 [5.757, 9.775] | 4.804 [3.82, 5.87] | -0.06225 [-0.4154, 0.2735] | 0.6611 [0.199, 1.112] | -11.51 [-13.66, -9.627] | 0 |
| jets H100 | gru | — | — | — | — | — | 2 |
| jets H100 | ph | — | — | — | — | — | 2 |
| ks H100 | linear | — | — | — | — | — | 1 |
| ks H100 | free | 2.318 [0.6434, 6.197] | 1.44 [0.151, 3.782] | 0.2083 [-0.388, 1.034] | 0.6944 [-0.1721, 2.287] | -1.696 [-3.512, -0.2844] | 0 |
| ks H100 | gru | — | — | — | — | — | 1 |
| ks H100 | ph | — | — | — | — | — | 1 |
| turb H100 | linear | — | — | — | — | — | 2 |
| turb H100 | free | 0.5243 [0.1173, 0.9082] | 0.2927 [0.03756, 0.5527] | 0.1154 [-0.06778, 0.3199] | 0.08227 [0.01254, 0.1547] | -2.184 [-2.589, -1.816] | 0 |
| turb H100 | gru | — | — | — | — | — | 2 |
| turb H100 | ph | — | — | — | — | — | 2 |

## jets · data 42 · multi_jump · dmdc · H500

Training bundles × initial trajectories = 1 × 16. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | — | — | — | — | — | — | — | — | — | — | — | — |
| gru/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| gru/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| gru/projection | — | — | — | — | — | — | — | — | — | — | — | — |
| linear/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| linear/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| linear/projection | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/adaptive0 | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/clip | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/fixed0 | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/mix0.25 | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/mix0.5 | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/mix0.75 | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/no_history | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/no_update | — | — | — | — | — | — | — | — | — | — | — | — |
| ph/projection | — | — | — | — | — | — | — | — | — | — | — | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.4204 | 0.3716 | 0.4495 | 0.3137 | 0.03512 | 0.08132 | 4.145 | 1.162 | 2.431 |
| early | fixed | 1.122 | 1.504 | 0.6905 | 0.3137 | 0.9399 | -0.3284 | 16.78 | 4.267 | -10.53 |
| early | projection | 0.2433 | 0 | 0.3779 | 0.3137 | 0 | 0 | 3.082 | 1.162 | — |
| middle | adaptive | 1.996 | 4.344 | 8.076 | 1279 | 35.92 | 41.23 | 30.94 | 16.59 | -24.95 |
| middle | fixed | 1.896 | 4.203 | 7.289 | 1279 | 26.9 | 113.5 | 67.19 | 12.82 | -60.04 |
| middle | projection | 0.6098 | 0 | 4.961 | 1279 | 0 | 0 | 2.349 | 1.471 | — |
| late | adaptive | — | — | — | — | — | — | — | — | — |
| late | fixed | — | — | — | — | — | — | — | — | — |
| late | projection | — | — | — | — | — | — | — | — | — |
| blackout | adaptive | 1.227 | 2.057 | 1.446 | 0.8068 | 2.205 | 0.7972 | 15.67 | 7.706 | -4.658 |
| blackout | fixed | 1.389 | 2.333 | 1.382 | 0.8068 | 2.739 | -0.07731 | 20.99 | 11.37 | -9.541 |
| blackout | projection | 0.5219 | 0 | 0.6667 | 0.8068 | 0 | 0 | 2.917 | 2.641 | — |
| paired_clean | adaptive | 1.146 | 1.582 | 1.225 | 0.8068 | 1.521 | 0.3943 | 9.694 | 6.504 | — |
| paired_clean | fixed | 1.314 | 2.153 | 1.307 | 0.8068 | 2.292 | -0.109 | 16.6 | 9.435 | — |
| paired_clean | projection | 0.5219 | 0 | 0.6667 | 0.8068 | 0 | 0 | 2.917 | 2.641 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | — | 5 |
| ph/fixed vs ph/adaptive control_error | — | 5 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 13 |
| ph/fixed vs ph/adaptive relcost_mae | — | 13 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 13 |
| ph/fixed vs ph/adaptive cos_zero | — | 5 |
| ph/fixed vs ph/adaptive selection_gain | — | 13 |
| ph/fixed vs ph/adaptive own_gain | — | 5 |
| ph/fixed vs ph/adaptive win_rate | — | 13 |
| ph/fixed vs ph/adaptive tie_rate | — | 13 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | — | 5 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 13 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 13 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 13 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 13 |
| ph fixed worse reconstruction and lower regret | — | 13 |
| ph/adaptive excess_over_projection | — | 13 |
| ph/fixed excess_over_projection | — | 13 |
| ph/adaptive blackout-clean regret_pct_zero | 5.972 [1.81, 10.89] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 4.388 [0.02005, 10.23] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 13 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 13 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 13 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 13 |
| free | 54 | — | — | — | — | 5 |
| gru | 54 | — | — | — | — | 13 |
| ph | 54 | — | — | — | — | 13 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | — | — | — | — | — | — |
| free | — | — | — | — | — | — |
| gru | — | — | — | — | — | — |
| ph | — | — | — | — | — | — |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | — | — | — | — | — | 0 | 1.115 |
| linear | 2 | — | — | — | — | — | 0 | 1.86 |
| linear | 5 | — | — | — | — | — | 0 | 4.099 |
| linear | 10 | — | — | — | — | — | 0 | 7.808 |
| linear | 20 | — | — | — | — | — | 0.01139 | 15.3 |
| linear | 40 | — | — | — | — | — | 0.02604 | 39.05 |
| free | 1 | — | — | — | — | — | 0 | 12.12 |
| free | 2 | — | — | — | — | — | 0 | 19.99 |
| free | 5 | — | — | — | — | — | 0 | 43.59 |
| free | 10 | — | — | — | — | — | 0.01823 | 83.12 |
| free | 20 | — | — | — | — | — | 0.04883 | 162.8 |
| free | 40 | — | — | — | — | — | 0.07422 | 323.4 |
| gru | 1 | — | — | — | — | — | 0 | 5.274 |
| gru | 2 | — | — | — | — | — | 0 | 9.008 |
| gru | 5 | — | — | — | — | — | 0 | 20.37 |
| gru | 10 | — | — | — | — | — | 0.000651 | 38.58 |
| gru | 20 | — | — | — | — | — | 0.02832 | 75.41 |
| gru | 40 | — | — | — | — | — | 0.05111 | 154.4 |
| ph | 1 | — | — | — | — | — | 0 | 14.36 |
| ph | 2 | — | — | — | — | — | 0 | 23.7 |
| ph | 5 | — | — | — | — | — | 0 | 51.71 |
| ph | 10 | — | — | — | — | — | 0.07747 | 98.55 |
| ph | 20 | — | — | — | — | — | 0.1602 | 191.6 |
| ph | 40 | — | — | — | — | — | 0.1706 | 388.3 |

## jets · data 42 · multi_jump · zero · H100

Training bundles × initial trajectories = 3 × 64. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | 1010 | 2261 | 1.048e+05 | 0.3975 | 0.316 | 0.007812 | 0.09505 | 15.16 | 11.48 | 33.88 | 0.4493 | 0.1307 |
| free/fixed | 16.36 | 39.6 | 122 | 0.3031 | 0.2236 | 0.01432 | 0.0625 | 22.2 | 18.81 | 47.89 | 0.2721 | 0.08567 |
| free/projection | 0.4876 | 0 | 0.6229 | 0.8704 | 0.7324 | 0.3151 | 0.6888 | 1.99 | 1.238 | 4.903 | 0.8277 | 0.02501 |
| gru/adaptive | 0.9653 | 1.785 | 1.056 | 0.4716 | 0.3708 | 0.00651 | 0.1458 | 11.49 | 7.921 | 23.9 | 0.4447 | 0.09907 |
| gru/fixed | 1.165 | 2.32 | 1.201 | 0.345 | 0.2578 | 0.03385 | 0.09375 | 17.95 | 14.59 | 37.55 | 0.2744 | 0.05271 |
| gru/projection | 0.4876 | 0 | 0.6236 | 0.8382 | 0.6914 | 0.2357 | 0.5664 | 3.057 | 1.924 | 7.368 | 0.7568 | 0.02995 |
| linear/adaptive | 0.97 | 1.833 | 1.082 | 0.465 | 0.3704 | 0 | 0.1198 | 11.36 | 7.846 | 23.68 | 0.4438 | 0.08097 |
| linear/fixed | 1.161 | 2.326 | 1.218 | 0.3578 | 0.2677 | 0.03906 | 0.1003 | 17.68 | 14.29 | 36.19 | 0.2724 | 0.0411 |
| linear/projection | 0.4876 | 0 | 0.6411 | 0.8742 | 0.7399 | 0.2943 | 0.6862 | 2.099 | 1.245 | 5.484 | 0.8298 | 0.02298 |
| ph/adaptive | 1.083 | 1.989 | 1.134 | 0.4918 | 0.3869 | 0.002604 | 0.1068 | 12.31 | 8.838 | 27.04 | 0.4637 | 0.1119 |
| ph/adaptive0 | 1.088 | 2.006 | 1.136 | 0.4961 | 0.3923 | 0.01432 | 0.1328 | 12.17 | 8.707 | 26.25 | 0.4726 | 0.09348 |
| ph/clip | 1.048 | 1.879 | 1.107 | 0.5086 | 0.3996 | 0.01302 | 0.1263 | 11.4 | 8.315 | 25.12 | 0.4485 | 0.08152 |
| ph/fixed | 1.318 | 2.491 | 1.315 | 0.3677 | 0.274 | 0.03776 | 0.07161 | 19.51 | 16.12 | 42.06 | 0.277 | 0.08824 |
| ph/fixed0 | 1.204 | 2.289 | 1.218 | 0.4092 | 0.3068 | 0.02214 | 0.08854 | 17.05 | 13.67 | 34.65 | 0.3413 | 0.08453 |
| ph/mix0.25 | 1.198 | 2.257 | 1.213 | 0.4156 | 0.313 | 0.03646 | 0.08854 | 17.44 | 14.38 | 35.59 | 0.3599 | 0.08173 |
| ph/mix0.5 | 1.127 | 2.106 | 1.158 | 0.4663 | 0.3597 | 0.01693 | 0.09635 | 12.97 | 9.372 | 28.36 | 0.4277 | 0.08898 |
| ph/mix0.75 | 1.089 | 2.015 | 1.133 | 0.4887 | 0.3841 | 0.01562 | 0.1042 | 12.28 | 8.795 | 26.99 | 0.4632 | 0.101 |
| ph/no_history | 0.8867 | 1.77 | 0.9058 | 0.5753 | 0.451 | 0.05469 | 0.2253 | 7.066 | 4.151 | 13.8 | 0.3126 | 0.00944 |
| ph/no_update | 1.182 | 2.102 | 1.217 | 0.5224 | 0.4095 | 0.04167 | 0.1784 | 9.243 | 5.529 | 17.16 | 0.2702 | 0.01004 |
| ph/projection | 0.4876 | 0 | 0.6082 | 0.8897 | 0.7559 | 0.3099 | 0.7005 | 1.819 | 1.036 | 4.793 | 0.8492 | 0.02403 |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.4044 | 0.3627 | 0.4848 | 0.337 | 0.04363 | 0.1081 | 2.678 | 3.151 | 10.71 |
| early | fixed | 1.054 | 1.547 | 1.251 | 0.337 | 1.983 | 0.05516 | 17.41 | 5.542 | -3.841 |
| early | projection | 0.228 | 0 | 0.3832 | 0.337 | 0 | 0 | 1.885 | 2.847 | — |
| middle | adaptive | 1.172 | 2.204 | 2.211 | 1.117 | 8.398 | 1.005 | 12.22 | 7.546 | -3.765 |
| middle | fixed | 1.248 | 2.552 | 2.16 | 1.117 | 8.763 | 0.6169 | 15.85 | 8.605 | -7.209 |
| middle | projection | 0.5747 | 0 | 0.7348 | 1.117 | 0 | 0 | 1.6 | 2.087 | — |
| late | adaptive | 1.525 | 3.017 | 2.949 | 1.619 | 18.29 | 1.736 | 20.71 | 9.688 | -13.38 |
| late | fixed | 1.647 | 3.201 | 2.904 | 1.619 | 15.18 | 2.122 | 25.56 | 10.08 | -17.27 |
| late | projection | 0.5833 | 0 | 0.8575 | 1.619 | 0 | 0 | 1.732 | 1.913 | — |
| blackout | adaptive | 1.23 | 2.373 | 2.345 | 1.702 | 7.79 | 1.629 | 13.62 | 9.551 | -7.453 |
| blackout | fixed | 1.322 | 2.664 | 2.207 | 1.702 | 7.016 | 1.165 | 19.22 | 11.74 | -12.44 |
| blackout | projection | 0.5645 | 0 | 0.8865 | 1.702 | 0 | 0 | 2.059 | 1.549 | — |
| paired_clean | adaptive | 1.131 | 2.054 | 1.966 | 1.702 | 4.584 | 1.394 | 10.8 | 7.213 | — |
| paired_clean | fixed | 1.213 | 2.486 | 1.942 | 1.702 | 5.153 | 0.4882 | 13 | 9.606 | — |
| paired_clean | projection | 0.5645 | 0 | 0.8865 | 1.702 | 0 | 0 | 2.059 | 1.549 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.2347 [0.1874, 0.2905] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.5019 [0.3653, 0.6442] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | 7.202 [4.967, 9.586] | 0 |
| ph/fixed vs ph/adaptive relcost_mae | 0.1332 [0.0527, 0.2146] | 0 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | 7.278 [5.066, 9.645] | 0 |
| ph/fixed vs ph/adaptive cos_zero | -0.1868 [-0.2356, -0.1377] | 0 |
| ph/fixed vs ph/adaptive selection_gain | -7.202 [-9.586, -4.967] | 0 |
| ph/fixed vs ph/adaptive own_gain | -6.719 [-8.963, -4.603] | 0 |
| ph/fixed vs ph/adaptive win_rate | 0.1667 [0.09375, 0.2552] | 0 |
| ph/fixed vs ph/adaptive tie_rate | 0 [0, 0] | 0 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 1.508 [0.4353, 2.587] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | 4.742 [3.356, 6.282] | 0 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | -0.1379 [-0.6113, 0.2769] | 0 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | 0.6607 [0.164, 1.243] | 0 |
| ph/projection vs ph/adaptive regret_pct_zero | -10.49 [-11.99, -9.103] | 0 |
| ph fixed worse reconstruction and lower regret | 0.1289 [0.09375, 0.1641] | 0 |
| ph/adaptive excess_over_projection | 9.75 [7.853, 12.32] | 0 |
| ph/fixed excess_over_projection | 9.224 [7.712, 10.95] | 0 |
| ph/adaptive blackout-clean regret_pct_zero | 2.824 [1.128, 4.548] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 6.217 [3.414, 9.344] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | 0.9464 [-0.4865, 2.429] | 0 |
| ph/adaptive vs free/adaptive regret_pct_zero | -2.851 [-6.058, -0.3024] | 0 |
| ph/adaptive vs gru/adaptive regret_pct_zero | 0.8116 [-1.862, 3.33] | 0 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | 9.005 | 11.96 | 19.16 | 7.199 [4.967, 9.577] | 0 |
| free | 54 | 9.195 | 12.15 | 19.37 | 7.215 [4.976, 9.596] | 0 |
| gru | 54 | 8.85 | 11.81 | 19.01 | 7.202 [4.967, 9.586] | 0 |
| ph | 54 | 9.035 | 9.008 | 14.37 | 5.367 [3.928, 6.919] | 0 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3347 | 0.4289 | 6.715 | 0.9844 | -1.935 [-2.109, -1.773] | 0.7286 [0.5205, 0.9355] |
| free | 0.3687 | 0.4567 | 7.788 | 0.9753 | -8.024e+10 [-4.789e+11, 2.739e+07] | 1.477 [1, 2.132] |
| gru | 0.3674 | 0.4422 | 7.556 | 0.9896 | -2.593 [-3.366, -1.978] | 0.7389 [0.4735, 1.037] |
| ph | 0.3707 | 0.4557 | 7.516 | 0.987 | -2.237 [-2.504, -2.026] | 0.964 [0.7227, 1.219] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 18.85 | 15.02 | -3.832 | 1.039 | 1.559 | 0 | 1.145 |
| linear | 2 | 18.16 | 15.3 | -2.859 | 1.71 | 1.082 | 0 | 1.91 |
| linear | 5 | 17.62 | 16.62 | -0.9965 | 2.822 | 0.7722 | 0 | 4.248 |
| linear | 10 | 17.33 | 16.74 | -0.5838 | 3.165 | 0.5843 | 0.0004883 | 8.152 |
| linear | 20 | 17.01 | 15.78 | -1.228 | 3.219 | 0.3333 | 0.04696 | 15.89 |
| linear | 40 | 16.92 | 15.75 | -1.168 | 3.26 | 0.184 | 0.08114 | 40.23 |
| free | 1 | 1.006e+11 | 14.99 | -1.006e+11 | 1.039 | 6.201e+08 | 0 | 12.45 |
| free | 2 | 1.828e+12 | 15.21 | -1.828e+12 | 1.762 | 8.257e+13 | 0 | 20.52 |
| free | 5 | 1.298e+10 | 16.78 | -1.298e+10 | 3.115 | 1.78e+10 | 0 | 45.28 |
| free | 10 | 1.201e+10 | 17.62 | -1.201e+10 | 3.739 | 3.205e+11 | 0.01725 | 86.31 |
| free | 20 | 1.018e+10 | 16.58 | -1.018e+10 | 3.848 | 1.131e+10 | 0.09768 | 168.6 |
| free | 40 | 2.035e+10 | 16.47 | -2.035e+10 | 3.853 | 3.583e+10 | 0.1321 | 335.7 |
| gru | 1 | 18.5 | 15 | -3.5 | 1.039 | 1.805 | 0 | 5.613 |
| gru | 2 | 17.64 | 15.27 | -2.371 | 1.78 | 1.309 | 0 | 9.618 |
| gru | 5 | 16.85 | 16.6 | -0.2474 | 3.056 | 0.9038 | 0 | 21.83 |
| gru | 10 | 16.44 | 16.81 | 0.3769 | 3.48 | 0.6764 | 0.003879 | 42.06 |
| gru | 20 | 16.04 | 15.78 | -0.257 | 3.567 | 0.4023 | 0.06445 | 82.53 |
| gru | 40 | 15.9 | 15.73 | -0.1679 | 3.677 | 0.2515 | 0.09907 | 165.6 |
| ph | 1 | 21.72 | 14.94 | -6.775 | 1.039 | 1.45 | 0 | 15.07 |
| ph | 2 | 21.02 | 15.09 | -5.931 | 1.749 | 1.063 | 0 | 24.86 |
| ph | 5 | 20.25 | 16.28 | -3.976 | 3.074 | 0.7295 | 0 | 54.67 |
| ph | 10 | 19.85 | 16.79 | -3.056 | 3.704 | 0.5358 | 0.01348 | 104.3 |
| ph | 20 | 19.56 | 15.99 | -3.573 | 3.783 | 0.352 | 0.08523 | 203 |
| ph | 40 | 19.48 | 15.91 | -3.574 | 3.749 | 0.2497 | 0.1121 | 405.8 |

## jets · data 42 · multi_jump · zero · H500

Training bundles × initial trajectories = 1 × 16. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 0.4964 | 0 | — | — | — | — | — | — | — | — | 0.8506 | — |
| gru/adaptive | 1.057 | 2.375 | — | — | — | — | — | — | — | — | 0.4358 | — |
| gru/fixed | 1.22 | 2.676 | — | — | — | — | — | — | — | — | 0.3201 | — |
| gru/projection | 0.4964 | 0 | — | — | — | — | — | — | — | — | 0.8116 | — |
| linear/adaptive | 1.016 | 2.321 | — | — | — | — | — | — | — | — | 0.3529 | — |
| linear/fixed | 1.191 | 2.62 | — | — | — | — | — | — | — | — | 0.2679 | — |
| linear/projection | 0.4964 | 0 | — | — | — | — | — | — | — | — | 0.8403 | — |
| ph/adaptive | 1.401 | 2.935 | — | — | — | — | — | — | — | — | 0.3563 | — |
| ph/adaptive0 | 1.362 | 2.76 | — | — | — | — | — | — | — | — | 0.4218 | — |
| ph/clip | 1.272 | 2.378 | — | — | — | — | — | — | — | — | 0.4065 | — |
| ph/fixed | 1.518 | 2.977 | — | — | — | — | — | — | — | — | 0.2793 | — |
| ph/fixed0 | 1.518 | 3.054 | — | — | — | — | — | — | — | — | 0.3067 | — |
| ph/mix0.25 | 1.456 | 3.04 | — | — | — | — | — | — | — | — | 0.3251 | — |
| ph/mix0.5 | 1.423 | 3.046 | — | — | — | — | — | — | — | — | 0.3385 | — |
| ph/mix0.75 | 1.406 | 2.863 | — | — | — | — | — | — | — | — | 0.3981 | — |
| ph/no_history | 0.8866 | 1.812 | — | — | — | — | — | — | — | — | 0.3903 | — |
| ph/no_update | 1.637 | 2.954 | — | — | — | — | — | — | — | — | 0.1701 | — |
| ph/projection | 0.4964 | 0 | — | — | — | — | — | — | — | — | 0.8772 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.3892 | 0.3622 | 0.4546 | 0.267 | 0.04541 | 0.088 | 2.055 | 2.345 | 11.01 |
| early | fixed | 1.053 | 1.498 | 1.135 | 0.267 | 1.689 | -0.08431 | 13.89 | 6.106 | -0.7065 |
| early | projection | 0.2216 | 0 | 0.3478 | 0.267 | 0 | 0 | 1.266 | 1.798 | — |
| middle | adaptive | 1.924 | 4.336 | — | — | — | — | — | 9.981 | -27.87 |
| middle | fixed | 1.871 | 3.881 | — | — | — | — | — | 12.59 | -22.5 |
| middle | projection | 0.6108 | 0 | — | — | — | — | — | 0.3156 | — |
| late | adaptive | 2.071 | 4.694 | — | — | — | — | — | 11.92 | -28.1 |
| late | fixed | 1.826 | 4.148 | — | — | — | — | — | 8.144 | -18.78 |
| late | projection | 0.597 | 0 | — | — | — | — | — | 0.7991 | — |
| blackout | adaptive | 1.222 | 2.347 | 2.381 | 1.851 | 6.774 | 3.101 | 14.09 | 11.82 | -8.453 |
| blackout | fixed | 1.323 | 2.379 | 2.088 | 1.851 | 5.271 | 2.523 | 18.24 | 13.27 | -12.01 |
| blackout | projection | 0.5562 | 0 | 0.9707 | 1.851 | 0 | 0 | 2.777 | 2.531 | — |
| paired_clean | adaptive | 1.122 | 1.952 | 2.109 | 1.851 | 4.6 | 3.449 | 10.64 | 8.613 | — |
| paired_clean | fixed | 1.19 | 2.186 | 1.742 | 1.851 | 2.749 | 1.693 | 10.1 | 7.624 | — |
| paired_clean | projection | 0.5562 | 0 | 0.9707 | 1.851 | 0 | 0 | 2.777 | 2.531 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.117 [0.01096, 0.2265] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.0419 [-0.3548, 0.4088] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 7 |
| ph/fixed vs ph/adaptive relcost_mae | — | 7 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 7 |
| ph/fixed vs ph/adaptive cos_zero | -0.07709 [-0.1908, 0.0296] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 7 |
| ph/fixed vs ph/adaptive own_gain | -0.1435 [-4.716, 4.719] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 7 |
| ph/fixed vs ph/adaptive tie_rate | — | 7 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 1.011 [-1.66, 3.764] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 7 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 7 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 7 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 7 |
| ph fixed worse reconstruction and lower regret | — | 7 |
| ph/adaptive excess_over_projection | — | 7 |
| ph/fixed excess_over_projection | — | 7 |
| ph/adaptive blackout-clean regret_pct_zero | 3.447 [-0.4123, 7.784] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 8.144 [0.9493, 16.35] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 7 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 7 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 7 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 7 |
| free | 54 | 8.938 | 21.29 | 22.38 | 1.096 [-3.647, 5.593] | 0 |
| gru | 54 | — | — | — | — | 7 |
| ph | 54 | — | — | — | — | 7 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3504 | 0.4449 | 7 | 1 | -2.468 [-2.957, -2.013] | 1.357 [0.6803, 2.093] |
| free | — | — | — | — | — | — |
| gru | 0.3875 | 0.4697 | 7.891 | 0.9688 | -2.949 [-3.752, -2.235] | 1.538 [0.7988, 2.3] |
| ph | 0.3859 | 0.4628 | 7.969 | 1 | -4.233 [-5.328, -3.201] | 2.996 [2.001, 4.072] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 20.58 | 17.01 | -3.575 | 1.039 | 1.788 | 0 | 1.082 |
| linear | 2 | 19.73 | 17.44 | -2.289 | 1.716 | 1.293 | 0 | 1.802 |
| linear | 5 | 18.92 | 19.13 | 0.219 | 2.87 | 0.8173 | 0 | 4.027 |
| linear | 10 | 18.63 | 19.68 | 1.045 | 3.276 | 0.6732 | 0.002604 | 7.711 |
| linear | 20 | 18.21 | 18.37 | 0.1627 | 3.261 | 0.377 | 0.05436 | 15.07 |
| linear | 40 | 18.12 | 18.37 | 0.25 | 3.324 | 0.2394 | 0.0944 | 38.11 |
| free | 1 | — | — | — | — | — | 0 | 11.28 |
| free | 2 | — | — | — | — | — | 0 | 18.5 |
| free | 5 | — | — | — | — | — | 0 | 40.2 |
| free | 10 | — | — | — | — | — | 0.01823 | 76.61 |
| free | 20 | — | — | — | — | — | 0.08529 | 151.2 |
| free | 40 | — | — | — | — | — | 0.1263 | 298.3 |
| gru | 1 | 21.71 | 16.74 | -4.964 | 1.039 | 1.894 | 0 | 4.849 |
| gru | 2 | 20.77 | 17.06 | -3.714 | 1.772 | 1.394 | 0 | 8.32 |
| gru | 5 | 19.75 | 18.84 | -0.9116 | 3.048 | 0.9195 | 0 | 18.74 |
| gru | 10 | 19.31 | 19.56 | 0.2512 | 3.512 | 0.6812 | 0.005534 | 36.06 |
| gru | 20 | 18.87 | 18.32 | -0.55 | 3.566 | 0.4133 | 0.07389 | 71.84 |
| gru | 40 | 18.76 | 18.28 | -0.4769 | 3.706 | 0.3091 | 0.1113 | 141.9 |
| ph | 1 | 47.12 | 16.9 | -30.23 | 1.039 | 1.927 | 0 | 13.4 |
| ph | 2 | 46.06 | 17.22 | -28.84 | 1.784 | 1.539 | 0 | 22.21 |
| ph | 5 | 44.32 | 19.25 | -25.07 | 3.313 | 1.083 | 0 | 48.61 |
| ph | 10 | 43.3 | 21.12 | -22.18 | 4.256 | 0.7683 | 0.07552 | 93.43 |
| ph | 20 | 42.98 | 20.08 | -22.89 | 4.353 | 0.6383 | 0.1712 | 182.2 |
| ph | 40 | 42.89 | 19.89 | -23 | 4.328 | 0.5745 | 0.2005 | 359.1 |

## jets · data 202709 · multi_jump · zero · H100

Training bundles × initial trajectories = 3 × 64. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | 1.58e+11 | 1.507e+11 | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 0.4947 | 0 | — | — | — | — | — | — | — | — | 0.7951 | — |
| gru/adaptive | 0.99 | 1.718 | — | — | — | — | — | — | — | — | 0.426 | — |
| gru/fixed | 1.181 | 2.111 | — | — | — | — | — | — | — | — | 0.2305 | — |
| gru/projection | 0.4947 | 0 | — | — | — | — | — | — | — | — | 0.7387 | — |
| linear/adaptive | 0.9774 | 1.693 | — | — | — | — | — | — | — | — | 0.4409 | — |
| linear/fixed | 1.158 | 2.096 | — | — | — | — | — | — | — | — | 0.2489 | — |
| linear/projection | 0.4947 | 0 | — | — | — | — | — | — | — | — | 0.8026 | — |
| ph/adaptive | 1.111 | 1.981 | — | — | — | — | — | — | — | — | 0.4083 | — |
| ph/adaptive0 | 1.126 | 2.01 | — | — | — | — | — | — | — | — | 0.4168 | — |
| ph/clip | 1.059 | 1.854 | — | — | — | — | — | — | — | — | 0.4007 | — |
| ph/fixed | 1.371 | 2.5 | — | — | — | — | — | — | — | — | 0.2059 | — |
| ph/fixed0 | 1.253 | 2.301 | — | — | — | — | — | — | — | — | 0.2555 | — |
| ph/mix0.25 | 1.241 | 2.266 | — | — | — | — | — | — | — | — | 0.2787 | — |
| ph/mix0.5 | 1.171 | 2.138 | — | — | — | — | — | — | — | — | 0.3482 | — |
| ph/mix0.75 | 1.128 | 2.034 | — | — | — | — | — | — | — | — | 0.3937 | — |
| ph/no_history | 0.8925 | 1.582 | — | — | — | — | — | — | — | — | 0.2949 | — |
| ph/no_update | 1.094 | 1.924 | — | — | — | — | — | — | — | — | 0.2407 | — |
| ph/projection | 0.4947 | 0 | — | — | — | — | — | — | — | — | 0.8262 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.4349 | 0.3778 | 0.4867 | 0.3712 | 0.05049 | 0.08684 | 2.261 | 2.88 | 9.376 |
| early | fixed | 1.039 | 1.468 | 1.19 | 0.3712 | 1.677 | 0.05329 | 17.41 | 4.177 | -5.66 |
| early | projection | 0.2528 | 0 | 0.4023 | 0.3712 | 0 | 0 | 1.544 | 2.33 | — |
| middle | adaptive | 1.194 | 2.12 | 2.023 | 0.9942 | 6.897 | 0.8046 | 14.4 | 8.195 | -6.667 |
| middle | fixed | 1.329 | 2.489 | 2.037 | 0.9942 | 6.605 | 0.8874 | 20.88 | 10.02 | -13.24 |
| middle | projection | 0.5838 | 0 | 0.7062 | 0.9942 | 0 | 0 | 1.698 | 1.148 | — |
| late | adaptive | 1.605 | 3.056 | — | — | — | — | — | 10.88 | -18.94 |
| late | fixed | 1.777 | 3.433 | — | — | — | — | — | 10.4 | -23.53 |
| late | projection | 0.578 | 0 | — | — | — | — | — | 2.058 | — |
| blackout | adaptive | 1.212 | 2.373 | 2.103 | 1.592 | 6.74 | 1.086 | 15.31 | 9.13 | -9.053 |
| blackout | fixed | 1.339 | 2.611 | 1.986 | 1.592 | 6.084 | 0.2717 | 20.5 | 10.4 | -14.16 |
| blackout | projection | 0.5643 | 0 | 0.8329 | 1.592 | 0 | 0 | 1.837 | 1.232 | — |
| paired_clean | adaptive | 1.135 | 2.115 | 1.911 | 1.592 | 5.275 | 0.6334 | 11.39 | 6.852 | — |
| paired_clean | fixed | 1.281 | 2.518 | 1.881 | 1.592 | 5.331 | 0.2125 | 14.33 | 9.35 | — |
| paired_clean | projection | 0.5643 | 0 | 0.8329 | 1.592 | 0 | 0 | 1.837 | 1.232 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.2596 [0.2022, 0.3307] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.5186 [0.3732, 0.6919] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 2 |
| ph/fixed vs ph/adaptive relcost_mae | — | 2 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 2 |
| ph/fixed vs ph/adaptive cos_zero | -0.2025 [-0.2568, -0.1486] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 2 |
| ph/fixed vs ph/adaptive own_gain | -7.827 [-10.41, -5.566] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 2 |
| ph/fixed vs ph/adaptive tie_rate | — | 2 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 0.9761 [-0.01845, 1.939] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 2 |
| ph fixed worse reconstruction and lower regret | — | 2 |
| ph/adaptive excess_over_projection | — | 2 |
| ph/fixed excess_over_projection | — | 2 |
| ph/adaptive blackout-clean regret_pct_zero | 3.918 [1.86, 6.563] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 6.17 [3.784, 8.698] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 2 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 2 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 2 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 2 |
| free | 54 | 8.38 | 14.43 | 22.5 | 8.071 [5.751, 10.74] | 0 |
| gru | 54 | — | — | — | — | 2 |
| ph | 54 | — | — | — | — | 2 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3416 | 0.4434 | 6.824 | 0.9766 | -1.672 [-1.844, -1.507] | 0.619 [0.4073, 0.8416] |
| free | — | — | — | — | — | — |
| gru | 0.378 | 0.4529 | 7.855 | 0.9896 | -2.43 [-3.016, -1.652] | 0.9131 [0.518, 1.292] |
| ph | 0.3801 | 0.4641 | 7.75 | 0.9805 | -2.167 [-2.475, -1.896] | 1.311 [1.045, 1.591] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 17.82 | 14.21 | -3.612 | 1.039 | 1.411 | 0 | 1.126 |
| linear | 2 | 17.22 | 14.47 | -2.745 | 1.683 | 0.987 | 0 | 1.887 |
| linear | 5 | 16.74 | 15.61 | -1.124 | 2.754 | 0.6917 | 0 | 4.194 |
| linear | 10 | 16.51 | 15.73 | -0.7842 | 3.105 | 0.5349 | 0.0004883 | 8.064 |
| linear | 20 | 16.22 | 14.84 | -1.38 | 3.129 | 0.2874 | 0.04069 | 15.77 |
| linear | 40 | 16.15 | 14.83 | -1.321 | 3.192 | 0.1594 | 0.07389 | 39.85 |
| free | 1 | — | — | — | — | — | 0 | 12.3 |
| free | 2 | — | — | — | — | — | 0 | 20.22 |
| free | 5 | — | — | — | — | — | 0 | 44.64 |
| free | 10 | — | — | — | — | — | 0.02748 | 84.82 |
| free | 20 | — | — | — | — | — | 0.1157 | 164.9 |
| free | 40 | — | — | — | — | — | 0.1599 | 329.7 |
| gru | 1 | 18.21 | 14.2 | -4.011 | 1.039 | 1.722 | 0 | 5.568 |
| gru | 2 | 17.4 | 14.51 | -2.895 | 1.762 | 1.261 | 0 | 9.598 |
| gru | 5 | 16.67 | 15.94 | -0.7269 | 3.014 | 0.8564 | 0 | 21.55 |
| gru | 10 | 16.32 | 16.24 | -0.0728 | 3.437 | 0.6608 | 0.003689 | 41.4 |
| gru | 20 | 15.91 | 15.12 | -0.7973 | 3.517 | 0.3818 | 0.06068 | 81.04 |
| gru | 40 | 15.78 | 15.11 | -0.6676 | 3.669 | 0.2325 | 0.09863 | 163.4 |
| ph | 1 | 19.62 | 14.16 | -5.463 | 1.039 | 1.382 | 0 | 14.9 |
| ph | 2 | 18.96 | 14.42 | -4.546 | 1.756 | 1.021 | 0 | 24.54 |
| ph | 5 | 18.2 | 15.8 | -2.402 | 3.101 | 0.7057 | 0 | 53.94 |
| ph | 10 | 17.8 | 16.4 | -1.398 | 3.761 | 0.5166 | 0.01858 | 102.5 |
| ph | 20 | 17.53 | 15.52 | -2.017 | 3.851 | 0.3433 | 0.09109 | 200.5 |
| ph | 40 | 17.46 | 15.47 | -1.985 | 3.834 | 0.2499 | 0.1194 | 399.5 |

## ks · data 42 · stationary · dmdc · H500

Training bundles × initial trajectories = 1 × 16. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 4.047e-06 | 0 | — | — | — | — | — | — | — | — | 0.9534 | — |
| gru/adaptive | 1.001 | 0.4779 | — | — | — | — | — | — | — | — | 0.6181 | — |
| gru/fixed | 1.148 | 0.5657 | — | — | — | — | — | — | — | — | 0.585 | — |
| gru/projection | 4.047e-06 | 0 | — | — | — | — | — | — | — | — | 0.5755 | — |
| linear/adaptive | 0.681 | 0.2849 | — | — | — | — | — | — | — | — | 0.5591 | — |
| linear/fixed | 0.7574 | 0.3528 | — | — | — | — | — | — | — | — | 0.5346 | — |
| linear/projection | 4.047e-06 | 0 | — | — | — | — | — | — | — | — | 0.9385 | — |
| ph/adaptive | 0.7268 | 0.3137 | — | — | — | — | — | — | — | — | 0.6901 | — |
| ph/adaptive0 | 0.6902 | 0.2843 | — | — | — | — | — | — | — | — | 0.6945 | — |
| ph/clip | 0.7801 | 0.3797 | — | — | — | — | — | — | — | — | 0.6538 | — |
| ph/fixed | 0.9959 | 0.4555 | — | — | — | — | — | — | — | — | 0.5847 | — |
| ph/fixed0 | 0.8197 | 0.3753 | — | — | — | — | — | — | — | — | 0.6349 | — |
| ph/mix0.25 | 0.8476 | 0.3751 | — | — | — | — | — | — | — | — | 0.6239 | — |
| ph/mix0.5 | 0.7414 | 0.32 | — | — | — | — | — | — | — | — | 0.6694 | — |
| ph/mix0.75 | 0.6963 | 0.2934 | — | — | — | — | — | — | — | — | 0.6917 | — |
| ph/no_history | 0.8468 | 0.4283 | — | — | — | — | — | — | — | — | 0.7775 | — |
| ph/no_update | 2.703 | 1.704 | — | — | — | — | — | — | — | — | 0.2713 | — |
| ph/projection | 4.047e-06 | 0 | — | — | — | — | — | — | — | — | 0.9438 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.1349 | 0.08754 | 0.2911 | 0.07438 | 0.0543 | 0.03588 | 0.4818 | 0.09826 | 48.1 |
| early | fixed | 0.417 | 0.3518 | 0.6469 | 0.07438 | 1.055 | -0.1185 | 6.812 | 1.944 | 41.76 |
| early | projection | 1.187e-06 | 0 | 0.1956 | 0.07438 | 0 | 0 | 0.3125 | 0.03439 | — |
| middle | adaptive | 1.165 | 0.4717 | — | — | — | — | — | 10.49 | 20.84 |
| middle | fixed | 1.707 | 0.6834 | — | — | — | — | — | 14.62 | 8.095 |
| middle | projection | 3.664e-06 | 0 | — | — | — | — | — | 1.746 | — |
| late | adaptive | 1.064 | 0.3897 | — | — | — | — | — | 10.27 | 24.15 |
| late | fixed | 1.155 | 0.4187 | — | — | — | — | — | 10.76 | 21.32 |
| late | projection | 3.983e-06 | 0 | — | — | — | — | — | 1.555 | — |
| blackout | adaptive | 0.5433 | 0.306 | 0.6888 | 0.3103 | 1.483 | -0.5775 | 2.549 | 2.25 | 38.08 |
| blackout | fixed | 0.7047 | 0.3682 | 1.087 | 0.3103 | 3.152 | -0.1072 | 19.33 | 5.858 | 21.57 |
| blackout | projection | 7.354e-06 | 0 | 0.3103 | 0.3103 | 0 | 0 | 0.3753 | 0.6565 | — |
| paired_clean | adaptive | 0.4883 | 0.2236 | 0.7126 | 0.3103 | 1.239 | -0.7061 | 0.4601 | 1.633 | — |
| paired_clean | fixed | 0.6379 | 0.2626 | 0.7841 | 0.3103 | 1.349 | -0.4123 | 10.63 | 1.666 | — |
| paired_clean | projection | 7.354e-06 | 0 | 0.3103 | 0.3103 | 0 | 0 | 0.3753 | 0.6565 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.2691 [0.05913, 0.5017] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.1418 [0.0303, 0.257] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 16 |
| ph/fixed vs ph/adaptive relcost_mae | — | 16 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 16 |
| ph/fixed vs ph/adaptive cos_zero | -0.1054 [-0.1735, -0.0478] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 16 |
| ph/fixed vs ph/adaptive own_gain | -9.609 [-16.85, -3.359] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 16 |
| ph/fixed vs ph/adaptive tie_rate | — | 16 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 2.517 [0.1094, 5.321] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 16 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 16 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 16 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 16 |
| ph fixed worse reconstruction and lower regret | — | 16 |
| ph/adaptive excess_over_projection | — | 16 |
| ph/fixed excess_over_projection | — | 16 |
| ph/adaptive blackout-clean regret_pct_zero | 2.089 [0.02834, 5.843] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 8.704 [2.299, 16.2] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 16 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 16 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 16 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 16 |
| free | 54 | 35.94 | 2.913 | 12.67 | 9.756 [3.28, 17.18] | 0 |
| gru | 54 | — | — | — | — | 16 |
| ph | 54 | — | — | — | — | 16 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3453 | 0.3802 | 10 | 0.9844 | -2.154 [-3.305, -1.542] | -1.309 [-1.623, -0.7196] |
| free | — | — | — | — | — | — |
| gru | 0.3074 | 0.3215 | 9.344 | 0.9375 | -5.332 [-5.609, -4.958] | -1.51 [-1.602, -1.372] |
| ph | 0.3117 | 0.3591 | 9.875 | 0.9844 | -3.011 [-3.454, -2.679] | -1.915 [-2.022, -1.772] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 8.453 | 6.444 | -2.008 | 1.039 | 0.7004 | 0 | 1.09 |
| linear | 2 | 8.011 | 6.143 | -1.868 | 1.872 | 0.6259 | 0 | 1.844 |
| linear | 5 | 7.039 | 5.468 | -1.571 | 3.973 | 0.472 | 0 | 4.063 |
| linear | 10 | 6.376 | 5.104 | -1.271 | 5.765 | 0.3725 | 0.1628 | 7.785 |
| linear | 20 | 6.316 | 5.156 | -1.16 | 6.062 | 0.3521 | 0.2985 | 15.22 |
| linear | 40 | 6.298 | 5.136 | -1.163 | 5.726 | 0.3458 | 0.3154 | 38.65 |
| free | 1 | — | — | — | — | — | 0 | 11.22 |
| free | 2 | — | — | — | — | — | 0 | 18.38 |
| free | 5 | — | — | — | — | — | 0 | 40.13 |
| free | 10 | — | — | — | — | — | 0.2842 | 75.52 |
| free | 20 | — | — | — | — | — | 0.332 | 146.6 |
| free | 40 | — | — | — | — | — | 0.3415 | 293.2 |
| gru | 1 | 12.21 | 6.275 | -5.937 | 1.039 | 1.252 | 0 | 5.238 |
| gru | 2 | 11.21 | 5.867 | -5.341 | 2.024 | 1.183 | 0 | 9.153 |
| gru | 5 | 8.851 | 5.101 | -3.75 | 4.776 | 0.9246 | 0 | 20.67 |
| gru | 10 | 7.238 | 4.854 | -2.384 | 7.285 | 0.7181 | 0.4837 | 39.63 |
| gru | 20 | 6.954 | 4.865 | -2.089 | 7.33 | 0.7018 | 0.6504 | 78.31 |
| gru | 40 | 6.879 | 4.765 | -2.114 | 7.24 | 0.7164 | 0.6582 | 151.2 |
| ph | 1 | 7.975 | 6.267 | -1.708 | 1.039 | 0.8862 | 0 | 13.12 |
| ph | 2 | 7.347 | 5.842 | -1.505 | 2.008 | 0.8054 | 0 | 21.61 |
| ph | 5 | 5.944 | 4.964 | -0.9797 | 4.615 | 0.5829 | 0 | 47.45 |
| ph | 10 | 5.068 | 4.495 | -0.5731 | 6.854 | 0.4173 | 0.3128 | 90.42 |
| ph | 20 | 4.99 | 4.366 | -0.6237 | 6.663 | 0.4099 | 0.4749 | 176.9 |
| ph | 40 | 4.964 | 4.352 | -0.6118 | 6.531 | 0.4285 | 0.5124 | 378.4 |

## ks · data 42 · stationary · zero · H100

Training bundles × initial trajectories = 3 × 64. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | 0.1553 | 0.1271 | — | — | — | — | — | — | — | — | 0.9772 | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 1.434e-06 | 0 | — | — | — | — | — | — | — | — | 0.9922 | — |
| gru/adaptive | 0.2381 | 0.1847 | — | — | — | — | — | — | — | — | 0.8866 | — |
| gru/fixed | 0.2821 | 0.2269 | — | — | — | — | — | — | — | — | 0.8778 | — |
| gru/projection | 1.434e-06 | 0 | — | — | — | — | — | — | — | — | 0.9483 | — |
| linear/adaptive | 0.1595 | 0.1145 | — | — | — | — | — | — | — | — | 0.9519 | — |
| linear/fixed | 0.2104 | 0.164 | — | — | — | — | — | — | — | — | 0.9377 | — |
| linear/projection | 1.434e-06 | 0 | — | — | — | — | — | — | — | — | 0.9596 | — |
| ph/adaptive | 0.2931 | 0.2584 | — | — | — | — | — | — | — | — | 0.9297 | — |
| ph/adaptive0 | 0.3224 | 0.2802 | — | — | — | — | — | — | — | — | 0.9156 | — |
| ph/clip | 0.2967 | 0.272 | — | — | — | — | — | — | — | — | 0.9281 | — |
| ph/fixed | 0.4387 | 0.412 | — | — | — | — | — | — | — | — | 0.8659 | — |
| ph/fixed0 | 0.3987 | 0.3606 | — | — | — | — | — | — | — | — | 0.8823 | — |
| ph/mix0.25 | 0.3933 | 0.3638 | — | — | — | — | — | — | — | — | 0.8843 | — |
| ph/mix0.5 | 0.3458 | 0.3111 | — | — | — | — | — | — | — | — | 0.9043 | — |
| ph/mix0.75 | 0.2974 | 0.264 | — | — | — | — | — | — | — | — | 0.9246 | — |
| ph/no_history | 0.3043 | 0.2234 | — | — | — | — | — | — | — | — | 0.9329 | — |
| ph/no_update | 1.333 | 1.24 | — | — | — | — | — | — | — | — | 0.4492 | — |
| ph/projection | 1.434e-06 | 0 | — | — | — | — | — | — | — | — | 0.9914 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.1249 | 0.08437 | 0.3581 | 0.1403 | 0.05429 | 0.0686 | 0.3207 | 0.08161 | 47 |
| early | fixed | 0.3142 | 0.2798 | 0.543 | 0.1403 | 0.6201 | -0.05739 | 3.093 | 0.6735 | 44.27 |
| early | projection | 1.071e-06 | 0 | 0.272 | 0.1403 | 0 | 0 | 0.1191 | 0.0342 | — |
| middle | adaptive | 0.2361 | 0.2107 | 0.792 | 0.1515 | 0.9874 | 0.252 | 1.756 | 0.2502 | 45.44 |
| middle | fixed | 0.3042 | 0.3001 | 0.8719 | 0.1515 | 1.641 | 0.08639 | 3.583 | 1.124 | 43.76 |
| middle | projection | 1.498e-06 | 0 | 0.3003 | 0.1515 | 0 | 0 | 0.1779 | 0.0917 | — |
| late | adaptive | 0.5248 | 0.438 | — | — | — | — | — | 1.901 | 36.59 |
| late | fixed | 0.7114 | 0.6376 | — | — | — | — | — | 3.084 | 31.13 |
| late | projection | 1.611e-06 | 0 | — | — | — | — | — | 0.04217 | — |
| blackout | adaptive | 0.2867 | 0.3004 | 1.081 | 0.1329 | 2.058 | 0.3481 | 2.342 | 0.7264 | 44.26 |
| blackout | fixed | 0.4251 | 0.4306 | 1.218 | 0.1329 | 3.78 | 0.07378 | 6.975 | 1.636 | 39.79 |
| blackout | projection | 1.558e-06 | 0 | 0.2756 | 0.1329 | 0 | 0 | 0.1734 | 0.03902 | — |
| paired_clean | adaptive | 0.2049 | 0.1843 | 0.7356 | 0.1329 | 0.8273 | 0.213 | 1.443 | 0.3903 | — |
| paired_clean | fixed | 0.2965 | 0.2891 | 0.8438 | 0.1329 | 1.638 | 0.1385 | 3.089 | 1.024 | — |
| paired_clean | projection | 1.558e-06 | 0 | 0.2756 | 0.1329 | 0 | 0 | 0.1734 | 0.03902 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.1456 [0.02868, 0.313] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.1537 [0.03402, 0.3421] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 1 |
| ph/fixed vs ph/adaptive relcost_mae | — | 1 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 1 |
| ph/fixed vs ph/adaptive cos_zero | -0.06387 [-0.1314, -0.009985] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 1 |
| ph/fixed vs ph/adaptive own_gain | -3.585 [-7.751, -0.3298] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 1 |
| ph/fixed vs ph/adaptive tie_rate | — | 1 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 0.8898 [0.0645, 1.89] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 1 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 1 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 1 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 1 |
| ph fixed worse reconstruction and lower regret | — | 1 |
| ph/adaptive excess_over_projection | — | 1 |
| ph/fixed excess_over_projection | — | 1 |
| ph/adaptive blackout-clean regret_pct_zero | 0.8986 [0.4348, 1.512] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 3.886 [1.107, 8.52] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 1 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 1 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 1 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 1 |
| free | 54 | 46.62 | 3.137 | 6.85 | 3.713 [0.4601, 7.851] | 0 |
| gru | 54 | — | — | — | — | 1 |
| ph | 54 | — | — | — | — | 1 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.2468 | 0.2842 | 8.625 | 0.875 | -5.601 [-5.783, -5.434] | -4.999 [-5.074, -4.925] |
| free | 0.1846 | 0.2326 | 6.138 | 0.7852 | -5.874 [-6.024, -5.757] | -5.09 [-5.173, -5.007] |
| gru | 0.2168 | 0.2449 | 7.169 | 0.7839 | -5.613 [-5.813, -5.403] | -4.962 [-5.055, -4.867] |
| ph | 0.2003 | 0.2571 | 6.493 | 0.7891 | -6.419 [-6.609, -6.223] | -4.748 [-4.92, -4.568] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 12.41 | 12.26 | -0.1566 | 1.039 | 1.492 | 0 | 1.122 |
| linear | 2 | 11.35 | 11.37 | 0.01954 | 2.049 | 1.392 | 0 | 1.876 |
| linear | 5 | 8.759 | 9.124 | 0.3648 | 4.9 | 1.114 | 0 | 4.175 |
| linear | 10 | 6.887 | 7.353 | 0.4664 | 7.579 | 0.8595 | 0.531 | 8.127 |
| linear | 20 | 6.833 | 7.261 | 0.4282 | 7.568 | 0.8593 | 0.6805 | 15.64 |
| linear | 40 | 6.813 | 7.259 | 0.4461 | 7.345 | 0.8678 | 0.6725 | 39.81 |
| free | 1 | 13.41 | 12.23 | -1.18 | 1.039 | 1.376 | 0 | 11.16 |
| free | 2 | 12.36 | 11.31 | -1.049 | 2.043 | 1.315 | 0 | 18.29 |
| free | 5 | 9.676 | 8.987 | -0.6892 | 4.861 | 1.126 | 0 | 40.45 |
| free | 10 | 7.586 | 7.186 | -0.4005 | 7.492 | 0.9268 | 0.6002 | 76.94 |
| free | 20 | 7.548 | 7.154 | -0.3937 | 7.439 | 0.9232 | 0.7012 | 150.4 |
| free | 40 | 7.534 | 7.138 | -0.3951 | 7.347 | 0.9231 | 0.7169 | 297.6 |
| gru | 1 | 12.88 | 12.27 | -0.608 | 1.039 | 1.239 | 0 | 5.329 |
| gru | 2 | 11.94 | 11.39 | -0.5442 | 2 | 1.171 | 0 | 9.149 |
| gru | 5 | 9.412 | 9.182 | -0.23 | 4.734 | 1.073 | 0 | 20.66 |
| gru | 10 | 7.398 | 7.447 | 0.04925 | 7.397 | 0.881 | 0.5648 | 39.72 |
| gru | 20 | 7.303 | 7.368 | 0.06502 | 7.439 | 0.8863 | 0.6937 | 77.98 |
| gru | 40 | 7.262 | 7.305 | 0.04323 | 7.356 | 0.8907 | 0.7091 | 156.8 |
| ph | 1 | 16.58 | 12.28 | -4.299 | 1.039 | 1.471 | 0 | 13.4 |
| ph | 2 | 15.45 | 11.41 | -4.047 | 2.041 | 1.41 | 0 | 22.12 |
| ph | 5 | 12.54 | 9.229 | -3.313 | 4.866 | 1.223 | 0 | 48.61 |
| ph | 10 | 10.21 | 7.58 | -2.631 | 7.531 | 1.028 | 0.6235 | 92.88 |
| ph | 20 | 10.17 | 7.55 | -2.62 | 7.5 | 1.026 | 0.7203 | 181.5 |
| ph | 40 | 10.16 | 7.528 | -2.628 | 7.415 | 1.027 | 0.732 | 360.7 |

## ks · data 42 · stationary · zero · H500

Training bundles × initial trajectories = 1 × 16. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 1.312e-06 | 0 | — | — | — | — | — | — | — | — | 0.9932 | — |
| gru/adaptive | 0.1946 | 0.1528 | — | — | — | — | — | — | — | — | 0.9031 | — |
| gru/fixed | 0.2607 | 0.2148 | — | — | — | — | — | — | — | — | 0.8902 | — |
| gru/projection | 1.312e-06 | 0 | — | — | — | — | — | — | — | — | 0.9465 | — |
| linear/adaptive | 0.1657 | 0.1195 | — | — | — | — | — | — | — | — | 0.9552 | — |
| linear/fixed | 0.2333 | 0.1863 | — | — | — | — | — | — | — | — | 0.9365 | — |
| linear/projection | 1.312e-06 | 0 | — | — | — | — | — | — | — | — | 0.9646 | — |
| ph/adaptive | 0.1788 | 0.1679 | — | — | — | — | — | — | — | — | 0.9683 | — |
| ph/adaptive0 | 0.2516 | 0.226 | — | — | — | — | — | — | — | — | 0.9456 | — |
| ph/clip | 0.2487 | 0.2352 | — | — | — | — | — | — | — | — | 0.9352 | — |
| ph/fixed | 0.3531 | 0.3197 | — | — | — | — | — | — | — | — | 0.9129 | — |
| ph/fixed0 | 0.2556 | 0.2503 | — | — | — | — | — | — | — | — | 0.9323 | — |
| ph/mix0.25 | 0.2723 | 0.263 | — | — | — | — | — | — | — | — | 0.942 | — |
| ph/mix0.5 | 0.2109 | 0.2067 | — | — | — | — | — | — | — | — | 0.9604 | — |
| ph/mix0.75 | 0.2133 | 0.1949 | — | — | — | — | — | — | — | — | 0.9552 | — |
| ph/no_history | 0.3022 | 0.2361 | — | — | — | — | — | — | — | — | 0.9272 | — |
| ph/no_update | 1.478 | 1.489 | — | — | — | — | — | — | — | — | 0.4282 | — |
| ph/projection | 1.312e-06 | 0 | — | — | — | — | — | — | — | — | 0.9931 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.1215 | 0.08736 | 0.344 | 0.1511 | 0.03926 | 0.04361 | 0.4151 | 0.09353 | 46.13 |
| early | fixed | 0.3815 | 0.3513 | 0.5945 | 0.1511 | 0.8894 | -0.1726 | 5.167 | 1.466 | 41.26 |
| early | projection | 1.11e-06 | 0 | 0.2839 | 0.1511 | 0 | 0 | 0.2126 | 0 | — |
| middle | adaptive | 0.1756 | 0.188 | — | — | — | — | — | 0.8097 | 45.87 |
| middle | fixed | 0.501 | 0.3794 | — | — | — | — | — | 2.558 | 39.71 |
| middle | projection | 1.175e-06 | 0 | — | — | — | — | — | 0 | — |
| late | adaptive | 0.1503 | 0.1389 | — | — | — | — | — | 0.4965 | 48.28 |
| late | fixed | 0.1576 | 0.1456 | — | — | — | — | — | 0.4965 | 48.2 |
| late | projection | 1.207e-06 | 0 | — | — | — | — | — | 0.02297 | — |
| blackout | adaptive | 0.268 | 0.2575 | 0.8661 | 0.1356 | 1.001 | 0.3421 | 1.728 | 0.8724 | 44.45 |
| blackout | fixed | 0.3722 | 0.4023 | 0.9957 | 0.1356 | 1.775 | 0.4072 | 4.851 | 1.554 | 41.53 |
| blackout | projection | 1.757e-06 | 0 | 0.2749 | 0.1356 | 0 | 0 | 0.2599 | 0 | — |
| paired_clean | adaptive | 0.2121 | 0.1706 | 0.614 | 0.1356 | 0.5953 | 0.1178 | 1.447 | 0.1399 | — |
| paired_clean | fixed | 0.2324 | 0.2354 | 0.7954 | 0.1356 | 1.39 | 0.3522 | 2.204 | 1.092 | — |
| paired_clean | projection | 1.757e-06 | 0 | 0.2749 | 0.1356 | 0 | 0 | 0.2599 | 0 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.1742 [0.08196, 0.2833] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.1517 [0.08371, 0.2344] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 2 |
| ph/fixed vs ph/adaptive relcost_mae | — | 2 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 2 |
| ph/fixed vs ph/adaptive cos_zero | -0.05534 [-0.09762, -0.02196] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 2 |
| ph/fixed vs ph/adaptive own_gain | -3.507 [-6.769, -1.05] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 2 |
| ph/fixed vs ph/adaptive tie_rate | — | 2 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 0.9507 [0.1279, 1.94] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 2 |
| ph fixed worse reconstruction and lower regret | — | 2 |
| ph/adaptive excess_over_projection | — | 2 |
| ph/fixed excess_over_projection | — | 2 |
| ph/adaptive blackout-clean regret_pct_zero | 0.2817 [-0.06302, 0.6809] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 2.646 [-0.122, 7.614] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 2 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 2 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 2 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 2 |
| free | 54 | 47.38 | 1.041 | 4.592 | 3.551 [1.1, 6.812] | 0 |
| gru | 54 | — | — | — | — | 2 |
| ph | 54 | — | — | — | — | 2 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.2562 | 0.3017 | 8.297 | 0.9375 | -5.521 [-5.744, -5.325] | -5.047 [-5.116, -4.979] |
| free | — | — | — | — | — | — |
| gru | 0.2207 | 0.2527 | 7.312 | 0.75 | -5.722 [-6.008, -5.426] | -5.084 [-5.169, -4.999] |
| ph | 0.177 | 0.2244 | 5.438 | 0.7344 | -6.121 [-6.419, -5.823] | -5.057 [-5.149, -4.947] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 12.24 | 12.17 | -0.06728 | 1.039 | 1.5 | 0 | 1.075 |
| linear | 2 | 11.18 | 11.26 | 0.07665 | 2.049 | 1.402 | 0 | 1.796 |
| linear | 5 | 8.624 | 8.975 | 0.3505 | 4.91 | 1.126 | 0 | 4.009 |
| linear | 10 | 6.774 | 7.193 | 0.4189 | 7.619 | 0.8685 | 0.5339 | 7.723 |
| linear | 20 | 6.733 | 7.139 | 0.406 | 7.6 | 0.868 | 0.6745 | 15.11 |
| linear | 40 | 6.715 | 7.122 | 0.4073 | 7.314 | 0.8757 | 0.6582 | 38.22 |
| free | 1 | — | — | — | — | — | 0 | 10.5 |
| free | 2 | — | — | — | — | — | 0 | 17.31 |
| free | 5 | — | — | — | — | — | 0 | 37.88 |
| free | 10 | — | — | — | — | — | 0.6019 | 72.08 |
| free | 20 | — | — | — | — | — | 0.709 | 140.7 |
| free | 40 | — | — | — | — | — | 0.7174 | 277.8 |
| gru | 1 | 12.39 | 12.16 | -0.2333 | 1.039 | 1.234 | 0 | 5.049 |
| gru | 2 | 11.42 | 11.25 | -0.1697 | 2.007 | 1.18 | 0 | 8.722 |
| gru | 5 | 8.788 | 8.971 | 0.1826 | 4.795 | 1.069 | 0 | 19.67 |
| gru | 10 | 6.769 | 7.21 | 0.4408 | 7.56 | 0.8644 | 0.5791 | 37.51 |
| gru | 20 | 6.702 | 7.13 | 0.428 | 7.621 | 0.8656 | 0.7275 | 74.17 |
| gru | 40 | 6.673 | 7.077 | 0.4042 | 7.436 | 0.8683 | 0.7217 | 146.6 |
| ph | 1 | 14.18 | 12.14 | -2.037 | 1.039 | 1.415 | 0 | 12.58 |
| ph | 2 | 13.09 | 11.21 | -1.876 | 2.045 | 1.352 | 0 | 20.91 |
| ph | 5 | 10.29 | 8.875 | -1.416 | 4.879 | 1.16 | 0 | 46.29 |
| ph | 10 | 8.108 | 7.117 | -0.9908 | 7.563 | 0.9634 | 0.6074 | 87.68 |
| ph | 20 | 8.075 | 7.106 | -0.9687 | 7.515 | 0.9588 | 0.7129 | 170.6 |
| ph | 40 | 8.059 | 7.086 | -0.9735 | 7.372 | 0.9577 | 0.7214 | 363.5 |

## ks · data 202709 · stationary · zero · H100

Training bundles × initial trajectories = 3 × 64. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | 4646 | 3.126e+04 | 7.014e+06 | 0.9762 | 0.9128 | 0.263 | 0.6498 | 0.5167 | 0.4099 | 2.931 | 0.9813 | 0.7041 |
| free/fixed | 554.4 | 3495 | 3.805e+07 | 0.9613 | 0.8818 | 0.1758 | 0.4206 | 1.183 | 1.056 | 4.692 | 0.9711 | 0.6897 |
| free/projection | 1.573e-06 | 0 | 0.06921 | 0.9857 | 0.9318 | 0.2734 | 0.6992 | 0.2139 | 0.1785 | 0.5541 | 0.9932 | 0.698 |
| gru/adaptive | 0.193 | 0.1457 | 0.2412 | 0.9424 | 0.8339 | 0.0651 | 0.2604 | 1.213 | 1.29 | 3.106 | 0.9177 | 0.7215 |
| gru/fixed | 0.244 | 0.1928 | 0.307 | 0.9314 | 0.8141 | 0.05339 | 0.181 | 1.655 | 1.69 | 4.14 | 0.91 | 0.7056 |
| gru/projection | 1.573e-06 | 0 | 0.07777 | 0.9713 | 0.8912 | 0.1979 | 0.5482 | 0.387 | 0.3859 | 0.9001 | 0.9447 | 0.7154 |
| linear/adaptive | 0.1646 | 0.1214 | 0.265 | 0.9185 | 0.7935 | 0.02734 | 0.1211 | 1.982 | 1.891 | 4.123 | 0.951 | 0.6626 |
| linear/fixed | 0.2095 | 0.1676 | 0.3305 | 0.9089 | 0.7744 | 0.02083 | 0.07161 | 2.743 | 2.638 | 6.198 | 0.9373 | 0.6714 |
| linear/projection | 1.573e-06 | 0 | 0.158 | 0.9335 | 0.8196 | 0.04167 | 0.1849 | 1.387 | 1.324 | 3.243 | 0.9596 | 0.6799 |
| ph/adaptive | 0.13 | 0.1145 | 0.1926 | 0.9634 | 0.8846 | 0.1016 | 0.3906 | 0.8168 | 0.7513 | 2.919 | 0.9797 | 0.7022 |
| ph/adaptive0 | 0.1368 | 0.1175 | 0.199 | 0.9628 | 0.8829 | 0.08984 | 0.3828 | 0.8217 | 0.7612 | 2.885 | 0.9798 | 0.7022 |
| ph/clip | 0.1327 | 0.1177 | 0.1988 | 0.9606 | 0.8823 | 0.1016 | 0.3867 | 0.9131 | 0.7586 | 3.72 | 0.9773 | 0.6998 |
| ph/fixed | 0.1947 | 0.1766 | 0.2823 | 0.9468 | 0.8527 | 0.04818 | 0.224 | 1.737 | 1.629 | 6.441 | 0.9669 | 0.6869 |
| ph/fixed0 | 0.1913 | 0.1709 | 0.2751 | 0.9468 | 0.8554 | 0.0625 | 0.2773 | 1.569 | 1.512 | 5.758 | 0.966 | 0.6883 |
| ph/mix0.25 | 0.1735 | 0.1558 | 0.2539 | 0.9495 | 0.8591 | 0.0612 | 0.2565 | 1.56 | 1.486 | 5.864 | 0.9713 | 0.6903 |
| ph/mix0.5 | 0.1538 | 0.1368 | 0.2267 | 0.9569 | 0.871 | 0.07682 | 0.3411 | 1.027 | 1.031 | 3.833 | 0.9758 | 0.6985 |
| ph/mix0.75 | 0.1381 | 0.1221 | 0.2047 | 0.9623 | 0.8815 | 0.09896 | 0.388 | 0.8217 | 0.7621 | 2.921 | 0.9786 | 0.7019 |
| ph/no_history | 0.3042 | 0.226 | 0.3571 | 0.934 | 0.8465 | 0.1302 | 0.4479 | 1.385 | 0.7689 | 6.228 | 0.9351 | 0.6905 |
| ph/no_update | 0.6044 | 0.531 | 0.7629 | 0.8149 | 0.7182 | 0.07943 | 0.2904 | 5.234 | 1.381 | 20.13 | 0.7973 | 0.6201 |
| ph/projection | 1.573e-06 | 0 | 0.07052 | 0.9828 | 0.923 | 0.237 | 0.6328 | 0.2702 | 0.2219 | 0.6635 | 0.992 | 0.6982 |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.1219 | 0.08583 | 0.3563 | 0.1149 | 0.06482 | 0.06688 | 0.2257 | 0.08889 | 47.28 |
| early | fixed | 0.3066 | 0.2732 | 0.441 | 0.1149 | 0.5085 | -0.1949 | 2.244 | 0.7378 | 45.33 |
| early | projection | 1.164e-06 | 0 | 0.2609 | 0.1149 | 0 | 0 | 0.1478 | 0.03919 | — |
| middle | adaptive | 0.1017 | 0.08989 | 0.3192 | 0.1159 | 0.07845 | 0.03545 | 0.6252 | 0.109 | 46.42 |
| middle | fixed | 0.1258 | 0.1084 | 0.3221 | 0.1159 | 0.1469 | -0.008652 | 0.7735 | 0.1036 | 46.28 |
| middle | projection | 1.296e-06 | 0 | 0.2504 | 0.1159 | 0 | 0 | 0.3145 | 0.06627 | — |
| late | adaptive | 0.1654 | 0.1521 | 0.4473 | 0.1462 | 0.3003 | 0.04055 | 1.391 | 0.549 | 45.05 |
| late | fixed | 0.1739 | 0.1615 | 0.4543 | 0.1462 | 0.3209 | 0.0355 | 1.562 | 0.5288 | 44.91 |
| late | projection | 2.439e-06 | 0 | 0.2773 | 0.1462 | 0 | 0 | 0.2924 | 0.1447 | — |
| blackout | adaptive | 0.1311 | 0.1304 | 0.4356 | 0.1308 | 0.2662 | 0.03909 | 1.026 | 0.2661 | 45.92 |
| blackout | fixed | 0.1725 | 0.1634 | 0.4814 | 0.1308 | 0.7474 | -0.08497 | 2.367 | 0.559 | 44.62 |
| blackout | projection | 1.394e-06 | 0 | 0.267 | 0.1308 | 0 | 0 | 0.3259 | 0.1638 | — |
| paired_clean | adaptive | 0.09571 | 0.08719 | 0.3384 | 0.1308 | 0.08163 | 0.03756 | 0.6328 | 0.2117 | — |
| paired_clean | fixed | 0.122 | 0.1064 | 0.3386 | 0.1308 | 0.1924 | -0.02971 | 0.7469 | 0.2903 | — |
| paired_clean | projection | 1.394e-06 | 0 | 0.267 | 0.1308 | 0 | 0 | 0.3259 | 0.1638 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.0647 [0.05142, 0.08047] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.06207 [0.04831, 0.07929] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | 0.9197 [0.5885, 1.423] | 0 |
| ph/fixed vs ph/adaptive relcost_mae | 0.03511 [0.0005398, 0.0744] | 0 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | 0.8779 [0.5459, 1.377] | 0 |
| ph/fixed vs ph/adaptive cos_zero | -0.01282 [-0.02051, -0.007888] | 0 |
| ph/fixed vs ph/adaptive selection_gain | -0.9197 [-1.423, -0.5885] | 0 |
| ph/fixed vs ph/adaptive own_gain | -0.8826 [-1.386, -0.548] | 0 |
| ph/fixed vs ph/adaptive win_rate | 0.1042 [0.02604, 0.2083] | 0 |
| ph/fixed vs ph/adaptive tie_rate | 0.005208 [0, 0.03125] | 0 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 0.2291 [0.1056, 0.4201] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | 0.7517 [0.4783, 1.212] | 0 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | 0.004916 [-0.02693, 0.0303] | 0 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | 0.2101 [0.09436, 0.4429] | 0 |
| ph/projection vs ph/adaptive regret_pct_zero | -0.5467 [-0.8438, -0.3561] | 0 |
| ph fixed worse reconstruction and lower regret | 0.04427 [0.02344, 0.06771] | 0 |
| ph/adaptive excess_over_projection | 0.2229 [0.1619, 0.3052] | 0 |
| ph/fixed excess_over_projection | 0.3677 [0.2307, 0.5847] | 0 |
| ph/adaptive blackout-clean regret_pct_zero | 0.3927 [0.2034, 0.6643] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 1.62 [0.6058, 3.549] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | -1.165 [-1.493, -0.8037] | 0 |
| ph/adaptive vs free/adaptive regret_pct_zero | 0.3001 [-0.1318, 0.5518] | 0 |
| ph/adaptive vs gru/adaptive regret_pct_zero | -0.3963 [-0.7458, -0.03304] | 0 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | 47.04 | 0.7984 | 1.718 | 0.9195 [0.5885, 1.423] | 0 |
| free | 54 | 46.89 | 0.6432 | 1.566 | 0.9224 [0.5897, 1.426] | 0 |
| gru | 54 | 47.02 | 0.7738 | 1.693 | 0.9195 [0.5877, 1.423] | 0 |
| ph | 54 | 47 | 0.5051 | 1.104 | 0.5993 [0.3391, 1.032] | 0 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.2539 | 0.2869 | 8.875 | 0.8789 | -5.603 [-5.757, -5.457] | -4.951 [-5.022, -4.882] |
| free | 0.186 | 0.2312 | 6.201 | 0.7917 | -1.213e+09 [-7.28e+09, -5.59] | -5.102 [-5.188, -4.993] |
| gru | 0.2467 | 0.2662 | 7.987 | 0.8294 | -5.71 [-5.913, -5.508] | -5.034 [-5.113, -4.957] |
| ph | 0.2079 | 0.2565 | 6.799 | 0.8268 | -5.638 [-5.758, -5.523] | -5.077 [-5.152, -5.002] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 12.22 | 12.22 | 0.001073 | 1.039 | 1.516 | 0 | 1.133 |
| linear | 2 | 11.14 | 11.33 | 0.194 | 2.049 | 1.413 | 0 | 1.899 |
| linear | 5 | 8.545 | 9.113 | 0.5676 | 4.889 | 1.125 | 0 | 4.202 |
| linear | 10 | 6.689 | 7.365 | 0.6759 | 7.54 | 0.8606 | 0.515 | 8.158 |
| linear | 20 | 6.634 | 7.273 | 0.6385 | 7.514 | 0.8588 | 0.6709 | 15.73 |
| linear | 40 | 6.613 | 7.266 | 0.6533 | 7.304 | 0.8684 | 0.6626 | 39.97 |
| free | 1 | 1.058e+18 | 12.18 | -1.058e+18 | 1.039 | 3.163e+12 | 0 | 11.38 |
| free | 2 | 1.058e+18 | 11.25 | -1.058e+18 | 2.042 | 3.125e+12 | 0 | 18.67 |
| free | 5 | 1.058e+18 | 8.923 | -1.058e+18 | 4.855 | 3.125e+12 | 0 | 41.38 |
| free | 10 | 1.058e+18 | 7.115 | -1.058e+18 | 7.468 | 3.125e+12 | 0.5757 | 78.75 |
| free | 20 | 1.058e+18 | 7.085 | -1.058e+18 | 7.406 | 3.125e+12 | 0.6874 | 153.3 |
| free | 40 | 1.058e+18 | 7.073 | -1.058e+18 | 7.31 | 3.125e+12 | 0.7051 | 304.5 |
| gru | 1 | 12.2 | 12.19 | -0.009991 | 1.039 | 1.186 | 0 | 5.443 |
| gru | 2 | 11.28 | 11.29 | 0.01041 | 2.007 | 1.144 | 0 | 9.335 |
| gru | 5 | 8.711 | 8.996 | 0.2855 | 4.783 | 1.088 | 0 | 21.12 |
| gru | 10 | 6.65 | 7.216 | 0.5654 | 7.46 | 0.895 | 0.5874 | 40.5 |
| gru | 20 | 6.548 | 7.19 | 0.6421 | 7.472 | 0.8952 | 0.6988 | 79.65 |
| gru | 40 | 6.495 | 7.161 | 0.6659 | 7.419 | 0.8995 | 0.7209 | 160.6 |
| ph | 1 | 12.55 | 12.18 | -0.368 | 1.039 | 1.356 | 0 | 13.59 |
| ph | 2 | 11.53 | 11.26 | -0.2697 | 2.04 | 1.292 | 0 | 22.44 |
| ph | 5 | 8.952 | 8.938 | -0.01382 | 4.832 | 1.099 | 0 | 49.52 |
| ph | 10 | 6.97 | 7.135 | 0.165 | 7.428 | 0.8973 | 0.571 | 94.3 |
| ph | 20 | 6.924 | 7.112 | 0.1883 | 7.389 | 0.8919 | 0.6848 | 183.5 |
| ph | 40 | 6.908 | 7.101 | 0.1931 | 7.295 | 0.8916 | 0.7022 | 364.8 |

## turb · data 42 · multi_jump · dmdc · H500

Training bundles × initial trajectories = 1 × 16. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 0.6248 | 0 | — | — | — | — | — | — | — | — | 0.6641 | — |
| gru/adaptive | 1.083 | 4.713 | — | — | — | — | — | — | — | — | -0.01015 | — |
| gru/fixed | 1.119 | 5.08 | — | — | — | — | — | — | — | — | 0.006166 | — |
| gru/projection | 0.6248 | 0 | — | — | — | — | — | — | — | — | 0.6237 | — |
| linear/adaptive | 1.001 | 3.817 | — | — | — | — | — | — | — | — | 0.0769 | — |
| linear/fixed | 1.038 | 4.127 | — | — | — | — | — | — | — | — | 0.006734 | — |
| linear/projection | 0.6248 | 0 | — | — | — | — | — | — | — | — | 0.6886 | — |
| ph/adaptive | 0.9992 | 3.808 | — | — | — | — | — | — | — | — | 0.1114 | — |
| ph/adaptive0 | 1.006 | 3.902 | — | — | — | — | — | — | — | — | 0.1301 | — |
| ph/clip | 0.9894 | 3.725 | — | — | — | — | — | — | — | — | 0.1444 | — |
| ph/fixed | 1.036 | 4.183 | — | — | — | — | — | — | — | — | 0.02659 | — |
| ph/fixed0 | 1.019 | 3.997 | — | — | — | — | — | — | — | — | 0.06552 | — |
| ph/mix0.25 | 1.023 | 4.057 | — | — | — | — | — | — | — | — | 0.05769 | — |
| ph/mix0.5 | 1.012 | 3.943 | — | — | — | — | — | — | — | — | 0.1028 | — |
| ph/mix0.75 | 1.005 | 3.868 | — | — | — | — | — | — | — | — | 0.1094 | — |
| ph/no_history | 0.9837 | 3.938 | — | — | — | — | — | — | — | — | 0.1328 | — |
| ph/no_update | 1.03 | 5.216 | — | — | — | — | — | — | — | — | 0.0988 | — |
| ph/projection | 0.6248 | 0 | — | — | — | — | — | — | — | — | 0.6981 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.832 | 2.71 | 1.849 | 7.314 | 1.609 | -0.6372 | 3.679 | 0.231 | -0.169 |
| early | fixed | 0.961 | 3.603 | 1.944 | 7.314 | 3.933 | -2.461 | 4.875 | 0.231 | -1.418 |
| early | projection | 0.2441 | 0 | 1.821 | 7.314 | 0 | 0 | 2.455 | 1.005 | — |
| middle | adaptive | 1.034 | 4.647 | — | — | — | — | — | 1.208 | -2.448 |
| middle | fixed | 1.043 | 4.816 | — | — | — | — | — | 1.801 | -2.82 |
| middle | projection | 0.7509 | 0 | — | — | — | — | — | 1.037 | — |
| late | adaptive | 1.071 | 4.07 | — | — | — | — | — | 1.454 | -2.569 |
| late | fixed | 1.062 | 3.924 | — | — | — | — | — | 1.569 | -2.125 |
| late | projection | 0.7615 | 0 | — | — | — | — | — | 1.347 | — |
| blackout | adaptive | 1.061 | 3.803 | 4.222 | 17.2 | 7.468 | 9.039 | 5.088 | 1.299 | -2.973 |
| blackout | fixed | 1.079 | 4.388 | 4.307 | 17.2 | 9.046 | 9.29 | 6.466 | 1.299 | -4.248 |
| blackout | projection | 0.7427 | 0 | 2.949 | 17.2 | 0 | 0 | 1.384 | 1.704 | — |
| paired_clean | adaptive | 1.078 | 3.56 | 4.065 | 17.2 | 6.36 | 8.667 | 3.932 | 2.038 | — |
| paired_clean | fixed | 1.092 | 4.03 | 4.164 | 17.2 | 7.924 | 9.185 | 5.449 | 1.299 | — |
| paired_clean | projection | 0.7427 | 0 | 2.949 | 17.2 | 0 | 0 | 1.384 | 1.704 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.03715 [0.02849, 0.04587] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.3753 [0.2745, 0.4807] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 10 |
| ph/fixed vs ph/adaptive relcost_mae | — | 10 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 10 |
| ph/fixed vs ph/adaptive cos_zero | -0.08479 [-0.1597, -0.007585] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 10 |
| ph/fixed vs ph/adaptive own_gain | -0.6131 [-1.201, -0.03667] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 10 |
| ph/fixed vs ph/adaptive tie_rate | — | 10 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | 0.1771 [0, 0.5026] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 10 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 10 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 10 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 10 |
| ph fixed worse reconstruction and lower regret | — | 10 |
| ph/adaptive excess_over_projection | — | 10 |
| ph/fixed excess_over_projection | — | 10 |
| ph/adaptive blackout-clean regret_pct_zero | 1.156 [0.09818, 2.6] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 1.017 [0.2321, 1.902] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 10 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 10 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 10 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 10 |
| free | 54 | 2.543 | 4.456 | 5.091 | 0.6346 [0.04395, 1.257] | 0 |
| gru | 54 | — | — | — | — | 10 |
| ph | 54 | — | — | — | — | 10 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.2922 | 0.4792 | 4.359 | 0.9219 | -0.8309 [-1.098, -0.6234] | 0.5013 [-0.1057, 1.159] |
| free | — | — | — | — | — | — |
| gru | 0.4672 | 0.5118 | 9.25 | 1 | -5.993 [-6.623, -5.371] | 7.175 [6.073, 8.278] |
| ph | 0.3262 | 0.4852 | 4.766 | 0.9844 | -0.9425 [-1.116, -0.7899] | 0.8572 [0.4111, 1.316] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 13.07 | 73.55 | 60.48 | 1.039 | 1.451 | 0 | 1.096 |
| linear | 2 | 12.74 | 73.87 | 61.13 | 1.178 | 1.037 | 0 | 1.835 |
| linear | 5 | 12.55 | 74.3 | 61.75 | 1.388 | 0.8489 | 0 | 4.066 |
| linear | 10 | 12.4 | 74.61 | 62.2 | 1.563 | 0.5707 | 0 | 7.833 |
| linear | 20 | 12.28 | 74.06 | 61.79 | 1.518 | 0.281 | 0.006185 | 15.29 |
| linear | 40 | 12.24 | 74.05 | 61.81 | 1.523 | 0.1161 | 0.01107 | 37.74 |
| free | 1 | — | — | — | — | — | 0 | 11.38 |
| free | 2 | — | — | — | — | — | 0 | 18.76 |
| free | 5 | — | — | — | — | — | 0 | 41.11 |
| free | 10 | — | — | — | — | — | 0.06185 | 77.57 |
| free | 20 | — | — | — | — | — | 0.1745 | 151.2 |
| free | 40 | — | — | — | — | — | 0.221 | 325 |
| gru | 1 | 27.27 | 73.75 | 46.48 | 1.039 | 3.934 | 0 | 4.939 |
| gru | 2 | 25.61 | 75.88 | 50.28 | 1.791 | 3.3 | 0 | 8.363 |
| gru | 5 | 23.63 | 81.28 | 57.65 | 3.161 | 2.302 | 0 | 18.85 |
| gru | 10 | 22.58 | 83.03 | 60.44 | 3.857 | 1.614 | 0.01302 | 36.14 |
| gru | 20 | 21.71 | 80.95 | 59.24 | 4.1 | 0.9831 | 0.0765 | 70.69 |
| gru | 40 | 21.27 | 80.92 | 59.65 | 4.399 | 0.5764 | 0.1104 | 143 |
| ph | 1 | 11.62 | 73.23 | 61.61 | 1.039 | 1.356 | 0 | 13.94 |
| ph | 2 | 11.3 | 73.8 | 62.5 | 1.353 | 1.034 | 0 | 22.9 |
| ph | 5 | 11.06 | 74.62 | 63.56 | 1.707 | 0.8669 | 0 | 50.49 |
| ph | 10 | 10.87 | 74.49 | 63.61 | 1.898 | 0.5567 | 0 | 95.19 |
| ph | 20 | 10.73 | 74.19 | 63.46 | 1.936 | 0.2834 | 0.01432 | 184 |
| ph | 40 | 10.68 | 74.09 | 63.41 | 1.957 | 0.1173 | 0.02279 | 366.5 |

## turb · data 42 · multi_jump · zero · H100

Training bundles × initial trajectories = 3 × 64. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | 3.861e+07 | 1.3e+08 | — | — | — | — | — | — | — | — | — | — |
| free/fixed | 544.6 | 2043 | — | — | — | — | — | — | — | — | 0.3751 | — |
| free/projection | 0.5846 | 0 | — | — | — | — | — | — | — | — | 0.7799 | — |
| gru/adaptive | 1.036 | 3.935 | — | — | — | — | — | — | — | — | 0.4192 | — |
| gru/fixed | 1.078 | 4.198 | — | — | — | — | — | — | — | — | 0.3714 | — |
| gru/projection | 0.5846 | 0 | — | — | — | — | — | — | — | — | 0.7198 | — |
| linear/adaptive | 0.9359 | 3.395 | — | — | — | — | — | — | — | — | 0.5108 | — |
| linear/fixed | 0.9697 | 3.628 | — | — | — | — | — | — | — | — | 0.4881 | — |
| linear/projection | 0.5846 | 0 | — | — | — | — | — | — | — | — | 0.7954 | — |
| ph/adaptive | 0.9272 | 3.211 | — | — | — | — | — | — | — | — | 0.5398 | — |
| ph/adaptive0 | 0.9333 | 3.279 | — | — | — | — | — | — | — | — | 0.5332 | — |
| ph/clip | 0.9245 | 3.194 | — | — | — | — | — | — | — | — | 0.5402 | — |
| ph/fixed | 0.9656 | 3.526 | — | — | — | — | — | — | — | — | 0.5019 | — |
| ph/fixed0 | 0.9477 | 3.367 | — | — | — | — | — | — | — | — | 0.5287 | — |
| ph/mix0.25 | 0.9507 | 3.41 | — | — | — | — | — | — | — | — | 0.5252 | — |
| ph/mix0.5 | 0.9395 | 3.32 | — | — | — | — | — | — | — | — | 0.5328 | — |
| ph/mix0.75 | 0.9319 | 3.254 | — | — | — | — | — | — | — | — | 0.537 | — |
| ph/no_history | 0.9428 | 4.074 | — | — | — | — | — | — | — | — | 0.3369 | — |
| ph/no_update | 0.9542 | 4.398 | — | — | — | — | — | — | — | — | 0.2785 | — |
| ph/projection | 0.5846 | 0 | — | — | — | — | — | — | — | — | 0.7941 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.793 | 2.731 | 2.453 | 9.4 | 2.836 | -0.6241 | 3.733 | 0.908 | 2.973 |
| early | fixed | 0.9283 | 3.58 | 2.82 | 9.4 | 10.5 | -6.058 | 4.695 | 0.6271 | 2.911 |
| early | projection | 0.218 | 0 | 2.197 | 9.4 | 0 | 0 | 2.498 | 3.614 | — |
| middle | adaptive | 0.9757 | 3.256 | 4.575 | 24.86 | 9.03 | 9.491 | 4.818 | 3.576 | -0.08413 |
| middle | fixed | 0.9843 | 3.431 | 4.432 | 24.86 | 9.83 | 6.745 | 5.643 | 3.581 | -0.3323 |
| middle | projection | 0.7101 | 0 | 3.67 | 24.86 | 0 | 0 | 2.426 | 2.335 | — |
| late | adaptive | 0.9695 | 3.428 | — | — | — | — | — | 3.661 | 0.1632 |
| late | fixed | 0.9712 | 3.427 | — | — | — | — | — | 3.585 | 0.1954 |
| late | projection | 0.7046 | 0 | — | — | — | — | — | 2.118 | — |
| blackout | adaptive | 0.9705 | 3.428 | 4.089 | 20.83 | 7.135 | 3.162 | 4.813 | 3.445 | 0.3252 |
| blackout | fixed | 0.9788 | 3.665 | 3.921 | 20.83 | 8.193 | 0.8024 | 5.829 | 3.192 | -0.1288 |
| blackout | projection | 0.7056 | 0 | 3.383 | 20.83 | 0 | 0 | 2.536 | 2.358 | — |
| paired_clean | adaptive | 0.9792 | 3.153 | 4.002 | 20.83 | 7.333 | 1.711 | 4.644 | 3.801 | — |
| paired_clean | fixed | 0.9873 | 3.342 | 3.841 | 20.83 | 8.095 | -0.7986 | 4.985 | 3.67 | — |
| paired_clean | projection | 0.7056 | 0 | 3.383 | 20.83 | 0 | 0 | 2.536 | 2.358 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.0384 [0.03327, 0.04365] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.3149 [0.2452, 0.3845] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 2 |
| ph/fixed vs ph/adaptive relcost_mae | — | 2 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 2 |
| ph/fixed vs ph/adaptive cos_zero | -0.0379 [-0.05541, -0.02032] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 2 |
| ph/fixed vs ph/adaptive own_gain | -0.1829 [-0.5939, 0.2313] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 2 |
| ph/fixed vs ph/adaptive tie_rate | — | 2 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | -0.1511 [-0.542, 0.1795] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 2 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 2 |
| ph fixed worse reconstruction and lower regret | — | 2 |
| ph/adaptive excess_over_projection | — | 2 |
| ph/fixed excess_over_projection | — | 2 |
| ph/adaptive blackout-clean regret_pct_zero | 0.1694 [-0.1603, 0.5315] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 0.8444 [0.2992, 1.453] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 2 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 2 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 2 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 2 |
| free | 54 | 6.048 | 4.473 | 5.188 | 0.7148 [0.3228, 1.11] | 0 |
| gru | 54 | — | — | — | — | 2 |
| ph | 54 | — | — | — | — | 2 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3399 | 0.4441 | 6.227 | 0.9727 | -2.481 [-2.742, -2.243] | 0.9708 [0.677, 1.27] |
| free | — | — | — | — | — | — |
| gru | 0.4307 | 0.4719 | 9.156 | 1 | -8.339 [-8.849, -7.842] | 5.923 [5.28, 6.578] |
| ph | 0.3361 | 0.433 | 6.285 | 0.9779 | -2.543 [-2.802, -2.306] | 0.8775 [0.5225, 1.25] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 14.07 | 51.92 | 37.84 | 1.039 | 2.429 | 0 | 1.121 |
| linear | 2 | 13.2 | 51.97 | 38.77 | 1.636 | 1.675 | 0 | 1.878 |
| linear | 5 | 12.63 | 53.7 | 41.07 | 2.46 | 1.391 | 0 | 4.19 |
| linear | 10 | 12.09 | 53.91 | 41.82 | 2.667 | 0.9295 | 0.0004069 | 8.037 |
| linear | 20 | 11.72 | 53.38 | 41.66 | 2.808 | 0.5569 | 0.03939 | 15.74 |
| linear | 40 | 11.59 | 52.89 | 41.29 | 2.781 | 0.2841 | 0.0542 | 39.54 |
| free | 1 | — | — | — | — | — | 0 | 11.63 |
| free | 2 | — | — | — | — | — | 0 | 19.08 |
| free | 5 | — | — | — | — | — | 0 | 41.81 |
| free | 10 | — | — | — | — | — | 0.02517 | 79.51 |
| free | 20 | — | — | — | — | — | 0.1093 | 154.6 |
| free | 40 | — | — | — | — | — | 0.1481 | 308.4 |
| gru | 1 | 30.55 | 52.21 | 21.66 | 1.039 | 4.89 | 0 | 5.139 |
| gru | 2 | 28.03 | 52.89 | 24.86 | 1.879 | 3.861 | 0 | 8.801 |
| gru | 5 | 25.18 | 58.13 | 32.95 | 3.54 | 2.683 | 0 | 19.94 |
| gru | 10 | 23.88 | 61.14 | 37.26 | 4.247 | 1.997 | 0.01687 | 38.15 |
| gru | 20 | 22.69 | 58.4 | 35.71 | 4.326 | 1.23 | 0.09486 | 75 |
| gru | 40 | 22.21 | 58.13 | 35.92 | 4.652 | 0.8633 | 0.14 | 150.4 |
| ph | 1 | 13.08 | 51.74 | 38.67 | 1.039 | 2.412 | 0 | 14.05 |
| ph | 2 | 12.15 | 51.74 | 39.59 | 1.679 | 1.684 | 0 | 23.09 |
| ph | 5 | 11.52 | 53.61 | 42.09 | 2.578 | 1.365 | 0 | 50.66 |
| ph | 10 | 11.03 | 53.88 | 42.85 | 2.792 | 0.9362 | 0.000651 | 96.21 |
| ph | 20 | 10.65 | 52.97 | 42.32 | 2.876 | 0.5279 | 0.03849 | 186.4 |
| ph | 40 | 10.53 | 52.62 | 42.09 | 2.887 | 0.2794 | 0.05333 | 371.6 |

## turb · data 42 · multi_jump · zero · H500

Training bundles × initial trajectories = 1 × 16. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | — | — | — | — | — | — | — | — | — | — | — | — |
| free/fixed | — | — | — | — | — | — | — | — | — | — | — | — |
| free/projection | 0.5367 | 0 | — | — | — | — | — | — | — | — | 0.7932 | — |
| gru/adaptive | 1.029 | 4.215 | — | — | — | — | — | — | — | — | 0.4992 | — |
| gru/fixed | 1.061 | 4.51 | — | — | — | — | — | — | — | — | 0.4712 | — |
| gru/projection | 0.5367 | 0 | — | — | — | — | — | — | — | — | 0.7584 | — |
| linear/adaptive | 0.9164 | 3.619 | — | — | — | — | — | — | — | — | 0.6061 | — |
| linear/fixed | 0.9479 | 3.863 | — | — | — | — | — | — | — | — | 0.578 | — |
| linear/projection | 0.5367 | 0 | — | — | — | — | — | — | — | — | 0.831 | — |
| ph/adaptive | 0.8931 | 3.282 | — | — | — | — | — | — | — | — | 0.6404 | — |
| ph/adaptive0 | 0.8939 | 3.301 | — | — | — | — | — | — | — | — | 0.6452 | — |
| ph/clip | 0.8872 | 3.207 | — | — | — | — | — | — | — | — | 0.6504 | — |
| ph/fixed | 0.9228 | 3.538 | — | — | — | — | — | — | — | — | 0.6154 | — |
| ph/fixed0 | 0.9109 | 3.446 | — | — | — | — | — | — | — | — | 0.63 | — |
| ph/mix0.25 | 0.91 | 3.434 | — | — | — | — | — | — | — | — | 0.6385 | — |
| ph/mix0.5 | 0.9012 | 3.362 | — | — | — | — | — | — | — | — | 0.6419 | — |
| ph/mix0.75 | 0.8958 | 3.313 | — | — | — | — | — | — | — | — | 0.6414 | — |
| ph/no_history | 0.9227 | 4.354 | — | — | — | — | — | — | — | — | 0.4584 | — |
| ph/no_update | 0.9907 | 5.587 | — | — | — | — | — | — | — | — | 0.2183 | — |
| ph/projection | 0.5367 | 0 | — | — | — | — | — | — | — | — | 0.8211 | — |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.8039 | 2.715 | 2.261 | 7.699 | 2.836 | -0.9342 | 3.834 | 1.157 | 3.499 |
| early | fixed | 0.9288 | 3.592 | 2.729 | 7.699 | 10.02 | -5.224 | 4.584 | 1.157 | 3.591 |
| early | projection | 0.2256 | 0 | 2.005 | 7.699 | 0 | 0 | 2.322 | 1.243 | — |
| middle | adaptive | 0.9245 | 3.273 | — | — | — | — | — | 3.197 | 3.071 |
| middle | fixed | 0.9248 | 3.276 | — | — | — | — | — | 3.197 | 3.061 |
| middle | projection | 0.6368 | 0 | — | — | — | — | — | 3.647 | — |
| late | adaptive | 0.8828 | 3.959 | — | — | — | — | — | 3.656 | 5.217 |
| late | fixed | 0.8826 | 3.958 | — | — | — | — | — | 3.656 | 5.209 |
| late | projection | 0.5886 | 0 | — | — | — | — | — | 1.814 | — |
| blackout | adaptive | 0.9611 | 3.182 | 4.105 | 25.53 | 6.578 | -0.9856 | 4.35 | 3.601 | 0.2867 |
| blackout | fixed | 0.9552 | 3.325 | 3.969 | 25.53 | 6.814 | -2.847 | 5.28 | 2.67 | 0.3004 |
| blackout | projection | 0.6958 | 0 | 3.6 | 25.53 | 0 | 0 | 2.703 | 1.671 | — |
| paired_clean | adaptive | 0.9541 | 2.802 | 4.262 | 25.53 | 4.892 | 2.716 | 4.459 | 5.62 | — |
| paired_clean | fixed | 0.9539 | 2.937 | 3.992 | 25.53 | 4.801 | -0.1093 | 4.963 | 4.289 | — |
| paired_clean | projection | 0.6958 | 0 | 3.6 | 25.53 | 0 | 0 | 2.703 | 1.671 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.02976 [0.02208, 0.03697] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.2556 [0.1347, 0.3606] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | — | 7 |
| ph/fixed vs ph/adaptive relcost_mae | — | 7 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | — | 7 |
| ph/fixed vs ph/adaptive cos_zero | -0.02499 [-0.0639, 0.01199] | 0 |
| ph/fixed vs ph/adaptive selection_gain | — | 7 |
| ph/fixed vs ph/adaptive own_gain | 0.02164 [-0.861, 0.9761] | 0 |
| ph/fixed vs ph/adaptive win_rate | — | 7 |
| ph/fixed vs ph/adaptive tie_rate | — | 7 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | -0.2326 [-0.6383, 0.05602] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | — | 7 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | — | 7 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | — | 7 |
| ph/projection vs ph/adaptive regret_pct_zero | — | 7 |
| ph fixed worse reconstruction and lower regret | — | 7 |
| ph/adaptive excess_over_projection | — | 7 |
| ph/fixed excess_over_projection | — | 7 |
| ph/adaptive blackout-clean regret_pct_zero | -0.1094 [-0.6658, 0.4035] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 0.3169 [-0.2405, 1.01] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | — | 7 |
| ph/adaptive vs free/adaptive regret_pct_zero | — | 7 |
| ph/adaptive vs gru/adaptive regret_pct_zero | — | 7 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | — | — | — | — | 7 |
| free | 54 | 8.001 | 4.001 | 4.441 | 0.4398 [-0.3842, 1.201] | 0 |
| gru | 54 | — | — | — | — | 7 |
| ph | 54 | — | — | — | — | 7 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3484 | 0.4491 | 6.766 | 0.9688 | -4.783 [-5.83, -3.897] | 1.22 [0.1549, 2.399] |
| free | — | — | — | — | — | — |
| gru | 0.4148 | 0.4487 | 8.906 | 1 | -9.492 [-10.78, -8.28] | 5.095 [3.679, 6.54] |
| ph | 0.3398 | 0.4298 | 6.625 | 1 | -3.667 [-4.456, -2.916] | 0.1076 [-0.7762, 1.071] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 22.48 | 53.96 | 31.48 | 1.039 | 3.436 | 0 | 1.24 |
| linear | 2 | 20.95 | 53.45 | 32.5 | 1.676 | 2.565 | 0 | 2.107 |
| linear | 5 | 19.29 | 54.86 | 35.57 | 2.7 | 1.775 | 0 | 4.659 |
| linear | 10 | 18.46 | 56.38 | 37.92 | 3.076 | 1.258 | 0.007812 | 8.976 |
| linear | 20 | 17.84 | 55.68 | 37.84 | 3.146 | 0.8064 | 0.06348 | 17.57 |
| linear | 40 | 17.7 | 55.18 | 37.48 | 3.097 | 0.5798 | 0.08203 | 42.08 |
| free | 1 | — | — | — | — | — | 0 | 13.74 |
| free | 2 | — | — | — | — | — | 0 | 22.65 |
| free | 5 | — | — | — | — | — | 0 | 49.63 |
| free | 10 | — | — | — | — | — | 0.1003 | 93.31 |
| free | 20 | — | — | — | — | — | 0.2207 | 181 |
| free | 40 | — | — | — | — | — | 0.279 | 398.1 |
| gru | 1 | 38.07 | 54.35 | 16.28 | 1.039 | 5.122 | 0 | 6.018 |
| gru | 2 | 35.28 | 54.38 | 19.11 | 1.884 | 4.083 | 0 | 10.34 |
| gru | 5 | 31.82 | 58.6 | 26.78 | 3.622 | 2.835 | 0 | 23.55 |
| gru | 10 | 30.29 | 61.8 | 31.51 | 4.389 | 2.154 | 0.02409 | 45.96 |
| gru | 20 | 29.06 | 59.5 | 30.44 | 4.386 | 1.442 | 0.1123 | 90.27 |
| gru | 40 | 28.58 | 59.44 | 30.86 | 4.708 | 1.08 | 0.1566 | 180.1 |
| ph | 1 | 16 | 53.66 | 37.66 | 1.039 | 2.92 | 0 | 16.29 |
| ph | 2 | 14.73 | 53.1 | 38.36 | 1.715 | 2.114 | 0 | 26.91 |
| ph | 5 | 13.58 | 54.24 | 40.66 | 2.726 | 1.586 | 0 | 59.55 |
| ph | 10 | 12.92 | 54.85 | 41.93 | 3.006 | 1.081 | 0.005208 | 113.1 |
| ph | 20 | 12.48 | 54.3 | 41.82 | 3.081 | 0.6526 | 0.05306 | 225 |
| ph | 40 | 12.33 | 53.76 | 41.43 | 3.073 | 0.4185 | 0.06901 | 436.4 |

## turb · data 202709 · multi_jump · zero · H100

Training bundles × initial trajectories = 3 × 64. The wall-clock batch size is 4.

| Model / filter | Field L2 | Control error | Rollout L2 | Spearman | Kendall | Top-1 | Top-5 hit | Regret % | Local regret % | CVaR10 % | Cos at zero | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| free/adaptive | 1161 | 4946 | 5.581e+06 | 0.4462 | 0.3368 | 0.005208 | 0.04036 | 15.75 | 13.66 | 35.57 | 0.3996 | 0.1235 |
| free/fixed | 402.8 | 1591 | 781.4 | 0.5561 | 0.4155 | 0.02214 | 0.08984 | 12.89 | 11.17 | 28.92 | 0.4158 | 0.0778 |
| free/projection | 0.5862 | 0 | 0.7567 | 0.8261 | 0.6614 | 0.1289 | 0.3958 | 3.159 | 1.824 | 6.679 | 0.78 | 0.03619 |
| gru/adaptive | 1.015 | 3.886 | 1.052 | 0.4325 | 0.315 | 0.001302 | 0.04167 | 15.25 | 13.21 | 25.24 | 0.4144 | 0.1516 |
| gru/fixed | 1.06 | 4.197 | 1.081 | 0.4556 | 0.33 | 0.007812 | 0.01823 | 16.22 | 14.44 | 25.85 | 0.3251 | 0.08982 |
| gru/projection | 0.5862 | 0 | 0.7505 | 0.7736 | 0.6073 | 0.1003 | 0.3073 | 4.802 | 3.413 | 10.91 | 0.7259 | 0.04316 |
| linear/adaptive | 0.9198 | 3.184 | 0.9524 | 0.7565 | 0.5831 | 0.003906 | 0.1693 | 4.797 | 3.075 | 9.711 | 0.5548 | 0.0555 |
| linear/fixed | 0.9582 | 3.452 | 0.9759 | 0.7596 | 0.5818 | 0.03776 | 0.2135 | 4.868 | 3.047 | 8.885 | 0.534 | 0.03174 |
| linear/projection | 0.5862 | 0 | 0.7852 | 0.8338 | 0.6676 | 0.1133 | 0.3997 | 3.03 | 1.541 | 6.133 | 0.7976 | 0.03649 |
| ph/adaptive | 0.9106 | 3.115 | 0.9321 | 0.7367 | 0.5647 | 0.01172 | 0.1667 | 4.818 | 3.14 | 9.695 | 0.5587 | 0.05425 |
| ph/adaptive0 | 0.9153 | 3.158 | 0.9356 | 0.7448 | 0.5716 | 0.01953 | 0.1628 | 4.808 | 3.053 | 9.529 | 0.5558 | 0.04872 |
| ph/clip | 0.9087 | 3.111 | 0.9306 | 0.739 | 0.5667 | 0.01432 | 0.1654 | 4.822 | 3.126 | 9.715 | 0.5597 | 0.05328 |
| ph/fixed | 0.9523 | 3.432 | 0.963 | 0.7376 | 0.5599 | 0.03385 | 0.1875 | 5.151 | 3.39 | 9.539 | 0.5285 | 0.03494 |
| ph/fixed0 | 0.9335 | 3.28 | 0.9483 | 0.739 | 0.563 | 0.02604 | 0.1914 | 5.14 | 3.354 | 9.476 | 0.5534 | 0.04462 |
| ph/mix0.25 | 0.9357 | 3.302 | 0.9502 | 0.7434 | 0.5669 | 0.03906 | 0.1953 | 5.082 | 3.264 | 9.444 | 0.5527 | 0.03847 |
| ph/mix0.5 | 0.9235 | 3.211 | 0.9412 | 0.7443 | 0.5691 | 0.01693 | 0.1523 | 4.888 | 3.115 | 9.634 | 0.5577 | 0.0491 |
| ph/mix0.75 | 0.9153 | 3.151 | 0.9354 | 0.7414 | 0.5688 | 0.01172 | 0.1628 | 4.854 | 3.087 | 9.692 | 0.5588 | 0.05309 |
| ph/no_history | 0.9343 | 4.044 | 0.9578 | 0.6854 | 0.524 | 0.04818 | 0.2096 | 4.932 | 2.61 | 9.303 | 0.3483 | 0.01354 |
| ph/no_update | 0.9433 | 4.35 | 0.9686 | 0.6842 | 0.5214 | 0.04688 | 0.2214 | 4.793 | 2.778 | 11.26 | 0.3225 | 0.009033 |
| ph/projection | 0.5862 | 0 | 0.727 | 0.8496 | 0.6877 | 0.1576 | 0.4818 | 2.544 | 1.379 | 5.323 | 0.7993 | 0.0322 |

### pH estimates by phase

| Phase | Filter | Field L2 | Control error | Relative-cost MAE | Model MSE | Filter MSE | Cross term × 2 | Regret % | Random regret % | 20-step gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| early | adaptive | 0.7718 | 2.688 | 2.567 | 9.659 | 3.814 | 0.1059 | 4.234 | 2.126 | 3.326 |
| early | fixed | 0.9352 | 3.744 | 3.162 | 9.659 | 13.73 | -7.015 | 5.727 | 1.03 | 2.753 |
| early | projection | 0.2209 | 0 | 2.248 | 9.659 | 0 | 0 | 2.468 | 3.943 | — |
| middle | adaptive | 0.9539 | 3.096 | 4.476 | 24.21 | 8.229 | 8.165 | 4.74 | 3.181 | 1.478 |
| middle | fixed | 0.9554 | 3.174 | 4.176 | 24.21 | 7.943 | 2.865 | 4.633 | 2.458 | 1.961 |
| middle | projection | 0.7119 | 0 | 3.448 | 24.21 | 0 | 0 | 2.284 | 2.298 | — |
| late | adaptive | 0.9542 | 3.305 | 4.834 | 32.83 | 9.277 | 5.094 | 5.09 | 4.106 | 1.071 |
| late | fixed | 0.9566 | 3.354 | 4.802 | 32.83 | 9.236 | 4.227 | 5.214 | 3.922 | 1.029 |
| late | projection | 0.6995 | 0 | 4.038 | 32.83 | 0 | 0 | 3.207 | 2.413 | — |
| blackout | adaptive | 0.9623 | 3.371 | 4.651 | 24.53 | 8.837 | 10.02 | 5.208 | 3.153 | -0.1044 |
| blackout | fixed | 0.9621 | 3.458 | 4.226 | 24.53 | 9.102 | 3.077 | 5.031 | 2.863 | 0.7095 |
| blackout | projection | 0.7127 | 0 | 3.578 | 24.53 | 0 | 0 | 2.214 | 1.559 | — |
| paired_clean | adaptive | 0.962 | 3.156 | 4.423 | 24.53 | 7.383 | 6.573 | 4.726 | 3.279 | — |
| paired_clean | fixed | 0.9621 | 3.234 | 4.096 | 24.53 | 7.893 | 0.9028 | 4.17 | 2.733 | — |
| paired_clean | projection | 0.7127 | 0 | 3.578 | 24.53 | 0 | 0 | 2.214 | 1.559 | — |

### Paired differences

Every contrast is the first named estimator minus the second. Lower regret is preferable. A negative excess MSE means that estimation offsets some projection-based prediction error.

| Estimand | Estimate [95% interval] | Undefined pairs |
|---|---:|---:|
| ph/fixed vs ph/adaptive rel_l2 | 0.04179 [0.03507, 0.04838] | 0 |
| ph/fixed vs ph/adaptive control_error | 0.3174 [0.2319, 0.4009] | 0 |
| ph/fixed vs ph/adaptive regret_pct_zero | 0.3332 [-0.1177, 0.7507] | 0 |
| ph/fixed vs ph/adaptive relcost_mae | -0.04048 [-0.1477, 0.06321] | 0 |
| ph/fixed vs ph/adaptive local_regret_pct_zero | 0.2496 [-0.2146, 0.6734] | 0 |
| ph/fixed vs ph/adaptive cos_zero | -0.03019 [-0.04964, -0.01044] | 0 |
| ph/fixed vs ph/adaptive selection_gain | -0.3332 [-0.7507, 0.1177] | 0 |
| ph/fixed vs ph/adaptive own_gain | 0.1705 [-0.2763, 0.6515] | 0 |
| ph/fixed vs ph/adaptive win_rate | 0.3542 [0.2448, 0.4688] | 0 |
| ph/fixed vs ph/adaptive tie_rate | 0 [0, 0] | 0 |
| ph/fixed vs ph/adaptive random_regret_pct_zero | -0.573 [-0.9908, -0.2059] | 0 |
| ph/fixed0 vs ph/adaptive regret_pct_zero | 0.3221 [-0.08884, 0.6922] | 0 |
| ph/adaptive0 vs ph/adaptive regret_pct_zero | -0.009549 [-0.1248, 0.09965] | 0 |
| ph/mix0.5 vs ph/adaptive regret_pct_zero | 0.07004 [-0.01645, 0.1542] | 0 |
| ph/projection vs ph/adaptive regret_pct_zero | -2.274 [-2.9, -1.712] | 0 |
| ph fixed worse reconstruction and lower regret | 0.1615 [0.125, 0.2005] | 0 |
| ph/adaptive excess_over_projection | 13.39 [10.17, 16.84] | 0 |
| ph/fixed excess_over_projection | 10.79 [7.918, 13.96] | 0 |
| ph/adaptive blackout-clean regret_pct_zero | 0.4824 [0.09724, 0.8914] | 0 |
| ph/fixed blackout-clean regret_pct_zero | 0.8616 [0.3197, 1.486] | 0 |
| ph/adaptive vs linear/adaptive regret_pct_zero | 0.02096 [-0.4989, 0.5697] | 0 |
| ph/adaptive vs free/adaptive regret_pct_zero | -10.94 [-13.02, -9.09] | 0 |
| ph/adaptive vs gru/adaptive regret_pct_zero | -10.44 [-11.46, -9.465] | 0 |

### Post hoc source sensitivity

Every row uses the same reduced plan set for all estimators. The coverage gain measures the best true plan's improvement over zero. Both pH regrets use that best plan as reference.

| Omitted | Candidates | Coverage gain % | Adaptive regret % | Fixed regret % | Fixed minus adaptive [95%] | Undefined pairs |
|---|---:|---:|---:|---:|---:|---:|
| linear | 54 | 6.431 | 4.316 | 4.651 | 0.3346 [-0.1154, 0.7508] | 0 |
| free | 54 | 6.806 | 4.691 | 5.025 | 0.3339 [-0.1173, 0.7523] | 0 |
| gru | 54 | 6.687 | 4.572 | 4.905 | 0.3332 [-0.1177, 0.7507] | 0 |
| ph | 54 | 6.592 | 4.661 | 4.665 | 0.004098 [-0.4938, 0.4698] | 0 |

### Optimizer path

Flip means a predicted decrease and a true increase on the same plan transition, with a scale tolerance. Adjacent flips divide by all optimizer transitions. Conditional flips divide by predicted decreases. The last two columns compare the final iterate to iteration 1.

| Method | Adjacent flips | Conditional flips | Longest run, mean | Run ≥3 | Δ predicted [95%] | Δ true [95%] |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.3231 | 0.4288 | 6.207 | 0.9688 | -2.557 [-2.834, -2.278] | 0.7165 [0.313, 1.123] |
| free | 0.3979 | 0.4946 | 8.105 | 0.9492 | 4.395e+12 [-7.932e+08, 2.631e+13] | 7.752 [6.319, 9.323] |
| gru | 0.4292 | 0.4672 | 9.18 | 0.9922 | -8.477 [-9.055, -7.929] | 5.983 [5.373, 6.636] |
| ph | 0.3314 | 0.4312 | 6.368 | 0.9831 | -2.576 [-2.825, -2.325] | 0.6547 [0.2908, 1.013] |

### Independent optimization budgets

| Method | Steps | Predicted | True | Gap | Action norm | Gradient norm | Saturation | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 1 | 13.41 | 52.42 | 39.01 | 1.039 | 2.498 | 0 | 1.109 |
| linear | 2 | 12.47 | 52.19 | 39.72 | 1.611 | 1.722 | 0 | 1.863 |
| linear | 5 | 11.87 | 53.87 | 42 | 2.474 | 1.345 | 0 | 4.15 |
| linear | 10 | 11.39 | 54.26 | 42.87 | 2.698 | 0.9775 | 0.0001628 | 7.958 |
| linear | 20 | 10.98 | 53.49 | 42.51 | 2.777 | 0.5534 | 0.03955 | 15.59 |
| linear | 40 | 10.85 | 53.14 | 42.28 | 2.766 | 0.2719 | 0.05558 | 39.14 |
| free | 1 | 1.316e+10 | 53.22 | -1.316e+10 | 1.039 | 5.46e+10 | 0 | 11.5 |
| free | 2 | 1.181e+11 | 53.65 | -1.181e+11 | 1.729 | 1.411e+10 | 0 | 18.91 |
| free | 5 | 8.541e+13 | 58.09 | -8.541e+13 | 3.074 | 2.179e+15 | 0 | 41.27 |
| free | 10 | 7.018e+10 | 62.25 | -7.018e+10 | 3.802 | 6.502e+12 | 0.02599 | 78.69 |
| free | 20 | 2.452e+10 | 61.22 | -2.452e+10 | 3.974 | 1.961e+12 | 0.1136 | 153.6 |
| free | 40 | 4.408e+12 | 60.97 | -4.408e+12 | 4.048 | 2.163e+13 | 0.1494 | 304.1 |
| gru | 1 | 30.08 | 53.14 | 23.06 | 1.039 | 4.911 | 0 | 5.059 |
| gru | 2 | 27.53 | 53.72 | 26.19 | 1.869 | 3.881 | 0 | 8.687 |
| gru | 5 | 24.68 | 59.09 | 34.41 | 3.558 | 2.673 | 0 | 19.61 |
| gru | 10 | 23.35 | 62.21 | 38.86 | 4.306 | 1.994 | 0.01647 | 37.67 |
| gru | 20 | 22.11 | 59.37 | 37.26 | 4.431 | 1.224 | 0.1019 | 73.94 |
| gru | 40 | 21.6 | 59.12 | 37.52 | 4.776 | 0.8568 | 0.1516 | 148.2 |
| ph | 1 | 12.82 | 52.53 | 39.71 | 1.039 | 2.482 | 0 | 13.81 |
| ph | 2 | 11.84 | 52.38 | 40.54 | 1.681 | 1.692 | 0 | 22.66 |
| ph | 5 | 11.26 | 54.26 | 43 | 2.629 | 1.37 | 0 | 49.78 |
| ph | 10 | 10.76 | 54.49 | 43.73 | 2.829 | 0.9592 | 0.0001899 | 94.46 |
| ph | 20 | 10.37 | 53.52 | 43.15 | 2.891 | 0.5364 | 0.03979 | 183.9 |
| ph | 40 | 10.25 | 53.19 | 42.94 | 2.896 | 0.2713 | 0.05425 | 366.7 |
