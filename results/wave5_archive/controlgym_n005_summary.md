# ControlGym Allen-Cahn Benchmark (noise_std=0.05)

| method | noise_std | seeds | test_trajs | id_gain_mean_pct | id_gain_std_pct | agg_id_gain_mean_pct | drop50_gain_mean_pct | drop50_gain_std_pct | agg_drop50_gain_mean_pct | failure_rate_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| act_jepa | 0.050 | 3 | 32 | 3.284 | 0.653 | 3.823 | 3.239 | 0.442 | 3.482 | 0.000 |
| ph_wm_cayley | 0.050 | 3 | 32 | 9.799 | 1.021 | 9.619 | 9.107 | 1.180 | 8.983 | 0.000 |
| ph_wm_fixed_gain | 0.050 | 3 | 32 | 7.965 | 2.581 | 7.924 | 5.730 | 3.519 | 5.753 | 0.000 |
| ph_wm_no_history | 0.050 | 3 | 32 | 11.533 | 0.172 | 11.354 | 11.451 | 0.074 | 11.188 | 0.000 |
| ph_dreamer_rk4 | 0.050 | 3 | 32 | 9.705 | 1.136 | 9.514 | 9.016 | 1.200 | 8.885 | 0.000 |
| unconstrained_rssm | 0.050 | 3 | 32 | 0.402 | 0.665 | 0.482 | 1.319 | 1.011 | 1.424 | 0.000 |
| fno_mpc | 0.050 | 3 | 32 | 10.324 | 0.292 | 10.108 | 8.782 | 0.434 | 8.599 | 0.000 |
