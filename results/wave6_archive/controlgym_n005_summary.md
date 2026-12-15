# ControlGym Allen-Cahn Benchmark (noise_std=0.05)

| method | noise_std | seeds | test_trajs | id_gain_mean_pct | id_gain_std_pct | agg_id_gain_mean_pct | drop50_gain_mean_pct | drop50_gain_std_pct | agg_drop50_gain_mean_pct | failure_rate_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| act_jepa | 0.050 | 3 | 32 | 3.053 | 1.210 | 3.655 | 3.109 | 1.072 | 3.328 | 0.000 |
| ph_wm_cayley | 0.050 | 3 | 32 | 10.346 | 1.161 | 10.125 | 10.206 | 0.829 | 9.951 | 0.000 |
| ph_wm_fixed_gain | 0.050 | 3 | 32 | 10.588 | 1.005 | 10.367 | 10.339 | 0.573 | 10.070 | 0.000 |
| ph_wm_no_history | 0.050 | 3 | 32 | 10.656 | 0.913 | 10.459 | 10.784 | 0.622 | 10.495 | 0.000 |
| ph_dreamer_rk4 | 0.050 | 3 | 32 | 10.403 | 1.078 | 10.173 | 10.203 | 0.835 | 9.942 | 0.000 |
| unconstrained_rssm | 0.050 | 3 | 32 | 0.576 | 1.474 | 0.734 | 1.256 | 1.428 | 1.450 | 0.000 |
| fno_mpc | 0.050 | 3 | 32 | 10.324 | 0.292 | 10.108 | 8.892 | 0.466 | 8.715 | 0.000 |
