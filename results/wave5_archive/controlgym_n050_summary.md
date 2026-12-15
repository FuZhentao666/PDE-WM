# ControlGym Allen-Cahn Benchmark (noise_std=0.5)

| method | noise_std | seeds | test_trajs | id_gain_mean_pct | id_gain_std_pct | agg_id_gain_mean_pct | drop50_gain_mean_pct | drop50_gain_std_pct | agg_drop50_gain_mean_pct | failure_rate_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| act_jepa | 0.500 | 3 | 32 | 3.699 | 0.750 | 3.947 | 2.577 | 0.424 | 2.809 | 0.000 |
| ph_wm_cayley | 0.500 | 3 | 32 | 6.378 | 0.696 | 6.246 | 7.343 | 1.497 | 7.307 | 0.000 |
| ph_wm_fixed_gain | 0.500 | 3 | 32 | 6.803 | 1.664 | 6.722 | 5.133 | 0.853 | 5.121 | 0.000 |
| ph_wm_no_history | 0.500 | 3 | 32 | 10.470 | 0.310 | 10.248 | 10.482 | 0.266 | 10.194 | 0.000 |
| ph_dreamer_rk4 | 0.500 | 3 | 32 | 6.509 | 0.534 | 6.398 | 7.566 | 1.209 | 7.538 | 0.000 |
| unconstrained_rssm | 0.500 | 3 | 32 | 1.657 | 0.459 | 1.821 | 1.566 | 1.002 | 1.753 | 0.000 |
| fno_mpc | 0.500 | 3 | 32 | 8.858 | 0.478 | 8.696 | 6.719 | 0.945 | 6.591 | 0.000 |
