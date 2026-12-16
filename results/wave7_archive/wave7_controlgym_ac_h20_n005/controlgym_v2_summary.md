# ControlGym v2 Benchmark (allen_cahn, H=20, noise_std=0.05, sensor=full)

| env | horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 20 | 0.050 | full | fixed_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 0.050 | full | train_fitted_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 0.050 | full | DMDc_KF_LQR | 1 | 18.630 | 0.000 | 0.869 | 15.368 | 18.540 | 18.615 |
| allen_cahn | 20 | 0.050 | full | ph_wm_cayley | 2 | 10.529 | 1.434 | 0.480 | 6.676 | 10.500 | 10.645 |
| allen_cahn | 20 | 0.050 | full | ph_wm_cayley_do | 2 | 10.482 | 1.323 | 0.477 | 6.281 | 10.592 | 10.589 |
| allen_cahn | 20 | 0.050 | full | ph_wm_free_lowrank | 2 | 10.333 | 1.509 | 0.469 | 6.172 | 10.213 | 10.532 |
| allen_cahn | 20 | 0.050 | full | ph_wm_no_history | 2 | 11.391 | 0.870 | 0.523 | 7.662 | 11.070 | 11.067 |
| allen_cahn | 20 | 0.050 | full | unconstrained_rssm | 2 | 3.487 | 0.317 | 0.161 | 0.906 | 3.540 | 3.431 |
| allen_cahn | 20 | 0.050 | full | fno_mpc | 2 | 10.478 | 0.392 | 0.481 | 5.646 | 9.024 | 7.799 |
