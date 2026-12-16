# ControlGym v2 Benchmark (allen_cahn, H=20, noise_std=0.5, sensor=full)

| env | horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 20 | 0.500 | full | fixed_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 0.500 | full | train_fitted_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 0.500 | full | DMDc_KF_LQR | 1 | 16.310 | 0.000 | 0.758 | 11.437 | 15.667 | 15.912 |
| allen_cahn | 20 | 0.500 | full | ph_wm_cayley | 2 | 9.805 | 0.761 | 0.450 | 6.108 | 10.197 | 9.835 |
| allen_cahn | 20 | 0.500 | full | ph_wm_cayley_do | 2 | 9.959 | 0.559 | 0.456 | 5.460 | 10.179 | 9.931 |
| allen_cahn | 20 | 0.500 | full | ph_wm_free_lowrank | 2 | 9.551 | 0.932 | 0.437 | 5.529 | 10.015 | 9.590 |
| allen_cahn | 20 | 0.500 | full | ph_wm_no_history | 2 | 10.720 | 0.015 | 0.487 | 6.675 | 10.526 | 10.526 |
| allen_cahn | 20 | 0.500 | full | unconstrained_rssm | 2 | 3.693 | 0.527 | 0.170 | 0.911 | 3.729 | 3.451 |
| allen_cahn | 20 | 0.500 | full | fno_mpc | 2 | 8.856 | 0.200 | 0.406 | 5.161 | 6.487 | 6.516 |
