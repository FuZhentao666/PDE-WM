# ControlGym v2 Benchmark (allen_cahn, H=100, noise_std=0.5, sensor=full)

| env | horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 100 | 0.500 | full | fixed_const | 1 | 8.527 | 0.000 | 5.235 | -1.606 | 8.527 | 8.527 |
| allen_cahn | 100 | 0.500 | full | train_fitted_const | 1 | 8.527 | 0.000 | 5.235 | -1.606 | 8.527 | 8.527 |
| allen_cahn | 100 | 0.500 | full | DMDc_KF_LQR | 1 | 22.996 | 0.000 | 14.304 | 14.936 | 22.074 | 20.845 |
| allen_cahn | 100 | 0.500 | full | ph_wm_cayley | 2 | 1.907 | 0.495 | 1.270 | -10.426 | 0.509 | 1.996 |
| allen_cahn | 100 | 0.500 | full | ph_wm_cayley_do | 2 | 2.191 | 2.005 | 1.466 | -7.570 | 1.501 | 2.085 |
| allen_cahn | 100 | 0.500 | full | ph_wm_free_lowrank | 2 | 1.146 | 0.426 | 0.816 | -10.042 | 1.249 | 1.695 |
| allen_cahn | 100 | 0.500 | full | ph_wm_no_history | 2 | 1.387 | 1.573 | 0.985 | -8.578 | 1.408 | 1.924 |
| allen_cahn | 100 | 0.500 | full | unconstrained_rssm | 2 | 0.777 | 0.856 | 0.458 | -5.137 | 0.190 | 0.629 |
| allen_cahn | 100 | 0.500 | full | fno_mpc | 2 | 1.404 | 0.730 | 1.085 | -10.857 | 0.666 | 1.112 |
