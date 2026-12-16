# ControlGym v2 Benchmark (allen_cahn_sym, H=100, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn_sym | 100 | 16 | 0.500 | full | fixed_const | 1 | -4.455 | 0.000 | -2.623 | -21.940 | -4.455 | -4.455 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | train_fitted_const | 1 | 0.151 | 0.000 | 0.134 | -4.206 | 0.151 | 0.151 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 25.734 | 0.000 | 16.067 | 16.128 | 24.553 | 23.034 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 26.063 | 0.000 | 16.200 | 17.857 | 25.039 | 23.093 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_ph_cayley | 1 | 24.530 | 0.000 | 15.309 | 13.101 | 23.614 | 22.356 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_ph_cayley_do | 1 | 24.495 | 0.000 | 15.288 | 12.967 | 23.599 | 22.317 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_free_lowrank | 1 | 24.529 | 0.000 | 15.309 | 13.098 | 23.612 | 22.354 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_ph_no_history | 1 | 15.253 | 0.000 | 9.640 | 1.015 | 13.085 | 12.008 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_gru_rssm | 1 | 24.340 | 0.000 | 15.183 | 12.866 | 23.319 | 22.390 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | fno_mpc | 1 | 4.923 | 0.000 | 3.194 | -6.444 | 5.428 | 5.384 |
