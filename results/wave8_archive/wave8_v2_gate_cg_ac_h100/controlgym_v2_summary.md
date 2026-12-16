# ControlGym v2 Benchmark (allen_cahn, H=100, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 100 | 16 | 0.500 | full | fixed_const | 1 | 8.527 | 0.000 | 5.235 | -1.606 | 8.527 | 8.527 |
| allen_cahn | 100 | 16 | 0.500 | full | train_fitted_const | 1 | 8.527 | 0.000 | 5.235 | -1.606 | 8.527 | 8.527 |
| allen_cahn | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 23.562 | 0.000 | 14.762 | 13.141 | 22.143 | 20.756 |
| allen_cahn | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 23.004 | 0.000 | 14.310 | 14.944 | 22.080 | 20.852 |
| allen_cahn | 100 | 16 | 0.500 | full | res_ph_cayley | 1 | 24.674 | 0.000 | 15.405 | 14.541 | 23.263 | 22.336 |
| allen_cahn | 100 | 16 | 0.500 | full | res_ph_cayley_do | 1 | 24.649 | 0.000 | 15.392 | 14.409 | 23.244 | 22.323 |
| allen_cahn | 100 | 16 | 0.500 | full | res_free_lowrank | 1 | 24.675 | 0.000 | 15.405 | 14.542 | 23.264 | 22.335 |
| allen_cahn | 100 | 16 | 0.500 | full | res_ph_no_history | 1 | 14.274 | 0.000 | 9.091 | 0.167 | 11.880 | 12.399 |
| allen_cahn | 100 | 16 | 0.500 | full | res_gru_rssm | 1 | 24.248 | 0.000 | 15.152 | 14.655 | 23.032 | 22.024 |
| allen_cahn | 100 | 16 | 0.500 | full | fno_mpc | 1 | 0.957 | 0.000 | 0.957 | -13.928 | 1.354 | -0.061 |
