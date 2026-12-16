# ControlGym v2 Benchmark (allen_cahn, H=100, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 100 | 16 | 0.500 | full | fixed_const | 1 | 8.527 | 0.000 | 5.235 | -1.606 | 8.527 | 8.527 |
| allen_cahn | 100 | 16 | 0.500 | full | train_fitted_const | 1 | 8.527 | 0.000 | 5.235 | -1.606 | 8.527 | 8.527 |
| allen_cahn | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 23.557 | 0.000 | 14.759 | 13.134 | 22.139 | 20.751 |
| allen_cahn | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 22.999 | 0.000 | 14.307 | 14.937 | 22.077 | 20.847 |
| allen_cahn | 100 | 16 | 0.500 | full | res_ph_cayley | 3 | 23.115 | 0.076 | 14.477 | 12.128 | 21.761 | 20.312 |
| allen_cahn | 100 | 16 | 0.500 | full | res_ph_cayley_do | 3 | 24.653 | 0.055 | 15.392 | 14.586 | 23.259 | 22.314 |
| allen_cahn | 100 | 16 | 0.500 | full | res_free_lowrank | 3 | 22.434 | 0.138 | 14.072 | 11.963 | 21.076 | 19.146 |
| allen_cahn | 100 | 16 | 0.500 | full | res_ph_no_history | 3 | 14.103 | 0.055 | 8.991 | -0.193 | 11.632 | 12.201 |
| allen_cahn | 100 | 16 | 0.500 | full | res_gru_rssm | 3 | 24.431 | 0.167 | 15.263 | 14.498 | 23.126 | 22.221 |
| allen_cahn | 100 | 16 | 0.500 | full | fno_mpc | 3 | -1.613 | 6.252 | -0.584 | -19.765 | -1.142 | -0.051 |
