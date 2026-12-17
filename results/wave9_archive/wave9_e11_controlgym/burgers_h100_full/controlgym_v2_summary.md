# Wave-9 ControlGym v2 (burgers, H=100, sensor=full, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers | 100 | 16 | 0.5000 | full | fixed_const | 1 | -1234.6187 | 0.0000 | -51.9965 | -1891.6971 | -1234.6187 | -1234.6187 |
| burgers | 100 | 16 | 0.5000 | full | train_fitted_const | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| burgers | 100 | 16 | 0.5000 | full | DMDc_KF_LQR_Hmatch | 1 | 80.1761 | 0.0000 | 3.4956 | 74.1306 | 75.6949 | 79.3985 |
| burgers | 100 | 16 | 0.5000 | full | DMDc_KF_LQR_Hfull | 1 | 80.1681 | 0.0000 | 3.4953 | 74.1202 | 75.6883 | 79.3917 |
| burgers | 100 | 16 | 0.5000 | full | res_linear_exact | 1 | 80.1906 | 0.0000 | 3.4963 | 73.8006 | 75.7117 | 79.4326 |
| burgers | 100 | 16 | 0.5000 | full | res_ph_cayley | 3 | 81.1964 | 0.0280 | 3.5395 | 75.2774 | 76.6211 | 80.5853 |
| burgers | 100 | 16 | 0.5000 | full | res_ph_exp_nosat | 3 | 81.1983 | 0.0309 | 3.5396 | 75.2780 | 76.6205 | 80.5863 |
| burgers | 100 | 16 | 0.5000 | full | res_free_exp_sat | 3 | 81.1134 | 0.0475 | 3.5359 | 75.0325 | 76.5241 | 80.4818 |
| burgers | 100 | 16 | 0.5000 | full | res_free_lowrank | 3 | 81.1134 | 0.0469 | 3.5359 | 75.0288 | 76.5267 | 80.4801 |
| burgers | 100 | 16 | 0.5000 | full | res_gru_rssm | 3 | 79.4609 | 0.5448 | 3.4656 | 72.8779 | 74.5166 | 78.3968 |
| burgers | 100 | 16 | 0.5000 | full | fno_mpc | 3 | 41.0591 | 1.1946 | 1.8311 | 26.2357 | 28.4399 | 52.9136 |
