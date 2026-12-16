# ControlGym v2 Benchmark (allen_cahn, H=20, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 20 | 16 | 0.500 | full | fixed_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 16 | 0.500 | full | train_fitted_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 16.500 | 0.000 | 0.767 | 11.606 | 15.872 | 16.097 |
| allen_cahn | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 16.310 | 0.000 | 0.758 | 11.437 | 15.667 | 15.912 |
| allen_cahn | 20 | 16 | 0.500 | full | res_ph_cayley | 3 | 16.336 | 0.042 | 0.762 | 11.090 | 15.691 | 15.868 |
| allen_cahn | 20 | 16 | 0.500 | full | res_ph_cayley_do | 3 | 16.407 | 0.107 | 0.765 | 11.430 | 15.733 | 15.913 |
| allen_cahn | 20 | 16 | 0.500 | full | res_free_lowrank | 3 | 16.277 | 0.027 | 0.759 | 10.944 | 15.652 | 15.819 |
| allen_cahn | 20 | 16 | 0.500 | full | res_ph_no_history | 3 | 13.902 | 0.103 | 0.640 | 5.733 | 13.288 | 13.424 |
| allen_cahn | 20 | 16 | 0.500 | full | res_gru_rssm | 3 | 15.048 | 1.525 | 0.704 | 9.966 | 14.262 | 14.505 |
| allen_cahn | 20 | 16 | 0.500 | full | fno_mpc | 3 | 10.358 | 0.374 | 0.468 | 4.108 | 7.983 | 9.319 |
