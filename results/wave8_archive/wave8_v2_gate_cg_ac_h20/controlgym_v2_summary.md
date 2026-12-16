# ControlGym v2 Benchmark (allen_cahn, H=20, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 20 | 16 | 0.500 | full | fixed_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 16 | 0.500 | full | train_fitted_const | 1 | 13.753 | 0.000 | 0.635 | 4.864 | 13.753 | 13.753 |
| allen_cahn | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 16.500 | 0.000 | 0.767 | 11.606 | 15.872 | 16.097 |
| allen_cahn | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 16.310 | 0.000 | 0.758 | 11.437 | 15.667 | 15.912 |
| allen_cahn | 20 | 16 | 0.500 | full | res_ph_cayley | 1 | 16.463 | 0.000 | 0.768 | 11.549 | 15.794 | 15.982 |
| allen_cahn | 20 | 16 | 0.500 | full | res_ph_cayley_do | 1 | 16.478 | 0.000 | 0.769 | 11.564 | 15.796 | 15.997 |
| allen_cahn | 20 | 16 | 0.500 | full | res_free_lowrank | 1 | 16.455 | 0.000 | 0.768 | 11.536 | 15.787 | 15.972 |
| allen_cahn | 20 | 16 | 0.500 | full | res_ph_no_history | 1 | 14.108 | 0.000 | 0.651 | 6.107 | 13.513 | 13.650 |
| allen_cahn | 20 | 16 | 0.500 | full | res_gru_rssm | 1 | 13.322 | 0.000 | 0.623 | 7.392 | 12.738 | 12.663 |
| allen_cahn | 20 | 16 | 0.500 | full | fno_mpc | 1 | 10.790 | 0.000 | 0.490 | 4.177 | 7.651 | 9.992 |
