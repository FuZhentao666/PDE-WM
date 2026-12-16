# ControlGym v2 Benchmark (allen_cahn_sym, H=20, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn_sym | 20 | 16 | 0.500 | full | fixed_const | 1 | -5.620 | 0.000 | -0.230 | -29.328 | -5.620 | -5.620 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | train_fitted_const | 1 | -0.990 | 0.000 | -0.037 | -8.834 | -0.990 | -0.990 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 13.568 | 0.000 | 0.628 | 7.669 | 12.267 | 13.250 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 11.711 | 0.000 | 0.545 | 6.377 | 10.956 | 11.407 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_ph_cayley | 1 | 16.667 | 0.000 | 0.779 | 13.989 | 15.018 | 16.301 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_ph_cayley_do | 1 | 16.666 | 0.000 | 0.779 | 13.983 | 15.016 | 16.303 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_free_lowrank | 1 | 16.668 | 0.000 | 0.779 | 13.993 | 15.017 | 16.302 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_ph_no_history | 1 | 14.382 | 0.000 | 0.675 | 9.162 | 10.750 | 9.727 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_gru_rssm | 1 | 10.347 | 0.000 | 0.485 | 5.703 | 9.655 | 9.881 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | fno_mpc | 1 | 2.812 | 0.000 | 0.129 | -5.700 | 0.729 | 2.803 |
