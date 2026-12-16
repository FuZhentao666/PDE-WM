# ControlGym v2 Benchmark (allen_cahn_sym, H=20, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn_sym | 20 | 16 | 0.500 | full | fixed_const | 1 | -5.620 | 0.000 | -0.230 | -29.328 | -5.620 | -5.620 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | train_fitted_const | 1 | -0.990 | 0.000 | -0.037 | -8.834 | -0.990 | -0.990 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 13.568 | 0.000 | 0.628 | 7.669 | 12.267 | 13.250 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 11.711 | 0.000 | 0.545 | 6.377 | 10.956 | 11.407 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_ph_cayley | 3 | 16.721 | 0.032 | 0.782 | 13.954 | 15.031 | 16.349 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_ph_cayley_do | 3 | 16.666 | 0.005 | 0.779 | 13.975 | 15.019 | 16.301 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_free_lowrank | 3 | 16.717 | 0.022 | 0.782 | 13.876 | 15.034 | 16.350 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_ph_no_history | 3 | 14.384 | 0.019 | 0.675 | 8.972 | 10.761 | 9.723 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | res_gru_rssm | 3 | 12.590 | 2.007 | 0.591 | 7.980 | 11.402 | 12.179 |
| allen_cahn_sym | 20 | 16 | 0.500 | full | fno_mpc | 3 | 5.523 | 2.674 | 0.247 | -3.708 | 2.492 | 4.317 |
