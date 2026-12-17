# Wave-9 ControlGym v2 (burgers, H=20, sensor=full, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers | 20 | 16 | 0.5000 | full | fixed_const | 1 | -86.2804 | 0.0000 | -1.2393 | -185.0764 | -86.2804 | -86.2804 |
| burgers | 20 | 16 | 0.5000 | full | train_fitted_const | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| burgers | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hmatch | 1 | 56.2857 | 0.0000 | 0.8363 | 40.8865 | 47.6470 | 52.6892 |
| burgers | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hfull | 1 | 56.2856 | 0.0000 | 0.8363 | 40.8865 | 47.6468 | 52.6891 |
| burgers | 20 | 16 | 0.5000 | full | res_linear_exact | 1 | 56.3592 | 0.0000 | 0.8374 | 40.8219 | 47.6491 | 52.8176 |
| burgers | 20 | 16 | 0.5000 | full | res_ph_cayley | 3 | 57.7510 | 0.0351 | 0.8590 | 41.6645 | 48.4628 | 54.7520 |
| burgers | 20 | 16 | 0.5000 | full | res_ph_exp_nosat | 3 | 57.7508 | 0.0345 | 0.8590 | 41.6646 | 48.4629 | 54.7529 |
| burgers | 20 | 16 | 0.5000 | full | res_free_exp_sat | 3 | 57.7182 | 0.0468 | 0.8585 | 41.6951 | 48.4254 | 54.7305 |
| burgers | 20 | 16 | 0.5000 | full | res_free_lowrank | 3 | 57.7186 | 0.0460 | 0.8585 | 41.6975 | 48.4244 | 54.7334 |
| burgers | 20 | 16 | 0.5000 | full | res_gru_rssm | 3 | 52.8006 | 0.4608 | 0.7847 | 38.6278 | 44.7230 | 49.2299 |
| burgers | 20 | 16 | 0.5000 | full | fno_mpc | 3 | 38.2792 | 0.4395 | 0.5758 | 22.5867 | 25.0989 | 38.3203 |
