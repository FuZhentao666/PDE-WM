# Wave-9 ControlGym v2 (allen_cahn_sym, H=20, sensor=full, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | fixed_const | 1 | -5.6200 | 0.0000 | -0.2297 | -29.3277 | -5.6200 | -5.6200 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | train_fitted_const | 1 | -0.9904 | 0.0000 | -0.0365 | -8.8341 | -0.9904 | -0.9904 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hmatch | 1 | 13.5680 | 0.0000 | 0.6284 | 7.6686 | 12.2673 | 13.2500 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hfull | 1 | 11.7110 | 0.0000 | 0.5446 | 6.3768 | 10.9556 | 11.4073 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | res_linear_exact | 1 | 16.6682 | 0.0000 | 0.7795 | 13.9932 | 15.0166 | 16.3015 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | res_ph_cayley | 3 | 16.7212 | 0.0318 | 0.7817 | 13.9542 | 15.0313 | 16.3492 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | res_ph_exp_nosat | 3 | 16.7035 | 0.0134 | 0.7809 | 13.7540 | 15.0205 | 16.3286 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | res_free_exp_sat | 3 | 16.7312 | 0.0211 | 0.7823 | 13.9292 | 15.0510 | 16.3714 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | res_free_lowrank | 3 | 16.7171 | 0.0217 | 0.7816 | 13.8756 | 15.0338 | 16.3499 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | res_gru_rssm | 3 | 12.5896 | 2.0074 | 0.5914 | 7.9803 | 11.4022 | 12.1790 |
| allen_cahn_sym | 20 | 16 | 0.5000 | full | fno_mpc | 3 | 5.5235 | 2.6740 | 0.2473 | -3.7076 | 2.4925 | 4.3169 |
