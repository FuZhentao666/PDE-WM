# Wave-9 ControlGym v2 (allen_cahn, H=20, sensor=full, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 20 | 16 | 0.5000 | full | fixed_const | 1 | 13.7532 | 0.0000 | 0.6345 | 4.8644 | 13.7532 | 13.7532 |
| allen_cahn | 20 | 16 | 0.5000 | full | train_fitted_const | 1 | 13.7532 | 0.0000 | 0.6345 | 4.8644 | 13.7532 | 13.7532 |
| allen_cahn | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hmatch | 1 | 16.5002 | 0.0000 | 0.7669 | 11.6059 | 15.8723 | 16.0971 |
| allen_cahn | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hfull | 1 | 16.3102 | 0.0000 | 0.7578 | 11.4374 | 15.6673 | 15.9117 |
| allen_cahn | 20 | 16 | 0.5000 | full | res_linear_exact | 1 | 16.4549 | 0.0000 | 0.7677 | 11.5355 | 15.7873 | 15.9726 |
| allen_cahn | 20 | 16 | 0.5000 | full | res_ph_cayley | 3 | 16.3360 | 0.0417 | 0.7618 | 11.0898 | 15.6913 | 15.8677 |
| allen_cahn | 20 | 16 | 0.5000 | full | res_ph_exp_nosat | 3 | 16.3347 | 0.0465 | 0.7617 | 11.0832 | 15.6935 | 15.8686 |
| allen_cahn | 20 | 16 | 0.5000 | full | res_free_exp_sat | 3 | 16.2845 | 0.0254 | 0.7592 | 10.9726 | 15.6545 | 15.8225 |
| allen_cahn | 20 | 16 | 0.5000 | full | res_free_lowrank | 3 | 16.2773 | 0.0274 | 0.7589 | 10.9438 | 15.6516 | 15.8188 |
| allen_cahn | 20 | 16 | 0.5000 | full | res_gru_rssm | 3 | 15.0477 | 1.5247 | 0.7041 | 9.9664 | 14.2622 | 14.5050 |
| allen_cahn | 20 | 16 | 0.5000 | full | fno_mpc | 3 | 10.3582 | 0.3744 | 0.4682 | 4.1085 | 7.9831 | 9.3186 |
