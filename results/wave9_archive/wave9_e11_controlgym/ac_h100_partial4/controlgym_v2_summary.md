# Wave-9 ControlGym v2 (allen_cahn, H=100, sensor=partial4, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | fixed_const | 1 | 8.5269 | 0.0000 | 5.2349 | -1.6055 | 8.5269 | 8.5269 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | train_fitted_const | 1 | 8.5269 | 0.0000 | 5.2349 | -1.6055 | 8.5269 | 8.5269 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | DMDc_KF_LQR_Hmatch | 1 | 18.9533 | 0.0000 | 11.9169 | 6.2599 | 17.4121 | 17.2431 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | DMDc_KF_LQR_Hfull | 1 | 18.0501 | 0.0000 | 11.2598 | 6.6438 | 17.4033 | 16.6865 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | res_linear_exact | 1 | 18.9774 | 0.0000 | 11.8909 | 6.7432 | 17.5926 | 17.6165 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | res_ph_cayley | 3 | 17.3943 | 0.0934 | 10.9870 | 3.8606 | 16.2253 | 15.9013 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | res_ph_exp_nosat | 3 | 17.3940 | 0.0916 | 10.9868 | 3.8579 | 16.2259 | 15.9007 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | res_free_exp_sat | 3 | 16.4395 | 0.1870 | 10.4482 | 1.9814 | 15.5552 | 14.8200 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | res_free_lowrank | 3 | 16.4453 | 0.1829 | 10.4517 | 1.9836 | 15.5590 | 14.8215 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | res_gru_rssm | 3 | 18.9023 | 0.2558 | 11.8435 | 6.6700 | 17.5237 | 17.4633 |
| allen_cahn | 100 | 16 | 0.5000 | partial4 | fno_mpc | 3 | -3.0612 | 4.0415 | -1.4867 | -18.0657 | -1.0446 | -1.6583 |
