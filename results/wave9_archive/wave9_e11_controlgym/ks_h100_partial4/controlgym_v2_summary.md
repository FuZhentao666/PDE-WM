# Wave-9 ControlGym v2 (kuramoto_sivashinsky, H=100, sensor=partial4, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | fixed_const | 1 | -2899.0615 | 0.0000 | -4844.3433 | -3142.3494 | -2899.0615 | -2899.0615 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | train_fitted_const | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | DMDc_KF_LQR_Hmatch | 1 | -1.8234 | 0.0000 | -2.9547 | -14.0261 | -1.9123 | -2.2539 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | DMDc_KF_LQR_Hfull | 1 | -2.5999 | 0.0000 | -4.1920 | -15.7813 | -1.6798 | -2.7112 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | res_linear_exact | 1 | -2.7332 | 0.0000 | -4.5071 | -15.1541 | -3.1391 | -3.5976 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | res_ph_cayley | 3 | -2.6733 | 1.1101 | -4.3708 | -12.9227 | -3.0452 | -2.0271 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | res_ph_exp_nosat | 3 | -2.7018 | 0.8548 | -4.4179 | -12.9411 | -3.1234 | -1.8971 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | res_free_exp_sat | 3 | -2.2709 | 0.2354 | -3.7238 | -10.9415 | -2.6885 | -1.0869 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | res_free_lowrank | 3 | -2.2854 | 0.2549 | -3.7608 | -11.3848 | -2.5469 | -1.1142 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | res_gru_rssm | 3 | -2.5305 | 0.9645 | -4.0585 | -14.5046 | -2.3237 | -2.2962 |
| kuramoto_sivashinsky | 100 | 16 | 0.5000 | partial4 | fno_mpc | 3 | -112.2126 | 10.4781 | -187.1657 | -143.4150 | -87.5812 | -99.8447 |
