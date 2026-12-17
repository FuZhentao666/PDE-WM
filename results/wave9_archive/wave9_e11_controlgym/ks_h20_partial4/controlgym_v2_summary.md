# Wave-9 ControlGym v2 (kuramoto_sivashinsky, H=20, sensor=partial4, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | fixed_const | 1 | -409.2754 | 0.0000 | -119.8181 | -488.5028 | -409.2754 | -409.2754 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | train_fitted_const | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | DMDc_KF_LQR_Hmatch | 1 | -0.2022 | 0.0000 | -0.0403 | -5.2323 | 0.0179 | 0.1744 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | DMDc_KF_LQR_Hfull | 1 | -0.1759 | 0.0000 | -0.0313 | -5.3297 | 0.0571 | 0.1935 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | res_linear_exact | 1 | -0.8306 | 0.0000 | -0.2414 | -4.1103 | -0.6820 | -0.5085 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | res_ph_cayley | 3 | -1.2817 | 0.2872 | -0.3744 | -6.6827 | -1.1434 | -0.9561 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | res_ph_exp_nosat | 3 | -1.2805 | 0.2722 | -0.3739 | -6.6828 | -1.1461 | -0.9458 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | res_free_exp_sat | 3 | -2.7780 | 0.5729 | -0.8117 | -9.5203 | -2.2755 | -1.7416 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | res_free_lowrank | 3 | -2.6992 | 0.4469 | -0.7877 | -9.4372 | -2.3134 | -1.7639 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | res_gru_rssm | 3 | -3.4878 | 0.7615 | -0.9962 | -12.1350 | -3.1540 | -2.6624 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | partial4 | fno_mpc | 3 | -103.6095 | 18.2803 | -30.0840 | -187.3272 | -75.7855 | -95.5404 |
