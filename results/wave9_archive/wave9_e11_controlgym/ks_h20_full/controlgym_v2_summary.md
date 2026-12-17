# Wave-9 ControlGym v2 (kuramoto_sivashinsky, H=20, sensor=full, noise=0.5)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | fixed_const | 1 | -409.2754 | 0.0000 | -119.8181 | -488.5028 | -409.2754 | -409.2754 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | train_fitted_const | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hmatch | 1 | 0.1793 | 0.0000 | 0.0682 | -11.5182 | 0.9341 | 1.5749 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | DMDc_KF_LQR_Hfull | 1 | 0.2154 | 0.0000 | 0.0803 | -11.4461 | 0.9625 | 1.6146 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | res_linear_exact | 1 | 0.3486 | 0.0000 | 0.1282 | -4.8286 | 0.1086 | 0.5984 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | res_ph_cayley | 3 | -3.7897 | 0.5029 | -1.1282 | -12.6350 | -2.3503 | -2.9421 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | res_ph_exp_nosat | 3 | -3.8337 | 0.5205 | -1.1411 | -12.7148 | -2.3742 | -2.9305 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | res_free_exp_sat | 3 | -5.1290 | 1.4061 | -1.4594 | -22.0533 | -3.3976 | -2.5566 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | res_free_lowrank | 3 | -5.0216 | 1.4263 | -1.4254 | -21.8929 | -3.3074 | -2.6475 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | res_gru_rssm | 3 | -4.3186 | 1.2412 | -1.2182 | -19.9958 | -2.8989 | -3.1849 |
| kuramoto_sivashinsky | 20 | 16 | 0.5000 | full | fno_mpc | 3 | -91.2892 | 30.6774 | -26.7394 | -141.0287 | -82.1041 | -103.6586 |
