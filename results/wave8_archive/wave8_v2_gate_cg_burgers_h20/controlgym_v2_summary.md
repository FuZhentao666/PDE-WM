# ControlGym v2 Benchmark (burgers, H=20, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers | 20 | 16 | 0.500 | full | fixed_const | 1 | -86.280 | 0.000 | -1.239 | -185.076 | -86.280 | -86.280 |
| burgers | 20 | 16 | 0.500 | full | train_fitted_const | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| burgers | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 56.286 | 0.000 | 0.836 | 40.886 | 47.647 | 52.689 |
| burgers | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 56.286 | 0.000 | 0.836 | 40.886 | 47.647 | 52.689 |
| burgers | 20 | 16 | 0.500 | full | res_ph_cayley | 1 | 56.358 | 0.000 | 0.837 | 40.822 | 47.649 | 52.811 |
| burgers | 20 | 16 | 0.500 | full | res_ph_cayley_do | 1 | 44.242 | 0.000 | 0.661 | 25.133 | 46.995 | 39.049 |
| burgers | 20 | 16 | 0.500 | full | res_free_lowrank | 1 | 56.359 | 0.000 | 0.837 | 40.822 | 47.649 | 52.813 |
| burgers | 20 | 16 | 0.500 | full | res_ph_no_history | 1 | 47.602 | 0.000 | 0.709 | 35.832 | 37.771 | 43.402 |
| burgers | 20 | 16 | 0.500 | full | res_gru_rssm | 1 | 52.273 | 0.000 | 0.777 | 38.240 | 44.541 | 48.736 |
| burgers | 20 | 16 | 0.500 | full | fno_mpc | 1 | 38.781 | 0.000 | 0.584 | 22.677 | 24.513 | 38.668 |
