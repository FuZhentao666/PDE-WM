# ControlGym v2 Benchmark (burgers, H=20, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers | 20 | 16 | 0.500 | full | fixed_const | 1 | -86.280 | 0.000 | -1.239 | -185.076 | -86.280 | -86.280 |
| burgers | 20 | 16 | 0.500 | full | train_fitted_const | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| burgers | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 56.286 | 0.000 | 0.836 | 40.887 | 47.647 | 52.689 |
| burgers | 20 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 56.286 | 0.000 | 0.836 | 40.887 | 47.646 | 52.689 |
| burgers | 20 | 16 | 0.500 | full | res_ph_cayley | 3 | 57.751 | 0.035 | 0.859 | 41.664 | 48.463 | 54.752 |
| burgers | 20 | 16 | 0.500 | full | res_ph_cayley_do | 3 | 56.761 | 0.051 | 0.845 | 40.702 | 48.573 | 52.628 |
| burgers | 20 | 16 | 0.500 | full | res_free_lowrank | 3 | 57.719 | 0.046 | 0.858 | 41.698 | 48.424 | 54.733 |
| burgers | 20 | 16 | 0.500 | full | res_ph_no_history | 3 | 47.649 | 0.018 | 0.710 | 35.663 | 37.816 | 43.422 |
| burgers | 20 | 16 | 0.500 | full | res_gru_rssm | 3 | 52.801 | 0.461 | 0.785 | 38.628 | 44.723 | 49.230 |
| burgers | 20 | 16 | 0.500 | full | fno_mpc | 3 | 38.279 | 0.440 | 0.576 | 22.587 | 25.099 | 38.320 |
