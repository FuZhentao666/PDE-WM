# ControlGym v2 Benchmark (allen_cahn_sym, H=100, Hp=16, noise_std=0.5, sensor=full)

| env | horizon | plan_horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn_sym | 100 | 16 | 0.500 | full | fixed_const | 1 | -4.455 | 0.000 | -2.623 | -21.940 | -4.455 | -4.455 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | train_fitted_const | 1 | 0.151 | 0.000 | 0.134 | -4.206 | 0.151 | 0.151 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hmatch | 1 | 25.736 | 0.000 | 16.068 | 16.132 | 24.554 | 23.037 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | DMDc_KF_LQR_Hfull | 1 | 26.068 | 0.000 | 16.203 | 17.862 | 25.042 | 23.097 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_ph_cayley | 3 | 24.272 | 0.083 | 15.153 | 12.773 | 23.354 | 22.203 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_ph_cayley_do | 3 | 24.513 | 0.025 | 15.299 | 13.073 | 23.613 | 22.328 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_free_lowrank | 3 | 23.679 | 0.042 | 14.805 | 12.816 | 22.649 | 21.500 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_ph_no_history | 3 | 15.488 | 0.218 | 9.758 | 1.576 | 13.247 | 12.205 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | res_gru_rssm | 3 | 23.640 | 1.367 | 14.775 | 12.125 | 22.605 | 21.629 |
| allen_cahn_sym | 100 | 16 | 0.500 | full | fno_mpc | 3 | 4.838 | 0.568 | 3.109 | -7.782 | 4.631 | 5.093 |
