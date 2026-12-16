# ControlGym v2 Benchmark (kuramoto_sivashinsky, H=20, noise_std=0.5, sensor=full)

| env | horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kuramoto_sivashinsky | 20 | 0.500 | full | fixed_const | 1 | -409.275 | 0.000 | -119.818 | -488.503 | -409.275 | -409.275 |
| kuramoto_sivashinsky | 20 | 0.500 | full | train_fitted_const | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| kuramoto_sivashinsky | 20 | 0.500 | full | DMDc_KF_LQR | 1 | 0.221 | 0.000 | 0.083 | -11.939 | 0.878 | 1.657 |
| kuramoto_sivashinsky | 20 | 0.500 | full | ph_wm_cayley | 2 | -66.362 | 28.612 | -19.240 | -116.983 | -60.709 | -68.120 |
| kuramoto_sivashinsky | 20 | 0.500 | full | ph_wm_cayley_do | 2 | -80.779 | 8.911 | -23.498 | -144.784 | -80.175 | -82.865 |
| kuramoto_sivashinsky | 20 | 0.500 | full | ph_wm_free_lowrank | 2 | -66.201 | 32.202 | -19.168 | -123.831 | -60.833 | -67.170 |
| kuramoto_sivashinsky | 20 | 0.500 | full | ph_wm_no_history | 2 | -143.410 | 7.976 | -41.744 | -211.603 | -148.602 | -165.502 |
| kuramoto_sivashinsky | 20 | 0.500 | full | unconstrained_rssm | 2 | -10.445 | 0.644 | -2.983 | -30.665 | -6.093 | -7.210 |
| kuramoto_sivashinsky | 20 | 0.500 | full | fno_mpc | 2 | -26.725 | 1.101 | -7.731 | -51.578 | -27.984 | -27.110 |
