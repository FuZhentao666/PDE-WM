# ControlGym v2 Benchmark (kuramoto_sivashinsky, H=20, noise_std=0.5, sensor=partial4)

| env | horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | fixed_const | 1 | -409.275 | 0.000 | -119.818 | -488.503 | -409.275 | -409.275 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | train_fitted_const | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | DMDc_KF_LQR | 1 | -0.019 | 0.000 | 0.012 | -4.652 | 0.141 | 0.316 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | ph_wm_cayley | 2 | -52.156 | 3.577 | -15.249 | -80.659 | -53.868 | -51.864 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | ph_wm_cayley_do | 2 | -72.259 | 25.482 | -20.986 | -115.999 | -78.722 | -67.155 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | ph_wm_free_lowrank | 2 | -63.282 | 19.894 | -18.476 | -98.418 | -64.004 | -61.546 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | ph_wm_no_history | 2 | -159.788 | 40.449 | -46.760 | -227.657 | -166.076 | -179.823 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | unconstrained_rssm | 2 | -7.507 | 3.458 | -2.148 | -21.346 | -6.683 | -5.646 |
| kuramoto_sivashinsky | 20 | 0.500 | partial4 | fno_mpc | 2 | -46.920 | 2.311 | -13.719 | -91.479 | -34.912 | -33.109 |
