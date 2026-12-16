# ControlGym v2 Benchmark (kuramoto_sivashinsky, H=20, noise_std=0.05, sensor=full)

| env | horizon | noise_std | sensor_mode | method | seeds | id_gain_mean_pct | id_gain_std_pct | id_delta_j_abs | id_worst10_pct | drop50_gain_mean_pct | blackout_gain_mean_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kuramoto_sivashinsky | 20 | 0.050 | full | fixed_const | 1 | -409.275 | 0.000 | -119.818 | -488.503 | -409.275 | -409.275 |
| kuramoto_sivashinsky | 20 | 0.050 | full | train_fitted_const | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| kuramoto_sivashinsky | 20 | 0.050 | full | DMDc_KF_LQR | 1 | -0.485 | 0.000 | -0.133 | -13.495 | 0.441 | 0.905 |
| kuramoto_sivashinsky | 20 | 0.050 | full | ph_wm_cayley | 2 | -72.938 | 35.279 | -21.157 | -127.613 | -62.738 | -73.673 |
| kuramoto_sivashinsky | 20 | 0.050 | full | ph_wm_cayley_do | 2 | -78.927 | 12.253 | -22.935 | -138.513 | -81.040 | -84.454 |
| kuramoto_sivashinsky | 20 | 0.050 | full | ph_wm_free_lowrank | 2 | -69.182 | 38.764 | -20.038 | -120.916 | -60.675 | -70.877 |
| kuramoto_sivashinsky | 20 | 0.050 | full | ph_wm_no_history | 2 | -146.142 | 6.361 | -42.611 | -213.934 | -140.045 | -165.332 |
| kuramoto_sivashinsky | 20 | 0.050 | full | unconstrained_rssm | 2 | -9.934 | 0.409 | -2.863 | -29.564 | -5.385 | -6.224 |
| kuramoto_sivashinsky | 20 | 0.050 | full | fno_mpc | 2 | -28.062 | 2.477 | -8.130 | -55.676 | -28.361 | -26.862 |
