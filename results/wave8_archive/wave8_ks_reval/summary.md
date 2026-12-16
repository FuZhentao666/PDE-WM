# Wave-8 Check 8a-1: ks1d_burnin DecodeCost + PureGrad (g20, lr=0.15) 3-Seed Re-evaluation

| method | seeds | ID_mean | ID_std | ID_w10 | D50_mean | Blackout_mean | OOD_mean | OOD_w10 | ZSG_phys_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ph_wm_cayley__DecodePureGrad | 3 | 75.48 | 1.00 | 67.99 | 71.91 | 74.02 | 61.98 | -4.64 | 77.52 |
| ph_wm_cayley_do__DecodePureGrad | 3 | 75.42 | 0.23 | 67.26 | 72.30 | 72.15 | 57.91 | -25.69 | 77.32 |
| ph_wm_free_lowrank__DecodePureGrad | 3 | 75.36 | 0.72 | 67.18 | 71.72 | 73.89 | 60.23 | -10.50 | 77.43 |
| unconstrained_rssm__DecodePureGrad | 3 | 67.45 | 5.40 | 52.10 | 60.65 | 64.30 | 5.92 | -224.71 | 69.04 |
| DMDc_KF_LQR_H6_d13_drift0 | 1 | 69.91 | 0.00 | 61.96 | 67.16 | 61.87 | 47.34 | -107.63 | 74.85 |
| DMDc_KF_LQR_d13_drift0 | 1 | 70.14 | 0.00 | 62.15 | 67.11 | 61.87 | 48.96 | -103.36 | 75.32 |
