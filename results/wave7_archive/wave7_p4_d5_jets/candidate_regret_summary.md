# Wave-7 P4 Regret, D5 Curve & Switch Transfer (ns2d_jets_switch)

## Exclusive-GPU End-to-End Batch=1 D5 Curve

| method | cem_samples | grad_steps | iters | p50_ms | p95_ms | gain_pct |
| --- | --- | --- | --- | --- | --- | --- |
| fno_mpc | 48 | 4 | 200 | 112.181 | 112.911 | -255.25% |
| ph_wm_cayley | 16 | 0 | 200 | 14.360 | 14.543 | 4.94% |
| ph_wm_cayley | 16 | 4 | 200 | 81.791 | 82.263 | 7.84% |
| ph_wm_cayley | 48 | 4 | 200 | 82.984 | 83.440 | 7.50% |
| ph_wm_cayley | 96 | 4 | 200 | 82.895 | 83.337 | 7.94% |
| ph_wm_cayley_do | 16 | 0 | 200 | 14.824 | 14.944 | 4.90% |
| ph_wm_cayley_do | 16 | 4 | 200 | 85.044 | 85.528 | 8.49% |
| ph_wm_cayley_do | 48 | 4 | 200 | 86.106 | 86.629 | 8.48% |
| ph_wm_cayley_do | 96 | 4 | 200 | 86.244 | 86.981 | 8.82% |
| DMDc_KF_LQR_d48 | 0 | 0 | 200 | 21.741 | 23.045 | ref |
