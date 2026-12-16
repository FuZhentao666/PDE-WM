# Wave-7 P4 Regret, D5 Curve & Switch Transfer (ks1d_burnin)

## Exclusive-GPU End-to-End Batch=1 D5 Curve

| method | cem_samples | grad_steps | iters | p50_ms | p95_ms | gain_pct |
| --- | --- | --- | --- | --- | --- | --- |
| ph_wm_cayley | 16 | 0 | 200 | 14.452 | 14.613 | 22.84% |
| ph_wm_cayley | 16 | 4 | 200 | 84.478 | 85.186 | 44.72% |
| ph_wm_cayley | 48 | 4 | 200 | 85.285 | 85.915 | 59.45% |
| ph_wm_cayley | 96 | 4 | 200 | 85.376 | 86.138 | 63.71% |
| ph_wm_cayley_do | 16 | 0 | 200 | 15.051 | 15.219 | 23.02% |
| ph_wm_cayley_do | 16 | 4 | 200 | 87.137 | 88.047 | 44.69% |
| ph_wm_cayley_do | 48 | 4 | 200 | 88.083 | 88.714 | 58.93% |
| ph_wm_cayley_do | 96 | 4 | 200 | 88.051 | 88.790 | 63.07% |
| DMDc_KF_LQR_d13 | 0 | 0 | 200 | 0.051 | 0.055 | ref |
