# Matched-Protocol PDEBench Burgers1D Evaluation

Source: `data/pdebench_cache/1D_Burgers_Sols_Nu0.01_n32_dt0.05.pt` | trajs=32 | steps=40 | sensors=8 | noise_std=0.02

| method | seeds | openloop_rel_l2_mean | openloop_latent_rel_l2_mean | openloop_spec_err_mean | openloop_blowup_mean | sparse8_rel_l2_mean | sparse8_rel_l2_std | sparse8_prior_rel_l2_mean | sparse8_latent_rel_l2_mean | sparse8_spec_err_mean | sparse8_blowup_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ph_dreamer_rk4 | 3 | 0.9977 | 0.4282 | 2.9404 | 0.0000 | 0.7848 | 0.0724 | 0.7871 | 0.6422 | 3.8745 | 0.0000 |
| ph_wm_cayley | 3 | 0.9934 | 0.4765 | 2.6401 | 0.0000 | 0.8225 | 0.1093 | 0.8230 | 0.7353 | 3.7168 | 0.0000 |
| ph_wm_fixed_gain | 3 | 1.0019 | 0.1970 | 3.4217 | 0.0000 | 0.7866 | 0.0842 | 0.7957 | 0.2465 | 3.4172 | 0.0000 |
| ph_wm_no_history | 3 | 1.0832 | 0.7904 | 2.8137 | 0.0000 | 0.7688 | 0.0088 | 0.7728 | 0.6646 | 1.1557 | 0.0000 |
| unconstrained_rssm | 3 | 2.2119 | 1.3957 | 3.2454 | 0.0000 | 0.8703 | 0.1600 | 1.1322 | 0.5220 | 2.5589 | 0.0000 |
