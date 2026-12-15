# Matched-Protocol PDEBench Burgers1D Evaluation

Source: `data/pdebench_cache/1D_Burgers_Sols_Nu0.01_n32_dt0.05.pt` | trajs=32 | steps=40 | sensors=8 | noise_std=0.02

| method | seeds | openloop_rel_l2_mean | openloop_latent_rel_l2_mean | openloop_spec_err_mean | openloop_blowup_mean | sparse8_rel_l2_mean | sparse8_rel_l2_std | sparse8_prior_rel_l2_mean | sparse8_latent_rel_l2_mean | sparse8_spec_err_mean | sparse8_blowup_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ph_dreamer_rk4 | 3 | 1.1019 | 0.6279 | 2.9016 | 0.0000 | 0.5742 | 0.0454 | 0.5934 | 0.4837 | 2.1155 | 0.0000 |
| ph_wm_cayley | 3 | 1.1014 | 0.6280 | 2.9175 | 0.0000 | 0.5768 | 0.0402 | 0.5960 | 0.4881 | 2.1276 | 0.0000 |
| ph_wm_fixed_gain | 3 | 1.0974 | 0.6321 | 2.8893 | 0.0000 | 0.6885 | 0.0335 | 0.7086 | 0.7505 | 3.1247 | 0.0000 |
| ph_wm_no_history | 3 | 1.1021 | 0.6285 | 2.9141 | 0.0000 | 0.7531 | 0.0166 | 0.7575 | 0.5510 | 1.1959 | 0.0000 |
| unconstrained_rssm | 3 | 1.7191 | 1.2738 | 2.9782 | 0.0000 | 0.4700 | 0.0389 | 0.6512 | 0.4681 | 2.0670 | 0.0000 |
