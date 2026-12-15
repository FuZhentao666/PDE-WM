# Matched-Protocol PDEBench Burgers1D Evaluation

Source: `data/pdebench_cache/1D_Burgers_Sols_Nu0.01_n32_dt0.05.pt` | trajs=32 | steps=40 | sensors=8 | noise_std=0.02

| method | seeds | openloop_rel_l2_mean | openloop_latent_rel_l2_mean | openloop_spec_err_mean | openloop_blowup_mean | sparse8_rel_l2_mean | sparse8_rel_l2_std | sparse8_prior_rel_l2_mean | sparse8_latent_rel_l2_mean | sparse8_spec_err_mean | sparse8_blowup_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| act_jepa | 3 | N/A | 0.8891 | N/A | 0.0000 | N/A | N/A | N/A | 0.2433 | N/A | 0.0000 |
| act_jepa_endpoints_only | 3 | N/A | 0.8805 | N/A | 0.0000 | N/A | N/A | N/A | 0.2387 | N/A | 0.0000 |
| fno_mpc | 3 | 1.1387 | N/A | 4.5957 | 0.0104 | 0.2491 | 0.0001 | 0.2536 | N/A | 3.2811 | 0.0000 |
| lewm_pde | 3 | N/A | 1.3311 | N/A | 0.0000 | N/A | N/A | N/A | 0.3598 | N/A | 0.0000 |
| pdejepa_act | 3 | N/A | 1.6233 | N/A | 0.0000 | N/A | N/A | N/A | 0.4997 | N/A | 0.0000 |
| ph_dreamer_rk4 | 3 | 1.0927 | 0.7879 | 3.3083 | 0.0000 | 0.9987 | 0.0472 | 1.0169 | 0.7685 | 1.2658 | 0.0000 |
| ph_wm_cayley | 3 | 1.1008 | 0.8317 | 3.0877 | 0.0000 | 1.0028 | 0.0340 | 1.0216 | 0.7893 | 1.2749 | 0.0000 |
| ph_wm_fixed_gain | 3 | 1.0654 | 0.7484 | 2.9294 | 0.0000 | 0.7484 | 0.0633 | 0.7641 | 0.5442 | 1.4690 | 0.0000 |
| ph_wm_no_history | 3 | 1.0769 | 0.8197 | 2.8072 | 0.0000 | 0.7267 | 0.0061 | 0.7316 | 0.6123 | 1.1733 | 0.0000 |
| unconstrained_rssm | 3 | 2.0764 | 1.4876 | 2.8615 | 0.0000 | 0.7191 | 0.0891 | 0.8882 | 0.5363 | 1.8145 | 0.0000 |
