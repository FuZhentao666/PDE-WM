# Matched-Protocol PDEBench Burgers1D Evaluation

Source: `data/pdebench_cache/1D_Burgers_Sols_Nu0.01_n32_dt0.05.pt` (file_sha256=`815bb8f1c51f52ed4d4766dca60296a509a9926a78c7d9c18f0d033a5ebf302e`, tensor_sha256=`bede2400d353d9f0...`) | POD fit: `data/generated_v4/burgers1d_dataset.pt` | trajs=32 | steps=40 | sensors=8 | noise_std=0.02

| method | seeds | openloop_rel_l2_mean | openloop_latent_rel_l2_mean | openloop_spec_err_mean | openloop_blowup_mean | sparse8_prior_rel_l2_mean | sparse8_post_rel_l2_mean | sparse8_post_rel_l2_std | sparse8_assim_gain_pct | sparse8_latent_rel_l2_mean | sparse8_spec_err_mean | sparse8_blowup_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| POD_DMDc_KF | 1 | 1.4571 | N/A | 3.7679 | 0.0000 | 1.5625 | 1.5496 | 0.0000 | 0.8207 | N/A | 4.4215 | 0.0000 |
| act_jepa | 3 | N/A | 0.8891 | N/A | 0.0000 | N/A | N/A | N/A | N/A | 0.2433 | N/A | 0.0000 |
| act_jepa_endpoints_only | 3 | N/A | 0.8805 | N/A | 0.0000 | N/A | N/A | N/A | N/A | 0.2387 | N/A | 0.0000 |
| fno_mpc | 3 | 1.1387 | N/A | 4.5957 | 0.0104 | 0.2536 | 0.2491 | 0.0001 | 1.7760 | N/A | 3.2811 | 0.0000 |
| frame_interp | 1 | 1.4065 | N/A | 1.4822 | 0.0000 | 0.2804 | 0.2541 | 0.0000 | 9.3828 | N/A | 3.1532 | 0.0000 |
| lewm_pde | 3 | N/A | 1.3311 | N/A | 0.0000 | N/A | N/A | N/A | N/A | 0.3598 | N/A | 0.0000 |
| pdejepa_act | 3 | N/A | 1.6233 | N/A | 0.0000 | N/A | N/A | N/A | N/A | 0.4997 | N/A | 0.0000 |
| persistence | 1 | 1.4065 | N/A | 1.4822 | 0.0000 | 0.2570 | 0.2541 | 0.0000 | 1.1566 | N/A | 3.1532 | 0.0000 |
| ph_dreamer_rk4@wave4_main | 3 | 1.0927 | 0.7879 | 3.3083 | 0.0000 | 1.0169 | 0.9987 | 0.0472 | 1.7896 | 0.7685 | 1.2658 | 0.0000 |
| ph_dreamer_rk4@wave6_route_b_1d | 3 | 1.1019 | 0.6279 | 2.9016 | 0.0000 | 0.5934 | 0.5742 | 0.0454 | 3.2421 | 0.4837 | 2.1155 | 0.0000 |
| ph_wm_cayley@wave4_main | 3 | 1.1008 | 0.8317 | 3.0877 | 0.0000 | 1.0216 | 1.0028 | 0.0340 | 1.8463 | 0.7893 | 1.2749 | 0.0000 |
| ph_wm_cayley@wave6_route_b_1d | 3 | 1.1014 | 0.6280 | 2.9175 | 0.0000 | 0.5960 | 0.5768 | 0.0402 | 3.2165 | 0.4881 | 2.1276 | 0.0000 |
| ph_wm_cayley_do | 2 | 1.0868 | 0.6407 | 2.5905 | 0.0000 | 0.5588 | 0.5374 | 0.0300 | 3.8395 | 0.4714 | 1.9446 | 0.0000 |
| ph_wm_fixed_gain@wave4_main | 3 | 1.0654 | 0.7484 | 2.9294 | 0.0000 | 0.7641 | 0.7484 | 0.0633 | 2.0536 | 0.5442 | 1.4690 | 0.0000 |
| ph_wm_fixed_gain@wave6_route_b_1d | 3 | 1.0974 | 0.6321 | 2.8893 | 0.0000 | 0.7086 | 0.6885 | 0.0335 | 2.8388 | 0.7505 | 3.1247 | 0.0000 |
| ph_wm_free_lowrank | 2 | 1.0748 | 0.6562 | 2.6277 | 0.0000 | 0.5071 | 0.4878 | 0.0711 | 3.7976 | 0.5548 | 1.9467 | 0.0000 |
| ph_wm_no_history@wave4_main | 3 | 1.0769 | 0.8197 | 2.8072 | 0.0000 | 0.7316 | 0.7267 | 0.0061 | 0.6718 | 0.6123 | 1.1733 | 0.0000 |
| ph_wm_no_history@wave6_route_b_1d | 3 | 1.1021 | 0.6285 | 2.9141 | 0.0000 | 0.7575 | 0.7531 | 0.0166 | 0.5874 | 0.5510 | 1.1959 | 0.0000 |
| unconstrained_rssm@wave4_main | 3 | 2.0764 | 1.4876 | 2.8615 | 0.0000 | 0.8882 | 0.7191 | 0.0891 | 19.0405 | 0.5363 | 1.8145 | 0.0000 |
| unconstrained_rssm@wave6_route_b_1d | 3 | 1.7191 | 1.2738 | 2.9782 | 0.0000 | 0.6512 | 0.4700 | 0.0389 | 27.8227 | 0.4681 | 2.0670 | 0.0000 |
| zero_field | 1 | 1.0000 | N/A | 1.1770 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | N/A | 1.1770 | 0.0000 |
