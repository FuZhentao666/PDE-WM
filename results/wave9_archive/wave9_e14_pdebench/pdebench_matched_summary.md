# Matched-Protocol PDEBench Burgers1D Evaluation

Source: `data/pdebench_cache/1D_Burgers_Sols_Nu0.01_n32_dt0.05.pt` (file_sha256=`815bb8f1c51f52ed4d4766dca60296a509a9926a78c7d9c18f0d033a5ebf302e`, tensor_sha256=`bede2400d353d9f0...`) | POD fit: `data/generated_v4/burgers1d_dataset.pt` | trajs=32 | steps=40 | sensors=8 | noise_std=0.02

| method | seeds | openloop_rel_l2_mean | openloop_latent_rel_l2_mean | openloop_spec_err_mean | openloop_blowup_mean | sparse8_prior_rel_l2_mean | sparse8_post_rel_l2_mean | sparse8_post_rel_l2_std | sparse8_assim_gain_pct | sparse8_latent_rel_l2_mean | sparse8_spec_err_mean | sparse8_blowup_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| POD_DMDc_KF | 1 | 1.4571 | N/A | 3.7679 | 0.0000 | 1.5625 | 1.5496 | 0.0000 | 0.8207 | N/A | 4.4215 | 0.0000 |
| frame_interp | 1 | 1.4065 | N/A | 1.4822 | 0.0000 | 0.2804 | 0.2541 | 0.0000 | 9.3828 | N/A | 3.1532 | 0.0000 |
| persistence | 1 | 1.4065 | N/A | 1.4822 | 0.0000 | 0.2570 | 0.2541 | 0.0000 | 1.1566 | N/A | 3.1532 | 0.0000 |
| res_free_lowrank | 3 | 1578.9720 | 1579.0416 | 10.8517 | 0.3333 | 9541.8780 | 9794.0776 | 5563.2017 | -2.6431 | 9794.5311 | 15.7674 | 0.6562 |
| res_gru_rssm | 3 | 1.4537 | 1.4536 | 5.4982 | 0.0000 | 2.5104 | 2.5291 | 0.0574 | -0.7445 | 2.5295 | 6.4407 | 0.0000 |
| res_linear_exact | 1 | 1.5144 | 1.5144 | 5.0017 | 0.0000 | 2.0616 | 2.0595 | 0.0000 | 0.1033 | 2.0599 | 5.9435 | 0.0000 |
| res_ph_cayley | 3 | 1.7028 | 1.7028 | 6.1578 | 0.0000 | 2.4140 | 2.4992 | 0.2108 | -3.5321 | 2.4997 | 7.0791 | 0.0000 |
| zero_field | 1 | 1.0000 | N/A | 1.1770 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | N/A | 1.1770 | 0.0000 |
