# Wave-7 P4 Regret, D5 Curve & Switch Transfer (ns2d_jets_switch)

## 64-Candidate Deployed Stabilize Summary

| checkpoint | method | regret_pct | spearman | top5_recall | h6_cos | h6_nopen_cos |
| --- | --- | --- | --- | --- | --- | --- |
| ns2d_jets_switch__fno_mpc__seed42 | fno_mpc | 40.291% | -0.375 | 0.008 | -0.632 | -0.646 |
| ns2d_jets_switch__fno_mpc__seed43 | fno_mpc | 43.443% | -0.300 | 0.013 | -0.550 | -0.580 |
| ns2d_jets_switch__fno_mpc__seed44 | fno_mpc | 42.361% | -0.396 | 0.008 | -0.585 | -0.611 |
| ns2d_jets_switch__ph_wm_cayley__seed42 | ph_wm_cayley | 14.638% | 0.480 | 0.213 | 0.420 | 0.419 |
| ns2d_jets_switch__ph_wm_cayley__seed43 | ph_wm_cayley | 15.362% | 0.494 | 0.208 | 0.422 | 0.420 |
| ns2d_jets_switch__ph_wm_cayley__seed44 | ph_wm_cayley | 13.373% | 0.511 | 0.229 | 0.445 | 0.444 |
| ns2d_jets_switch__ph_wm_cayley_do__seed42 | ph_wm_cayley_do | 16.078% | 0.483 | 0.200 | 0.424 | 0.423 |
| ns2d_jets_switch__ph_wm_cayley_do__seed43 | ph_wm_cayley_do | 14.191% | 0.525 | 0.225 | 0.443 | 0.441 |
| ns2d_jets_switch__ph_wm_cayley_do__seed44 | ph_wm_cayley_do | 14.526% | 0.486 | 0.212 | 0.369 | 0.367 |
| ns2d_jets_switch__ph_wm_free_lowrank__seed42 | ph_wm_free_lowrank | 17.154% | 0.495 | 0.221 | 0.417 | 0.416 |
| ns2d_jets_switch__ph_wm_free_lowrank__seed43 | ph_wm_free_lowrank | 15.954% | 0.484 | 0.204 | 0.382 | 0.380 |
| ns2d_jets_switch__ph_wm_free_lowrank__seed44 | ph_wm_free_lowrank | 13.735% | 0.509 | 0.242 | 0.413 | 0.412 |
| ns2d_jets_switch__ph_wm_no_history__seed42 | ph_wm_no_history | 25.005% | 0.240 | 0.054 | 0.244 | 0.242 |
| ns2d_jets_switch__ph_wm_no_history__seed43 | ph_wm_no_history | 17.996% | 0.286 | 0.112 | 0.260 | 0.258 |
| ns2d_jets_switch__ph_wm_no_history__seed44 | ph_wm_no_history | 20.398% | 0.338 | 0.133 | 0.344 | 0.343 |
| ns2d_jets_switch__unconstrained_rssm__seed42 | unconstrained_rssm | 13.312% | 0.376 | 0.233 | -0.015 | -0.013 |
| ns2d_jets_switch__unconstrained_rssm__seed43 | unconstrained_rssm | 14.954% | 0.358 | 0.158 | -0.038 | -0.035 |
| ns2d_jets_switch__unconstrained_rssm__seed44 | unconstrained_rssm | 17.093% | 0.276 | 0.188 | -0.040 | -0.038 |

## Wave-6 -> Wave-7 Zero-Shot Switch Transfer

| checkpoint | method | jump_id_gain | jump_w10 | drift_gain | blackout_gain |
| --- | --- | --- | --- | --- | --- |
| ns2d_jets__act_jepa__seed42 | act_jepa | 12.15% | -6.35% | 10.82% | -38.99% |
| ns2d_jets__act_jepa__seed43 | act_jepa | 6.94% | -12.71% | 8.80% | -25.15% |
| ns2d_jets__act_jepa__seed44 | act_jepa | -2.11% | -32.52% | 1.30% | -23.65% |
| ns2d_jets__act_jepa_endpoints_only__seed42 | act_jepa_endpoints_only | -7.33% | -48.87% | -7.78% | -44.57% |
| ns2d_jets__act_jepa_endpoints_only__seed43 | act_jepa_endpoints_only | 3.36% | -24.02% | 7.87% | -26.34% |
| ns2d_jets__act_jepa_endpoints_only__seed44 | act_jepa_endpoints_only | -6.19% | -39.48% | -8.17% | -45.49% |
| ns2d_jets__act_jepa_no_bands__seed42 | act_jepa_no_bands | -7.17% | -59.62% | -5.61% | -33.26% |
| ns2d_jets__act_jepa_no_bands__seed43 | act_jepa_no_bands | 1.40% | -23.62% | 1.06% | -27.51% |
| ns2d_jets__act_jepa_no_bands__seed44 | act_jepa_no_bands | -22.28% | -66.03% | -21.28% | -45.94% |
| ns2d_jets__act_jepa_no_idm__seed42 | act_jepa_no_idm | -30.47% | -109.76% | -24.64% | -39.75% |
| ns2d_jets__act_jepa_no_idm__seed43 | act_jepa_no_idm | -28.80% | -97.91% | -20.76% | -47.09% |
| ns2d_jets__act_jepa_no_idm__seed44 | act_jepa_no_idm | -38.40% | -154.19% | -53.29% | -30.66% |
| ns2d_jets__fno_hist_mpc__seed42 | fno_hist_mpc | -221.31% | -347.50% | -219.58% | -30.96% |
| ns2d_jets__fno_hist_mpc__seed43 | fno_hist_mpc | -92.82% | -186.85% | -82.51% | -24.00% |
| ns2d_jets__fno_hist_mpc__seed44 | fno_hist_mpc | -56.87% | -130.87% | -47.62% | -23.69% |
| ns2d_jets__fno_mpc__seed42 | fno_mpc | -69.06% | -142.80% | -66.61% | -28.54% |
| ns2d_jets__fno_mpc__seed43 | fno_mpc | -83.52% | -149.04% | -76.60% | -23.85% |
| ns2d_jets__fno_mpc__seed44 | fno_mpc | -70.29% | -145.32% | -66.81% | -23.56% |
| ns2d_jets__lewm_pde__seed42 | lewm_pde | -88.89% | -208.20% | -71.93% | -44.11% |
| ns2d_jets__lewm_pde__seed43 | lewm_pde | -110.55% | -221.40% | -101.14% | -48.31% |
| ns2d_jets__lewm_pde__seed44 | lewm_pde | -155.49% | -249.13% | -148.72% | -75.04% |
| ns2d_jets__pdejepa_act__seed42 | pdejepa_act | -167.44% | -310.72% | -147.81% | -47.06% |
| ns2d_jets__pdejepa_act__seed43 | pdejepa_act | -119.32% | -228.73% | -115.75% | -48.64% |
| ns2d_jets__pdejepa_act__seed44 | pdejepa_act | -212.65% | -320.84% | -201.24% | -34.26% |
| ns2d_jets__ph_dreamer_rk4__seed42 | ph_dreamer_rk4 | 5.70% | -17.12% | 4.30% | 7.12% |
| ns2d_jets__ph_dreamer_rk4__seed43 | ph_dreamer_rk4 | 6.14% | -19.73% | 5.64% | 6.49% |
| ns2d_jets__ph_dreamer_rk4__seed44 | ph_dreamer_rk4 | 4.86% | -21.81% | 5.91% | 4.13% |
| ns2d_jets__ph_wm_cayley__seed42 | ph_wm_cayley | 6.74% | -16.03% | 4.98% | 7.41% |
| ns2d_jets__ph_wm_cayley__seed43 | ph_wm_cayley | 6.65% | -20.14% | 6.23% | 6.79% |
| ns2d_jets__ph_wm_cayley__seed44 | ph_wm_cayley | 4.05% | -25.94% | 4.69% | 4.07% |
| ns2d_jets__ph_wm_fixed_gain__seed42 | ph_wm_fixed_gain | 5.47% | -17.35% | 5.26% | 6.57% |
| ns2d_jets__ph_wm_fixed_gain__seed43 | ph_wm_fixed_gain | 6.84% | -17.77% | 6.12% | 6.00% |
| ns2d_jets__ph_wm_fixed_gain__seed44 | ph_wm_fixed_gain | 5.70% | -21.70% | 5.33% | 5.49% |
| ns2d_jets__ph_wm_no_history__seed42 | ph_wm_no_history | -31.34% | -93.56% | -34.62% | -16.87% |
| ns2d_jets__ph_wm_no_history__seed43 | ph_wm_no_history | -33.11% | -101.27% | -28.75% | -17.74% |
| ns2d_jets__ph_wm_no_history__seed44 | ph_wm_no_history | -30.05% | -80.10% | -29.08% | -15.24% |
| ns2d_jets__unconstrained_rssm__seed42 | unconstrained_rssm | 7.91% | -10.10% | 3.94% | 4.66% |
| ns2d_jets__unconstrained_rssm__seed43 | unconstrained_rssm | 4.62% | -15.54% | 4.13% | 4.06% |
| ns2d_jets__unconstrained_rssm__seed44 | unconstrained_rssm | 4.73% | -15.60% | 4.04% | 1.95% |
