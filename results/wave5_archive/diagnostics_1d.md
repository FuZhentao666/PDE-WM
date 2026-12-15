# Wave-4 Post-Training Diagnostic Suite

## 1. Analytic Feedback-Proof Baselines
```json
{
  "burgers1d": {
    "num_eval_trajs": 64,
    "best_const_action_val": [
      0.0,
      0.0,
      0.0,
      0.0
    ],
    "id": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 35.177371978759766
    },
    "ood": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 36.559967041015625
    }
  },
  "ks1d": {
    "num_eval_trajs": 64,
    "best_const_action_val": [
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0
    ],
    "id": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 82.31196594238281
    },
    "ood": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 82.7920913696289
    }
  },
  "ns2d_phase": {
    "num_eval_trajs": 64,
    "best_const_action_val": [
      0.0,
      0.0,
      0.0,
      0.0
    ],
    "id": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 28.52792739868164
    },
    "ood": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 29.11908721923828
    }
  }
}
```

## 2. Unified Physical-Space Long Rollout
```json
[
  {
    "env": "burgers1d",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.024123787879944,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 1.7961183389027913,
    "max_hamiltonian_mean": 21.493938128153484
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.8542651732762654,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 1.4810543060302734,
    "max_hamiltonian_mean": 17.347577412923176
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.6973883708318074,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.470731019973755,
    "max_hamiltonian_mean": 126.95915857950847
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.521554470062256,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 3.1708404223124185,
    "max_hamiltonian_mean": 12.392386436462402
  },
  {
    "env": "burgers1d",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 5.293358325958252,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.7480227947235107,
    "max_hamiltonian_mean": 1.1359831889470418
  },
  {
    "env": "ks1d",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.9294834931691487,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 6.463028430938721,
    "max_hamiltonian_mean": 917.6217854817709
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.7812186082204182,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 6.25182580947876,
    "max_hamiltonian_mean": 824.5891927083334
  },
  {
    "env": "ks1d",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.749400536219279,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 6.424804210662842,
    "max_hamiltonian_mean": 1236.715596516927
  },
  {
    "env": "ks1d",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.2017003297805786,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.301019191741943,
    "max_hamiltonian_mean": 59.51459248860677
  },
  {
    "env": "ks1d",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 0.8502716422080994,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 3.773928085962931,
    "max_hamiltonian_mean": 4.494125684102376
  }
]
```

## 3. Frozen-Vector-Field Cayley vs RK4 Stiffness Scaling
Total configs evaluated: 48

## 4. Same-Checkpoint Barrier Toggle (1.0x vs 1.8x High-Energy)
```json
[
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 8.44919204711914,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 52.25227355957031,
    "j_controlled": 1.751300573348999,
    "barrier_trigger_rate": 0.005078125,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 8.44919204711914,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 52.24950408935547,
    "j_controlled": 1.7516196966171265,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 8.44919204711914,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 44.354820251464844,
    "j_controlled": 6.63114595413208,
    "barrier_trigger_rate": 0.2984375,
    "physical_energy_violation_rate": 0.18125000596046448,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 8.44919204711914,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 43.93994903564453,
    "j_controlled": 6.6993842124938965,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.19375000894069672,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 28.3729305267334,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": -34.74496078491211,
    "j_controlled": 3.9604363441467285,
    "barrier_trigger_rate": 0.001953125,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 28.3729305267334,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": -33.84578323364258,
    "j_controlled": 3.909613847732544,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 28.3729305267334,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 25.362964630126953,
    "j_controlled": 7.905819892883301,
    "barrier_trigger_rate": 0.329296875,
    "physical_energy_violation_rate": 0.19687500596046448,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 28.3729305267334,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 26.968460083007812,
    "j_controlled": 7.6334123611450195,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.18437500298023224,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 13.668148040771484,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 53.9692497253418,
    "j_controlled": 1.7127485275268555,
    "barrier_trigger_rate": 0.001953125,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 13.668148040771484,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 54.12221145629883,
    "j_controlled": 1.7039220333099365,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 13.668148040771484,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 44.86482238769531,
    "j_controlled": 6.602543354034424,
    "barrier_trigger_rate": 0.301171875,
    "physical_energy_violation_rate": 0.1875,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 13.668148040771484,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 43.56441879272461,
    "j_controlled": 6.847067356109619,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.20937500894069672,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 59.86407108306885,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 91.90989685058594,
    "j_controlled": 0.7622107267379761,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 59.86407108306885,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 92.0192642211914,
    "j_controlled": 0.7513058185577393,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 59.86407108306885,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 83.35079956054688,
    "j_controlled": 3.1617655754089355,
    "barrier_trigger_rate": 0.0015625,
    "physical_energy_violation_rate": 0.03125,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 59.86407108306885,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 85.04963684082031,
    "j_controlled": 2.838021755218506,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.02500000037252903,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 61.3128438949585,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 91.38433074951172,
    "j_controlled": 0.8012421131134033,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 61.3128438949585,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 91.45193481445312,
    "j_controlled": 0.7937315702438354,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 61.3128438949585,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 83.7249984741211,
    "j_controlled": 3.087038516998291,
    "barrier_trigger_rate": 0.0015625,
    "physical_energy_violation_rate": 0.02500000037252903,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 61.3128438949585,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 84.59089660644531,
    "j_controlled": 2.9039647579193115,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.02500000037252903,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 50.870025444030766,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 90.16703796386719,
    "j_controlled": 0.9200453758239746,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 50.870025444030766,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 90.35765075683594,
    "j_controlled": 0.8997640609741211,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 50.870025444030766,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 82.24077606201172,
    "j_controlled": 3.403437614440918,
    "barrier_trigger_rate": 0.003125,
    "physical_energy_violation_rate": 0.02812500111758709,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 50.870025444030766,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 84.02609252929688,
    "j_controlled": 3.011590003967285,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.02187499962747097,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  }
]
```

## 5. Synchronized Batch=1 Latency vs Gain Pareto
```json
[
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "fast",
    "p50_ms": 37.56113909184933,
    "p95_ms": 37.80035832896829,
    "paired_gain_pct": 77.47892761230469
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "standard",
    "p50_ms": 75.85828751325607,
    "p95_ms": 76.06283463537693,
    "paired_gain_pct": 91.68441772460938
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "heavy",
    "p50_ms": 145.8202674984932,
    "p95_ms": 146.90260076895356,
    "paired_gain_pct": 92.91044616699219
  }
]
```

## 6. Corrected 64x64 -> 128x128 NS2D Super-Resolution Transfer
```json
{}
```
