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
    "physical_rel_l2_mean": 4.130360047022502,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 4.271093686421712,
    "max_hamiltonian_mean": 13.610957145690918
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 4.02963129679362,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 4.376492023468018,
    "max_hamiltonian_mean": 13.786660194396973
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 3.7169531981150308,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 4.011221408843994,
    "max_hamiltonian_mean": 10.091369152069092
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 4.115849653879802,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 4.377847830454509,
    "max_hamiltonian_mean": 13.169690450032553
  },
  {
    "env": "burgers1d",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.1973149379094443,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 1.3134886026382446,
    "max_hamiltonian_mean": 0.9675191640853882
  },
  {
    "env": "ks1d",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.3369523684183757,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.2586188316345215,
    "max_hamiltonian_mean": 38.63129425048828
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.326172947883606,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.451333204905192,
    "max_hamiltonian_mean": 37.02794647216797
  },
  {
    "env": "ks1d",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.310724933942159,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.171444892883301,
    "max_hamiltonian_mean": 38.35072580973307
  },
  {
    "env": "ks1d",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.3220686515172322,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.398594220479329,
    "max_hamiltonian_mean": 37.22114817301432
  },
  {
    "env": "ks1d",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 0.8345892826716105,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 3.3956483205159507,
    "max_hamiltonian_mean": 4.083098967870076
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
    "energy_limit": 1.3943732976913452,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 55.295448303222656,
    "j_controlled": 1.6612297296524048,
    "barrier_trigger_rate": 0.004296875,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 1.3943732976913452,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 55.26266098022461,
    "j_controlled": 1.6632866859436035,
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
    "energy_limit": 1.3943732976913452,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 44.80173873901367,
    "j_controlled": 6.603978633880615,
    "barrier_trigger_rate": 0.343359375,
    "physical_energy_violation_rate": 0.19062499701976776,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 1.3943732976913452,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 45.00952911376953,
    "j_controlled": 6.570283889770508,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.18437500298023224,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 1.696609616279602,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 55.54420471191406,
    "j_controlled": 1.6527459621429443,
    "barrier_trigger_rate": 0.0015625,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 1.696609616279602,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 55.5260009765625,
    "j_controlled": 1.6537275314331055,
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
    "energy_limit": 1.696609616279602,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 45.22084426879883,
    "j_controlled": 6.588030815124512,
    "barrier_trigger_rate": 0.337109375,
    "physical_energy_violation_rate": 0.1875,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 1.696609616279602,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 45.124961853027344,
    "j_controlled": 6.6065263748168945,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.1875,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 1.8440123796463013,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 55.35190963745117,
    "j_controlled": 1.653872013092041,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.0,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 1.8440123796463013,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 55.307674407958984,
    "j_controlled": 1.656555414199829,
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
    "energy_limit": 1.8440123796463013,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 45.215415954589844,
    "j_controlled": 6.553985595703125,
    "barrier_trigger_rate": 0.309765625,
    "physical_energy_violation_rate": 0.18437500298023224,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 1.8440123796463013,
    "e_safe": 0.5545169115066528,
    "paired_gain_pct": 45.44187927246094,
    "j_controlled": 6.52365255355835,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.18437500298023224,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 1.0673110485076904,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 90.63626098632812,
    "j_controlled": 0.8710286617279053,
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
    "energy_limit": 1.0673110485076904,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 90.61907958984375,
    "j_controlled": 0.8722670674324036,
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
    "energy_limit": 1.0673110485076904,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 84.72993469238281,
    "j_controlled": 2.87106990814209,
    "barrier_trigger_rate": 0.0109375,
    "physical_energy_violation_rate": 0.02500000037252903,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 1.0673110485076904,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 84.55757141113281,
    "j_controlled": 2.896284341812134,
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
    "energy_limit": 1.152387261390686,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 85.62232208251953,
    "j_controlled": 1.3271948099136353,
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
    "energy_limit": 1.152387261390686,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 85.62232208251953,
    "j_controlled": 1.3271948099136353,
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
    "energy_limit": 1.152387261390686,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 81.85911560058594,
    "j_controlled": 3.39799427986145,
    "barrier_trigger_rate": 0.007421875,
    "physical_energy_violation_rate": 0.02500000037252903,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 1.152387261390686,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 81.75003814697266,
    "j_controlled": 3.4151697158813477,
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
    "energy_limit": 1.180991768836975,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 87.41011810302734,
    "j_controlled": 1.1624104976654053,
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
    "energy_limit": 1.180991768836975,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 87.42827606201172,
    "j_controlled": 1.1600890159606934,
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
    "energy_limit": 1.180991768836975,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 82.96577453613281,
    "j_controlled": 3.1915059089660645,
    "barrier_trigger_rate": 0.01171875,
    "physical_energy_violation_rate": 0.02500000037252903,
    "final_physical_violation_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 1.180991768836975,
    "e_safe": 0.6921856522560119,
    "paired_gain_pct": 82.7806625366211,
    "j_controlled": 3.2179298400878906,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.02500000037252903,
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
    "p50_ms": 40.52815027534962,
    "p95_ms": 47.01440064236521,
    "paired_gain_pct": 78.21208190917969
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "standard",
    "p50_ms": 94.65613029897213,
    "p95_ms": 99.59754403680563,
    "paired_gain_pct": 90.17451477050781
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "heavy",
    "p50_ms": 173.92160929739475,
    "p95_ms": 182.62705886736512,
    "paired_gain_pct": 91.67000579833984
  }
]
```

## 6. Corrected 64x64 -> 128x128 NS2D Super-Resolution Transfer
```json
{}
```
