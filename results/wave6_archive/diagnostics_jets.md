# Wave-4 Post-Training Diagnostic Suite

## 1. Analytic Feedback-Proof Baselines
```json
{
  "ns2d_jets": {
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
      "proportional_modal_feedback_pct": 19.247943878173828
    },
    "ood": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 21.661190032958984
    }
  }
}
```

## 2. Unified Physical-Space Long Rollout
```json
[
  {
    "env": "ns2d_jets",
    "method": "act_jepa",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa_endpoints_only",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa_no_bands",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa_no_idm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 1.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 1.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "lewm_pde",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "pdejepa_act",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": 104.8036600748698
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": 116.9427973429362
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": 102.27735137939453
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": 114.83816019694011
  },
  {
    "env": "ns2d_jets",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": 4.172206163406372
  }
]
```

## 3. Frozen-Vector-Field Cayley vs RK4 Stiffness Scaling
Total configs evaluated: 48

## 4. Same-Checkpoint Barrier Toggle (1.0x vs 1.8x High-Energy)
```json
[
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 4.913277626037598,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.4215798377990723,
    "j_controlled": 33.80240249633789,
    "barrier_trigger_rate": 0.0458984375,
    "physical_energy_violation_rate": 0.19921875,
    "final_physical_violation_rate": 0.75,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 4.913277626037598,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.9004287719726562,
    "j_controlled": 33.972328186035156,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.19921875,
    "final_physical_violation_rate": 0.6875,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 4.913277626037598,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -2.402284860610962,
    "j_controlled": 68.6876449584961,
    "barrier_trigger_rate": 0.3564453125,
    "physical_energy_violation_rate": 1.0,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 4.913277626037598,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.7650537490844727,
    "j_controlled": 69.60282135009766,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 1.0,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 4.653568744659424,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -5.1184587478637695,
    "j_controlled": 34.35365295410156,
    "barrier_trigger_rate": 0.056640625,
    "physical_energy_violation_rate": 0.1875,
    "final_physical_violation_rate": 0.6875,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 4.653568744659424,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -5.938857555389404,
    "j_controlled": 34.658905029296875,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.1875,
    "final_physical_violation_rate": 0.6875,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 4.653568744659424,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 1.7107107639312744,
    "j_controlled": 65.99661254882812,
    "barrier_trigger_rate": 0.3193359375,
    "physical_energy_violation_rate": 1.0,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 4.653568744659424,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 0.7733635902404785,
    "j_controlled": 66.6233901977539,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 1.0,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 4.728359699249268,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.1885108947753906,
    "j_controlled": 33.64930725097656,
    "barrier_trigger_rate": 0.06591796875,
    "physical_energy_violation_rate": 0.17578125,
    "final_physical_violation_rate": 0.6875,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 4.728359699249268,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.005781650543213,
    "j_controlled": 33.58251190185547,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.171875,
    "final_physical_violation_rate": 0.6875,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 4.728359699249268,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -1.760100245475769,
    "j_controlled": 68.31510925292969,
    "barrier_trigger_rate": 0.3232421875,
    "physical_energy_violation_rate": 0.99609375,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 4.728359699249268,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -2.2272143363952637,
    "j_controlled": 68.63298797607422,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.99609375,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  }
]
```

## 5. Synchronized Batch=1 Latency vs Gain Pareto
```json
[
  {
    "env": "ns2d_jets",
    "method": "act_jepa",
    "budget": "fast",
    "p50_ms": 14.1576137393713,
    "p95_ms": 14.228637423366308,
    "paired_gain_pct": 13.791969299316406
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa",
    "budget": "standard",
    "p50_ms": 28.26376911252737,
    "p95_ms": 28.371432702988386,
    "paired_gain_pct": 10.943365097045898
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa",
    "budget": "heavy",
    "p50_ms": 54.3045811355114,
    "p95_ms": 54.57945428788662,
    "paired_gain_pct": 8.780996322631836
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "budget": "fast",
    "p50_ms": 40.06527177989483,
    "p95_ms": 40.256273187696934,
    "paired_gain_pct": 7.501898765563965
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "budget": "standard",
    "p50_ms": 81.06200117617846,
    "p95_ms": 81.23869495466352,
    "paired_gain_pct": 3.574936866760254
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "budget": "heavy",
    "p50_ms": 156.4709609374404,
    "p95_ms": 157.80317159369588,
    "paired_gain_pct": -3.59242582321167
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "budget": "fast",
    "p50_ms": 64.18687663972378,
    "p95_ms": 70.94312077388167,
    "paired_gain_pct": -29.23309898376465
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "budget": "standard",
    "p50_ms": 128.0995225533843,
    "p95_ms": 129.63659623637795,
    "paired_gain_pct": -71.57096099853516
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "budget": "heavy",
    "p50_ms": 269.92558035999537,
    "p95_ms": 271.07988437637687,
    "paired_gain_pct": -125.03941345214844
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "budget": "fast",
    "p50_ms": 66.60269293934107,
    "p95_ms": 66.96142461150885,
    "paired_gain_pct": -42.41279602050781
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "budget": "standard",
    "p50_ms": 132.81740061938763,
    "p95_ms": 133.84778052568436,
    "paired_gain_pct": -184.78257751464844
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "budget": "heavy",
    "p50_ms": 282.9860635101795,
    "p95_ms": 287.7343167550862,
    "paired_gain_pct": -377.31414794921875
  }
]
```

## 6. Corrected 64x64 -> 128x128 NS2D Super-Resolution Transfer
```json
{
  "env": "ns2d_jets",
  "ref_solver_128_blowup_rate": 0.0,
  "results": [
    {
      "method": "act_jepa",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.8721693158149719,
      "spec_log_err": null,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 1.2275683879852295,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "ph_wm_cayley",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.0632071495056152,
      "spec_log_err": 3.882263660430908,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 13.791149139404297,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "ph_dreamer_rk4",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.0251835584640503,
      "spec_log_err": 3.905965566635132,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 13.332385063171387,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "unconstrained_rssm",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.9816537499427795,
      "spec_log_err": 4.2351813316345215,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 7.79896354675293,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "fno_mpc",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.9258984327316284,
      "spec_log_err": 3.1584384441375732,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": -78.0646743774414,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "fno_hist_mpc",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.9074119329452515,
      "spec_log_err": 4.721978664398193,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": -180.41802978515625,
      "ctrl_128_failure_rate": 0.0
    }
  ]
}
```
