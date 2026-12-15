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
      "proportional_modal_feedback_pct": 20.647216796875
    },
    "ood": {
      "zero_action_pct": 0.0,
      "best_constant_action_pct": 0.0,
      "proportional_modal_feedback_pct": 17.694786071777344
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
    "latent_rel_l2_mean": 1.166143774986267,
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
    "latent_rel_l2_mean": 1.7820358673731487,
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
    "latent_rel_l2_mean": 1.2774826486905415,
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
    "latent_rel_l2_mean": 1.1890751123428345,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 1.0,
    "physical_rel_l2_mean": 2302858336.575846,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 33.78634071350098,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 1.0,
    "physical_rel_l2_mean": 57169.8012415568,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 21.250410238901775,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "lewm_pde",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.4899682601292927,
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
    "latent_rel_l2_mean": 1.2150075038274128,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_jets",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.285484552383423,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.188932180404663,
    "max_hamiltonian_mean": 659.6554158528646
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.2232168912887573,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.1918419202168784,
    "max_hamiltonian_mean": 602.6282348632812
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.2565790017445884,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.139689286549886,
    "max_hamiltonian_mean": 743.9266967773438
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.5185649394989014,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.1920059521993003,
    "max_hamiltonian_mean": 887.9144897460938
  },
  {
    "env": "ns2d_jets",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.2525489727656047,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 4.491779168446858,
    "max_hamiltonian_mean": 5.791140238444011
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
    "energy_limit": 25.52825355529785,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.3249621391296387,
    "j_controlled": 33.70090866088867,
    "barrier_trigger_rate": 0.07470703125,
    "physical_energy_violation_rate": 0.1484375,
    "final_physical_violation_rate": 0.625,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 25.52825355529785,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.1224074363708496,
    "j_controlled": 33.63795852661133,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.14453125,
    "final_physical_violation_rate": 0.5625,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 25.52825355529785,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 6.399980545043945,
    "j_controlled": 63.5159797668457,
    "barrier_trigger_rate": 0.94189453125,
    "physical_energy_violation_rate": 1.0,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 25.52825355529785,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 1.026008129119873,
    "j_controlled": 67.26264953613281,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.98828125,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 21.716331481933594,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 0.02570098638534546,
    "j_controlled": 32.639686584472656,
    "barrier_trigger_rate": 0.03564453125,
    "physical_energy_violation_rate": 0.13671875,
    "final_physical_violation_rate": 0.375,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 21.716331481933594,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -0.13687419891357422,
    "j_controlled": 32.69100570678711,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.14453125,
    "final_physical_violation_rate": 0.5,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 21.716331481933594,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 8.132140159606934,
    "j_controlled": 62.3450927734375,
    "barrier_trigger_rate": 0.91748046875,
    "physical_energy_violation_rate": 1.0,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 21.716331481933594,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 3.9292731285095215,
    "j_controlled": 65.21577453613281,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.95703125,
    "final_physical_violation_rate": 1.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 22.10929298400879,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -3.502237319946289,
    "j_controlled": 33.684593200683594,
    "barrier_trigger_rate": 0.060546875,
    "physical_energy_violation_rate": 0.140625,
    "final_physical_violation_rate": 0.4375,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 22.10929298400879,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -4.519595623016357,
    "j_controlled": 34.063072204589844,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 0.15625,
    "final_physical_violation_rate": 0.5625,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 22.10929298400879,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": 6.795211315155029,
    "j_controlled": 63.30261993408203,
    "barrier_trigger_rate": 0.927734375,
    "physical_energy_violation_rate": 0.97265625,
    "final_physical_violation_rate": 0.9375,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_jets",
    "checkpoint": "ns2d_jets__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 22.10929298400879,
    "e_safe": 3.0974932670593263,
    "paired_gain_pct": -2.6367311477661133,
    "j_controlled": 69.70930480957031,
    "barrier_trigger_rate": 0.0,
    "physical_energy_violation_rate": 1.0,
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
    "p50_ms": 10.93607023358345,
    "p95_ms": 11.080391332507133,
    "paired_gain_pct": 11.48428726196289
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa",
    "budget": "standard",
    "p50_ms": 21.831762976944447,
    "p95_ms": 22.049975395202637,
    "paired_gain_pct": 5.584234714508057
  },
  {
    "env": "ns2d_jets",
    "method": "act_jepa",
    "budget": "heavy",
    "p50_ms": 41.83152690529823,
    "p95_ms": 42.48491721227765,
    "paired_gain_pct": 2.1890628337860107
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "budget": "fast",
    "p50_ms": 31.729523092508316,
    "p95_ms": 31.88308607786894,
    "paired_gain_pct": 7.37363338470459
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "budget": "standard",
    "p50_ms": 63.83640132844448,
    "p95_ms": 64.123600628227,
    "paired_gain_pct": 1.8116655349731445
  },
  {
    "env": "ns2d_jets",
    "method": "ph_wm_cayley",
    "budget": "heavy",
    "p50_ms": 122.38624878227711,
    "p95_ms": 123.15334910526872,
    "paired_gain_pct": -3.5488476753234863
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "budget": "fast",
    "p50_ms": 52.76213865727186,
    "p95_ms": 53.03196385502815,
    "paired_gain_pct": -48.33576202392578
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "budget": "standard",
    "p50_ms": 104.79447711259127,
    "p95_ms": 105.10444706305861,
    "paired_gain_pct": -177.6114501953125
  },
  {
    "env": "ns2d_jets",
    "method": "fno_mpc",
    "budget": "heavy",
    "p50_ms": 225.69642961025238,
    "p95_ms": 226.61155657842755,
    "paired_gain_pct": -441.754638671875
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "budget": "fast",
    "p50_ms": 53.49558126181364,
    "p95_ms": 53.985857125371695,
    "paired_gain_pct": -54.9183464050293
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "budget": "standard",
    "p50_ms": 107.66636207699776,
    "p95_ms": 108.45617111772299,
    "paired_gain_pct": -198.33358764648438
  },
  {
    "env": "ns2d_jets",
    "method": "fno_hist_mpc",
    "budget": "heavy",
    "p50_ms": 238.9795845374465,
    "p95_ms": 243.95046308636665,
    "paired_gain_pct": -452.680419921875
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
      "rel_or_lat_l2": 0.8870985507965088,
      "spec_log_err": null,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": -21.942626953125,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "ph_wm_cayley",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.051523208618164,
      "spec_log_err": 3.87577223777771,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 12.150323867797852,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "ph_dreamer_rk4",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.053115725517273,
      "spec_log_err": 3.8622419834136963,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 10.945053100585938,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "unconstrained_rssm",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.9565873742103577,
      "spec_log_err": 4.3175272941589355,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 3.9503509998321533,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "fno_mpc",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.9341228008270264,
      "spec_log_err": 5.441769599914551,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": -168.98068237304688,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "fno_hist_mpc",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.5214598178863525,
      "spec_log_err": 6.5072760581970215,
      "rollout_blowup_rate": 0.125,
      "ctrl_128_gain_pct": -166.66835021972656,
      "ctrl_128_failure_rate": 0.0
    }
  ]
}
```
