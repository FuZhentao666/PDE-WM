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
    "method": "act_jepa",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 3.3307062784830728,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "burgers1d",
    "method": "act_jepa_endpoints_only",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 5.897188186645508,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "burgers1d",
    "method": "fno_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 0.43291213115056354,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.790884176890055,
    "max_hamiltonian_mean": null
  },
  {
    "env": "burgers1d",
    "method": "lewm_pde",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.0402491092681885,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "burgers1d",
    "method": "pdejepa_act",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 4.217422167460124,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "burgers1d",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 6.138509591420491,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 3.8771088123321533,
    "max_hamiltonian_mean": 30.32791264851888
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 6.263919830322266,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 3.833561658859253,
    "max_hamiltonian_mean": 29.284244537353516
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 3.0494109789530435,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.752116560935974,
    "max_hamiltonian_mean": 15.726449648539225
  },
  {
    "env": "burgers1d",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 2.4491309324900308,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.9147932529449463,
    "max_hamiltonian_mean": 6.275961637496948
  },
  {
    "env": "burgers1d",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 5.024801731109619,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.1885255177815757,
    "max_hamiltonian_mean": 1.1321979761123657
  },
  {
    "env": "ks1d",
    "method": "act_jepa",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.2231552998224895,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ks1d",
    "method": "act_jepa_endpoints_only",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.2951901356379192,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ks1d",
    "method": "fno_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.08333333333333333,
    "physical_rel_l2_mean": 233.1987581451734,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 4.623984098434448,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ks1d",
    "method": "lewm_pde",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 0.9077025254567465,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ks1d",
    "method": "pdejepa_act",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 0.8095061182975769,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ks1d",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.5120208263397217,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.27021853129069,
    "max_hamiltonian_mean": 97.82600402832031
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.5295326709747314,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.124262650807698,
    "max_hamiltonian_mean": 99.50887298583984
  },
  {
    "env": "ks1d",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.5563398599624634,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.133200168609619,
    "max_hamiltonian_mean": 60.31885274251302
  },
  {
    "env": "ks1d",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.120554526646932,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.1362888018290205,
    "max_hamiltonian_mean": 51.80182902018229
  },
  {
    "env": "ks1d",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 0.7017447153727213,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 3.7714247703552246,
    "max_hamiltonian_mean": 7.637849489847819
  },
  {
    "env": "ns2d_phase",
    "method": "act_jepa",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.1551705201466878,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_phase",
    "method": "act_jepa_endpoints_only",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.3138782978057861,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_phase",
    "method": "fno_mpc",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 1.0,
    "physical_rel_l2_mean": 262522251.34635416,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 37.60360463460287,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_phase",
    "method": "lewm_pde",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 1.0965100328127544,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_phase",
    "method": "pdejepa_act",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": null,
    "latent_rel_l2_mean": 0.81205948193868,
    "spectral_log_err_mean": null,
    "max_hamiltonian_mean": null
  },
  {
    "env": "ns2d_phase",
    "method": "ph_dreamer_rk4",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.7727696895599365,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.534020026524862,
    "max_hamiltonian_mean": 112.58351643880208
  },
  {
    "env": "ns2d_phase",
    "method": "ph_wm_cayley",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.7178053458531697,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.7149125734965005,
    "max_hamiltonian_mean": 95.93765767415364
  },
  {
    "env": "ns2d_phase",
    "method": "ph_wm_fixed_gain",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.7985140482584636,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.4997477531433105,
    "max_hamiltonian_mean": 124.74305725097656
  },
  {
    "env": "ns2d_phase",
    "method": "ph_wm_no_history",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.772252122561137,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 2.8962392012278237,
    "max_hamiltonian_mean": 136.47011057535806
  },
  {
    "env": "ns2d_phase",
    "method": "unconstrained_rssm",
    "steps": 500,
    "seeds": 3,
    "blowup_rate_mean": 0.0,
    "physical_rel_l2_mean": 1.153322458267212,
    "latent_rel_l2_mean": null,
    "spectral_log_err_mean": 5.42184321085612,
    "max_hamiltonian_mean": 2.472452402114868
  }
]
```

## 3. Frozen-Vector-Field Cayley vs RK4 Stiffness Scaling
Total configs evaluated: 96

## 4. Same-Checkpoint Barrier Toggle (1.0x vs 1.8x High-Energy)
```json
[
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 6.173895597457886,
    "paired_gain_pct": 53.56531524658203,
    "j_controlled": 1.7468936443328857,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 6.173895597457886,
    "paired_gain_pct": 53.56531524658203,
    "j_controlled": 1.7468936443328857,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 6.173895597457886,
    "paired_gain_pct": 43.10926055908203,
    "j_controlled": 6.881667137145996,
    "barrier_trigger_rate": 0.13541666851378978,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 6.173895597457886,
    "paired_gain_pct": 43.237083435058594,
    "j_controlled": 6.861422538757324,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 4.196570813655853,
    "paired_gain_pct": 53.01913833618164,
    "j_controlled": 1.754871129989624,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 4.196570813655853,
    "paired_gain_pct": 53.01913833618164,
    "j_controlled": 1.754871129989624,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 4.196570813655853,
    "paired_gain_pct": 43.26898956298828,
    "j_controlled": 6.820914268493652,
    "barrier_trigger_rate": 0.2880208405666053,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 4.196570813655853,
    "paired_gain_pct": 42.8596076965332,
    "j_controlled": 6.8765974044799805,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 9.347926378250122,
    "paired_gain_pct": 53.05119705200195,
    "j_controlled": 1.7396389245986938,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 9.347926378250122,
    "paired_gain_pct": 53.05119705200195,
    "j_controlled": 1.7396389245986938,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 9.347926378250122,
    "paired_gain_pct": 43.00188064575195,
    "j_controlled": 6.882284164428711,
    "barrier_trigger_rate": 0.06145833465270698,
    "failure_rate": 0.0
  },
  {
    "env": "burgers1d",
    "checkpoint": "burgers1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 9.347926378250122,
    "paired_gain_pct": 43.22442626953125,
    "j_controlled": 6.840757369995117,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 10.900959968566895,
    "paired_gain_pct": 88.30288696289062,
    "j_controlled": 1.0776506662368774,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 10.900959968566895,
    "paired_gain_pct": 88.30288696289062,
    "j_controlled": 1.0776506662368774,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 10.900959968566895,
    "paired_gain_pct": 80.00489044189453,
    "j_controlled": 3.7468414306640625,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 10.900959968566895,
    "paired_gain_pct": 80.00489044189453,
    "j_controlled": 3.7468414306640625,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 13.69647741317749,
    "paired_gain_pct": 85.74984741210938,
    "j_controlled": 1.294188380241394,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 13.69647741317749,
    "paired_gain_pct": 85.74984741210938,
    "j_controlled": 1.294188380241394,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 13.69647741317749,
    "paired_gain_pct": 79.13070678710938,
    "j_controlled": 3.88301420211792,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 13.69647741317749,
    "paired_gain_pct": 79.13070678710938,
    "j_controlled": 3.88301420211792,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 15.926247835159302,
    "paired_gain_pct": 88.36552429199219,
    "j_controlled": 1.0751731395721436,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 15.926247835159302,
    "paired_gain_pct": 88.36552429199219,
    "j_controlled": 1.0751731395721436,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 15.926247835159302,
    "paired_gain_pct": 80.05490112304688,
    "j_controlled": 3.7454419136047363,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ks1d",
    "checkpoint": "ks1d__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 15.926247835159302,
    "paired_gain_pct": 80.05490112304688,
    "j_controlled": 3.7454419136047363,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 13.794491291046143,
    "paired_gain_pct": 10.575427055358887,
    "j_controlled": 28.9755859375,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed42",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 13.794491291046143,
    "paired_gain_pct": 10.575427055358887,
    "j_controlled": 28.9755859375,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 13.794491291046143,
    "paired_gain_pct": -1.9895720481872559,
    "j_controlled": 69.11390686035156,
    "barrier_trigger_rate": 0.00390625,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed42",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 13.794491291046143,
    "paired_gain_pct": -1.989843487739563,
    "j_controlled": 69.11410522460938,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 11.812429428100586,
    "paired_gain_pct": 13.438112258911133,
    "j_controlled": 28.28640365600586,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed43",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 11.812429428100586,
    "paired_gain_pct": 13.438112258911133,
    "j_controlled": 28.28640365600586,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 11.812429428100586,
    "paired_gain_pct": 2.378875970840454,
    "j_controlled": 66.21435546875,
    "barrier_trigger_rate": 0.01171875,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed43",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 11.812429428100586,
    "paired_gain_pct": 2.368271827697754,
    "j_controlled": 66.22216796875,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": true,
    "energy_limit": 8.336448669433594,
    "paired_gain_pct": 14.249454498291016,
    "j_controlled": 27.745512008666992,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed44",
    "energy_scale": 1.0,
    "barrier_enabled": false,
    "energy_limit": 8.336448669433594,
    "paired_gain_pct": 14.249454498291016,
    "j_controlled": 27.745512008666992,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": true,
    "energy_limit": 8.336448669433594,
    "paired_gain_pct": -3.7172107696533203,
    "j_controlled": 70.26176452636719,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  },
  {
    "env": "ns2d_phase",
    "checkpoint": "ns2d_phase__ph_wm_cayley__seed44",
    "energy_scale": 1.8,
    "barrier_enabled": false,
    "energy_limit": 8.336448669433594,
    "paired_gain_pct": -3.7172107696533203,
    "j_controlled": 70.26176452636719,
    "barrier_trigger_rate": 0.0,
    "failure_rate": 0.0
  }
]
```

## 5. Synchronized Batch=1 Latency vs Gain Pareto
```json
[
  {
    "env": "ks1d",
    "method": "act_jepa",
    "budget": "fast",
    "p50_ms": 12.450790032744408,
    "p95_ms": 12.741846032440662,
    "paired_gain_pct": 73.89051818847656
  },
  {
    "env": "ks1d",
    "method": "act_jepa",
    "budget": "standard",
    "p50_ms": 25.250337086617947,
    "p95_ms": 25.762063544243574,
    "paired_gain_pct": 91.91859436035156
  },
  {
    "env": "ks1d",
    "method": "act_jepa",
    "budget": "heavy",
    "p50_ms": 48.45163971185684,
    "p95_ms": 48.897140473127365,
    "paired_gain_pct": 93.72817993164062
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "fast",
    "p50_ms": 35.143621265888214,
    "p95_ms": 35.26784451678395,
    "paired_gain_pct": 75.62364959716797
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "standard",
    "p50_ms": 78.60256731510162,
    "p95_ms": 78.89114171266556,
    "paired_gain_pct": 88.166748046875
  },
  {
    "env": "ks1d",
    "method": "ph_wm_cayley",
    "budget": "heavy",
    "p50_ms": 148.55135418474674,
    "p95_ms": 149.0782338194549,
    "paired_gain_pct": 86.97990417480469
  },
  {
    "env": "ks1d",
    "method": "fno_mpc",
    "budget": "fast",
    "p50_ms": 39.510710164904594,
    "p95_ms": 39.930063765496016,
    "paired_gain_pct": 80.36367797851562
  },
  {
    "env": "ks1d",
    "method": "fno_mpc",
    "budget": "standard",
    "p50_ms": 79.43723723292351,
    "p95_ms": 80.37770800292492,
    "paired_gain_pct": 93.11602783203125
  },
  {
    "env": "ks1d",
    "method": "fno_mpc",
    "budget": "heavy",
    "p50_ms": 153.501751832664,
    "p95_ms": 154.4558902271092,
    "paired_gain_pct": 89.89400482177734
  },
  {
    "env": "ns2d_phase",
    "method": "act_jepa",
    "budget": "fast",
    "p50_ms": 12.40536104887724,
    "p95_ms": 12.542725820094347,
    "paired_gain_pct": 31.29615020751953
  },
  {
    "env": "ns2d_phase",
    "method": "act_jepa",
    "budget": "standard",
    "p50_ms": 24.900933727622032,
    "p95_ms": 25.127802789211273,
    "paired_gain_pct": 41.29998016357422
  },
  {
    "env": "ns2d_phase",
    "method": "act_jepa",
    "budget": "heavy",
    "p50_ms": 47.61530924588442,
    "p95_ms": 48.6190240830183,
    "paired_gain_pct": 41.07636260986328
  },
  {
    "env": "ns2d_phase",
    "method": "ph_wm_cayley",
    "budget": "fast",
    "p50_ms": 35.2960554882884,
    "p95_ms": 35.4414070956409,
    "paired_gain_pct": 11.868610382080078
  },
  {
    "env": "ns2d_phase",
    "method": "ph_wm_cayley",
    "budget": "standard",
    "p50_ms": 79.08724900335073,
    "p95_ms": 79.52402522787452,
    "paired_gain_pct": 11.452726364135742
  },
  {
    "env": "ns2d_phase",
    "method": "ph_wm_cayley",
    "budget": "heavy",
    "p50_ms": 148.97754043340683,
    "p95_ms": 149.50563050806522,
    "paired_gain_pct": 6.410636901855469
  },
  {
    "env": "ns2d_phase",
    "method": "fno_mpc",
    "budget": "fast",
    "p50_ms": 58.93541872501373,
    "p95_ms": 59.171768464148045,
    "paired_gain_pct": -8.145804405212402
  },
  {
    "env": "ns2d_phase",
    "method": "fno_mpc",
    "budget": "standard",
    "p50_ms": 119.51796058565378,
    "p95_ms": 120.1675208285451,
    "paired_gain_pct": -32.553245544433594
  },
  {
    "env": "ns2d_phase",
    "method": "fno_mpc",
    "budget": "heavy",
    "p50_ms": 257.10582360625267,
    "p95_ms": 258.66937981918454,
    "paired_gain_pct": -69.31624603271484
  }
]
```

## 6. Corrected 64x64 -> 128x128 NS2D Super-Resolution Transfer
```json
{
  "env": "ns2d_phase",
  "ref_solver_128_blowup_rate": 0.0,
  "results": [
    {
      "method": "act_jepa",
      "rollout_steps": 100,
      "rel_or_lat_l2": 0.9741901159286499,
      "spec_log_err": null,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 36.456600189208984,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "ph_wm_cayley",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.0277059078216553,
      "spec_log_err": 4.247026443481445,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 18.328842163085938,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "ph_dreamer_rk4",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.0703943967819214,
      "spec_log_err": 4.089041233062744,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 15.993485450744629,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "unconstrained_rssm",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.001473307609558,
      "spec_log_err": 4.42717981338501,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": 5.902570724487305,
      "ctrl_128_failure_rate": 0.0
    },
    {
      "method": "fno_mpc",
      "rollout_steps": 100,
      "rel_or_lat_l2": 1.2175028324127197,
      "spec_log_err": 3.4259607791900635,
      "rollout_blowup_rate": 0.0,
      "ctrl_128_gain_pct": -53.2244873046875,
      "ctrl_128_failure_rate": 0.0
    }
  ]
}
```
