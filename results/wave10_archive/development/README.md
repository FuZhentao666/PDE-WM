# Wave 10 development results

All panels here were available for mechanism studies or design selection. They have no role in independent testing. The [job ledger](../../wave10_manifest.json) records resumption attempts. This directory uses 2,587 distinct jobs. Several studies share the same simulations, such as the untreated paths and fixed controllers. Job counts, controller evaluations and independent samples differ.

- [groups.csv](groups.csv) gives 5,058 estimates by endpoint, including raw costs, gain, lower tails, negative-or-invalid risk and alarms.
- [effects.csv](effects.csv) contains 8,362 paired comparisons. Positive gain differences and absolute savings favor the first arm. For adverse rates, a negative difference favors the first.
- [by_seed.csv](by_seed.csv) preserves each dataset and model's results. A single deterministic fit is coded 42. Its row is used only once in the arm statistics.
- [summary.json.gz](summary.json.gz) includes sample axes, source job IDs, zero and scenario hashes, invalidity counts and diagnostics. Its field design_comparisons records matches where array design and its refit were the factors allowed to change.
- [power.csv](power.csv) is the original moment-based variance projection from two development datasets. The subsequent [sample-size analysis](../planning/observer_mde.csv) examines a larger design and multiple comparisons.

Use the slash-separated keys to select a block, PDE, schedule, device, condition, controller and horizon. A condition can encode the feedback law or training policy as well as the measurement design. Device labels bw and cpu are distinct even for the same starting states. Percentages use each path's own uncontrolled cost. A blank estimate is unavailable. An invalid zero denominator can invalidate a gain even when all controlled states are finite. Empty latent fields may also reflect controllers without that monitor.

| Block | Distinct jobs within block | Purpose |
|---|---:|---|
| standard | 650 | Original dynamics and fixed-gain variants on short and long tasks |
| observer | 133 | Coverage, loss, direct readout, ranking and FIR |
| stress | 650 | Noise, missing observations, blackout, history, shifted array, drift speed |
| transfer | 260 | Frozen development models against refitted models on dataset 202709 |
| physical | 10 | Privileged full-state and solver interventions |
| action | 36 | Access to executed actions and one-step audit |
| feedback | 8 | Small controller screen |
| withdraw | 54 | Stop the causal policy at fixed time points |
| grid | 318 | Equal-budget measurement arrays with refits |
| law | 420 | CPU observers and MPC on verified identical untreated paths |
| force | 12 | Privileged load references and projection screen |
| projection | 44 | Fixed, random and norm-matched action subspaces |
| loads | 64 | Recurrent and deterministic load predictors |
| harmonic | 228 | Three equal-budget phase layouts |
| continuation | 80 | Matched-data Kalman and regression comparisons |
| harmonicpilot | 24 | Restricted phase experiment |
| kfpilot | 6 | Initial Kalman experiment |

The original Jets benchmark uses one dataset. The other full development comparisons usually have two, with three training labels for stochastic estimators and 64 starts per dataset. The pilot, transfer, privileged and deterministic cases have different axes recorded in the summary. All pointwise intervals use the paired, crossed 20,000-replicate bootstrap. These thousands of related exploratory contrasts cannot support confirmatory inference.

Recompute the tables from the public ledger at the repository root.

~~~bash
python scripts/summarize_wave10_groups.py --workers 12
~~~

Related studies cover [decision quality](../decision/README.md), [planner and filter interventions](../planners/README.md), [one-step accounting](../work/README.md), [prefix effects](../withdrawal/README.md), [fixed-action refinement](../withdrawal_refine/README.md) and [transport at equal physical time](../transport/README.md).
