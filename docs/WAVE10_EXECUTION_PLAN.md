# Wave 10 | Partially observed control under model mismatch

Baseline `27ae684fb0f7dcd098eb767501f75c7b51cc9fff`. Start 2026-12-17. No changes to Wave 9 scripts, checkpoints, data or reports. Route A and architecture searches stay frozen.

## Evidence hierarchy

1. Recalculate E1–E14 from the archive. Shared rows are paired by training label and trajectory, clustered by independent dataset. Where IDs, losses, states or weights were never saved, flag that gap.
2. Rebuild the three original tasks with the original generation flags and seeds on CPU. For E4, rerun the original code using these new checkpoints, 32 trajectories, H500, 20 gradient steps, horizon 6 and seed 9600. Compare aligned instrumentation against those identical checkpoints. This is a new run. The earlier accelerators' random draws and weights are unavailable.
3. Fit one train-only basis per dataset with POD seed 20301. Cache all anchor tensors and use identical minibatch, mask and window streams across model families. Fit the historical DMDc-KF-LQR separately with seed 20302. Its rank and optional drift state differ by design. Train pH, matched Free, historical Free and GRU for 60 epochs with validation every 5 epochs including 0. Test data never decide checkpoints. Linear and the saturated zero residual use epoch 0 only.
4. Separate numerical failure from threshold crossing, model propagation, estimation error and negative control gain. Diagnose recorded-action replay, physical substep refinement, action amplitude, observation updates, planning budget, privileged state and true solver oracles. Every horizon uses the same prefix within a given scenario.
5. On development data, screen gain, planner and interaction hypotheses with 16–32 trajectories before expanding to 3 training seeds × 64 trajectories. Test with identical observations and initial states. Compare common-state candidate regret and paired closed-loop effects separately. Use zero, DMDc, Linear, Free, GRU and pH controls. Audit raw and scaled actions. Use all failures in rate denominators.
6. Check robust alternatives on the original Jets and ControlGym tasks using genuine dynamics. Independent confirmation is conditional on locking the recipe and metrics. A method that fails to beat strong controls motivates a mechanism paper. No result-based removal of environments, trajectories or baselines.

## Splits and statistical units

| Role | Dataset seeds | Model seeds | Evaluation |
|---|---|---|---|
| CPU rerun of E4 | 42 | 42–44 | Original E4 protocol |
| Development | 42, 202709 | 101–103 | Held-out ID, OOD, drift and noise challenges used for development only |
| Independent confirmation, reserved | 310017, 310019, 310031 | 211, 223, 227, 229, 233 | 256 new initial states per dataset and condition, untouched until recipe lock |

Wave 9 already exposed 202709. It cannot count as a new blind test. Use 20,000 crossed paired bootstrap draws, resampling training seeds across matched methods, datasets and trajectories within dataset. Fixed baselines have one row per dataset. Define gain per trajectory as 100 (J0 − J) / J0. J is the unchanged sum of the post-transition energy (KS) or enstrophy (NS) and 0.01 times mean squared action. Report both raw cost units and percentage points. A nonfinite cost invalidates the unconditional mean. Also report failure, negative-or-nonfinite risk and conditional statistics clearly. Do not interpret training seeds as independent initial states.

## Operations and deliverables

CPU tasks run at low priority with one numerical thread each. No task is placed on an accelerator carrying another user's job. Work is distributed across three hosts using isolated shards and atomic job ownership, with per-attempt logs, failure snapshots and resumable checkpoints. Raw data, states and weights remain under ignored `data/wave10` and `outputs/wave10`. The public surface contains code, settings, hashes, lightweight paired records, audit reports, figures and a manifest. All dates and conference targets in this project are planning assumptions supplied by the team.

Stage gates are the corrected Wave 9 audit, independent E4 reproduction and attribution, decision diagnostics, held-out screening, pre-registered confirmation and an adversarial review. A finite-time energy estimate never counts as evidence of real closed-loop stability.
