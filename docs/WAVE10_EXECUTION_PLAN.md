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
| Crossed internal confirmation | 310017, 310019, 310031, 310043, 310049 | 211, 223, 227, 229, 233, 239, 241, 251 | 256 new starts per task and dataset, smaller 3 × 5 secondary panels as specified |
| Independent internal batch tests | 511013 + 137j | 601 + 2j | One fresh pair for each j from 0 through 31, 256 starts per task and pair |
| ControlGym confirmation | 412213, 412229, 412241 | Five crossed labels in the external protocol | 256 resets per task and dataset, native action period and H100 |

The original internal design had three datasets and five training labels. The [development variance projection](../results/wave10_archive/planning/observer_mde.csv) motivated the expanded design before sampling. See the [internal registration](WAVE10_INTERNAL_PREREGISTRATION.md) and [external registration](WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md) for the binding contrasts, code, thresholds and directions. The internal batch tests count a single win per independent training and data pair. They estimate the frequency of positive paired effects with no monitored failures in a 256-start batch. The crossed study estimates magnitudes. These estimands should be kept separate.

Wave 9 already exposed 202709. It cannot count as a new blind test. Use 20,000 crossed paired bootstrap draws, resampling training seeds across matched methods, datasets and trajectories within dataset. Fixed baselines have one row per dataset. Define gain per trajectory as 100 (J0 − J) / J0. J is the unchanged sum of the post-transition energy (KS) or enstrophy (NS) and 0.01 times mean squared action. Report both raw cost units and percentage points. A nonfinite cost invalidates the unconditional mean. Also report failure, negative-or-nonfinite risk and conditional statistics clearly. Do not interpret training seeds as independent initial states.

## Operations and deliverables

CPU tasks run at low priority with one numerical thread each. No task is placed on an accelerator carrying another user's job. Early work was distributed using isolated shards and atomic job ownership. Following the resource reassignment, the remaining queues use worker1 alone with eight BW1000 devices and separate host workers. We retain per-attempt logs, failure snapshots and resumable checkpoints. Raw data, states and weights remain under ignored `data/wave10` and `outputs/wave10`. The public surface contains code, settings, hashes, compressed paired records, audit reports, figures and a manifest. The [source receipt](../results/wave10_archive/planning/source_lock.json) identifies the publication used for the internal jobs. All dates and conference targets in this project are planning assumptions supplied by the team.

Stage gates are the corrected Wave 9 audit, independent E4 reproduction and attribution, decision diagnostics, held-out screening, pre-registered confirmation and an adversarial review. A finite-time energy estimate never counts as evidence of real closed-loop stability.

## One sensitivity calculation across the four separate block studies

18 December, before inspection of any of these four independent series. The internal study has 53 directional events, the fixed-calibration phase study 32, feedback refits 16 and external block comparisons 54. All four registrations retain their own definitions, directions, alarm criteria and multiplicity controls. The [cross-study audit](../scripts/check_wave10_families.py) will independently recount the 4,960 votes, check the four original corrections and report one additional sensitivity column using all 155 block tests. It will compare a binomial survival probability against 0.05/155 and invert the test by the corresponding beta quantile. This changes no predeclared interpretation. It cannot promote a claim. The 155-test multiplicity adjustment already specified in the last study is applied here to the other three as well.

All tests have 32 blocks. At 25 wins the unadjusted one-sided probability under 0.5 is 0.0010512, passing the 16- and 32-test rules but missing the 53-, 54- and 155-test rules. At 26 wins it is 0.00026753, or 0.041467 after multiplying by 155. The uncertainty unit is the independent assigned block within each study. The count 4,960 is a ledger size. Blocks and endpoints overlap across analyses. No individual path or fitted baseline is promoted to an extra block.

These calculations assume independent draws from the specified block population within each test. Bonferroni does not require independence across tests. The interpretation of the pooled sensitivity is conditional on the reported set. It does not correct for all earlier development choices. Crossed estimates and their bootstrap intervals, previous external confirmatory comparisons, follow-up diagnostics and dependent replays retain separate roles. They are outside these 155 discrete events.

## Additional family and mechanism checks

The subsequent [KS identification study](WAVE10_KS_BLOCKS_PREREGISTRATION.md) retained the four earlier families and added 32 directional events on independent KS draws. A [separate joint audit](../scripts/check_wave10_joint_family.py) preserves the 155-test analysis and then charges all 187 events. This increases the sensitivity threshold from 26 to 27 wins. For 26 of 32 the 187-fold adjusted probability is 0.050027430756017566. The new ledger contains 5,984 binary observations, with many outcomes sharing physical or training randomness within a block.

The additional [matched decisions](WAVE10_KS_ACTION_BRANCHES.md) and [known-physics controls](WAVE10_KS_ANALYTIC.md) are descriptive. Keep the detailed independent initial-frame error rule even after the development replay revealed a different sign of the initial and later field-error differences. The known-physics simulator panels add 34 assignments. The original study objectives, alarm handling, sensor and solver protocols stay frozen throughout.
