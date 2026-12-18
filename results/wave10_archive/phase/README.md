# Phase and effort study

Read the [protocol](../../../docs/WAVE10_PHASE_PREREGISTRATION.md), [independent results](../../../docs/WAVE10_PHASE_RESULTS.md) and [audit limitations](../../../docs/WAVE10_PHASE_AUDIT.md).

* `manifest.json` binds 236 jobs to the source, configuration, protocol and compressed record hashes. `preflight.json.gz` holds the initial-state comparisons. `validation.json` records the trace counts, calibration and matching checks.
* Each line in `records/*.jsonl.gz` describes one job. It includes the arm and matched reference endpoints by start, solver flags and the identities required to validate its assignment. The original high-frequency trajectories and trained weights stay on the compute system.
* In `independent_policy_blocks.csv` and `independent_paired_blocks.csv`, one row is one block estimate for one named endpoint or pair at one physical horizon. Within a task, `dataset` identifies repeated use of the same 256 starts. `jet` is the actuator translation. The index in `gN` is the absolute sensor translation. The two job kinds differ in simulator batch layout. Compare arms in the same kind. The tables without `_blocks` give the distribution across blocks and descriptive intervals. The corresponding development outputs and bridge are retained.
* `batch_events.csv`, `event_margins.csv` and `sign_tests.csv` contain the votes, underlying margins and registered multiplicity correction. Distinguish within-block win rates over trajectories from the number of independent blocks passing a conjunction.
* [phase_law](../phase_law) contains the pure forcing and Stokes predictions. [phase_replay](../phase_replay) contains the two Stokes evaluations with the same forcing histories. [crossflow](../crossflow) changes the action sequences under the full PDE. All use the original paths.

The public checks cover 407,744,000 arm decisions, including 16,640,000 reverse and 8,320,000 coupled comparisons. These counts include development jobs and repetitions. Only 32 new blocks of 256 initial conditions per flow enter the registered test family. Calibration is shared. No block replacement was required.

Run from the repository root. The first command checks signs from the exported data. The second also regenerates the pointwise intervals, figures and linear-response summaries. Drop `--partial` when checking a complete release.

~~~bash
python scripts/check_wave10_phase_signs.py --results results
python scripts/reproduce_wave10.py --statistics --only phase --partial
~~~
