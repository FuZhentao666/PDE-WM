# Sensitivity to the execution platform with feedback restored

This is a retrospective diagnostic. We know the registered frequency outcomes and have seen field discrepancies and alarm changes in a small open-loop host replay. The [actuation audit](WAVE10_ACTUATION_AUDIT.md) holds commands fixed, so its differences need not be representative of decisions taken in response to the host states. Can actual feedback on the host change which of the twelve main block comparisons or the three local reversal events exceed the original frequency threshold? This question was specified before running the feedback panel on the host.

## Assignment

Reuse all 32 matched data and training pairs on each of KS, Jets and Turb. The 192 original panel recipes of the replica_main phase use 256 starts, 500 steps and the original native solver. Use the same full arm batches as on the accelerator, including the additional arms in some FIR runs. Keep the identical fits, sensor coordinates, masks, forcing, initial states and noise. Switch the device argument to CPU. No training, model selection, tuning, or change of precision, time step, batch structure or comparator. In each neural panel repeat the original local saving calculation from the visited states. The controller receives no counterfactual observations. Retain the traces and logs privately.

Review all assignments including any failures. For each environment and dataset the untreated field digest and untreated costs must match on both host panels before comparing any arms. Each available fit and input must match the original digest. Record any change in a first alarm or invalid gain. Evaluate the original indicator for each of C against zero, S, D and FIR and the majority reversal event for C. The latter requires over half of the 256 starts to have a positive sum of local savings and a negative feedback gain, and no monitored failure in zero or C or invalid local saving. The same conditions, including nonfinite handling, apply on both platforms. Publish both outcomes on every paired block, the absolute margins where defined, original-only and host-only wins, and shifts relative to the original 26-win rule. Report how often a sign changes by start and how many starts have an invalid comparison. Report aggregate percentage-point changes only where all compared gains are defined.

There are 480 paired block outcomes and no additional independent trials. No new p-values or multiplicity claims attach to this check. Any material discrepancy qualifies the interpretation of the original result, which remains in the primary table. A hardware contrast mixes numerical libraries, operation order and controller arithmetic. Holding the nominal solver fixed cannot establish time-step or spatial convergence. The same training backend is used for both, so this does not evaluate the portability of training.

## Execution

Run on the study host with its original private inputs and fitted parameters, with one numerical thread per process and no visible GPU. The roster is prepared with [the actuation reader](WAVE10_ACTUATION_AUDIT.md). The first six tasks cover one block on all three systems. Inspect only technical status before scheduling the rest. Completed receipts are immutable and reused. A technical retry creates a separate attempt with identical settings.

~~~bash
python scripts/replay_wave10_host.py --roster /scratch/policy/roster.json --out /scratch/host --workers 6 --pilot
python scripts/replay_wave10_host.py --roster /scratch/policy/roster.json --out /scratch/host --workers 24
~~~

The [runner](../scripts/replay_wave10_host.py) at e1c32d2 checks every stored parent panel before use. It calls the same panel function as the original run. Full settings are reproduced from the frozen recipe generator, checked against the original parent and changed only at the device argument. The source checkout must be clean. The CPU workspace stores signed first failure times, pre-rounded cumulative costs, weights and input identifiers, local savings, action digests, process timing and the checked raw histories in separate attempt folders. The public export omits the process identifiers and the private raw histories.

After all assignments, use a current analysis checkout and a fresh output directory.

~~~bash
python scripts/summarize_wave10_host.py --private /scratch/host --out /scratch/paired
python scripts/summarize_wave10_host.py --out /scratch/paired
~~~

The [comparison](../scripts/summarize_wave10_host.py) verifies the accelerator recipe, 480 original decisions, failure denominators and margins against the published batch ledger. The additional CPU receipts supply per-start past costs and first event times. For average changes, draw 32 paired blocks with replacement 20,000 times with seed 20261217, reporting the 2.5 and 97.5 percentiles. These intervals describe sensitivity conditional on the algorithm and simulators. The sign counts are computed on jointly defined scores. Each undefined count is given separately. For C versus a reference the score is a difference in percentage points. For reversals the score is the indicator that a start both improves locally in sum and loses over 500 decisions. Its displayed mean is a proportion and its block margin subtracts one half. A shortened summary must distinguish changed alarm timing from new or disappearing alarms.

## Offline comparison

The [packet builder](../scripts/build_wave10_device_packet.py) uses the published primary and withdrawal archives as independent inputs. It compares all original costs and signed alarm times with the primary arrays before omitting the duplicate accelerator fields. The [isolated reader](../paper/wave10/review/devices.py) compares the total local benefit recomputed from eight cut points with 500 times the stored mean for every original start. It requires both a numerical match and the exact positivity decision. It uses only NumPy and the standard library. The full supplement requires all 480 accelerator votes to agree with the independently constructed original ballots. These votes are a subset of the existing study, never additional evidence for the same claim.

A technical identity check substituted the same published accelerator panel for both sides in a temporary location. All 480 votes and 480 arm records agreed. The largest discrepancy in the original integrated savings was 7.11 × 10⁻¹⁵ in absolute value, and no sign changed on any of the 24,576 starts. This check validates the reader before any host results are used.
