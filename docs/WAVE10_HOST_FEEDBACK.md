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
