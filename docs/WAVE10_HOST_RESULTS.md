# What persisted when the CPU closed the loop?

The [platform protocol](WAVE10_HOST_FEEDBACK.md) used the original 32 fits and test blocks per task. The CPU recalculated the commands from its own state histories for all 500 periods. All 192 assignments completed. Each pair of panels used the same original weights, initial conditions, measurements, forcing and noise draws. There were 24,576 starts across three tasks, with no new training or test draws.

## Counts and exceptions

All 15 totals agreed with the accelerator, including their relation to the original threshold of 26 out of 32. This conceals ten differences among 480 paired block decisions, all on Turb. Five blocks changed from success to failure in a comparison and five changed in the other direction. The same block can enter several comparisons.

| Turb comparison | Successes on either platform separately | Accelerator only | CPU only | Different signs among 8,189 comparable starts |
| --- | ---: | ---: | ---: | ---: |
| C over zero | 0 | 0 | 0 | 993 |
| C over S | 31 | 1 | 1 | 2,495 |
| C over D | 11 | 2 | 2 | 3,158 |
| C over FIR | 31 | 1 | 1 | 2,925 |
| Majority reversal for C | 31 | 1 | 1 | 1,016 |

The reversal row compares the indicator of a positive sum of local savings with negative long-run gain. A sign difference includes a tie on just one device. See [all paired results](../results/wave10_archive/host_feedback/paired.csv) and [block decisions](../results/wave10_archive/host_feedback/blocks.csv).

* Six changes involve the untreated reference. One accelerator failure on dataset 512520 disappears on CPU. Two CPU failures occur on 512383. On each platform its affected block loses the C over S, C over FIR and majority reversal decisions. The Turb gain means and their paired changes remain undefined. We did not compute them on surviving rows.
* The remaining four concern C over D on datasets 511150, 511698, 512657 and 513342. All had complete reference costs. The respective margins move from 0.307, −0.162, −1.101 and 0.040 to −0.307, 0.566, 0.165 and −0.632 points. These four changes persist without a change of missingness.
* Among 8,192 starts on each of the other two tasks, one KS start changes sign for C over S. One Jets start each changes sign for C over S and C over D. There are no other changes of sign there. Jets mean gain for C decreases by 0.000416 points, with paired block interval [−0.000565, −0.000249]. Its difference against D changes by −0.000009 [−0.000070, 0.000052] points.

## Interpretation

None of the 384 nonzero-policy action arrays was byte identical across platforms. The same-platform [command audit](WAVE10_ACTUATION_AUDIT.md) and this experiment ask different questions. A policy can reproduce logged actions on the original measurement stream while operating differently as the numerical state and observations change. Agreement of the block totals has limited scope. It does not establish stability of individual trajectories, convergence under refinement or portability of training.

[Per-start CPU endpoints](../results/wave10_archive/host_feedback/feedback.json.gz) · [arm-level block comparisons](../results/wave10_archive/host_feedback/arm_blocks.csv) · [alarm counts](../results/wave10_archive/host_feedback/alarms.csv) · [validation record](../results/wave10_archive/host_feedback/audit.json).

Regenerate the tables with `python scripts/summarize_wave10_host.py`. The anonymous statistics packet also rebuilds the decisions and checks its 480 original block labels against the primary evidence. The run used 1,077,556 process seconds summed across single-thread jobs. That number does not describe elapsed time.

## What if the host executes the recorded commands on the very same starts?

The [matched replay protocol](WAVE10_FIXED_FEEDBACK.md) returns to the earlier crossed study. Its 135 panel assignments are distinct from the 192 above. On each panel the CPU first integrates the full sequence of accelerator commands. It also runs the original controllers from scratch on the same CPU, processing each new observation from the evolving plant. Both passes use identical untreated paths. This is a comparison between executing a fixed sequence from a different numerical trajectory and renewing feedback on the host. Both the policy evaluation arithmetic and the state history can change. The stored accelerator results remain a third reference.

Each task has 5 datasets with 256 starts each. A neural arm contributes eight observations per start, one per training label. FIR and zero contribute one each. All six panels that motivated the check remain in the 135. Of 390 paired command arrays, the 15 untreated arrays agree. Every other array differs in at least one bit. This is a weak criterion for numerical difference.

For C, renewing feedback on KS raises the saving from 78.940% to 97.233% at H500. The paired change is +18.292 points [18.081, 18.544]. On Jets the change is +0.000061 [−0.000042, 0.000160] points. Neither task shows any physical alarms among the five policies. On Turb all selected fixed sequences are alarm-free through H200. By H500, at least one fixed sequence has raised an alarm on 1,201 of the 1,280 distinct starts. At least one charge is nonfinite on 1,197. No CPU feedback or untreated trajectory has a physical alarm. The union combines overlapping arms and labels.

| Turb arm | Observations | Fixed alarms | Fixed nonfinite charges | Feedback gain (%) | Fixed adverse | Feedback adverse | Change in adverse rate (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 10,240 | 795 | 774 | −19.36 | 8,771 | 9,342 | +5.576 [4.287, 6.924] |
| S | 10,240 | 2,204 | 2,166 | −26.80 | 9,559 | 9,889 | +3.223 [2.002, 4.297] |
| D | 10,240 | 635 | 625 | −17.61 | 8,562 | 9,131 | +5.557 [3.848, 7.539] |
| FIR | 1,280 | 189 | 184 | −24.88 | 1,169 | 1,233 | +5.000 [2.812, 7.344] |

An adverse outcome includes any negative or undefined gain. All four fixed means and the original accelerator mean for C are undefined. On the accelerator one C cost is nonfinite. At H200, with both means defined, C has −15.765% fixed and −15.532% with feedback. The sign of the mean can deteriorate well before any physical alarm. The reported changes at H500 are paired pointwise percentile intervals using 20,000 crossed draws, with training labels shared across the five datasets. The C physical alarm rate changes by −7.764 [−9.199, −6.270] points.

### Accounting for the extra adverse outcomes

This split is descriptive and was chosen after the totals were known. Pair each training label and start before counting changes. The table keeps every record, including all undefined gains. The first two columns are restricted to paths with no alarm under either computation. All fixed sequences with an alarm already have negative or undefined gain. Among them some end with nonnegative gain after renewing feedback. The last column subtracts both recovery counts from the first column.

| Arm | Newly adverse without alarm | Recovered without alarm | Recovered from an alarm | Net increase |
| --- | ---: | ---: | ---: | ---: |
| C | 831 | 213 | 47 | 571 |
| S | 454 | 57 | 67 | 330 |
| D | 903 | 281 | 53 | 569 |
| FIR | 79 | 10 | 5 | 64 |

For C, 46 of the 774 previously undefined gains and one of the 21 finite alarm cases finish nonnegative. The other 748 finish negative. All 831 newly adverse cases have finite charges on both runs and no alarm. Each arm has fewer alarms and a higher adverse rate within each of the five datasets. These signs are dependent. Alarm status itself depends on the realized trajectory. The decomposition does not assign a causal effect to preventing an alarm, identify the more accurate discretization or establish the benefit of executing fixed commands.

Compute with `python scripts/summarize_wave10_feedback_pair.py`. The [independent reader](../paper/wave10/review/replay.py) compares the raw charges directly with the CPU reference to check the transitions. It reconstructs 1,560 strata, including zero-count rows, with the fixed and online alarms kept separate. The two passes sum to 558,939 and 748,635 process seconds respectively.

[Design and checks](../results/wave10_archive/feedback_pair/audit.json) · [per-seed figures](../results/wave10_archive/feedback_pair/by_seed.csv) · [all paired changes](../results/wave10_archive/feedback_pair/differences.csv) · [transitions](../results/wave10_archive/feedback_pair/transitions.csv) · [five prefixes](../results/wave10_archive/feedback_pair/endpoints.csv).
