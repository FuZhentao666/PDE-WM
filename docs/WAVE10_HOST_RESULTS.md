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
