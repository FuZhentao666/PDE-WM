# Jets changes sign when the forcing phase is allowed to jump

[Design](WAVE10_PERSISTENCE_PROTOCOL.md) · [frozen inputs and block tables](../results/wave10_archive/persistence) · [all 72 cells](../results/wave10_figures/persistence.png)

The benefit on switching Jets does **not** transfer to the original stationary load. With the controllers held fixed, changing the phase schedule is sufficient to flip the mean sign in this experiment. Changing the amplitude schedule alone leaves the means negative. This is a statement about the specified schedules, low-dimensional inputs, feedback laws and simulator.

## A matched test on 8,192 new initial fields

The 32 development-independent training blocks are shared with the other replication studies. Every block supplies 256 new starts. The same start, sensor noise, initial forcing and trained weights are used in the four load schedules. Before the first jump, observations, actions and costs agree. The command at the jump agrees as well. Both halves of a policy comparison use their own feedback after divergence. The switch occurs after 7 to 12 periods of the common input. A time step of 0.01, 0.005 or 0.0025 gives 5, 10 or 20 substeps per decision with physical duration 0.05. All 96 assignments finished in their first attempts. This amounts to 589,824 paths and 294,912,000 decisions including zero control. The 32 blocks are the independent units.

The table gives the mean percentage of untreated cost saved at 500 decisions and the paired phase-only change at quarter step. A negative sign means that the controller lost. Values are averages of pathwise ratios. The final column uses 20,000 matched block resamples with seed 20261217 and reports a descriptive 95% interval in percentage points. The protocols include no new directional test.

| Frozen policy | Fixed | Amplitude only | Phase only | Both | Phase only minus fixed |
|---|---:|---:|---:|---:|---:|
| C, contrast | −15.09 | −15.03 | 53.35 | 52.86 | 68.44 [67.76, 69.10] |
| S, state | −16.79 | −16.49 | 52.21 | 51.35 | 69.00 [68.38, 69.65] |
| D, direct | −14.43 | −14.44 | 53.10 | 52.60 | 67.53 [66.82, 68.26] |
| FIR | −18.61 | −18.08 | 48.90 | 47.77 | 67.52 [66.83, 68.23] |
| Load filter | −1.98 | −1.75 | 24.36 | 24.54 | 26.34 [25.91, 26.79] |

The largest change in these 20 cell means between the two refined steps is 0.085 points or less. All 32 block means of C, S, D and FIR agree on the sign in every schedule on each refined clock. The load filter has five exceptions over both clocks, all at fixed phase. Its feedback law and limit also differ. The amplitude-only change for C is +0.064 [−0.488, 0.623] points. The interaction is −0.552 [−1.154, 0.039]. These intervals leave room for modest effects.

## What changes with the observation horizon

| Periods | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|
| C fixed, quarter step (%) | 18.78 | 15.88 | 3.91 | −4.21 | −15.09 |
| C phase only (%) | 16.08 | 26.01 | 34.89 | 43.80 | 53.35 |
| C amplitude only (%) | 18.86 | 16.12 | 3.95 | −4.28 | −15.03 |
| C both (%) | 16.14 | 26.17 | 34.96 | 43.53 | 52.86 |

C loses on 5,987 of 8,192 fixed-load starts with a block-average fractional lower CVaR10 of −59.10%. With phase jumps alone or with both changes there are no observed adverse starts, and the corresponding tails are +33.34% and +34.77%. Zero events do not establish a safety guarantee.

The direction survives a check in raw units. Mean untreated cost is 3,357.93 at fixed load and 1,578.40 with phase jumps. C costs 3,784.66 and 709.51 respectively, of which just 0.099 and 0.040 are direct action charges. The gap in field costs changes sign. Neither the denominator nor the direct action charge explains it by itself. The experiment varies temporal forcing coherence. It cannot isolate the role of memory, observer accuracy, frequency, forcing work or individual nonlinear modes.

## Keep the nominal failures

At the original step, the fixed schedule has 966 invalid untreated costs, 1,144 invalid C costs and 1,829 invalid ratios. This implies 281 common failures. Among first numerical failures for C, 1,040 appear first in the physical solver and 104 during physical cost evaluation, with a median first period of 290. The first physical alarm appears on 1,151 C paths in total. A later alarm in a learned component on the same path is not proof of a learned origin. Even the phase-only cell has one invalid untreated reference at the original step. No subset of survivors yields an unconditional gain. Only the joint schedule has a complete nominal gain for C (+52.89%).

No numerical, monitored latent or physical event was observed in any refined cell. This separates two effects. Reducing the time step removes the observed numerical failures. Feedback at fixed phase still loses under both refinements. No claim of spatial convergence follows from changing the internal time step.

## Recompute

Run `python scripts/summarize_wave10_persistence.py` and `python scripts/plot_wave10_persistence.py` from the repository root. The first command reads all three shards and the signed-replay parent identity. The archive retains the ordered per-start outcomes, first alarm counts including untriggered events, raw and paired block rows, bootstrap intervals, clocks and dataset labels. The source protocol and input certificate are bound in the manifest.
