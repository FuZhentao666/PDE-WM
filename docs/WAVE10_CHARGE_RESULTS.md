# Can a stricter comparison prevent the long loss?

**No, in these numerical examples.** In Turb the C proposal still has 253 reversals in 512 starts after requiring each charge to improve when choosing an action. This count holds separately for two and four charges. The two sets have 196 starts in common. With true-field proposals the counts fall to one and two. No such event occurs on Jets. The average effect of the stricter rule on C in Turb is uncertain.

## What changed

The [earlier check](WAVE10_WINDOW_DIAGNOSTIC.md) retained a trajectory chosen by a cumulative rule, and examined its second charges retrospectively. In Turb 270 of 512 starts lost on all three schemes under C despite passing cumulative checks. None of those 270 passed every individual comparison on all schemes. This could suggest that enforcing the additional comparisons prevents losses.

The [locked experiment](WAVE10_CHARGE_PROTOCOL.md) actually enforces them. It reuses the 32 frozen fits and draws 16 new starts per fit in each flow. Each rule chooses among the same five fractions of the same proposal at a given state and horizon. Zero always qualifies. Nonzero choices must clear an immediate margin and save on every longer prefix. The stricter rule also requires savings at every later offset. Trials apply one command, then zero. Only the first command is executed. Both decisions use the simulator and the true drive, including future drive inside the window. The feedback policies can reach different states at the next decision. Changing window length changes computational cost.

A reversal requires valid cumulative cost above that of no control, strictly positive sums of both immediate and preview savings, and no failed prefix comparisons through H500. A separate reversal additionally requires every individual comparison to pass. We first intersect on the same origin across spatial cutoff 21, cutoff 42 and cutoff 42 with half steps. A failure remains in the denominator. The [agreement table](../results/wave10_archive/charge/agreement.csv) uses 32 paired whole-block draws in each of 20,000 bootstrap replicates. These intervals are descriptive. There are no new directional tests.

## Reversals when taking feedback decisions

Here Sum enforces the cumulative conditions and Each adds the individual conditions. The first count is for Sum. The second reclassifies its same trajectories by requiring the individual checks too. The third is for the closed loop that selects using Each. All denominators are 512. A majority requires at least nine of the 16 starts in a complete block.

| Task | Proposal | Charges | Sum | Sum passing all individual checks | Each | Each rate and 95% interval (%) | Each majority blocks / 32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Turb | C | 2 | 268 | 0 | 253 | 49.4 [44.7, 54.1] | 11 |
| Turb | C | 4 | 258 | 0 | 253 | 49.4 [44.1, 54.7] | 12 |
| Turb | Field | 2 | 1 | 0 | 1 | 0.2 [0, 0.6] | 0 |
| Turb | Field | 4 | 1 | 0 | 2 | 0.4 [0, 1.0] | 0 |
| Jets | C, Field separately | 2 or 4 separately | 0 | 0 | 0 | 0 [0, 0] | 0 |

The zero-width bootstrap intervals provide no upper guarantee on unseen cases. Under C on Turb, the counts with Each are 441, 348 and 340 on the individual schemes at length two. They are 440, 350 and 336 at length four. The intersection is stricter than any single-scheme decision. These discretizations do not prove convergence.

## Effects on the finest scheme

Gains are percentages relative to the untreated trajectory. Changes are Each minus Sum, in percentage points. The tail is the mean of the lowest tenth in each block, using fractional weight for the second order statistic, then averaged across blocks. The last two columns report how often the two rules make different choices on a common state, first along Sum and then along Each.

| Task | Proposal | Charges | Sum gain | Each gain | Gain change [95%] | Change in tail [95%] | Sum history (%) | Each history (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jets | C | 2 | 54.30 | 54.44 | +0.15 [0.08, 0.22] | +0.28 [−0.004, 0.58] | 1.7 | 1.7 |
| Jets | C | 4 | 54.70 | 55.17 | +0.46 [0.31, 0.62] | +0.88 [0.12, 1.62] | 5.7 | 7.6 |
| Jets | Field | 2 | 60.19 | 60.24 | +0.05 [0.04, 0.07] | +0.13 [0.05, 0.23] | 2.6 | 2.7 |
| Jets | Field | 4 | 60.30 | 60.42 | +0.12 [0.06, 0.19] | +0.22 [0.03, 0.41] | 7.4 | 10.3 |
| Turb | C | 2 | −5.94 | −6.47 | −0.52 [−1.56, 0.49] | −1.23 [−3.77, 1.41] | 1.7 | 1.7 |
| Turb | C | 4 | −6.44 | −5.90 | +0.54 [−0.46, 1.52] | +0.51 [−2.46, 3.49] | 4.2 | 4.1 |
| Turb | Field | 2 | 16.93 | 16.98 | +0.05 [−0.18, 0.28] | +0.16 [−0.52, 0.83] | 0.5 | 0.5 |
| Turb | Field | 4 | 17.08 | 16.88 | −0.21 [−0.49, 0.07] | −0.83 [−1.88, 0.14] | 3.0 | 3.4 |

The four-period Each rule under C in Turb saves 1.07 points in summed overlapping trials. Its mean gain is −5.90% [−7.42, −4.35]. The remaining −6.98 points are an accounting difference. A decrease in the pulse objective need not predict the cost of continuing feedback. None of the eight interventions or untreated paths triggered an alarm on either flow in any scheme. This result depends on the specified tasks, command set, preview, recording and solver.

## Post hoc check of the tied counts

The [per-start ledger](../results/wave10_archive/charge/matching.csv) retains all 2,048 task, proposal and start keys. For C in Turb, the common Each events are 196 at both lengths, 57 only at two, 57 only at four, 202 at neither. The intersections between Sum and Each are 210 for two charges and 190 for four. Across both lengths and both selectors 151 C starts lose, with at least one in each block. One of these starts also reverses for all four true-field policies. This selected case, block 12 and start 15 counting from zero, motivates a numerical replay. Counting conditional on the outcomes adds no evidence about population frequency.

## Audit

All 192 assignments finished without retries. The [exporter](../scripts/export_wave10_charge.py) independently checked 12,288,000 executed choices, 61,440,000 trial fractions and 122,449,920 continuations. Total solver advances, including the untreated arm, were 185,425,920. The [anonymous reader](../paper/wave10/review/charges.py) recovers 17,800 estimates and recomputes each matched start from ordered endpoints. The private full tensors are only needed to repeat the trial-by-trial export. Regenerate with `python scripts/summarize_wave10_charge.py` followed by `python scripts/build_wave10_charge_packet.py`.

[All gains and alarms](../results/wave10_archive/charge/policy.csv) · [All paired contrasts](../results/wave10_archive/charge/paired.csv) · [Savings and choices](../results/wave10_archive/charge/preview.csv) · [Block counts](../results/wave10_archive/charge/agreement_blocks.csv) · [Figure](../results/wave10_figures/charge.png).
