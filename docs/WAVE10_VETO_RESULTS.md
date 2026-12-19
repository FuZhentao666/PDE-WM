# Does a perfect one-period veto protect the full trajectory?

[Design fixed before the new runs](WAVE10_VETO_PROTOCOL.md) · [Stage-order identity](WAVE10_STAGE_ORDER.md) · [Tables and figure](../results/wave10_analysis_report.md) · [Archive](../results/wave10_archive/veto/)

On Turb the answer is **no**. The oracle compares two actual successors from the current controlled history, with access to the hidden drive. It replaces a proposal with zero whenever the trial would cost more in that period, including effort. Future observations follow the executed branch. An immediate saving compares actions from the same history. A gain at 500 periods compares complete trajectories from the same initial condition.

The independent solver finished all 192 assignments without a retry. Each of two flow tasks contributed 32 paired blocks of 64 fresh starts. Five fixed proposers on three space and time settings gave 30,720,000 such decisions, with no unavailable comparisons or alarms. All intervals below resample blocks 20,000 times and describe these diagnostics. The five proposers and the discretizations share starts. They do not supply extra independent blocks.

## When the veto helps and still leaves a loss

On Turb at cutoff 42 with half steps, the sparse C controller improved from −8.69% to −7.91% [−8.77, −7.07]. The paired change was +0.78 [0.32, 1.24] percentage points. It accepted 77.33% of proposals. Relative to the cost of the untreated trajectory, local savings contributed +0.25 points and the remaining continuation effect contributed −8.16 points. The three other sparse proposers also improved and remained negative. The field proposal evaluates the same nominal target from the entire observation lattice. With the same veto it gained +16.46% [16.10, 16.80], rejecting only 196 of 1,024,000 commands. It uses privileged observations and does not solve the optimal control problem.

A strict reversal requires all 500 local comparisons to be weakly favorable, their sum to be strictly favorable and the full controlled trajectory to cost more than the untreated one. The last column counts blocks with a strict majority of starts in the intersection.

| Turb | Cutoff 21 | Cutoff 42 | Cutoff 42, half step | Same starts in all three | Majority blocks / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 1,792 | 1,435 | 1,413 | 1,089 | 20 |
| S | 1,937 | 1,812 | 1,817 | 1,624 | 32 |
| D | 1,748 | 1,266 | 1,252 | 910 | 10 |
| FIR | 1,931 | 1,850 | 1,862 | 1,672 | 32 |
| Field | 102 | 73 | 72 | 5 | 0 |

All denominators are 2,048. For C the intersection is 53.2% [50.3, 56.0]. For all five proposals on Jets the count is zero in every column. On Turb, C's two time steps at cutoff 42 give a net difference of 22 reversals while 432 starts change gain-sign classification. Aggregate agreement cannot establish convergence on individual paths.

## What changes after the first intervention?

Using the finest setting, we extended each controlled prefix from 0 to 50, 250 and 500 periods, setting every later command to zero. The three successive changes in H500 gain were −1.91, −4.09, −1.91 points for Turb C and −4.86, +8.30, +13.02 for the field proposal. Withdrawing the field policy after 50 periods still left a loss. Continuing it reversed the sign. This comparison measures the effect of retaining a feedback segment, including its later consequences.

At the first period that costs more than the untreated path on the 1,413 strict C reversals, the two zero-input successors already have the unfavorable order. The untreated minus controlled-history difference in external work is negative in 1,411 cases. The viscous contribution is negative in 842, with 840 in both sets. The work terms describe the two paths under the same input. Their signs alone do not isolate the response to removing a force.

Across all starts the weighted external, control and viscous terms for C are −199.33, +60.84 and +130.57 points. For the field proposal they are −265.66, +260.15 and +21.96. Thus a worse external-work term can accompany the better policy. Each increment at period t receives weight 501−t. We deduct effort once, then use each start's own untreated total as denominator. The average sum of the two paths' weighted absolute balance residuals is below 0.00008 points on Turb. It checks accounting accuracy within each simulation, without bounding discretization error.

## Reproduction

Run `python scripts/reproduce_wave10.py --statistics --partial --only veto` on the interim release, or omit `--partial` with the full manifest. The [paired contrasts](../results/wave10_archive/veto/paired.csv), [first excesses](../results/wave10_archive/veto/first_counts.csv), [withdrawals](../results/wave10_archive/veto/withdrawal.csv) and [work](../results/wave10_archive/veto/work.csv) keep the other settings visible. The public summaries regenerated from the same arrays on Linux and Windows matched byte for byte across all 21 CSV and JSON files.
