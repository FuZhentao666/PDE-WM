# What changes the sign at the first higher charge?

The [one-period study](WAVE10_CROSSING_PROTOCOL.md) uses frozen proposals, commands and histories from the [simulator veto](WAVE10_VETO_RESULTS.md). It covers all 4,096 original starts and 192 panels. A first excess compares the actual charge to an untreated trajectory in the same period. A strict reversal also requires valid adverse total gain through 500 and positive summed savings, with no local comparison lost. The two time rules can select the same period. No extra observation enters a directional test.

![First excess, intersection with strict loss, and decision 50](../results/wave10_figures/crossing.png)

## Event time

In Turb, C has a first excess on 2,047 of 2,048 starts with cutoff 42 and half steps. Of those, 1,413 also have a strict reversal. We replay one period on the same incoming fields with and without each physical term. The table shows counts on **all 2,048 assigned starts**. Each deletion column gives the number on which a positive first excess becomes nonpositive, first for the unactuated comparison between the two histories and then after recomputing the veto. Both time resolutions must pass the tolerance tests. All disappearances in this archive become strictly negative.

| Task | Proposal | Timing | Eligible | Delete drive | Delete advection | Delete viscosity |
|---|---|---|---:|---:|---:|---:|
| Jets | C | First | 414 | 394 / 411 | 2 / 7 | 4 / 24 |
| Jets | Field | First | 315 | 291 / 314 | 3 / 19 | 3 / 36 |
| Turb | C | First | 2,047 | 1,939 / 1,993 | 78 / 198 | 67 / 133 |
| Turb | Field | First | 2,014 | 1,901 / 2,007 | 3 / 155 | 6 / 175 |
| Turb | C | First and strict | 1,413 | 1,337 / 1,375 | 49 / 132 | 42 / 86 |
| Turb | Field | First and strict | 72 | 67 / 72 | 0 / 5 | 0 / 7 |

For the Turb C strict subset, removing the drive eliminates 1,375 of 1,413 first excesses after the veto. The joint frequency is 67.14% [64.50, 69.87] of the 2,048 starts. The corresponding counts are 1,768 of 1,792 at cutoff 21 and 1,398 of 1,435 at cutoff 42 before halving the step. The selected starts and event times can differ across these schemes. These are descriptive pointwise intervals over 32 blocks.

Of the 1,413 selected pairs, deleting the drive changes 49 rejections to acceptances and 42 acceptances to rejections. The free comparison still changes sign on 1,337 pairs. Thus the altered veto decision is insufficient to explain the effect. The mean paid excess within this set is 0.09743 under the original law and −0.11702 with the drive removed. On Jets the first event often occurs even though neither policy has a strict long-run reversal. First excess alone is a poor surrogate for failure of the full episode.

## Fixed period

At period 50, Turb C on the same fine scheme has 896 positive paid excesses. Removing the drive eliminates 70, introduces 15 and leaves 826 positive in both cases. Removing advection eliminates 9 and adds 9. Removing viscosity eliminates 4 and adds 6. The effect at the first excess is conditional on selecting a transition from one order to another. At an arbitrary time, an earlier history can already have higher energy. The comparison makes no prediction about changing the drive over the whole experiment.

## Checks

The [coverage and numerical audit](../results/wave10_archive/crossing/checks.csv) reports 38,913 selected periods, including 24,576 scheduled observations at period 50. All reproduced the recorded incoming and original charges exactly. There were no failed comparisons. For the 20 variants per period the computation involved 2,334,780 successor charges. No sign or acceptance disagreement appeared under substep doubling. With advection off, the largest difference from exact modewise charges was below 2.03e−11 at the original step and 1.25e−12 at half steps. With advection alone the largest deviation from free conservation was 3.02e−5 or less and fell below 9.52e−7 at half steps.

The [independent reader](../paper/wave10/review/CROSSING.md) reproduced 15,552 frequencies and intervals from the [individual trials](../results/wave10_archive/crossing/trials.zip). The 24 examples selected by assignment order contributed 1,440 checks on larger convolution grids using a flux calculation. The maximum absolute difference was 4.62e−14. These checks concern the same retained modes. They leave spatial convergence and new trajectories under the changed law open.

[All eight equations, both endpoints, clock sensitivity and intervals](../results/wave10_archive/crossing/interventions.csv) · [Reproduction instructions](WAVE10_REPRODUCTION.md#one-period-mechanism-checks-after-the-veto-export).
