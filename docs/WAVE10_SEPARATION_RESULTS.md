# Free evolution increased distance on winning and losing paths

The [replay](WAVE10_SEPARATION_PROTOCOL.md) asked whether the free dynamics brought two states closer together on the pairs actually visited by feedback. One state comes from the paid history. The other comes from the same start without control. During the comparison both take the same external drive and zero command. Growth counts only if the increase in half squared distance exceeds the full magnitude of the time integration defect and the prescribed tolerance.

**Every one of the 24,576 path records had at least one such increase.** No Jets path cost more by the end. On Turb 4,890 did. These are dependent counts from 1,024 starts. Each start contributes eight rules measured three ways. All policies here can consult the true one-period outcomes to choose among commands. Neither task's result transfers directly to an unaided controller.

## Timing on the same starts

The [order comparison](WAVE10_ORDER_COMPARISON.md) was added with the control outcomes known and the new distances unseen. A final loss means that cumulative cost at 500 exceeds untreated cost. The first three count columns partition the 512 starts by the pattern of final losses across all three discretizations. The last two compare the first guarded growth to the first cumulative loss within that intersection.

| Turb proposal and rule | Final loss on all three | No final loss on any | Mixed final signs | Growth first on all three among common losses | Tie on all three among common losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| C local | 283 | 23 | 206 | 283 | 0 |
| C half | 272 | 19 | 221 | 271 | 1 |
| C full | 267 | 19 | 226 | 266 | 1 |
| C preview | 270 | 17 | 225 | 270 | 0 |
| Field local | 0 | 466 | 46 | 0 | 0 |
| Field half | 0 | 466 | 46 | 0 | 0 |
| Field full | 0 | 467 | 45 | 0 | 0 |
| Field preview | 1 | 462 | 49 | 1 | 0 |

For C local, 283/512 gives 55.27% with a pointwise 95% interval of 50.59–59.77% by resampling the 32 whole blocks 20,000 times. The [block counts](../results/wave10_archive/separation/order_blocks.csv) keep each start matched across discretizations. With cutoff 42 and half steps alone, 368 starts lost. Changing the criterion to agreement on all three schemes changes the estimand.

In every Turb cell the median first guarded growth was period two, the earliest possible after the common start. On the finest scheme under C local the first cumulative excess occurred on 485 starts, with conditional median 83. Ordering alone provides little discrimination if growth is early and universal. The common final losses give no example with excess strictly before growth on all schemes. The temporal comparison cannot determine which term caused the excess.

Jets gives an instructive counterexample to a stronger claim about temporary losses. In 87 of its 99 records with cumulative excess at some point, the excess preceded guarded growth. For C local the same ten starts did so on all three schemes, or 1.95% [0.78, 3.12]. All recovered by 500. First guarded growth had median 10 with C and 6 with field access. These counts refer only to the [margin study](WAVE10_MARGIN_PROTOCOL.md), including all zero decisions.

![First events on matched starts](../results/wave10_figures/separation.png)

## Distance, alignment and the limits of a certificate

On the finest grid and time step, the mean relative excess equals distance plus signed alignment minus the immediate saving. Units are percentage points of untreated cost, first normalized within each start. Separate rounding can affect sums.

| Local rule | Distance | Alignment | Saving | Excess [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Jets C | 112.404 | −166.297 | 0.723 | −54.62 [−55.37, −53.84] |
| Jets field | 113.008 | −172.555 | 0.869 | −60.42 [−61.09, −59.76] |
| Turb C | 196.270 | −188.157 | 0.249 | +7.86 [6.61, 9.08] |
| Turb field | 177.110 | −192.228 | 1.126 | −16.24 [−17.02, −15.51] |

Both successes and losses can have distance above 100% of reference cost. The signed alignment is essential to the identity. Removing a measured term from this sum does not simulate an intervention on the dynamics. The [one-period intervention](WAVE10_CROSSING_RESULTS.md) changes the physical equations and answers a separate question.

Under full margin or preview, the [weaker aggregate bound](WAVE10_SEPARATION_REPLAY.md) applied to all 6,144 Jets records and 52 of 6,144 Turb records. None gave an upper factor of two or less. For example, the median factor was about 255 on the finest Jets C full group, even though all 512 starts gained. The retrospective inequality is too loose for this purpose. Both its inputs and the ordering above use histories unavailable at the time of action.

## Checks and limitations

All [192 receipts](../results/wave10_archive/separation/manifest.json) reproduced 38,400,000 scalar measurements from 12,288,000 controlled decisions. No regrouping retry was required. All paths were available. The maximum absolute residuals in the cost and distance sums were below 1.85e−11 and 2.01e−11 respectively in raw units. A separate [NumPy reader](../paper/wave10/review/DISTANCES.md) recomputed the 3,360 estimates and intervals, with full traces for the first 48 examples. The [timing histograms](../results/wave10_archive/separation/timing.csv), [per-cell counts](../results/wave10_archive/separation/counts.csv) and [all intervals](../results/wave10_archive/separation/paired.csv) include censored events. The guard controls a discrete energy defect. It cannot bound the solution error of a continuous PDE.
