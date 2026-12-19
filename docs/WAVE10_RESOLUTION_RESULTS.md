# Sign reversals across spatial and temporal discretizations

All 192 assignments in the [protocol](WAVE10_RESOLUTION_PROTOCOL.md) closed on the first attempt. We opened the results after the last exit. The three new schemes together ran 30,720,000 periods. They reuse the signed replay with a stride of four, giving **2,048 existing starts per task**. This is a solver sensitivity study. It contributes no extra training seeds, replications or hypothesis tests. The [full two-clock study](WAVE10_SIGNED_REPLAY_RESULTS.md) retains its original denominators.

![Matching the identity of the starts across five numerical schemes](../results/wave10_figures/resolution.png)

## Counts can be stable while membership changes

For a given start and scheme, the event requires both signed actions to save more than 1% over that scheme's untreated reference after accounting for summation error. A transferred action uses the donor immediately preceding the original index in its full 256-start block. Entries in the last three rows are **intersections on the same starts**. The intervals are pointwise 95% whole-block bootstrap intervals, using 20,000 matched draws from 32 blocks. The original two scheme names refer to steps relative to the native solver. The three new schemes use complex128 dealiased RK4 on common projected inputs.

| Scheme or intersection | Turb original / 2,048 | Turb transfer / 2,048 | Jets original / 2,048 | Jets transfer / 2,048 |
|---|---:|---:|---:|---:|
| Native half | 479 | 520 | 0 | 2 |
| Native quarter | 453 | 495 | 0 | 2 |
| RK4, cutoff 21 | 444 | 514 | 0 | 2 |
| RK4, cutoff 42 | 445 | 524 | 0 | 2 |
| RK4, cutoff 42 and half step | 436 | 499 | 0 | 2 |
| Both native schemes | 175 | 186 | 0 | 2 |
| All three RK4 schemes | 67 | 99 | 0 | 2 |
| All five schemes | 17 | 27 | 0 | 2 |

The Turb original event occurs in 21.29–23.39% of starts separately at H500. Only 0.83% [0.49, 1.22] meet the criterion on all five. For transfers, the corresponding intersection is 1.32% [0.88, 1.81]. With identical RK4 step size, widening the spatial cutoff from 21 to 42 removes 328 of 444 original hits and adds 329. Only 116 remain in both sets. At cutoff 42, halving the step removes 175 of 445 and adds 166. The corresponding lost and new counts for transfers are 372 and 382, then 184 and 159. These results bound the interpretation of any single-start example. They do not establish an absence of genuine pathwise phenomena in the continuum.

At H100, H200 and H500 the all-five intersection for the original Turb commands is 2.83%, 3.66% and 0.83%. Over the same horizons the fine RK4 marginal rises from 4.98% to 15.09% to 21.29%. Replaying a recorded command keeps that sequence fixed as the state evolves. These comparisons cannot predict what a controller rerun in feedback on each new grid would do.

## Utility and risks

All recorded costs and gains are finite. We found no numerical or physical alarm. Inapplicable readout checks and the unavailable native high-band diagnostic are blank in the files.

| Turb, original commands | Gain % [95%] | Adverse % | Mean block CVaR10 % | Binary-menu bound (points) |
|---|---:|---:|---:|---:|
| Native half | 9.45 [9.01, 9.90] | 18.26 | −10.46 | 0.973 |
| Native quarter | 5.26 [4.68, 5.81] | 30.86 | −17.72 | 0.918 |
| RK4, cutoff 21 | 5.60 [5.03, 6.26] | 29.74 | −16.94 | 0.896 |
| RK4, cutoff 42 | 4.15 [3.50, 4.76] | 35.84 | −20.79 | 0.982 |
| RK4, cutoff 42 and half step | 4.07 [3.40, 4.72] | 35.30 | −20.23 | 0.953 |

The paired gain changes are −1.45 [−2.29, −0.70] points when widening the spatial cutoff and −0.08 [−0.44, 0.29] when halving the integration step on the wider grid. The latter small change in the mean coexists with substantial changes of membership. The positive and negative transferred commands average −3.01% and −2.94% on the finest grid. Jets original forward gains range from 28.91% to 28.92%. The binary-menu column averages the [per-start lower bound](WAVE10_SIGNED_COSTS.md) on a common convex score for fixed menus. It gives no bound for a feedback policy.

The largest removed energy fractions at initialization and for the jets are below 8.1 × 10⁻¹⁵ and 9.84 × 10⁻⁷, respectively. On the finest grid the mean fraction of integrated field cost above cutoff 21 is 1.987% for original forward Turb commands and 0.0045% in Jets. Lifetime effects can be large even if little input energy was discarded. Changing from the native schemes to RK4 also changes input projection, precision and integration. These results neither isolate a cause of lost matches across those implementations nor certify convergence.

See [agreement](../results/wave10_archive/resolution/agreement.csv), [signed scores](../results/wave10_archive/resolution/signed.csv), [costs and risks](../results/wave10_archive/resolution/policy.csv), [changes](../results/wave10_archive/resolution/changes.csv), [projection](../results/wave10_archive/resolution/projection.csv) and the [input and shard hashes](../results/wave10_archive/resolution/manifest.json). Every summary except projection has its block-level companion.

~~~bash
python scripts/reproduce_wave10.py --statistics --only resolution
~~~
