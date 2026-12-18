# What transfers when the actuator moves?

**Frozen-filter evidence on new flows.** The [phase protocol](WAVE10_PHASE_PREREGISTRATION.md) was published at [1ed890d](https://github.com/FuZhentao666/PDE-WM/commit/1ed890d59dc8c98c4b16c446d6a4826bce6a84a0). The [complete archive](../results/wave10_archive/phase) contains the 44 earlier jobs plus every one of the 192 independent assignments. This study tests geometry and control magnitude. It cannot establish the superiority of learned dynamics or replace the [main replication](WAVE10_INTERNAL_PREREGISTRATION.md).

Each flow had 32 fresh blocks of 256 paired starts under multi-jump forcing. We reused the training source 42, the same six-increment filters and the original calibration throughout. Random labels are shared across flows. All arrays and both actuator locations within a block reuse the same physical inputs. The two flows share a periodic actuator geometry and are closely related. Half integration steps with twice the substeps preserve 500 physical decisions. This sensitivity setting was selected on development data. Inference here is conditional on the frozen calibration and this solver.

## 1. Two locations, the same crossover

Here $j$ translates the actuators along both axes in grid cells, $g$ translates the sensor sites, and $d=g-j$. The standard controller subtracts its known nominal response to its preceding action at the actual sites. The fully fixed crossed rule also freezes that response at the old value. All numbers in this table are mean pathwise gains (%) at H500 on the parity panel. A crossed pair uses $g=4-j$. The current-load and previous-load controls, negative replay and magnitude coupling require privileged information.

| Rule | Jets, $j=0$ | Jets, $j=4$ | Turb, $j=0$ | Turb, $j=4$ |
|---|---:|---:|---:|---:|
| Aligned | 28.76 | 28.84 | 8.84 | 8.86 |
| $d=2$ | 12.26 | 12.34 | 4.92 | 5.13 |
| $d=3$ | −6.64 | −6.75 | 1.20 | 1.08 |
| Crossed | −27.48 | −26.91 | −3.39 | −3.47 |
| Crossed, old response | −101.66 | −118.56 | −4.09 | −4.58 |
| $d=8$ | −59.42 | −59.82 | −13.05 | −12.93 |
| $d=8$, sign corrected | 28.89 | 28.98 | 8.31 | 8.40 |
| $d=16$ | 29.03 | 29.09 | 8.40 | 8.31 |
| Negative aligned replay | −68.31 | −68.53 | −9.80 | −9.82 |
| Previous load, $d=2$ | 12.69 | 12.61 | 7.30 | 7.49 |
| Previous load, $d=3$ | −10.65 | −10.60 | −7.86 | −7.83 |

![Displacement, controller and block tests](../results/wave10_figures/phase_independent.png)

With the actuators at their original sites, the aligned filter exceeds the crossed filter by 56.24 [55.87, 56.59] points on Jets and 12.24 [11.92, 12.56] on Turb. After moving the hardware it is the other array that wins, by 55.75 [55.36, 56.13] and 12.33 [12.00, 12.65]. Changing the nominal response alone leaves large deficits. The sign correction at half a forcing wavelength rescues much of the gain using the same causal measurements. The phase calculation predicts periodicity for pure forcing. It imposes no pointwise equality on closed-loop observations.

In a separate paired intervention, each negative replay executes the opposite of the aligned policy's actual command at each decision. This fixes the full sequence of norms. At $j=0$, the gain differences are +97.06 [96.62, 97.53] and +18.64 [18.39, 18.89] points. The corresponding savings in raw cumulative cost are 1535.01 [1528.28, 1541.88] and 986.39 [972.77, 999.98]. The opposed policy responding to its own observations instead earns −59.32% and −13.07%. It also changes action magnitude. A favorable command direction matters even when the entire action charge is held fixed.

### Where the phase prediction fails

At $d=3$ the [lag-one calculation](WAVE10_PHASE_LAW.md) correctly anticipates the negative sign of the privileged previous-load controls in both flows. The causal controller differs in two ways.

* At $j=0$ in Jets the sign changes over time. Its gains at 20, 50, 100, 200 and 500 decisions are +1.38, −0.41, −2.27, −4.22 and −6.64%. The last interval is [−6.87, −6.41].
* In Turb the corresponding sequence is +0.80, +0.97, +0.75, +0.64 and +1.20%. Both H500 intervals lie above zero, [0.94, 1.47] at $j=0$ and [0.84, 1.33] at $j=4$. The registered event predicting a negative gain at this offset and a positive gain at two cells wins **0/32** Turb blocks. The direction was fixed before these outcomes. We did not switch it.

The [linear history replay](WAVE10_STOKES.md) distinguishes a pure input, a recorded feedback sequence and a change in the physical response. The [four-way replay](WAVE10_CROSSFLOW.md) holds actions fixed across two plants. These analyses reuse the same paths.

## 2. Average gains still conceal losses

Aligned, $j=0$. The confidence intervals are pointwise 95% percentile intervals from 20,000 resamples of whole blocks. Each block supplies a mean of per-path percentage gains and a fractional lower-tail mean. Ratios of average costs give different answers.

| H500 statistic | Jets | Turb |
|---|---:|---:|
| Untreated cumulative cost | 1600.10 | 5327.17 |
| Controlled cumulative cost | 1135.76 | 4812.86 |
| Absolute saving | 464.35 [460.97, 467.68] | 514.31 [501.34, 527.06] |
| Mean gain (%) | 28.76 [28.61, 28.91] | 8.84 [8.62, 9.07] |
| Negative or invalid (%) | 0.10 [0.04, 0.17] | 19.95 [19.04, 20.87] |
| Lower CVaR10 (%) | 16.23 [15.85, 16.64] | −11.30 [−11.83, −10.77] |

No invalid paths or protocol alarms were recorded in any independent arm, including the badly misaligned ones. A loss can be severe at finite cost. This observation gives no physical safety certificate or estimate for the original time step.

## 3. The estimator comparison depends on effort

For this separate moments panel we use $W$ for the nominal Wiener rule and $E$ for the supervised rule. The nominal rule uses known forcing statistics and a calibration moment measured on clean simulator data. Both rules see noisy observations during deployment. Their whole-panel batch shapes differ from the parity experiment, so we only take differences **within** each panel. The table gives the mean paired gain difference in percentage points, a pointwise 95% block interval and the number of strict successful blocks out of 32. A prime denotes rescaling to the other rule's **training** RMS before clipping.

| Comparison | Jets | Turb |
|---|---:|---:|
| $W-E$ | −1.320 [−1.398, −1.241], 0 | 2.863 [2.649, 3.077], 32 |
| $W-E'$ | −0.714 [−0.782, −0.646], 0 | 0.148 [−0.014, 0.311], 19 |
| $W'-E$ | −0.641 [−0.722, −0.560], 0 | 0.061 [−0.175, 0.292], 18 |
| $W-1.5E$ | −3.897 [−4.053, −3.745], 0 | −0.692 [−0.851, −0.539], 2 |
| $W-E$ at equal instantaneous effort | −0.206 [−0.285, −0.130], 7 | −0.665 [−0.945, −0.368], 7 |

![Mean paired effects and actual action charges](../results/wave10_figures/phase_effort.png)

On Turb the original $W$ achieves 11.70% against 8.84% and pays 1.87 times the action charge. Its cost saving against the supervised rule is 150.93 [139.52, 162.30]. Coupling both commands to their smaller norm at every decision makes that saving −35.00 [−49.65, −19.62]. The correction changes both histories, uses both trajectories and has no standalone deployment interpretation. Fixed training rescalings are deployable. Neither establishes an advantage for $W$ under the prespecified comparisons. The intervals crossing zero do not establish equivalence.

$W$ beats the diagonal and isotropic nuisance specifications by 5.52 and 5.25 points on Turb but loses by 1.90 and 1.98 on Jets. The positive part of the residual covariance is inactive on Turb (minimum eigenvalue +0.33604). The unadjusted and adjusted coefficient hashes agree and every comparison ties. On Jets the one removed mode has eigenvalue −0.000266. The gain change is only +0.000008 [−0.000031, 0.000044] points. There is no evidence that this correction accounts for the Turb result.

## 4. All registered events

The [event definitions](WAVE10_PHASE_PREREGISTRATION.md) require every stated inequality, valid matching and no relevant failures on **any** start in a block. In parity they also require both actuator positions simultaneously. Counts are in event order.

| Flow | 1–4 | 5–8 | 9–12 | 13–16 | Passed |
|---|---|---|---|---|---:|
| Jets | 32, 32, 32, 32 | 32, 32, 32, 32 | 0, 0, 0, 0 | 0, 0, 20, 7 | 8/16 |
| Turb | 32, 32, 32, 32 | 0, 32, 32, 32 | 32, 19, 18, 2 | 32, 32, 0, 7 | 10/16 |

The family uses a directional binomial test against success probability at most one half. Bonferroni correction across 32 requires 25 wins. All 18 successes had 32 wins, adjusted $p=7.45\times10^{-9}$ and one-sided simultaneous lower bound 0.8172. They survive the 85-test sensitivity and even multiplication by 187. This tests frequent complete-block success conditional on training. The pointwise intervals, replay analyses and reversed directions are descriptive. [All unrounded tests](../results/wave10_archive/phase/sign_tests.csv), [margins](../results/wave10_archive/phase/event_margins.csv), [block estimates](../results/wave10_archive/phase/independent_paired_blocks.csv) and [reproduction steps](../results/wave10_archive/phase/README.md) are available.
