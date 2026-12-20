# Jets failure risk across 320 fresh fits

**The joint failure count was 0 out of 81,920 starts. With independent refits the one-sided 95% upper confidence limit is 0.931798%, below the prespecified 1% target.** This applies to a random start from the specified multi-jump Jets experiment. Three starts nevertheless cost more under C than under zero control.

[Protocol](WAVE10_JETS_PRECISION.md) · [Assignments](../results/wave10_archive/planning/jets_precision_lock.json) · [Counts](../results/wave10_archive/jets_precision/counts.csv) · [First times](../results/wave10_archive/jets_precision/first.csv) · [Calculation](../results/wave10_archive/jets_precision/validation.json)

## What was decided in advance

The earlier 32-block study was visible during design. It had no failures on these arms in Jets but an 8.94% upper limit for each arm considered separately. We set the new sample size and single union criterion at fae0396, fixed the implementation at 23c9c78 and published the assignment receipt at 436f2c5. No start or fit from the earlier study entered the new estimate. Each of the two initial integrity runs counted once. The remaining 318 were completed before examining control outcomes. This follow-up adds no directional test or new choice of controller to the earlier experiments.

For each dataset, C predicts a state with extra weight on action-relevant errors, S predicts a state, D predicts the control coordinates directly and FIR fits a linear finite-history predictor. Fit each from scratch with the assigned inputs. Evaluate each policy and zero in the same accelerator batch on 256 matched starts. The original comparison used separate panels for neural policies and FIR. The [grouping check](WAVE10_PANEL_WIDTH.md) reuses these exact weights and starts. Its outcome cannot replace this five-arm result.

A start counts once if any of the five policies has a physical alarm, latent alarm, nonfinite signal or unavailable gain through the stated horizon. This includes a bad common reference. A finite loss does not by itself count. Each of the five arms and the union had zero in each category at 20, 50, 100, 200 and 500. There were no numerical training aborts or previous attempts among these 640 jobs. They represent 320 blocks and 204,800,000 evaluated policy periods.

## Interpreting the threshold

The sampling unit is one refit block. The target is the average probability of failure on a uniformly chosen start from a uniformly chosen block. It differs from the probability of seeing one or more failures somewhere in a batch of 256. For block failure fractions $X_i$, the [product bound](WAVE10_BLOCK_RISK.md) gives

$$
U=1-\left(0.05\prod_{i=1}^{320}(1-X_i)\right)^{1/320}
  =1-0.05^{1/320}.
$$

The [block counts](../results/wave10_archive/jets_precision/risk_blocks.csv) were used to compare the limit to 1% exactly by integer products. The reader independently checked the 20-place value 0.00931797940888407504 in probability units. Each policy's failure event is contained in the union. No failure guarantee is claimed for the earlier pH planner, stationary forcing, other discretizations, physical deployment or the collection of studies.

The bound permits arbitrary dependence within a block and heterogeneous risks across independent blocks. Independence between blocks is a modeling assumption about seeded training, data and testing conditional on fixed algorithms and platform. With hypothetical all-clean data and one unrestricted dependent pair, the sharp upper limit can rise to 1.029467% if marginal risks differ. See the [sensitivity proof and explicit counterexample](WAVE10_RISK_SENSITIVITY.md) specified before reviewing these outcomes. An input digest comparison can find exact reuse but cannot establish statistical independence.

## Cost and tail behavior

![Failure risk and gain by policy and horizon](../results/wave10_figures/jets_precision.png)

The following gains are percentages of untreated cost saved, averaged over starts within a block and then equally over blocks. The last three columns refer to decision 500. Lower tenth uses fractional mass at the boundary. Negative gives the number of negative gains among all 81,920 starts. All gains were available.

| Policy | 20 | 50 | 100 | 200 | 500 | Raw cost | Lower tenth | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 16.06 | 26.16 | 35.01 | 43.52 | 52.73 | 742.63 | 34.30 | 3 |
| S | 17.16 | 27.77 | 35.97 | 42.92 | 51.45 | 762.85 | 31.56 | 5 |
| D | 15.79 | 25.69 | 34.55 | 43.23 | 52.48 | 746.67 | 34.19 | 1 |
| FIR | 12.70 | 22.54 | 30.60 | 38.15 | 47.77 | 820.86 | 27.60 | 12 |
| Zero | 0 | 0 | 0 | 0 | 0 | 1604.52 | 0 | 0 |

For C the mean gain at 500 was 52.734% with a descriptive interval of [52.631, 52.832]. C trailed S by 0.967 points at 100 and led it by 0.602 points at 200. The observations at these two horizons do not locate an exact crossing time.

The next table uses C on the left. Positive gain differences and raw savings favor C. The first two effects use left minus right gain and right minus left cost respectively. All intervals are pointwise 95% percentiles from 20,000 common whole-block bootstrap draws. None enters the decision on failure risk.

| Reference | Gain difference, points | Raw saving | Difference of lower tenths, points | Lower tenth of paired differences, points |
| --- | ---: | ---: | ---: | ---: |
| S | 1.288 [1.179, 1.394] | 20.219 [18.537, 21.872] | 2.745 [2.544, 2.940] | −7.311 [−7.474, −7.154] |
| D | 0.251 [0.125, 0.381] | 4.043 [2.068, 6.072] | 0.116 [−0.097, 0.327] | −7.518 [−7.685, −7.358] |
| FIR | 4.961 [4.864, 5.055] | 78.227 [76.724, 79.688] | 6.699 [6.502, 6.896] | −4.012 [−4.171, −3.859] |

C outperformed D on 42,639 of 81,920 starts (52.05%). A favorable mean here coexists with close individual-policy lower tenths. To study losses on switching controllers, sort C minus D on the same starts. In the lowest tenth of those paired differences C loses 7.518 points on average. Each policy's own lower tenth can involve different starts. The additional data suggest a small mean advantage over D in this setting. They do not establish broad superiority, a tail advantage over D or a benefit of dissipative dynamics.

[All 350 estimates](../results/wave10_archive/jets_precision/policy.csv) · [All 650 paired estimates](../results/wave10_archive/jets_precision/paired.csv) · [Policy by block](../results/wave10_archive/jets_precision/policy_blocks.csv) · [Pairs by block](../results/wave10_archive/jets_precision/paired_blocks.csv)

## Verification and scope

All raw histories were checked before compact export. The [manifest](../results/wave10_archive/jets_precision/manifest.json) binds ten shards of 32 blocks each. The release includes per-start charges at five horizons and first event times. Input generation and private numerical histories remain separate from outcome arithmetic.

A [separate Linux generation](../results/wave10_archive/evidence/refit_inputs.json) matched 1,600 split payloads, 320 test banks and 2,560 teacher inputs to the executed jobs. The 337,920 starting-field fingerprints were all distinct and disjoint from 76,488 earlier ones. The [platform comparison](WAVE10_INPUT_REPLAY.md) documents discrepancies on other systems. Windows and Linux produced identical hashes on all seven CSV files, the validation JSON and the manifest. A separate NumPy reader recomputed 1,000 descriptive estimates and the failure calculation. The outer reader checked the identities of all 431 primary and additional evaluations and the order of all new starting fields. These are checks on supplied records. The [isolated one-block exercise](WAVE10_REFIT_REHEARSAL.md) has separate scope.

Run these commands from the project root to verify the records and build the numerical reader.

```sh
python scripts/export_wave10_precision.py --verify
python scripts/check_wave10_refit_inputs.py
python scripts/summarize_wave10_precision.py
python scripts/plot_wave10_precision.py
python scripts/build_wave10_precision_packet.py
```

The final bundle uses the additional `--with-width` switch on the last command to include the numerical regrouping. See the [reader guide](../paper/wave10/review/REFITS.md) and [complete reproduction procedure](WAVE10_REPRODUCTION.md).

## What an anonymous CPU reconstruction reproduced

We ran the [preselected first block](WAVE10_REFIT_REHEARSAL.md) with a single CPU thread, starting from the anonymous code and seed inputs. The data, eight teacher input streams and evaluation input fingerprints matched before fitting. The run took 59.8 minutes with no retry. It had access to neither original weights nor scores. The separate comparison reproduced all 30 rows from the published results and the new CPU endpoints. There was no joint failure in either execution on these 256 starts.

| H500 policy | Accelerator gain (%) | CPU gain (%) | CPU minus accelerator (points) |
| --- | ---: | ---: | ---: |
| C | 52.2378 | 53.1117 | +0.8739 |
| S | 51.7504 | 48.9077 | −2.8427 |
| D | 49.8497 | 51.4802 | +1.6305 |
| FIR | 47.2447 | 47.2445 | −0.0003 |

The ordering of S and D reverses. The S minus D gap moves from +1.901 to −2.572 points. Every stored policy cost changes, including all untreated costs. The gain comparison uses each execution's own reference and stored gains. Equal input fingerprints do not fix device-specific minibatch draws, masks, training noise, numerical teacher outputs or solver arithmetic. This exercise covers one specified block. It gives no equivalence claim and adds no independent observations to the joint bound.

[Assignment](../results/wave10_archive/rehearsal/assignment.json) · [input identity](../results/wave10_archive/rehearsal/identity.json) · [accounting checks](../results/wave10_archive/rehearsal/receipt.json) · [all five horizons](../results/wave10_archive/rehearsal/comparison.csv). Recalculate with `python scripts/check_wave10_rehearsal.py`. The [standalone procedure](../paper/wave10/review/SIMULATION.md) separates training and comparison.

## Holding weights fixed and changing the accelerator batch

The [grouping experiment](WAVE10_PANEL_WIDTH.md) repeated all 320 five-policy panels. Each run also evaluated two four-policy panels. The first placed zero before C, S and D. The second placed zero before FIR, C and S. We cycled through the six possible call orders by block. Each panel used its own zero reference. This isolates the specified grouping changes from a change of training or backend.

All 25,600 tensor digest comparisons agreed. For each block there were 16 matched policy comparisons and five recorded signals per comparison, covering commands, field energy charges, effort, cumulative costs and alarm records through period 500. None differed numerically at any start. Gains and references also agreed at each of the five reporting horizons. In particular, each grouping had zero joint failures out of 81,920. The two-panel grouping includes both zero references, C, S and D from the first panel and FIR from the second.

These 532,480,000 additional policy periods reuse the original fits and starts. They add no independent evidence to the risk limit. Agreement on the recorded quantities does not establish equality of every grid entry or portability to other hardware. It is compatible with the ranking change above after refitting on CPU.

[All 80 signal comparisons](../results/wave10_archive/panel_width/trace.csv) · [timing](../results/wave10_archive/panel_width/timing.csv) · [400 horizon comparisons](../results/wave10_archive/panel_width/prefix.csv) · [failure counts](../results/wave10_archive/panel_width/risk.csv) · [block detail](../results/wave10_archive/panel_width/risk_blocks.csv). Run `python scripts/summarize_wave10_width.py` to rebuild the tables. The independent reader checks the compact records with the `--with-width` build option above.
