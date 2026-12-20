# Mixed-condition prefix forecasts in development

[Model and hypotheses](WAVE10_RISK_PREFIX.md) · [Reducer](../scripts/reduce_wave10_risk_prefix.py) · [Release checks](../tests/test_wave10_risk_prefix_release.py)

The earlier base-only predictors lost calibration after interventions. Their results stay in the original factor release. The new mixed-condition model was designed after that release. This note describes development evidence only. The primary model remains the projected-increment model throughout, including cases where the unprojected control wins.

## Split, clock and comparison

Each held observer supplies 64 starts with identical initial draws and observation noise across conditions. Pool all six original conditions of each training observer. Fit separate models on Turb and Jets. Keep both measurements on the actual decision clock. A prefix ends after command 20 or 50, before the next observation. The event is a strict local reversal at H500. The continuous target is actual H500 controlled cost minus untreated cost. Lower Brier scores and lower mean absolute errors (MAE) are better.

| Panel | Training observers per fold | Held observers | Conditions per observer |
| --- | ---: | ---: | ---: |
| v2b/factors | 2 | 3 in turn | 6 |
| v5/phase | 2 | 3 in turn | 2 |
| v5/transportfit | 3 | 1 new observer per flow | 5 |

The phase panel reuses the original fits, starts and noise. Its matching original observer and all six of its training conditions are removed together. The transfer panel supplies new observer weights and new starts. Check launch receipts, complete rosters, raw and projected start hashes, noise, fitted weights and matched inputs before scoring.

**Expectations recorded after the original leave-one-observer-out review and before opening the two v5 panels.** On the new observer, expect projected increments to lower both H50 Brier and H50 MAE against the equal-training ridge baseline, averaged equally over the five conditions. Expect higher H50 projected directional coherence for a fixed phase than for a fixed amplitude in the phase panel, and than for base in the new-observer panel. Expect higher forecast risk on Jets in those same contrasts. Expect smaller early H50 increment RMS with weaker forcing than base on the new observer. No directional claim favors projection over the matched raw increments. These are development predictions without independent escrow.

## Original six conditions

All 36 assignments passed. No invalid fit, charge mismatch or alarm was observed. The 1,152 rows per flow reuse 192 starts across interventions. Each row below first averages over starts and conditions within an observer, then over observers.

| Flow | Score | Prefix | Constant | Sensor RMS | Action RMS | Ridge | Increments | Projected | True gap¹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turb | Brier | 20 | .20409 | .19193 | .20379 | .19377 | .18351 | .18485 | .20297 |
| Turb | Brier | 50 | .20409 | .16055 | .19781 | .16002 | .14306 | .14532 | .19467 |
| Turb | MAE | 20 | 865.51 | 845.45 | 863.81 | 864.06 | 835.76 | 843.26 | 865.00 |
| Turb | MAE | 50 | 865.51 | 778.47 | 844.20 | 792.43 | 695.82 | 707.18 | 814.60 |
| Jets | Brier | 20 | .09692 | .08585 | .09682 | .08090 | .04627 | .04767 | .09440 |
| Jets | Brier | 50 | .09692 | .05615 | .09682 | .05812 | .04505 | .04401 | .09691 |
| Jets | MAE | 20 | 337.01 | 346.54 | 324.50 | 327.14 | 254.32 | 257.49 | 337.59 |
| Jets | MAE | 50 | 337.01 | 339.54 | 311.12 | 303.78 | 230.80 | 236.49 | 327.38 |

¹ The realized prefix gap relative to the untreated twin requires privileged information.

### H50 by held observer

Each cell gives Brier / MAE. Rows use the original observer indices.

| Flow | Held | Ridge | Increments | Projected |
| --- | ---: | ---: | ---: | ---: |
| Turb | 0 | .17792 / 859.31 | .15795 / 768.27 | .15946 / 782.02 |
| Turb | 1 | .14542 / 732.56 | .12676 / 623.32 | .12969 / 637.91 |
| Turb | 2 | .15673 / 785.42 | .14447 / 695.87 | .14680 / 701.61 |
| Jets | 0 | .05099 / 312.47 | .04109 / 246.20 | .03906 / 247.18 |
| Jets | 1 | .06839 / 295.98 | .05192 / 219.16 | .05086 / 225.76 |
| Jets | 2 | .05498 / 302.88 | .04212 / 227.04 | .04211 / 236.54 |

### Paired differences at H50

The columns give comparator score minus projected score, then that difference as a percentage of the comparator. Positive values favor projection. Intervals are conditional on the fitted models and sampled observers.

| Flow | Score | Comparator | Difference [95% interval] | Relative |
| --- | --- | --- | ---: | ---: |
| Turb | Brier | Ridge | .01470 [.00961, .01975] | 9.19% |
| Turb | Brier | Increments | −.00226 [−.00351, −.00101] | −1.58% |
| Turb | MAE | Ridge | 85.25 [64.13, 106.80] | 10.76% |
| Turb | MAE | Increments | −11.36 [−16.88, −5.81] | −1.63% |
| Jets | Brier | Ridge | .01411 [.00804, .02033] | 24.28% |
| Jets | Brier | Increments | .00103 [−.00110, .00314] | 2.29% |
| Jets | MAE | Ridge | 67.28 [55.29, 79.44] | 22.15% |
| Jets | MAE | Increments | −5.69 [−9.14, −2.20] | −2.47% |

The unprojected increments also improve on ridge at H50. Their Brier decreases are 10.60% on Turb and 22.50% on Jets. Their corresponding MAE decreases are 12.19% and 24.02%. Projecting did worse on all four H20 comparisons with the unprojected version.

## Which part of the error fell?

For each held observer and condition, let $r_i=p_i-y_i$ be the prediction residual for one assigned start. The Brier score splits exactly into $\bar r^2 + \operatorname{mean}_i[(r_i-\bar r)^2]$. Average the two terms over the same observer-condition groups. The first captures mean event-rate error. The second measures the remaining error after recentering each group. Group means use observed outcomes only for this retrospective diagnostic. All predictions were fixed before recentering.

| Flow | H50 method | Mean-rate error squared | Centered Brier |
| --- | --- | ---: | ---: |
| Turb | Constant | .09718 | .10691 |
| Turb | Ridge | .04188 | .11815 |
| Turb | Increments | .02474 | .11831 |
| Turb | Projected | .02649 | .11883 |
| Jets | Constant | .05895 | .03796 |
| Jets | Ridge | .01665 | .04147 |
| Jets | Increments | .00571 | .03934 |
| Jets | Projected | .00624 | .03777 |

On Turb, the projected method's Brier improvement over ridge comes entirely from mean-rate error. Centered error worsened by .00069. Mean within-group AUROC was .511 for projection and .538 for ridge across all 18 groups. On Jets, only four of 18 groups had both outcomes. These four yielded mean AUROC .658 for projection and .620 for ridge. Held forcing accounted for 124 of the 125 Jets reversals. An individual-risk advantage across operating conditions remains unestablished.

An independent check recomputed both error components within each paired bootstrap draw. For the centered component, ridge minus projected was −.00069 [−.00452, .00311] on Turb and .00370 [−.00135, .00880] on Jets. Constant minus projected was −.01193 [−.01724, −.00628] and .00019 [−.00410, .00443] respectively. These post-hoc intervals condition on the same observers. To reproduce them, recompute the group-specific means and centered second moments with the same resampled start weights on each draw before differencing methods. Summing both components within each draw recovered the reported total-error intervals.

In Turb with weaker forcing, projected mean risk was .362 against .083 observed. Under increased damping its Brier was .274 against .255 for ridge. On Jets with held forcing, projected mean risk was .502 against .646 observed. Pooling conditions hides these errors.

## Phase intervention and new-observer checks

Both v5 exits were zero. The two rosters used source `284780ee99c903f0328e482cc15353dbd5797956`. The frozen reduction verified 12 phase and 10 transfer assignments. All had valid fits and outcome labels, with no recorded alarms. Both groups used the identical reducer and prefix code as the last six-condition replay.

### Scores at the two prefix lengths

Each cell gives Brier / MAE. The first four rows hold out the matched original observer. The last four rows use all three original observers for training and a single new one per flow for evaluation.

| Panel | Flow | Prefix | Ridge | Increments | Projected |
| --- | --- | ---: | ---: | ---: | ---: |
| Phase | Turb | 20 | .13030 / 1233.56 | .11986 / 1180.02 | .12106 / 1194.19 |
| Phase | Turb | 50 | .11403 / 1150.96 | .09972 / 1068.77 | .10037 / 1081.26 |
| Phase | Jets | 20 | .23361 / 610.57 | .15411 / 441.26 | .15540 / 442.11 |
| Phase | Jets | 50 | .18497 / 513.12 | .14559 / 408.81 | .14224 / 410.78 |
| Transfer | Turb | 20 | .15976 / 1051.69 | .15423 / 1024.12 | .15485 / 1033.43 |
| Transfer | Turb | 50 | .12548 / 911.25 | .11306 / 843.70 | .11525 / 852.34 |
| Transfer | Jets | 20 | .17468 / 381.76 | .11101 / 286.96 | .11242 / 296.35 |
| Transfer | Jets | 50 | .14184 / 329.78 | .11293 / 251.83 | .11405 / 252.67 |

For the three phase folds in index order, projected H50 Brier / MAE were .10850 / 1148.24, .10414 / 965.64 and .08847 / 1129.89 on Turb. The corresponding Jets values were .12551 / 371.66, .16494 / 416.77 and .13627 / 443.91. Both scores were below ridge on each phase fold. On the new Turb observer the H20 differences versus ridge were uncertain for both Brier [−.00256, .01187] and MAE [−4.43, 40.59].

### H50 comparisons

The table gives ridge minus projected and conditional paired-start intervals, followed by relative improvement over ridge.

| Panel | Flow | Brier difference [95%] | Relative | MAE difference [95%] | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| Phase | Turb | .01366 [.00667, .02077] | 11.98% | 69.71 [35.86, 103.58] | 6.06% |
| Phase | Jets | .04272 [.02466, .06082] | 23.10% | 102.34 [78.29, 126.70] | 19.94% |
| Transfer | Turb | .01023 [.00059, .01944] | 8.16% | 58.92 [27.10, 90.20] | 6.47% |
| Transfer | Jets | .02779 [.01245, .04302] | 19.59% | 77.11 [59.08, 95.29] | 23.38% |

The transfer contrasts against ridge went in the anticipated direction. Raw increments performed better on **all four** transfer point estimates. For increments minus projected the Brier differences were −.00219 [−.00448, .00005] on Turb and −.00112 [−.00593, .00381] on Jets. The respective MAE differences were −8.64 [−20.39, 2.62] and −.84 [−6.17, 4.50]. All four intervals include zero. On phase Turb, however, raw increments reduced MAE by 12.49 [2.47, 22.55] against projection.

### Group means versus individual forecasts

The first two columns of results give squared error in group means / centered Brier. The constant column gives centered error alone, equal to the group event variance. AUROC averages the projected model's scores over only the listed groups with both event classes. Groups are defined by held observer and condition.

| Panel | Flow | Ridge | Projected | Constant centered | Mean AUROC (eligible groups) |
| --- | --- | ---: | ---: | ---: | ---: |
| Phase | Turb | .02530 / .08874 | .01878 / .08159 | .07800 | .505 (6/6) |
| Phase | Jets | .04814 / .13683 | .01560 / .12664 | .11161 | .571 (3/6) |
| Transfer | Turb | .03759 / .08789 | .02420 / .09105 | .07495 | .402 (5/5) |
| Transfer | Jets | .05367 / .08817 | .02556 / .08849 | .07925 | .488 (2/5) |

On both new observers, the entire Brier advantage over ridge came from smaller mean-rate errors. Centered Brier **increased** by .00316 on Turb and .00032 on Jets. Relative to the centered constant, the increases were .01610 [.00897, .02320] and .00924 [.00128, .01714]. The results support sensitivity to operating conditions. They do not establish reliable risk ordering of individual starts.

### Directional checks and calibration failures

The following H50 contrasts use paired starts, the same interval draws as the score comparisons and the projected method. The phase panel compares held phase with held amplitude, two different interventions on the same original input. That contrast alone cannot isolate the effect of changing a single parameter. Transfer contrasts compare each named variant with base.

| Contrast | Measured quantity | Turb difference [95%] | Jets difference [95%] |
| --- | --- | ---: | ---: |
| Phase hold minus amplitude hold | Coherence | .00251 [.00117, .00388] | .17660 [.16240, .19103] |
| Phase hold minus amplitude hold | Predicted risk | .04051 [.01874, .06242] | .46994 [.43697, .50320] |
| Transfer phase hold minus base | Coherence | .00185 [−.00066, .00431] | .17066 [.14881, .19298] |
| Transfer phase hold minus base | Predicted risk | .00887 [−.01924, .03693] | .48199 [.43303, .53159] |
| Transfer weaker minus base | Early increment RMS | −.22507 [−.24581, −.20463] | −.07507 [−.07771, −.07250] |

The expected feature and Jets risk directions held in the point estimates. Turb's new-observer coherence contrast is compatible with zero. Neither the proxy nor its change gives a causal estimate of external work. On Jets the phase panel had 125/192 reversals with held phase versus 0/192 with held amplitude. The forecast means were .491 and .021. Transfer Jets held phase had 51/64 reversals against mean risk .505, and slow phase had 24/64 against .182. Transfer Turb with weaker forcing had 10/64 against .358. On transfer Turb, projected Brier was worse than ridge under both held and slow phase. These calibration and ordering failures limit the claim even where the pooled scores improved.

## Reproduction and uncertainty

From the simulation checkout use the frozen source directory on PYTHONPATH and one CPU thread. The positional group names are `lofo`, `phase` and `transportfit`. Each output must be new.

~~~bash
python -P -m scripts.reduce_wave10_risk_prefix lofo --out results/wave10_risk/prefix_lofo
python -P -m scripts.reduce_wave10_risk_prefix phase --out results/wave10_risk/prefix_phase
python -P -m scripts.reduce_wave10_risk_prefix transportfit --out results/wave10_risk/prefix_transfer
python -m pytest -q tests/test_wave10_risk_prefix_release.py tests/test_wave10_risk_prefix.py
~~~

The command checks all required exit markers before opening launch receipts and outcomes. The compressed `starts.npz` stacks the [numeric evaluation contract](WAVE10_RISK_PREFIX.md) in plan order. The manifest binds each split to its jobs, controller weights, predictor digest, source and array hashes. Its endpoint order is Brier at 20 and 50 followed by MAE at 20 and 50.

For each endpoint use 20,000 paired multinomial resamples of start IDs within each fixed fold, retaining every variant and method of a sampled start together. Use seeds 991371 on Turb and 991372 on Jets. Report the 2.5th and 97.5th percentiles of the paired score difference. Do not drop invalid assignments. A separate 20,000-draw bootstrap of whole folds is a sensitivity analysis. With three folds and overlapping training sets, it has very limited support. It is undefined for one held observer. Neither procedure refits models. These are descriptive uncertainty summaries without multiplicity-adjusted testing.
