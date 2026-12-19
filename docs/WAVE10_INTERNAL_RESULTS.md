# The primary observer and the long-run reversal

The [locked internal protocol](WAVE10_INTERNAL_PREREGISTRATION.md) generated 22,187 crossed jobs and 3,520 jobs for refitted blocks. All 25,707 are present. The first release on 19 December followed complete layout, withdrawal and harmonic-array evaluation. The [audit of the 53 tests](../results/wave10_archive/replication/independent_checks.json) reconstructs all 1,696 block events from the trajectory records. The storage checks verified the identity of the 111 generated banks. Nineteen timestamp changes in 2,148 checks did not alter the bytes.

![Every primary comparison](../results/wave10_figures/confirmation.png)

## What did the loss change?

C and S share the observer, input stream, weights at initialization and feedback readout. C gives actuator directions more weight in the loss. D directly predicts the actuator readout, removing the state head and auxiliary penalty. FIR has a different history representation. The four use the same simulator-extended training coverage. See [design](WAVE10_METHOD_DESIGN.md).

The magnitude columns below show mean paired differences in percentage points of untreated cost. Brackets use crossed resampling with the wider primary quantiles $0.025/12$ and $1-0.025/12$. These intervals are descriptive. For the separate 32-block study, a single invalid start or detected alarm on any required path loses that block. A tie also loses. At least 26 wins are needed for the original family of 53 tests. A 191-comparison sensitivity needs 27. The original family has 31 passing tests. Seven of the twelve primary contrasts pass under either count rule.

| Task | Reference for C | Crossed difference and widened interval | Mean difference across 32 blocks | Valid wins |
|---|---|---:|---:|---:|
| KS | Zero | 97.233 [97.174, 97.291] | 97.213 | 32 |
| KS | S | 0.004 [−0.023, 0.027] | −0.004 | 14 |
| KS | D | −0.022 [−0.057, 0.017] | −0.012 | 9 |
| KS | FIR | 0.849 [0.544, 1.775] | 0.682 | 32 |
| Jets | Zero | 52.159 [50.967, 53.341] | 52.741 | 32 |
| Jets | S | 1.408 [0.287, 2.552] | 1.422 | 32 |
| Jets | D | 0.267 [−0.821, 1.572] | 0.310 | 20 |
| Jets | FIR | 5.140 [4.135, 6.017] | 5.119 | 32 |
| Turb | Zero | unavailable | unavailable | 0 |
| Turb | S | unavailable | unavailable | 31 |
| Turb | D | unavailable | unavailable | 11 |
| Turb | FIR | unavailable | unavailable | 31 |

The [source table](../results/wave10_archive/overview/primary.csv) includes absolute savings, pointwise intervals, leave-one-dataset-out ranges, intervals conditional on fit labels, counts, exact tails and simultaneous lower limits. The [390 fit summaries](../results/wave10_archive/overview/by_seed.csv) keep a fixed estimator at one fit per dataset. The separate [path risk summaries](../results/wave10_archive/replication/policy_effects.csv) and [contrasts](../results/wave10_archive/replication/comparison_effects.csv) use entire blocks.

The most informative matched loss effect is on Jets. Direct prediction is a strong alternative there. On KS, all three recurrent rules exceed 97% mean gain but their paired differences are tiny. In Turb, C improves more often than S and FIR while still losing to zero. None of the three tasks clears the valid-win threshold for C versus D. The evidence does not support a general methods advantage.

## Exactly what is missing?

* The crossed Turb panel has 9,357 adverse C outcomes among 10,240 fit-by-start cells. The controlled trajectory at dataset 310049, training label 229, zero-based start 4 has physical, numerical and latent alarms at decisions 384, 385 and 386. One invalid controlled cost makes all four unconditional primary differences unavailable. Every zero cost in this panel is valid.
* The independent Turb panel has 7,438 adverse C outcomes among 8,192 starts. This time it is the **untreated** path in block 11 at dataset 512520, training label 623, zero-based start 41 that fails. Physical and numerical alarms occur at decisions 435 and 436. The empirical adverse fraction is 90.80% [90.01, 91.58] with a whole-block interval. The affected block loses all four comparisons. No imputation or mean over selected survivors is used.
* At half the integration step, the crossed Turb C comparison with zero is finite on all cells. Its gain is −19.28% [−20.68, −17.92], the adverse rate is 92.04% and CVaR10 is −44.03%. This is the registered sensitivity. No integrated refinement replaces an original result. Across all registered 500-step panels, a supplementary [finite-growth alarm](../results/wave10_archive/integration/exposure.csv) flags 125 further entries counting repeated controls. It changes none of the [53 vote totals](../results/wave10_archive/integration/replication_sensitivity.csv).

## Consequences of continuing a locally beneficial policy

All three Turb events replicate. In 31 of 32 independent blocks a majority of starts have positive cumulative immediate savings from the same state and negative 500-step gain. In 31 blocks the policy helps through decision 50 but stopping the commands there leaves a negative final gain. In 30 blocks the period from cuts 50 to 250 has positive mean immediate savings but extending the active prefix from 50 to 250 worsens the final result. KS and Jets have zero valid wins in each of these three reversal tests. The [vote table](../results/wave10_archive/replication/sign_tests.csv) also includes every projected-action, shifted-array and load-filter comparison.

The extension from 50 to 250 in Jets yields 19.70 points of net savings in the independent study. Immediate savings account for 0.28 points and downstream savings for 19.42. In KS the corresponding values are 41.65, 0.18 and 41.47. Even a correct sign on each immediate comparison gives little information about the magnitude. See the [withdrawal terms](../results/wave10_archive/replication/withdrawal_effects.csv), the [paired event ledger](../results/wave10_archive/replication/batch_events.csv) and the [telescoping identity](WAVE10_ACTUATOR_THEORY.md).

## Recheck

~~~bash
python scripts/check_wave10_signs.py
python scripts/plot_wave10_confirmation.py
python scripts/build_wave10_review_packet.py
~~~

The metadata-minimized reader requires only NumPy once extracted. It recomputes the main comparisons and risk rows using the paired costs and first alarms. It cannot verify the upstream simulator, training, raw fields or novelty. Full public inputs for the numerical audit are accessible through the [release manifest](../results/wave10_manifest.json).

## Sensitivity to unavailable endpoints

The [finite-record upper bound](WAVE10_COMPLETION.md) holds all valid endpoints fixed. Even assigning both unavailable ratios the most favorable possible gain in their respective studies leaves C below −19.38% in the crossed Turb study and below −18.71% in replication. This post hoc argument neither fills the missing scores in the primary analysis nor covers a change of integrator that could move every endpoint.
