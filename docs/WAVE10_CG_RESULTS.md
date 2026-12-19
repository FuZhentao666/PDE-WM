# Independent ControlGym blocks

The [locked external protocol](WAVE10_CG_BLOCKS_PREREGISTRATION.md) finished with 2,112 assignments and no retry. There are 96 data banks, 480 dynamics fits, 288 observer fits, 96 deterministic FIR fits and 1,152 official simulator evaluations. The 24,576 distinct evaluation starts support 294,912 controlled rollouts plus the zero references. All were assigned before this series was inspected. The [prior nine comparisons](../results/wave10_archive/evidence/external.csv) used three datasets per task and shared fit labels. This follow-up uses 32 independent data, fit and test blocks per task. It does not replace their estimates.

## Three original questions

The table uses the post-transition project cost at H100. Half linear applies the same fixed output law as the decision-trained observers to an adaptive linear estimate. The contrast (C) and state (S) observers differ in loss. Direct (D) also changes the output. A positive difference favors the first arm. The earlier interval includes a nine-comparison correction. The new intervals are descriptive 95% paired percentiles from 20,000 resamples of whole blocks. The final column uses the official pre-transition ControlGym objective, with its own zero denominator.

| Task | Difference | Earlier crossed pp | Independent pp | Forward / reverse valid blocks | Native pp |
|---|---|---:|---:|---:|---:|
| Burgers | D − Half linear | 17.29 [7.79, 26.38] | 10.21 [7.05, 13.42] | 29 / 3 | 10.12 |
| Burgers | C − S | 17.05 [2.10, 38.46] | 16.99 [11.40, 22.62] | 28 / 4 | 16.68 |
| Burgers | D − Zero | 60.56 [49.23, 67.27] | 53.77 [50.45, 57.07] | 32 / 0 | 52.00 |
| Allen–Cahn | D − Half linear | −2.56 [−3.00, −2.20] | −2.42 [−2.47, −2.37] | 0 / 32 | −2.20 |
| Allen–Cahn | C − S | −0.22 [−0.50, 0.02] | −0.17 [−0.23, −0.12] | 7 / 25 | −0.18 |
| Allen–Cahn | D − Zero | 5.85 [5.42, 6.27] | 6.04 [5.98, 6.11] | 32 / 0 | 5.90 |
| KS | D − Half linear | 4.97 [−1.50, 10.78] | 9.78 [5.51, 14.43] | 28 / 4 | 9.83 |
| KS | C − S | 8.99 [−4.84, 22.96] | 11.45 [7.57, 16.04] | 29 / 3 | 11.27 |
| KS | D − Zero | 1.39 [−4.47, 7.55] | −0.34 [−3.11, 1.99] | 19 / 13 | −0.11 |

![All 27 block effects and 54 directional counts](../results/wave10_figures/cg_blocks.png)

A valid win is a strict positive mean difference over the block's 256 starts, without a common alarm in the two arms or untreated reference. Both orders must earn their own wins. The exact one-sided tests against probability one half, corrected over 54 directions, require 26 wins out of 32. Seventeen passed. All 17 also pass the 155-event sensitivity. The [independent tally](../scripts/check_wave10_cg_signs.py) reconstructs all 1,728 events from the compressed simulator records. It checks the full assignment hash and does not import the study estimator.

## Interpreting the controls

- **Burgers.** D achieved 53.77% gain with a worst-decile mean of 46.42%. The half linear feedback achieved 43.56%, whereas linear MPC achieved −49.78%. Adaptive pH improved on fixed pH in 29 blocks. Both pH means were negative (−50.55% and −64.49%). Linear MPC beat adaptive pH in 27 blocks. A favorable filter comparison alone says little about the entire controller.
- **Allen–Cahn.** Linear MPC and pH both achieved 31.11% at two decimals. D achieved 6.04%, half linear 8.47% and FIR 6.21%. FIR beat D in 26 blocks and C in 31. The frequency of S beating C fell one block short of the threshold despite a negative descriptive interval for C minus S.
- **KS.** D beat half linear and FIR in 28 and 27 blocks. Its mean cost was 150.76 versus 150.27 for zero, its mean gain was −0.34%, its mean block CVaR was −5.44%, and 3,749 of 8,192 individual gains were adverse. D's block gain ranged from −28.28% to 10.99%. C and S saved −3.25% and −14.70%, respectively. The comparison of training objectives is favorable despite both negative means. No controller ranking here can stand in for improvement over zero.

## Failures and scope

In KS, Free and low-rank Free had 30 and 34 invalid costs in 17 and 18 blocks. Their unconditional gains, tail means, and paired effects needing those costs are unavailable. Physical alarms hit 3 and 2 paths respectively. Free and low-rank Free had 3,828 and 3,900 monitored latent alarms. Standard and fixed pH had 8 and 39 physical alarms. With common alarms, pH and Free beat each other in 5 and 9 blocks. Adding the method-specific latent or output thresholds leaves zero valid wins in both orders for this pair and changes no other win count. The 17 passing directions remain the same. Neither Burgers nor Allen–Cahn had common alarms. All failures stay in risk denominators.

The external runs use partial noisy observations and the official reset families. Allen–Cahn and KS initial fields vary along one direction each. External KS uses the first 100 decisions of a native 500-decision episode. It differs from the internal stationary KS task. All estimands are conditional on these generators, the fixed training budgets and the feedback scaling. They give no general ranking across PDEs.

## Inspect the numbers

[All directions and simultaneous probability bounds](../results/wave10_archive/cg_blocks/sign_tests.csv) · [Block votes](../results/wave10_archive/cg_blocks/events.csv) · [Per-block costs and risks](../results/wave10_archive/cg_blocks/policy_blocks.csv) · [Paired differences](../results/wave10_archive/cg_blocks/paired.csv) · [Protocol hashes and trajectory records](../results/wave10_archive/cg_blocks/manifest.json).

```sh
python scripts/reproduce_wave10.py --partial --statistics --only cg_blocks
```
