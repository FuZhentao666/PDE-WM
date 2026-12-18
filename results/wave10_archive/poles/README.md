# Feedback direction under fixed development fits

**Question.** A filter that subtracts the estimated response of the previous command feeds its own output into future decisions. Do high proposed gains or the correction path better explain a large finite increase in vorticity? We vary them independently. The [analysis](../../../docs/WAVE10_FEEDBACK_LIMIT.md) explains why the distinction matters even when all deployed actions are bounded. This study uses development data. The [separate refit study](../../../docs/WAVE10_RETURN_PREREGISTRATION.md) locks its own events and utility comparisons.

![Feedback direction and finite growth events](../../wave10_figures/feedback_development.png)

## Assigned comparisons

Use the fixed cosine-grid matrices from training population 42. W uses nominal moments and E uses supervision from the load. Across Jets and Turb each uses the same 64 starts from each development bank 42 and 202709. For each task, starting bank and readout, simulate 22 arms in a single 500-period block at half and quarter substeps. The physical periods stay fixed. This gives 16 jobs, 11,264,000 period records and 256 distinct initial fields across the two environments. Every cell in the table below counts **512 records**, with both filters evaluated on the same starts. There are no independent-fitted-model intervals from these data.

Let the first real unit-root gain be g*. A uniform intervention uses an output multiplier o times g*, with the nominal response rescaled by r/o. Thus r controls the previous-command contribution in the unsaturated recurrence. For the directional intervention fix o at 1.2 and contract one mode in command space by one third. The two changes have the same matrix norm. Equal realized effort or equal activations are not imposed. The restricted model explains a unit root but cannot forecast the exact failure time in the driven, nonlinear simulations.

Each entry gives the number with at least one **finite growth excess / nonfinite module / held command preceding excess**. An excess is a positive RMS increment above 101% of the conservative allowed input magnitude integrated over one control interval. A held command has an absolute signed mean exceeding 2 over four consecutive projections on the leading direction. A held command and an excess in the same period do not count as preceding.

| Treatment | Half step | Quarter step |
|---|---:|---:|
| o = r = 0.80 | 0 / 0 / 0 | 0 / 0 / 0 |
| o = r = 1.00 | 0 / 0 / 0 | 0 / 0 / 0 |
| o = r = 1.01 | 0 / 0 / 0 | 0 / 0 / 0 |
| o = r = 1.05 | 193 / 189 / 127 | 76 / 66 / 73 |
| o = r = 1.10 | 430 / 427 / 410 | 277 / 266 / 277 |
| o = r = 1.20 | 509 / 509 / 509 | 465 / 456 / 465 |
| o = 0.80, r = 1.20 | 512 / 512 / 512 | 508 / 507 / 508 |
| o = 1.20, r = 0.80 | 0 / 0 / 0 | 0 / 0 / 0 |
| Contract leading | 0 / 0 / 0 | 0 / 0 / 0 |
| Contract perpendicular | 509 / 509 / 509 | 466 / 461 / 466 |

The intervention separates output gain from return strength within this simulator. It also shows why neither a unit crossing nor a held command alone identifies numerical failure. At 1.01 the four fits remain finite across both refinements, yet mean Turb gain ranges from −1.67% to −0.53%. At 1.05 and half step, 66 of the 193 finite excesses occurred without a strictly preceding held command. At 1.20 every finite excess had a preceding held command, and the finer solver reduced the count. For o = 1.20 and r = 0.80, half-step mean gains are 31.18% and 31.11% for Jets W and E and 13.74% and 14.10% for Turb W and E. These statements concern the same two filters at the sampled points. The full controller, closed-loop PDE and numerical integrator all enter this comparison.

## Rebuild from the public records

```sh
python scripts/export_wave10_poles.py --verify
python scripts/verify_wave10_poles.py
python scripts/summarize_wave10_poles.py
python scripts/plot_wave10_feedback.py
```

- [Coefficients](coefficients.json), [unit-root checks](algebra.json) and [directional controls](poles.csv) encode four fits, randomized algebra checks, recurrence diagnostics and steady-command witnesses.
- [Records](records.jsonl.gz) preserve episode outcomes and validation receipts. [Validation](validation.json) covers 9,549,086 finite action reconstructions with maximum absolute difference below 4.0e−7. The other steps remain in their original treatment histories. A fresh numerical replay requires the simulator, original input banks and raw streams.
- [Per-bank data](development.csv) and [paired changes](contrasts.csv) include five horizons. [Timing](timing.csv) gives counts, first-event times and strict precedence for each flow, fit, refinement and intervention. Missing full-sample gains remain blank whenever an endpoint is invalid. No replacement policy fills a failed suffix.
