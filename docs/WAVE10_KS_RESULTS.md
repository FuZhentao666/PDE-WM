# When KS reconstruction and control disagree

[Registration](WAVE10_KS_BLOCKS_PREREGISTRATION.md) · [32 events](../results/wave10_archive/ks_blocks/sign_tests.csv) · [paired means](../results/wave10_archive/ks_blocks/paired.csv) · [action branches](../results/wave10_archive/ks_block_branches) · [analytic benchmark](../results/wave10_archive/ks_analytic)

## What survived the independent test

Across 32 new dataset and training pairs, four tests support an eight-frame FIR controller against selected six-step planners. One more test supports a specific reversal between field error and control. None support the proposed carry reversal, refit interaction, optimizer-only interaction or recursive control claim. The four FIR tests survive a sensitivity correction over both 187 and 191 directional events. The reversal does not. It would be misleading to present a generic benefit of retaining the recursive complement.

The registered study closed 3,296 assignments with 83 policies and 372 paired contrasts per block. Each block has 256 common starts and 500 decisions. This gives 339,968,000 evaluated periods. There are 3,153,920 plan checks at the five specified times across the 77 MPC arms. The evidence comprises a full cost and state-intervention replay, a sampled plan check and an initial-state response calculation. Endpoints are held fixed across all comparisons. The new inputs differ from the earlier crossed and replication panels.

All event conditions must hold in the same independent block with a clean untreated arm and clean compared policies. An alarm, missing score or tie counts against success. Alarm counts below are for blocks, with possible overlap across events. The exact one-sided binomial tests at 0.5 require at least 25 wins for a family of 32 at 5% family error. Broader sensitivity requires 27. The count is a statement about the probability of joint block success. It does not estimate a difference in mean return.

| Event at H500 | Wins of 32 | Alarmed blocks | Adjusted p in family of 32 |
|---|---:|---:|---:|
| FIR beats all four carry planners, C | 28 | 2 | 0.000309 |
| FIR beats all four privileged-complement planners, C | 28 | 0 | 0.000309 |
| FIR beats all four carry planners, S | 27 | 3 | 0.001809 |
| FIR beats all four privileged-complement planners, S | 29 | 0 | 0.000041 |
| pH with C, zero complement raises gain and both field errors | 26 | 0 | 0.008561 |

The remaining 15 reversal tests reach at most 24 wins. All eight **carry** joint reversals have zero wins. Of the eight refit tests the highest count is 23. Planner-only interaction succeeds on 20 and 17 blocks with C and S. Ordinary recursive Linear at penalty 10 succeeds on 20 blocks with a joint refit and two with a change confined to optimization. The mean gain of the refit is +6.02%, with 38.12% adverse starts. The initial recursive Linear has −30.11% and the planning-only change gives −40.62%. On the different history feedback design, DMDc with a Kalman filter and LQR gives +33.12%.

## Which complement and which plan?

The observer state is a row r, the action readout is W and P projects onto the column space of W. Replacing r by rP leaves rW unchanged. Whole supplies r to MPC. Zero supplies rP. Carry adds the recursive posterior in the complementary subspace and writes the result back. The privileged variant adds the corresponding component of the true projected field. It still uses an estimated readout and the same finite-horizon model and optimizer. It does not supply an optimal command. Each policy subsequently receives observations from its own path.

For pH with C at the default penalty, deleting the complement increases first-state relative L2 from 0.373 to 0.508, and the mean over the two policies' own histories from 0.707 to 0.782. Gain rises from 75.36% to 89.09%. The paired differences are +0.135 [0.132, 0.138], +0.076 [0.048, 0.105] and +13.72 [9.04, 19.30] points. The first-state comparison shares the true field. The history comparison also reflects a change in visited states. The profiles below have C as observer and use the original penalty. Gain is the mean percentage of untreated cost saved.

| MPC model | Whole | Zero complement | Carry | Privileged complement | Refit whole | Refit carry |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 74.43 | 89.09 | 39.94 | 93.12 | 88.22 | 87.61 |
| Free | 75.09 | 89.13 | 62.50 | 93.10 | 88.30 | 87.69 |
| pH | 75.36 | 89.09 | 75.34 | 93.03 | 88.23 | 87.53 |
| GRU | 79.25 | 85.49 | 72.10 | 93.78 | 86.20 | 86.46 |

A finite mean can coexist with failure. For example, Linear carry with C has a 5.85% latent alarm rate. The seven policies with unavailable unconditional H500 means lose 5,000 scores in total across repeated policy evaluations. Counts include Free shadow with C (651) and S (730), Free carry with S (256), ordinary recursive Free (2,142 and 1,057) and ordinary recursive pH (144 and 20) in default and refitted order. Across all 83 policies, the union of monitored alarms and invalidity totals 7,698 policy-start records. These are not independent starts. See [alarm records](../results/wave10_archive/ks_blocks/first_alarm.csv) and [block rows](../results/wave10_archive/ks_blocks/policy_blocks.csv).

## Same-history evidence and identification sensitivity

The assignment-level six-period mixed derivative at the common starting fields separates a readout-preserving direction from a direction irrelevant to planning. For the default linear identification penalty of 0.0001, the mean Frobenius norm fraction of the response outside P is 0.997 for the anchor and 0.312 for the plant. Their full cosine is 0.067. At 0.001 it is 0.164. At 10 it reaches 0.813 and the anchor fraction drops to 0.349, yet the ordinary recursive controller still has modest gain. Mean validation error is 0.0328, 0.0329 and 0.0445 respectively. The response comparison concerns a local mixed derivative at zero action. Re-estimation also affects propagation, covariance and model fitting.

The subsequent whole-versus-carry audit uses 512 matched pairs, each with two recorded histories and 13 probe times. For each pair of plans it keeps the field, measurements, past actions and warm start fixed. After the shared first time, pH with C at 0.0001 gives +0.224 [0.138, 0.326] spatial RMS error for carry minus whole, alongside +0.0477 [0.0128, 0.0781] lower physical cost per period over the next six steps. At 0.001 the differences are +0.0291 [0.0208, 0.0384] and −0.0209 [−0.0351, −0.0059]. This is a short open-loop comparison conditional on two policies' histories. The pH/C full gain difference for carry at the default is only −0.02 points. The branch observation does not rescue its failed reversal test.

The audit spans 131,072,000 history periods and 3,407,872 probes. Seven pairs include alarms affecting 1,756 policy-start records. Free with S at 0.0001 has 514 incomplete probes on dataset 874231, training label 1741. Its affected means and intervals are withheld. Extreme finite errors remain visible on symmetric log axes. In 159 squared-contrast expansions the floating addition failed the original tolerance. Each was rechecked using exact rational arithmetic on the stored binary inputs, including a termwise rounding check. The largest absolute discrepancy was 0.01914 and the largest discrepancy normalized by the squared sum of absolute error components was 8.27e−17. All estimates use the direct squared error. No paths or policies were removed.

[Default probes](../results/wave10_figures/ks_branches_4.png) · [refit probes](../results/wave10_figures/ks_branches_3.png) · [audit totals](../results/wave10_archive/ks_block_branches/validation.json)

## How much is left for learning?

The [analytic benchmark](WAVE10_KS_ANALYTIC.md) shares starts, noise, eight sensors and the direct policies' action limit. It adds six nonzero controls with no demonstration fitting. Each has access to selected physical information. The Fourier readout estimates the constant and three sine/cosine pairs. The LQR uses a known linearization and the affine tracking offset additionally uses the known static forcing. The shuffled negative control reuses another start's actions and is excluded from deployable rankings.

| Policy | H500 gain (%) | Fractional lower CVaR10 (%) |
|---|---:|---:|
| C | 97.213 | 96.370 |
| S | 97.217 | 96.369 |
| D | 97.220 | 96.369 |
| FIR | 96.556 | 94.557 |
| Periodic interpolation | 95.964 | 94.633 |
| Fourier | 96.854 | 96.339 |
| Fourier LQR | 97.284 | 96.687 |
| Affine tracking LQR | 97.426 | 96.854 |

Tracking trails D by 7.35 [7.18, 7.52] points after 20 decisions and by 0.46 [0.44, 0.49] at 200. It leads by 0.207 [0.194, 0.219] at 500. The raw saving at the last horizon is 2.285 [2.144, 2.424]. Static cancellation alone gives 34.32% and shuffling gives 31.30%. Stationary KS is highly controllable under these specific sensors, action limits and known physics. The analytic comparison is descriptive. Its small late advantage and stronger prior make it inappropriate to claim a general learned-control advantage.

All continuous intervals above use 20,000 whole-block percentile resamples with seed 20261217. The analysis keeps repeated policies, model labels and starts together. The [analytic figure](../results/wave10_figures/ks_analytic_independent.png) shows the early cost and the late rate. The script sequence is `summarize_wave10_ks_blocks.py`, `check_wave10_ks_signs.py`, `audit_wave10_ks_block_branches.py` and `summarize_wave10_ks_analytic.py`, each under `scripts/` and run with Python. The matching plot scripts use the independent split.
