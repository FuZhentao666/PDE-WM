# Separating the random streams in the early Turb feedback screen

Recorded 20 December 2026, China Standard Time, before running either correction. This note is retrospective with respect to the original results. It changes no endpoint, method choice, sign test or confirmation result.

## What happened

At commit `536d8e48abdde554018af415c83b9640bf663e45` the eight development-only feedback fits all used Turb dataset 42, training label 101, and 256 successive updates of eight periods. Every eight updates start a new simulated training batch of 32 trajectories. For batch $i=0,\ldots,31$ the code seeds the CPU generator for the initial training indices and observation noise with $b+i$, where $b=101690100$. In the same batch it seeds the CPU generator for the forcing schedule with $b+i+17$. Thus 15 seeds used for the drive are reused for later indices and noise. The within-batch streams are different. The generated quantities have different distributions and shapes. Overlap of generator states at initialization does not imply identical physical inputs. All eight fits deliberately use the same sequence. There are 15 distinct conflicts in that sequence.

These fits use simulator-based feedback variants on development data. None of their updated weights supplies a primary controller. The original supervised continuation procedure has eight shards per dataset and therefore no such overlap between a shard index and an index shifted by 17. Check the rest of the seed plan separately. A check for unique initial fields would not by itself detect reuse of a generator state.

## Locked correction

Retain both original receipts of every pair, every previous failed attempt and the development weights. Reuse the exact warm states, train split, simulator and optimization code from the original revision. Keep the existing scratch initialization when applicable. Apply two changes separately. Both leave 49 of the 64 original seed assignments intact and all 64 resulting seeds distinct within the corrected schedule.

| Correction | Batches with a different stream | New seed |
| --- | --- | --- |
| drive | Forcing only, $i=0,\ldots,14$ | $b+49+i$ |
| sample | Initial index selection and noise only, $i=17,\ldots,31$ | $b+64+(i-17)$ |

For each correction repeat the original direct feedback variants policy1, policy8, scratch8 and onpolicy, and state and contrast variants policy8 and joint8. Use training scale 0.5, all 256 updates and only the terminal weights. Each of these 16 follow-up assignments includes training and one evaluation panel. Keep the original panel of four ordered scales 0.1, 0.25, 0.5 and 0.75, 32 Turb development starts, multiple jumps and 500 decisions. Check the identity of the original data, anchor, warm start, observations, forcing, masks, ordered starts, untreated trajectory and costs. Check the first 32 batches of input digests against the unmodified calls, allowing differences only in the specified fields. An engineering failure is retained and may be retried without altering the design. Never regenerate an existing valid fit.

Read the effects only when the full assignment has been accounted for. Preserve every invalid cost, alarm and loss. Compare all three assignments by method and scale at 20, 50, 100, 200 and 500 periods. Show raw cost, mean gain, lower-tail gain, adverse fraction, time of first failure, and gain and risk differences against the original. Report descriptive intervals using 20,000 paired draws over the 32 starts and seed 20261217. No interval describes variability over training. Missing required costs invalidate unconditional averages. There is no directional test.

Only a single training label is available. These interventions also change random draws. Any observed sensitivity therefore combines changes in dependence with ordinary sensitivity to training samples. Neither comparison estimates the effect of dependence alone. Do not promote a variant or revise a registered test from these results. The 16 corrections belong to a separate development ledger and are excluded from the 40,520 assigned study jobs.

## Reproduction on the original inputs

Use a source export of 536d8e4 containing pde_wm and scripts, the original study root with its data and job receipts, and the correction driver's own version. The preparation step runs without accelerator visibility. Execute the pilot commands separately on two cards. Once those receipts pass, run the last command on eight distinct devices, using a different slot from 0 through 7 for each. All processes share one output directory. Each process should see only its assigned accelerator.

~~~bash
python scripts/replay_wave10_dev_streams.py --frozen "$ORIGINAL" --revision "$DRIVER" --out "$OUT" --prepare
python scripts/replay_wave10_dev_streams.py --frozen "$ORIGINAL" --revision "$DRIVER" --out "$OUT" --pilot --shard 0 2
python scripts/replay_wave10_dev_streams.py --frozen "$ORIGINAL" --revision "$DRIVER" --out "$OUT" --pilot --shard 1 2
python scripts/replay_wave10_dev_streams.py --frozen "$ORIGINAL" --revision "$DRIVER" --out "$OUT" --shard "$SLOT" 8
~~~

The driver replaces only the training input provider and the storage of the terminal observer. The pilot covers the one-period truncation and the scratch model, with one of the two stream changes on each. Pilot tasks remain in the full design. A successful training checkpoint survives a subsequent evaluation exception. The private folder retains attempts, PIDs, actual batch calls, models and full traces.

Use driver commit b98f51f57fd735d57c3f6e7b68cef286de9b2b1d. The digest of all preflight inputs is 28055d99b9cb3ff7b8531a371e9ec36e8edcad86216ec435a2795b0fd2c0735e. Export once with `python scripts/summarize_wave10_dev_streams.py --private "$OUT"`. All subsequent rebuilds use `python scripts/summarize_wave10_dev_streams.py` with the archived records.

## Measurements

Each cost includes effort. Gains and both tail measures are percentages relative to the matched zero trajectory. Worst10 averages the four smallest gains out of 32. CVaR10 uses the smallest three and one fifth of the fourth, divided by 3.2. Changes subtract the original estimate from the revised one, including for cost and alarm fractions. Each interval uses the same bootstrap indices on both sides. The tails are computed inside each draw before taking the difference. Endpoints and contrast rows with missing required values remain empty. A missing gain counts as adverse and as a failure. A recorded alarm counts by its first observed period, including an event exactly at the endpoint. In first_events.csv, −1 denotes no recorded event through 500. The event called nonfinite concerns the numerical monitor. Invalid separately counts unavailable gains. Failure counts their union with the physical and latent monitors. Discordance lists both switches in each pair. These are conditional checks on individual trajectories. No estimate is pooled over the three runs or used as a new test.

## Paired development results

All 16 assignments passed on the first attempt. The [ledger](../results/wave10_archive/dev_streams/ledger.csv) identifies the original fits and both corrections. Each entry in the table counts configurations with positive **mean** gain out of 32. The last column counts negative gains among the 1,024 overlapping configuration and start pairs at 500.

| Training schedule | 20 | 50 | 100 | 200 | 500 | Losses at 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 32 | 31 | 2 | 0 | 0 | 931 |
| Forcing replaced | 32 | 32 | 2 | 0 | 0 | 923 |
| Sampling and noise replaced | 32 | 31 | 2 | 0 | 0 | 924 |

Every mean was negative by 200. At 500 every configuration lost on a majority of starts. All costs were available with no physical, latent or numerical alarms. In the forcing comparison 41 pairs acquired a loss and 49 ceased to have one. For sampling the counts were 38 and 45.

![All 480 estimates of gain, and mean versus tail changes at 500](../results/wave10_figures/dev_streams.png)

The [changes](../results/wave10_archive/dev_streams/changes.csv) in mean gain at 500 ranged from −4.63 to +2.81 points after replacing the forcing stream, and from −3.06 to +3.93 after changing sampling. One of the 64 individual paired 95% intervals excluded zero, for contrast/joint8 at scale 0.25 with the forcing correction, −4.63 [−8.74, −0.93]. The largest absolute change in the lower tenth occurred for direct/onpolicy at scale 0.5 with corrected sampling, +20.81 [1.04, 27.36] points. Its mean changed by +3.81 [−1.04, 8.78] points. These are descriptive extremes without multiplicity adjustment. Every interval conditions on the one realized fit per variant and schedule. Replacing a stream also changes the data consumed in training, so the paired check cannot attribute the differences solely to shared randomness.

The independent reader in the seed audit archive reproduced 480 configuration endpoints across horizons and 1,320 paired summaries from the trajectory records. Windows and Linux produced identical bytes in all five CSV tables. The JSON metadata agree after parsing. See [the other seed audit](WAVE10_CG_EPOCHS.md) for a separate collision across external studies. Both evaluations reuse previously inspected starts.
