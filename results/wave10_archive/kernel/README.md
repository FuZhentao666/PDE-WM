# Complementary KS state interventions

These are development results on two datasets, three paired learned observer labels and 64 starts per dataset. The 384 outcomes in each cell share 128 initial states. Linear is fitted once per dataset. The observer still varies by label. The reference route is explained in the [study design](../../../docs/WAVE10_KS_COMPLEMENT.md). All treatments and failed hypotheses are retained.

- [Per fit and dataset](by_seed.csv) gives 288 rows. Six estimates feed each frozen model. Each of the 96 prior whole and carry controllers appears as a linked endpoint of one of the new zero-complement runs.
- [Arms](arms.csv) includes gain, unnormalized costs, tails, alarms, field error and the squared gradient decomposition. [Comparisons](pairs.csv) contains 180 paired contrasts. A savings or gain difference above zero favors the left arm. For errors and adverse events a positive difference denotes a larger value under the left arm.
- [Local derivatives](response.csv) reports the physical solver and linear anchor for 128 initial fields. Use horizon 6 and actions 48 for the full six-period comparison. Actions 8 at horizon 6 refers to the first action only.
- [Manifest](manifest.json) covers 192 new closed-loop jobs and two derivative calculations. The [compressed records](records.jsonl.gz) hold all path costs, diagnostics and provenance, including nested endpoint copies. Decode with the records iterator in [the export module](../../../scripts/export_wave10_kernel.py). The release index counts original endpoints only in the main ledger.
- [Validation](validation.json) counts 9,216,000 periods and 92,160 optimizer checks. No invalid gain or physical, latent or numerical event was observed across the 18,432 dependent policy paths. There was one negative result at path level. Thresholds are diagnostic.

To rebuild the tables and [figure](../../wave10_figures/ks_complement.png) from the release, run the following from the repository root.

~~~sh
python scripts/summarize_wave10_kernel.py
python scripts/plot_wave10_ks.py --only kernel
~~~

The crossed intervals use 20,000 paired resamples. The two data clusters give very limited support for population inference. Each policy produces its own post-action states. The on-policy error cannot establish which observer would be more accurate on the same inputs. The [fresh block study](../../../docs/WAVE10_KS_BLOCKS_PREREGISTRATION.md) adds a separate requirement on the common first frame.
