# Linear KS identification sweep

[Study and findings](../../../docs/WAVE10_KS_REGULARIZATION.md) · [figure](../../wave10_figures/ks_regularization.png)

The grid has two independent development datasets, each with 64 shared starts. Linear identification is deterministic within each dataset. Each learned observer has three training labels. Power q denotes the penalty 10 to the q on the unnormalized sum of squared residuals, including the intercept. The two ordinary feedback rows at q = −4 are the same controllers. They contribute only one observation per dataset.

| File | Contents |
|---|---|
| [Manifest](manifest.json) and [records](records.jsonl.gz) | Two calibrations and 196 new evaluations. Read using the records iterator in [the export script](../../../scripts/export_wave10_ridge.py). The 26 historical controllers are joined by experiment identity from the main ledger. |
| [Sensitivity](sensitivity.csv) | All 16 data and penalty combinations. Physical derivatives are shared with the [complement audit](../kernel/README.md). |
| [By seed](by_seed.csv) | 224 rows, 222 distinct controller runs. The two shared references carry an explicit flag. |
| [Arms](arms.csv) | 48 conditions with descriptive means, failures, unconditional tails and crossed intervals. |
| [Pairs](pairs.csv) | 95 contrasts. Positive savings favor the named method. The change in carry effect is the current difference minus the default difference. |
| [Validation](validation.json) | 6,272,000 new physical periods and 62,720 optimizer checks. All 14,208 distinct path observations including the reused references had finite gain with no observed alarms. Many still incurred higher costs than zero. |

~~~sh
python scripts/summarize_wave10_ridge.py
python scripts/plot_wave10_ks.py --only ridge
~~~
