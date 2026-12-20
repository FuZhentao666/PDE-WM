# Recompute the twelve primary comparisons

Unzip this folder. Run the following command with Python 3.11 or 3.12 and NumPy 1.26 or later. The program runs on CPU with no model library or network access.

```bash
python recompute.py --out recomputed
```

The program calculates every comparison from the endpoint arrays before checking the reference table. It stops on a mismatch. The three output files are `primary.csv`, `risk.csv` and `block_risk.csv`. The first contains paired effects, bootstrap intervals and independent block tests. The second contains arm costs, gains, tails, adverse rates and alarm rates. The third gives limits across refits as detailed below. Blank entries mean the corresponding unconditional quantity is undefined. A failure may leave a finite cost.

## Data

* `outcomes.npz` holds 30 float64 arrays. The key joins design, environment and method with underscores. The tasks are stationary KS, multi-jump Jets and multi-jump Turb at the default sensors and original numerical scheme. Actions are limited to 1.2 before scaling by 0.5 for KS and 0.25 for both other systems.
* Axes are data set, training label, ordered test start, and four fields. The fields are total cost at step 500, first physical alarm, first numerical alarm, and first monitored latent alarm. Dates of alarms run from decision 1 through 500. The value -1 marks no detected event. Zero action has no estimator. A nonfinite cost is represented by NaN. Nonpositive or missing zero cost invalidates the corresponding relative gain.
* `cross` has five independent data sets, eight training labels and 256 starts per data set. `zero` and `fir` have a singleton training axis. Each uses a single untreated path or one deterministic fit per data set. `block` has 32 independent data-and-training pairs, each with its own 256 starts. Their training axis has length one. Seed ordering and file digests are in `inventory.json`.
* C (`contrast`) and S (`state`) have the same architecture, fixed task readout and inference rule, with different training losses. D (`direct`) uses a direct task readout. FIR is a linear finite-history predictor. The zero policy supplies both a comparator and the per-path denominator.

The inventory links each of the 111 dataset and task combinations to an evaluation bank and a digest of the complete corresponding record in the separate input archive. The outer verifier compares these entries with `inputs.json`. The standalone reader checks roster membership, uniqueness and format.

## Interpretation

The gain is 100 times the cost saving divided by that start's zero cost. The primary difference is C minus the reference in percentage points. Positive absolute saving also favors C. The resampling draws independent data and training labels, then shared starts within each sampled data set. All 20,000 replicates preserve method pairing. Intervals are pointwise 95% and percentile limits using 0.025 divided by twelve in each tail. With five data sets and eight labels, exact coverage is uncertain. Worst ten percent averages the lowest 26 gains within a fit. Fractional CVaR uses the lowest 25 plus 0.6 times the next, divided by 25.6.

A block contributes one success if the mean paired gain is strictly positive and neither method nor zero has any monitored alarm or invalid gain at any start. The exact one-sided binomial tail is adjusted by 53 for the original family. The factor 191 is a broader sensitivity. The packet recounts the twelve comparisons displayed in the main table. It does not reproduce the other hypotheses. A block-success probability and an expected gain have different meanings.

The file `block_risk.csv` uses the 32 freshly fitted blocks for each method and task. Each block contributes a fraction X of starts with a monitored alarm on that arm or an invalid gain, including failures of the untreated denominator. A finite alarm on a different arm is excluded here. The pointwise upper limit is one minus the 32nd root of 0.05 times the product of the 32 surviving fractions (1−X), with the entire product under the root. Independence across blocks, the arithmetic–geometric mean inequality and Markov's inequality give coverage of at least 95% for the mean failure fraction. The simultaneous column uses 0.05 divided by 15. No independence of starts within a fit is required. The analysis is retrospective. It does not change a registered block decision.

These are reduced records. They permit an independent check of the primary numerical results conditional on the supplied data and pairing. Recreating the training data, model fits, simulations, input certificates, secondary and external experiments requires the full research archive. The SHA-256 checks detect changes to supplied files and cannot establish scientific independence or rule out prior access.
