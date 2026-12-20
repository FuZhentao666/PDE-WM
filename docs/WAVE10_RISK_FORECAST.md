# Prospective forecasts on the Wave-10 panels

Use [the forecast module](../pde_wm/wave10_risk_forecast.py) only after the relevant roster is released. Train once per environment and proposer. The caller verifies receipts and checks start, noise, training-stream and historical hashes before supplying the records. The module checks the exact [panel assignments](../pde_wm/wave10_risk_panels.py) for training, rejects duplicate seeds and checks evaluation seed overlap. Seed checks alone cannot establish independence.

~~~python
import numpy as np
from pde_wm import wave10_risk_forecast as f

# samples is a list of (config, CPU tensor dictionary) pairs.
model = f.fit(samples)
scores = f.evaluate(model, c, y)
np.savez_compressed(destination, **scores)
~~~

Only `labels` and `valuelabels` can train. Each policy has its own fits. Evaluation uses the matching policy if supplied. A single available policy also allows a transfer diagnostic. Always report the source policy and transfer flag. Algorithm and fit dates stay fixed across variants, controller refits and test assignments. Each training start contributes once to each date. No fitted model pools dates.

## Time boundaries and outcomes

All dates count from one. Higher signed cost differences are worse. Probabilities refer to the binary event in the table. Point forecasts and sign errors always concern the signed quantity.

| TASKS | Regression target | Event | Conditional scoring subset |
| --- | --- | --- | --- |
| d20, d50, d250 | Full candidate cost minus zero cost from the same inlet, both followed by zero to 500 | Positive difference | Full candidate passes that date's privileged one-step veto test |
| loss20, loss50 | H500 paired controlled cost minus untreated cost | Positive excess | Prefix paired cost strictly below untreated |
| reversal20, reversal50 | Same H500 excess | Positive excess, all 500 same-state savings nonnegative, sum strictly positive | Same prefix advantage |
| failure20, failure50 | Same H500 excess | Any latent, physical or reference alarm, numerical invalidity, selected-charge inconsistency or invalid paired denominator | No such alarm or invalidity through the prefix |

A full proposal can be rejected on the logged path. Its pulse label still includes the proposal fee $0.01\,\mathrm{mean}(u_t^2)$ exactly once. Sum signed alignment plus displacement square from $t$ through 500. Check field-energy differences, the free successor and the proposed successor charge. A failed check invalidates that label. Earlier invalid path history through $t$ also invalidates it. Future feedback after $t$ has no part in the pulse comparison.

At decision $t$, features end with sensor $y_t$, the causal projected direction and the full candidate. Executed commands and charged states end at $t-1$. For prefix $t$, include executed command $t$ and allow privileged accounts through $t$. Both exclude sensor $y_{t+1}$, future disturbances, final denominators, acceptance flags, first crossing times and serialized feature stacks. The conditional subsets only stratify evaluation. The pulse subset depends on successors and is retrospective.

For strict reversals, compare the original free and selected trials. Rejection gives exactly zero local savings. Selection flags only construct truth labels. A finite disagreement between the recorded cost and selected trial beyond absolute tolerance $10^{-9}$ plus relative tolerance $2\times10^{-10}$ invalidates the path and sets `feedback_mismatch`.

## Predictors

`METHODS` follows the order below. `PRIVILEGED` flags additional simulator access. The first five use observations, controller readouts and logged commands. On veto paths the commands themselves came from a privileged selector. These scores alone cannot validate an autonomous sensor policy.

| Name | Information |
| --- | --- |
| constant | Training mean and training event rate |
| sensor_norm | Current sensor RMS |
| action_norm | Candidate RMS for pulses, executed command RMS over a prefix |
| ridge | Current sensors, physical readout direction, proposal, latest available command and RMS summaries |
| temporal | Ridge inputs, three preceding frames of observations and commands, cumulative means and 16 fixed tanh features |
| true_norm | Field RMS at the last available successor |
| true_local | Cumulative same-state free cost minus executed charge |
| true_gap | Cumulative executed charge minus untreated cost |
| true_error | RMS of true inlet readout minus estimated direction |

Each scalar baseline gets its own linear and logistic fit. The [shared fitter](../pde_wm/wave10_risk_predict.py) uses training-only standardization, up to 24 principal components for wide inputs, ridge penalty 0.05 and seed 42. Observer axes specific to a fitted basis never enter the predictors. A one-class fit outputs that training rate. Reliability bins are evaluation summaries. They never recalibrate on scored outcomes.

## Numeric NPZ contract

Let $T=9$, $M=9$, $N$ be the assigned number of starts and $R$ the length of `METRICS`. Preserve the original start order and caller-supplied block IDs.

* `loss`, `event`, `subset` have shape $T\times N$. Unknown membership is NaN. `pred`, `prob` have shape $T\times M\times N$.
* `metrics`, `conditional` have shape $T\times M\times R$. Columns follow `METRICS` and cover counts, MAE, positive-sign error, prevalence, positives, AUROC, noninterpolated average precision at tied thresholds, Brier and ECE. `calibration`, `conditional_calibration` have shape $T\times M\times10\times3$ with count, mean forecast and observed rate per equal-width probability bin. The final bin includes 1.
* `fit_invalid`, `fit_invalid_loss`, `fit_invalid_event`, `fit_failed` are $T\times M$ counts of affected starts or an indicator of numerical fitting failure. `fit_size`, `fit_veto`, `transfer` are scalars. `subset_unknown` counts unknown memberships per task.
* `pulse_total`, `pulse_mismatch` retain raw totals and finite charge inconsistencies at the three pulse dates. `numerator`, `denominator`, `valid`, `numeric`, `alarm`, `local_total`, `favorable` retain start-level H500 accounting, including invalid rows.

Any nonfinite training input or target disables its entire affected head. An independently defined failure event may still be fit when regression is unavailable. Missing evaluation values suppress the corresponding full-set score. Finite alarms stay in the cost sample. Unknown membership suppresses conditional scores. An empty subgroup has zero support and undefined rates. No positive examples makes both ranking metrics undefined. No negatives makes AUROC undefined. Recompute pooled rankings and calibration from start-level predictions within each block resample. Dates, variants and methods share starts.

Run `python -m pytest -q tests/test_wave10_risk_forecast.py tests/test_wave10_risk_predict.py` for synthetic checks, including perturbations on both sides of the time boundary, rejected proposals, rotated observer coordinates and missing records.
