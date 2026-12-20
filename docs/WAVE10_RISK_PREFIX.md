# Forecasting reversal from projected sensor increments

This is a development follow-up to the [fixed forecasts](WAVE10_RISK_FORECAST.md). The released [factor assignments](../results/wave10_risk/factors/manifest.json) and [start table](../results/wave10_risk/factors/starts.npz) motivated the design. Under weaker forcing on Turb, 16 of 192 assigned starts reversed, while the original H50 ridge forecast averaged 0.922. Under held forcing on Jets, 124 of 192 reversed while that predictor gave zero. These estimates pool three reused observer fits. Keep the old forecasts and their calibration errors in the comparison. This analysis does not turn the inspected data into new confirmation evidence.

## Fixed design

Train one model per environment and prefix length, pooling all six original conditions equally. The only allowed training panels are the C veto runs in v2b/factors. Use all three earlier observers to transfer to a separate development refit. For the grouped internal check, remove one complete observer and its six panels before fitting. The three observers yield 1,152 training rows per date per environment but only 192 assigned starts repeated across conditions. Report paired comparisons by observer, with start pairing preserved between variants. A single new observer cannot characterize refit variability.

The [model](../pde_wm/wave10_risk_prefix.py) reads observations and executed actions through decision $p$, with $p=20$ or $50$. Sensor $Y_p$ precedes command $u_p$. No observation following that command is used. Executed commands are available in the logged feedback system, whose selection step has simulator access. In particular action frequency can reflect the selector. This forecast does not by itself implement that selector from sensors.

### Spatial structure

The [flow implementation](../pde_wm/wave10_galerkin.py) has external curl of the form $f(y)+g(x)$. On a full Cartesian sensor array, a row-plus-column field is in the range of the orthogonal projection

$$ (P Y)_{ij}=\overline Y_{i\cdot}+\overline Y_{\cdot j}-\overline Y_{\cdot\cdot}. $$

The residual has zero row and column sums, so it is orthogonal to every sum of one row and one column function. The projection therefore keeps any such sampled external component, including after translating the Cartesian array. It also keeps additive components of viscosity, advection, actuation and noise. No exact drive reconstruction is assumed. The projection needs square sensor order and uses no locations, intervention labels, PDE parameters or controller coordinates.

Take $Z_t=P Y_t$ for the primary method and $Z_t=Y_t$ for the matched unprojected comparison. Define two-step changes $v_t=(Z_{t+2}-Z_t)/2$ for $1\le t\le p-2$. Use the sensor-mean inner product and its RMS norm. The seven inputs are

| Input | Definition |
| --- | --- |
| sensor_rms | RMS of all original sensor readings in the prefix |
| command_rms | RMS of the executed commands |
| nonzero_rate | Fraction of dates with a nonzero executed command |
| early_step_rms, late_step_rms | RMS of changes in the first and second halves of the $p-2$ increments |
| coherence | Squared norm of the time mean of $v_t/\lVert v_t\rVert$, assigning zero to an exactly zero change |
| lagged_work | Mean of $\langle Z_{t-1},v_t\rangle$ for $2\le t\le p-2$ |

Constant direction with positive varying amplitude gives unit coherence. Opposing increments can cancel. Alternating every period can disappear under two-step differences. The work proxy separates its state sample from both increment endpoints to avoid a shared noise sample. It measures lagged field-change alignment per decision. Integrated external work still requires simulator access. Transport or dissipation can change the proxy without a change in forcing.

### Comparisons and targets

The primary `projected` fit and `increments` have identical feature counts and differ only by $P$. Compare them to a constant, sensor RMS, action RMS, and a linear ridge model with the first three summaries plus current and mean sensor and action vectors. The privileged `true_gap` model uses cumulative realized cost minus untreated cost through $p$. All heads use training-only standardization and the [same linear and logistic fitter](../pde_wm/wave10_risk_predict.py) with fixed penalty 0.05. No post-hoc probability recalibration uses the evaluation starts.

The signed target is $\sum_{t=1}^{500}(J_t-J^0_t)$ in raw cost units. Loss means positive excess. Strict reversal also requires weak same-state savings at all 500 decisions with a positive total. Rejected proposals have exactly zero saving. Conditional scores restrict evaluation to strict prefix advantages over the untreated path, using privileged charges for membership. Invalid training rows disable the affected head. Invalid evaluation rows suppress the corresponding full-set score. Finite alarms remain. With no positive events ranking metrics are undefined. Brier score and base rate remain defined on valid assignments.

## Interface

~~~python
from pde_wm import wave10_risk_prefix as f
import numpy as np

model = f.fit(samples)  # (configuration, CPU tensor dictionary) pairs
out = f.evaluate(model, c, y)
np.savez_compressed(destination, **out)
~~~

Only `y, executed, cost, zero, initial_free, proposed, accepted, physical, reference, latent, bad` are required. Use the original records for these fields. All returned arrays are numeric. Keep the caller's assignment and receipt metadata alongside the NPZ.

* `TASKS` orders loss20, loss50, reversal20, reversal50. `METHODS` orders constant, sensor_norm, action_norm, ridge, increments, projected, true_gap. `PRIVILEGED` flags only the last method.
* `loss,event,subset` have shape (4, N). `pred,prob` have shape (4, 7, N). `metrics,conditional` follow the fixed forecast's `METRICS` order. `calibration,conditional_calibration` have ten equal probability bins with columns in `CALIBRATION` order.
* `features` has shape (2, N, 7) in `DATES, FEATURES` order. `coefficients` has shape (4, 2, 8) for the primary predictor. Columns give a raw-unit intercept and seven slopes. The two heads predict excess and log odds. For a single-class training sample `constant_prob` gives the observed rate and logit coefficients are undefined. A negative constant sentinel denotes a fitted logistic head.
* `fit_blocks,fit_starts,fit_size` count observers, assigned starts and repeated training rows. `fit_invalid,fit_failed` flag unusable fits. The extra per-start accounting mirrors the original labels. The caller must check input hashes, fit provenance and historical overlaps in addition to this module's assignment and seed checks.

Run `python -m pytest -q tests/test_wave10_risk_prefix.py` for synthetic projections, work, direction changes, raw-coefficient reproduction, grouped holdouts, invalid records and perturbations of future data.
