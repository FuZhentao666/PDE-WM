# Forecasts of residual pulse cost and prefix risk

[Estimator](../pde_wm/wave10_risk_predict.py) · [Synthetic tests](../tests/test_wave10_risk_predict.py) · [Window comparison](WAVE10_WINDOW_BOUND.md)

## Label and prediction time

For a candidate command and a zero command starting from the same controlled state, apply each command once and set all later commands to zero on both branches. Use the same forcing, simulator, physical time interval and objective. Let $S_t$ be window savings and $T_t$ the signed excess after that window. The net regression target is

$$D_t = T_t-S_t = J_t(u,0,\ldots,0)-J_t(0,0,\ldots,0).$$

Positive means that the candidate would cost more. Include its effort once. A window ending at the scoring deadline has $T_t=0$. A shorter label that stops before the deadline is a truncated cost. Its calibration covers only that truncation. When the score charges the pre-action state, the current field cancels and no field beyond the deadline can be included.

For the prefix question, fix the prefix horizon, controller and terminal event before unsealing outcomes. A reversal requires the prescribed local eligibility as well as a strict total loss. Pass that binary event explicitly to `fit_prefix` and `metrics`. Omitting the event defines only a positive cost excess. Terminal loss and its denominator, if used as labels, are unavailable as features. The same restriction applies to the actual future drive, later states, future local trials, first overspending time and any eventual success indicator.

## Inputs and splitting

- Use an entirely separate training set for all coefficients, scaling and history projections. Development data can set dimension, penalty, features, policy and a positive residual scale. Use distinct calibration assignments to fix the quantile once. Leave the final panel untouched until the protocol, parent fits and readers are frozen.
- A row contains a frozen observation history ending at the current decision. Legal inputs can include masked sensors, availability, previously executed commands, remaining horizon and model outputs that can be computed at deployment. The action menu is constructed before scoring any continuation label. Recovering the current sensor stream from a future field or normalizing a prefix by its eventual cost would leak information.
- `causal_stack(x, lags)` maps a batch of path × time × channel arrays to rolling histories. It pads zeros on the left and only uses the present and earlier entries. If the last channel is an action, shift it to the previously executed action before stacking. Include an availability bit to distinguish padding from a measured zero. The routine cannot establish that the caller supplied lawful channels.
- A grouped fit or sensor stream must remain in its assigned split. Use whole refit blocks rather than rows, time points or candidates for independent units when fitting induces dependence. Fit separate estimates for tasks and label conventions. Request frozen transfer explicitly when a distribution shift is part of the protocol. Validate declared splits, actual fields in both precisions, noise and training streams upstream. An estimate cannot detect a reused input from the arrays alone.
- Training rejects nonfinite labels or inputs. Preserve the failed assignment. The fitters assign equal weight to rows within a balanced design. Subsampling decision times changes the target grid. Its inclusion probabilities and any survey weights must be recorded by the study. A nonuniform sample cannot certify simultaneous coverage at unvisited decisions.

## Frozen estimators

All fits use CPU float64 arrays. Each training column is centered and divided by its training standard deviation. Constant columns receive zero scale. Above the dimension cap the fit retains up to that many leading principal components of the standardized training data, skipping numerically unsupported modes and whitening the retained coordinates. A dual calculation handles more features than rows. The default caps are 24 for net and terminal cost, and 64 for prefix prediction. All maps are frozen for inference. The nonlinear variant appends 16 fixed, seeded tanh features of the joint history followed by a fitted readout. With lagged inputs it is a small nonlinear finite-history predictor. It does not train a recurrent state or increase the observation budget.

For $z$ the transformed history and $v$ the command divided componentwise by training RMS, the net model has the form

$$\widehat D(z,v)=(b+W^\top z)^\top v+ v^\top Qv.$$

It fits linear, history-action and upper triangular quadratic coefficients by the mean square error over non-reference slots plus $\alpha$ times their squared coefficient norm. $Q$ is symmetric, unconstrained in sign. A command coordinate that never varies away from zero during training is ignored. There is no intercept independent of the action, so every exact zero command has predicted excess zero. Costs are in supplied units. The model does not enforce positivity of predicted action values or uniqueness of the selected policy.

`fit_value` fits a scalar continuation label with an unpenalized intercept and a linear, nonlinear or full symmetric quadratic readout. Terminal cost is tied to a specific policy, information set, label horizon and objective. An additive baseline may be used only if it cancels across the declared alternatives. Downstream evaluation must handle the exact zero remaining horizon. A predicted cost is not a bound on the value of an optimal controller.

`fit_prefix` returns a ridge loss forecast and a separately fitted logistic event probability. Its negative log likelihood is averaged over rows and uses an L2 slope penalty $\alpha/2$. When training contains one class it returns that class as a constant probability. The event probability from this model is a forecast. Its calibration on new blocks is measured independently.

### Minimal use

~~~python
from pde_wm import wave10_risk_predict as risk

net = risk.fit_net(x_train, u_train, d_train, kind="ridge", alpha=1e-3)
pred_cal = net.predict(x_cal, u_cal)
audit = risk.calibrate(d_cal, pred_cal, group_cal, alpha=.1, scale=s_cal)
q = audit["margin"]
pred = net.predict(x_now, u_now)
index, valid = risk.select_action(pred, q, scale=s_now, return_valid=True)
~~~

Histories have shape `(rows, features)`. Menus have shape `(rows, K, actions)`, with the zero action first, and targets have shape `(rows, K)` in matching order. Nominal alternatives are zero, quarter, half, three-quarter and full bounded proposals. A vector of selected indices can gather the commands from that original menu. Record menu index, actual command, effort and any fallback separately. A nonzero index may still name a zero-sized command. Pass the executed command forward when advancing the estimator.

`net.to(device, dtype=torch.float64)` returns a callable Torch module with frozen buffers. It keeps gradients with respect to the input. To retain a CPU model, use `np.savez(path, **net.state_dict())` and `load_net`, `load_prefix` or `load_value` on the saved arrays loaded with `allow_pickle=False`. The experiment should bind them by digest to its inputs, solver and version. Training arrays and controller weights stay outside the public source tree.

## Group calibration and residual control

For a fixed forecast and a prespecified positive scale $r_{itj}$ estimated without the calibration labels, assign each independent calibration unit $i$ one score

$$M_i=\max\left(0,\max_{t,j>0}\frac{D_{itj}-\widehat D_{itj}}{r_{itj}}\right).$$

All rows bearing the same ID are pooled. If multiple starts share a fit and the target is a new refit, use the fit ID as the group. Only exchangeability of complete groups with the target group permits the rank interpretation. If a group includes missing required costs, its score is infinite. Let $q$ be the order statistic of rank $\lceil(n+1)(1-\alpha)\rceil$ among the $n$ scores, padding one infinity. An impossible rank or insufficient finite scores gives $q=+\infty$. This means abstention. Serialize it explicitly as such in strict JSON, retaining the finite flag and rank.

If the $n$ scored units and one future unit are exchangeable with an unchanged prediction procedure and label grid, the chance of satisfying every upper inequality in the new unit is at least $1-\alpha$ for fully observed scores. With random tie breaking, the rank of the extra score among $n+1$ is uniform. Accepting ties can only enlarge the covered set. This statement is marginal across whole groups under those conditions. Missing outcomes are charged as missing in the empirical audit, even when the margin is infinite.

The adaptive margin is $q r_{itj}$. Omitting `scale` means a constant margin. A prespecified positive command-size scale could be $0.05+\|u\|_2/\sqrt{8}$ for eight control channels. It must be the same formula on calibration and evaluation, with its provenance recorded separately. Arrays must broadcast to the full label shape. For a per-row scale provide a final singleton axis. An action-only scale cannot encode future outcomes. Zero margin and constant margin need separate comparisons. Zero margin means $q=0$. Constant margin uses its own calibration with $r=1$.

The selector minimizes $U=\widehat D+q r$ across non-reference alternatives only if the minimum is strictly negative. It returns zero on equality and takes the first candidate on a negative tie. The reference has bound zero by identity. An invalid bound or forecast returns zero with a failure flag. A positive infinite margin alone indicates deliberate abstention, which is reported separately. `coverage(truth, pred, group, q, scale=s)` counts candidate-wise, same-row and grouped simultaneous coverage as well as observed harmful choices. Its acceptance is based on the chosen index. The study records actual nonzero effort separately.

For a closed loop using the exact full-horizon zero continuation labels on its own history, let $D_t$ and $U_t$ refer to the executed command. The sum of the stage costs minus zero-policy performance telescopes because adding the next cost-to-go of the zero policy and subtracting its current cost-to-go leaves only the endpoints. Thus

$$J_\pi-J_0=\sum_t D_t\le\sum_t U_t+\sum_t(D_t-U_t)_+\le\sum_t(D_t-U_t)_+.$$

The algebra requires the actual trajectory and fixed common exogenous input. It gives a trajectory certificate only when all required true values are available or the bounds are justified jointly. Calibrating on a fixed parent trajectory then choosing different actions generally changes the visited states. Recomputing the entire calibrated controller on new starts is essential. A time sample, an off-policy rescore or a one-step residual quantile alone gives no simultaneous claim over the new closed loop. For incomplete histories, `sum_violation` sums across the supplied decisions only. A new viscosity, forcing law, actuator or sensor location also requires reporting empirical coverage separately.

## Evaluation conventions

`metrics(loss, pred, event, prob)` compares a single assigned cross-section with its paired targets. It reports absolute error, sign error for the strict event $D>0$, binary prevalence and positive count, AUROC with half weight for ties, AUPRC as non-interpolated average precision at unique thresholds, Brier score, fixed-width reliability bins and expected calibration error. Bins are left inclusive and the final bin includes 1. Empty bins have undefined means. Class probabilities must lie in $[0,1]$. If omitted, the loss score supplies ranking only. If there are no positives, both ranking measures are undefined. With only positives AUROC is undefined and average precision equals 1, carrying no discrimination evidence. The Brier score remains defined for a single class. Classification and regression validity are tracked separately. Missing required values suppress the affected metric over the entire assigned set. No survivor average is substituted.

Always compare real holdout predictions to prespecified simple alternatives, including current available losses, deployable short forecasts, training prevalence and a constant loss forecast. State norms or local trial savings computed with privileged true fields must remain distinct from sensor-only comparisons. Training-only constants can be obtained by using a column of ones. Single-feature models use a two-dimensional column of training data. The metric helper returns point estimates. For paired inferential comparisons, resample the assigned refit blocks across all policies together and recompute each nonlinear metric on the selected groups. Report resamples with absent classes rather than inventing AUROC values.

## Reproducibility

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_wave10_risk_predict.py
~~~

The default tests use synthetic CPU examples. For an assigned and otherwise idle accelerator, set `WAVE10_RISK_TEST_ACCELERATOR=cuda:0` within a one-device process to add tensor comparisons on that mapped device. The tests cover causal masking of future times, grouped quantile rank, abstention, nonfinite costs, nonlinear model persistence, candidate menu ordering, analytic quadratic values and gradients, ties and single-class scores. Passing tests provides no evidence about a reserved panel's performance.

The CPU quantile uses the decimal value of the tail probability for rank arithmetic. If reconstructing $p+qr$ from a normalized score would round below its training-independent calibration label, that score is rounded upward until it covers the label, or set to infinity after four adjacent representable values. Exact score ties are kept. The default deployment precision is also float64. Differences between CPU, accelerator and precision regimes still require checking their decisions on identical inputs.
