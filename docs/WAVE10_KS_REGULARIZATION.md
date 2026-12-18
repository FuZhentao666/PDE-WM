# Reidentifying the linear plan in KS

## Why a further control is needed

The [complement study](WAVE10_KS_COMPLEMENT.md) held the identification procedure fixed. A model can put large weight on a state direction which has tiny variance on the identification data. A controller that suppresses this direction could then improve the closed loop even if it worsens the state estimate. Increasing a conventional ridge penalty is an important alternative explanation.

The following investigation is exploratory. Before specification, a training-only calculation on the two KS development sets examined the same eight penalties with the cached float32 POD basis converted to float64. With 8,000 transitions per dataset, the unregularized Gram matrices of the 32 states, eight actions and intercept had condition numbers about $4.49\times10^{11}$ and $5.97\times10^{11}$. At penalty $10^{-4}$ the six-period linear mixed derivative had Frobenius norm 9.29 and 6.95. At unit penalty these norms fell to 0.62 and 0.64, while the training relative residual changed from about 0.032–0.033 to 0.034–0.035. At penalty 1,000 the training residual exceeded 0.27. The full sweep is retained, including heavy underfitting. These observations concern sensitivity and fit. They do not establish a better feedback controller.

## Development assignment

Run all eight values $\lambda=10^{-4},10^{-3},\ldots,10^3$ for the original summed ridge objective

$$
\min_{A,B,f}\sum_i\|z_{i+1}-Az_i-Bu_i-f\|^2+
\lambda(\|A\|_F^2+\|B\|_F^2+\|f\|_2^2).
$$

Use the training-only identification code with the same split, full-precision eigendecomposition, 32 modes, actuator profiles, sample count and observation model. Validate the unchanged basis, sensing map and priors. The default fit is read from the original cache. No checkpoint or observation reference is replaced. The development benchmark uses datasets 42 and 202709, the same 64 starts, stationary KS, H500, six-step plans and six projected Adam updates. The physical cost is unchanged.

* **Planner only.** Hold the original filter, including the dynamics for the prior mean, fixed. Only the rollouts used by the optimizer use the new matrices. The recorded one-step filter prediction continues to use the previous identification. The recorded optimizer prediction uses the new fit. Evaluate the original recursive estimate, and the whole and carry alternatives for both state and contrast observers at all three training labels.
* **Joint refit.** For the ordinary recursive filter change both the planning model and its observer, including the residual covariance. This evaluates whether the simple linear controller works after consistent reidentification. It does not introduce a learned observer, simulator extensions or extra training data. All methods still use the original actions, bounds and physical clock.
* **Model audit.** Report native training residual, validation residual, spectral radius, six-period action-gradient sensitivity and its physical reference as measured in the complement study. This comparison uses pure linear dynamics. It is separate from the frozen residual experiments, and provides no evidence that these regularization settings improve any particular residual architecture.

There are 13 existing configurations per dataset at the original penalty. The two forms of ordinary recursive feedback coincide there. Two new fitting tasks compute seven alternatives each. Another 196 jobs execute the 14 policy conditions at each new penalty for each dataset. No duplicated baseline counts toward additional precision. Record gains relative to zero, paired differences from the original identification, carry minus whole, full-state error, alarm rates, tail risks and the raw paired data. The ordinary recursive filter has one deterministic fit on each dataset. Learned observers have three matched training labels. Pointwise intervals use 20,000 crossed draws. The full layout and sensitivity curves include all penalties, without selecting a winning setting for a protected study.

## Outcome on the two development datasets

The [released sweep](../results/wave10_archive/ridge/README.md) consists of 222 unique controller runs. In the ordinary recursive column the Kalman estimate uses the original propagation and noise model, with the indicated planning penalty. The joint column changes both. The whole and carry columns use the same frozen C observer with only the optimizer's model changed. Entries are mean H500 gain in percent except the final column, a paired difference in percentage points with a pointwise 95% crossed interval.

| Penalty | Recursive | Joint | Whole C | Carry C | Carry minus whole |
|---:|---:|---:|---:|---:|---:|
| 0.0001 | −22.86 | −22.86 | 78.29 | 93.37 | 15.08 [6.05, 24.40] |
| 0.001 | −24.90 | −7.44 | 89.79 | 90.32 | 0.53 [−0.95, 1.74] |
| 0.01 | −24.63 | −3.44 | 90.10 | 86.93 | −3.16 [−6.54, −1.00] |
| 0.1 | −9.52 | −31.65 | 89.43 | 85.38 | −4.05 [−5.35, −2.92] |
| 1 | −16.68 | −47.79 | 88.43 | 84.88 | −3.55 [−5.05, −2.14] |
| 10 | −36.04 | 25.38 | 80.15 | 74.13 | −6.02 [−11.19, −0.53] |
| 100 | −96.73 | −33.60 | −49.07 | −55.46 | −6.39 [−50.68, 39.52] |
| 1,000 | −118.08 | −104.19 | −114.75 | −113.45 | 1.31 [−4.88, 7.84] |

![Identification and control on the full penalty grid](../results/wave10_figures/ks_regularization.png)

A tenfold increase from the original penalty barely moves the mean one-step validation residual from 0.03384 to 0.03392. At the same time the average Frobenius norm of the six-period response falls from 8.118 to 3.274. The cosine to the physical response rises from 0.069 to 0.168. The last eight POD coordinates contribute fractions 0.249 and 0.416 of the original matrix norm on the two datasets, falling to 0.078 and 0.095. These are ratios of norms, not shares of variance. The spectral radii remain above one in both fits.

At 0.001, whole C gains 11.50 [3.42, 19.51] points, whereas carry C loses 3.05 [0.81, 6.69]. The paired change in the advantage of carry is −14.55 [−23.25, −6.62] points. The corresponding change for S is −10.21 [−21.55, −3.80]. The gain advantage at the original identification therefore depends on what the planner does with the complementary coordinates. The policy that wins at a different identification need not be the policy with the better field estimate. A small interval around zero at a single grid point cannot establish equivalence.

With an ordinary recursive estimator, 10 is the only joint penalty yielding positive mean gain on both datasets, 28.02 and 22.74 percent. Its mean gain is 25.38 [22.60, 28.16] with CVaR10 of 23.10. Replacing only the optimizer's model at the same penalty gives −36.04 [−48.33, −23.76]. Their matched difference is 61.41 [51.90, 70.93] points or 673.79 [569.72, 777.41] in cumulative cost. Propagation and covariance updates change together, so this comparison cannot isolate either one. The filter's own field score alone is also uninformative here. Its relative error rises from 1.707 at the initial fit to 1.892 after the joint refit. The larger penalties exhibit severe underfit and high finite costs.

The two development datasets permit only descriptive inference. The [independent KS protocol](WAVE10_KS_BLOCKS_PREREGISTRATION.md) uses separately drawn trainings and tests and retains both the chosen ordinary controller and its optimizer-only comparison.
