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
