# Counterfactual action and dynamics replay

18 December 2026, after development inspection and before accessing independent phase outcomes. This supplementary analysis completes the fourth corner of the [Stokes replay](WAVE10_STOKES.md). It does not add new independent observations, make new declarations of statistical significance or alter the 32 registered phase tests. We will publish every displacement without any choice based on independent performance.

## Design

Reuse the phase study with its exact original starts, external coefficients, ordered noise, action constraints, actor weights, integrator and untreated reference. The 8 development parity jobs and 128 independent parity jobs are the parents. Compute an idealized negative command sequence $u$ by running the frozen estimator on pure corrected increments (known external phase projections and the same adjacent measurement-noise differences), retaining all six startup maps, projection and clipping. Use CPU double precision for this calculation, cast the result to float32 and run the actual PDE with commands $-u$. The idealized observer requires exogenous information unavailable to a deployed controller. It uses no held-out training, no future forcing and no nonlinear feedback. The recorded negative action $v$ is from the original closed-loop policy operating on this path.

The main quantities are absolute mean stage savings $S(P,c)$ against the corresponding untreated trajectory. Cross the full advective simulator $N$ and the no-advection linear system $L$ with $c=u$ and $c=v$. Report all four quantities, both differences for holding commands fixed, both differences for holding the system fixed, and the additive interaction

$$
I = [S(N,v)-S(N,u)]-[S(L,v)-S(L,u)].
$$

Positive values indicate that the recorded command history is relatively more favorable versus the pure-input command in the full PDE. Include the mean paired closed-loop percentage gain difference in the full PDE, failure, physical and numerical alarms, action fees, enstrophy, adverse fraction and lower-tail metrics. Use the same pathwise rule for invalid and negative outcomes, with finite alarms charged and an unavailable mean if any assigned cost is missing. Pointwise 95% percentile intervals on the independent sample resample the 32 whole blocks at fixed checkpoint 20,000 times with seed 20261217. Development results retain the two block estimates without inferential claims.

## Assignment and numerical controls

The batch and chunk shapes are the same as in the original parity implementation. Replace the original array slots with the corresponding pure-input commands. Preserve the zero and all five privileged lag command histories. The six remaining comparator slots replay the actual recorded actions from the six arrays shared with independent evaluation. These are the two absolute arrays 0 and 4 and four relative offsets of 2, 3, 8 and 16. This gives 33 arms at each development setting and 18 at each independent one. The replay is performed for both flows, both actuator positions and all original datasets. Only the direct effects and interactions for exactly matched zero and comparator histories will be interpreted. Save and disclose mismatch counts, including step-level field energy, effort, full cost, charge and physical flags. Failures remain in the ledger.

The independent launches require that the full original phase study, including the separate moments experiment, has closed. All replay files are separate from the original study. Preserve code and parent identities and original trace hashes. Check the resulting zero, command and response identities against the public phase export. No input to any protected training pipeline is produced here. Conditional on the frozen dataset-42 filter, the same nonlinear paths are reused. The paired contrast compares **fixed actions from two information regimes** under two dynamics. It is no guarantee of on-policy performance under modified physics.
