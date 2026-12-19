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

## Development evidence

The [full sweep](../results/wave10_figures/command_development.png) shows 21 sensor arrays for each of two actuator positions in each flow. Each point is the mean of two datasets of 64 starts with matched external histories. The 42 positions per flow overlap and have no independent-sample interpretation. All eight new replays used the original phase parents. Recomputing their 8,448,000 control periods verified 3,072,000 reference periods exactly. All 336 path-group summaries of recorded and substituted commands at H500 have zero numerical, physical and invalid-cost flags.

The table gives *absolute* mean stage savings, with larger values better. The last column gives the paired change in the average of individual percentage gains under the full dynamics, in percentage points. In the first column $j$ is the actuator shift and $d$ the relative displacement. All original displacements appear in the [paired ledger](../results/wave10_archive/crossflow/paired.csv).

| Flow, $j$, $d$ | $S(L,u)$ | $S(L,v)$ | $S(N,u)$ | $S(N,v)$ | Interaction | Gain change |
|---|---:|---:|---:|---:|---:|---:|
| Jets, 0, 0 | 0.5994 | 0.1031 | 0.9768 | 0.9157 | 0.4353 | −2.012 |
| Jets, 4, 0 | 0.6452 | 0.1010 | 0.9927 | 0.9243 | 0.4758 | −2.189 |
| Turb, 0, 0 | 5.4450 | −0.1775 | 0.9248 | 1.0896 | 5.7873 | +1.601 |
| Turb, 4, 0 | 5.7854 | −0.0841 | 1.0027 | 1.0626 | 5.9294 | +0.748 |
| Jets, 0, 3 | −0.0297 | −0.0321 | 0.0309 | −0.2050 | −0.2334 | −7.028 |
| Jets, 4, 3 | 0.0488 | −0.0442 | 0.0420 | −0.2000 | −0.1491 | −7.193 |
| Turb, 0, 3 | 0.7535 | −0.1402 | 0.1532 | 0.2094 | 0.9500 | +0.691 |
| Turb, 4, 3 | 1.3152 | −0.0684 | −0.0172 | 0.1606 | 1.5614 | +1.835 |

Three observations distinguish the mechanisms.

- **A command change can switch the sign with fixed physics.** At displacement 3, the pure-input commands save energy in Jets under the full PDE at both actuator positions. The recorded commands lose energy at both. All four individual dataset means show the same reversal. In Turb at $j=4$ the means reverse in the opposite direction. This last pattern only holds within dataset 42. Dataset 202709 has positive stage savings for both commands.
- **The relative value of the commands depends on the dynamics.** At aligned Turb, moving from pure-input to recorded commands decreases savings in the linear replay, yet increases mean savings under the full PDE at both actuator positions. Even in that aligned case, at $j=4$ the paired percentage change ranges from +1.884 points to −0.389 between the two datasets. In the full sweep recorded commands improve absolute savings in 37/42 Turb and 8/42 Jets positions. On individual-percentage weighting the counts are 36 and 8. Improvements can leave a negative absolute saving, for instance at displacement 8.
- **Descriptive agreement depends on the surrogate.** In Turb the sign of the pure-input linear replay matches the full recorded saving at 42/42 positions, versus 22/42 with recorded commands in the same linear plant. In Jets those counts are 39 and 42. Agreement of the interaction with the full recorded sign on these examples has a built-in dependence. The interaction explicitly contains the observed full-system result. It is unsuitable as a prospective predictor. The [load-proxy law](WAVE10_PHASE_LAW.md) is a separate calculation.

These comparisons condition on commands collected in the original simulator. A deployed policy in the modified simulator would receive different measurements. The pure-input command also changes the information supplied to the estimator. Neither contrast isolates a universal contribution of nonlinear feedback.

## Independent paired replay, 19 December

[The frozen positions](../results/wave10_figures/command_independent.png) use the same independent starts as the phase experiment. The export verified 303,360,000 periods across both splits, including 199,680,000 reference periods. All 48 independent H500 policy summaries are free of recorded numerical, physical and invalid-cost flags. These are descriptive comparisons, conditional on the earlier fitted filter. The bracketed ranges below are pointwise 95% intervals across whole blocks.

| Flow, actuator, displacement | Full, pure | Full, recorded | Change in stage savings | Gain change (pp) |
|---|---:|---:|---:|---:|
| Jets, 0, 3 | 0.0361 | −0.2044 | −0.2405 [−0.2492, −0.2312] | −7.282 [−7.545, −7.007] |
| Jets, 4, 3 | 0.0349 | −0.2070 | −0.2420 [−0.2511, −0.2322] | −7.346 [−7.626, −7.058] |
| Turb, 0, 3 | 0.0775 | 0.2201 | +0.1426 [0.1136, 0.1729] | +1.361 [1.093, 1.638] |
| Turb, 4, 3 | 0.0862 | 0.2075 | +0.1213 [0.0916, 0.1521] | +1.167 [0.879, 1.463] |

The Jets sign reversal recurs at both actuator positions. The exploratory Turb sign reversal at actuator 4 disappears. Both command sequences now have positive mean stage savings there. At alignment, substituting recorded commands for pure commands in Turb changes stage savings by −5.2364 and −5.1735 in the linear plant, and by +0.0605 and +0.0518 with advection. Thus the relative ranking under the modified dynamics can reverse. This interaction depends on the chosen plant and the two realized command histories.

Across all 12 positions the recorded command has larger mean full-plant stage savings in 11 Turb cells and 2 Jets cells. At displacement 16 the Turb differences have opposite point signs and both intervals include zero. Position counts summarize a dependent sweep. No position was selected for a new test. See the [paired quantities](../results/wave10_archive/crossflow/paired.csv), [block values](../results/wave10_archive/crossflow/paired_blocks.csv) and [validation record](../results/wave10_archive/crossflow/validation.json).
