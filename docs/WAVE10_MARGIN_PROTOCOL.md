# How far can stricter local acceptance carry into feedback?

This prospective follow-up was designed on 19 December 2026. The original internal outcomes and the separate interacting shear results are known. At design time neither the veto nor return-feedback outcomes have been inspected. The assignment reuses part of the veto study's inputs and its fixed proposal models. It supplies no additional independent training sets, test starts, directional hypotheses or primary comparisons. The original 40,112 jobs and the 192 veto and 24 shear follow-ups retain their own definitions. This diagnostic is locked separately before evaluating any assigned job. Development uses synthetic arrays, independent short inputs and analytical examples only.

## Question

[The local margin calculation](WAVE10_LOCAL_MARGIN.md) distinguishes a command that saves immediately from a command with a quantified margin relative to the squared change it induced. For a linear action map, margin one is equivalent to optimality along the segment back to zero. The actual flow integrator maps held actions to states nonlinearly and contains an external drive. Neither the predicted sharp ratios nor optimality on that continuous segment is assumed here. We directly impose the realized, finite-action inequality. We ask whether a long-run reversal on this plant can survive it. We also ask whether checking the next zero continuation helps at the same local margin. This is a privileged diagnostic. No branch is available to a controller with only sparse measurements.

## Inputs, budgets and order

* Recreate the entire certified 64-start veto bank for each of Jets and Turb and each of its 32 fit blocks. Check its full source fingerprint and select array positions 0 through 15 inclusive in every block, before any data-dependent operation. This is a fixed compute allocation. Keep all 512 selected starts per environment even on failure. Use the 500-period forcing and sensor noise of each selected path. Compare the same starts, loads, noise, proposals and fits across interventions and solvers. State histories after different actions are necessarily different.
* Use the same three complex double precision dealiased Fourier--Galerkin solvers and fixed clocks as the veto panel. For each of the 192 jobs use the frozen C observer with the original sensors and the privileged full-field projection on the 64-square lattice. Both use the original fixed map $-0.25\,\mathrm{clip}(p,[-1.2,1.2])$ to generate a proposal. The observer state and input history belong to each closed loop separately. Its previous action is the executed command. No update of weights or readout, no new fitted gain and no choice of sensor is permitted.
* Every policy chooses among fractions $0,1/4,1/2,3/4,1$ of that period's proposal. The grid repeats the original amplitude scale plus zero. Use one true simulation from the same incoming state for every candidate, with the actual current hidden forcing. No additional directions. At a common state the one-period candidate budget and controller are identical. All policies run for the entire horizon even on rejection. The untreated baseline applies zero throughout from the common initial field.

## Four interventions for each proposal

For candidate index $i$, denote the successor by $w_i$, the effort by $e_i=0.01\|u_i\|^2/8$, the energy by $E(w)=\langle w^2\rangle/2$ and the stage charge by $c_i=E(w_i)+e_i$. Write

$$
 s_i=c_0-c_i,\qquad b_i=E(w_i-w_0)+e_i .
$$

Zero is always feasible. Require $s_i-\gamma b_i>10^{-9}\max(1,c_0,c_i)$ for each accepted nonzero index. Ties select the smallest index. All comparisons are computed in float64.

1. **Local** minimizes $c_i$ over feasible candidates at $\gamma=0$.
2. **Half margin** minimizes $c_i$ at $\gamma=1/2$.
3. **Full margin** minimizes $c_i$ at $\gamma=1$.
4. **Continuation** also requires $\gamma=1$, but minimizes $c_i+E(F_{t+1}(w_i))$, where $F_{t+1}$ advances one period with zero command and the actual next hidden forcing. At decision 500 use the single-stage score. This branch has additional lookahead and information. It is not an equal-compute improvement. Only the first action is executed.

On each of the two full-margin trajectories compute all five next-period zero continuations, including the immediate selector's alternatives. These provide same-state differences in current and summed two-step cost between the immediate full-margin and continuation choices. Only the continuation selector can use these values to act. A missing next-period value on the immediate branch invalidates its two-period diagnostic only. It is not an input to that branch. Candidate synthesis, effort and executed commands use float64. As in the original study the observer receives its own previous command cast to its float32 input precision. Future loads never enter the observation, current proposal or immediate acceptance. A negative current saving for the continuation arm relative to the immediate full-margin selector need not imply a negative saving against zero. Conversely, accepting a better two-period continuation does not certify a whole path with repeated reoptimization.

## Outcomes and failure handling

Report cumulative gain relative to the common untreated cost, raw savings, adverse fraction, failure, action energy, final cost and lower tenth over 20, 50, 100, 200 and 500 decisions. At each prefix record immediate savings and $b_i$ along the visited states, margin slack, nonzero fractions and frequencies at each of the five levels. A strict reversal requires a positive sum of realized local savings and a higher total cost than untreated with no invalid value. Retain gains with finite alarm states, and count alarms in failure separately. Report common-state decision disagreements, immediate regret against the full-margin selector and next-period net improvement on both full-margin histories, excluding the terminal period from two-step summaries. These comparisons use different visited histories. Do not add them to the closed-loop cost difference.

Retain the veto study's field and latent monitoring thresholds. A nonfinite proposal, current or required next candidate cost or executed state invalidates the corresponding branch from that decision, even if a different candidate would be finite. A failed reference invalidates every relative result sharing it. On nonfinite input choose zero for propagation and retain the invalid prefix flag. Do not delete an assignment. A finite positive untreated denominator is required. Include invalid paths in adverse counts. Mark any mean or tail involving invalid contributions unavailable. Report the number of attempts and technical failures. Only identical technical retries are allowed.

Weight the 32 blocks equally. Each block has 16 paired starts, fixed noise histories and one training draw. Use 20,000 common resamples of whole blocks, seed 20261217, for pointwise descriptive percentile intervals. Report every intervention and within-proposal pair, both proposal sources and all three schemes. Report the changes from low to wide and wide to fine. Include counterexamples and reversals irrespective of sign, and raw absolute costs beside ratios. Keep proposal and scheme changes distinct from changes in acceptance criteria. No pooled test across solvers, no inference over untested amplitudes, and no use of these outcomes to retune an earlier study. All 192 assignments and their audits must complete before looking at any aggregate outcome.
