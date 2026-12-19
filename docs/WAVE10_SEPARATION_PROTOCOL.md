# Does the free step contract on the states visited in feedback?

This is a mechanistic follow-up, specified before reading outcomes of the margin, veto or feedback-refit studies. Earlier switching-flow losses and the analytical examples are known. The question is whether the distance condition used in the [window bound](WAVE10_WINDOW_BOUND.md) and the [uniform comparison](WAVE10_FIXED_DRIVE.md) even holds on a necessary set of pairs. It does not follow from enstrophy dissipation of an unforced flow. No new policy, independent draw, directional test or parameter is selected. The original outcomes keep their interpretation.

## Fixed assignment

After the complete [margin export](WAVE10_MARGIN_PROTOCOL.md), reuse all its 192 panels, eight controlled branches, two tasks, three Fourier schemes and the first 16 starts of each of 32 fit blocks. Keep all 500 decisions of every assigned history. Replay the recorded actions without re-estimating state or choosing a candidate. Compare the free and paid successors and the untreated path. Require exact reproduction of every recorded untreated energy, selected successor energy, free alternative energy and squared pulse displacement, allowing matching NaN positions. These include every alarm and invalid suffix. A mismatch is a failed technical replay. Preserve the attempt and try the original candidate batch shape if grouping changed the arithmetic. Do not replace the parent result or drop an assignment. Release paired summaries only after all checks.

## Two accounts of a loss

Use the mean field inner product with $E(v)=\langle v,v\rangle/2$. Let $x_t$ be the actual state, $z_t$ the untreated field, $y_t$ the zero-command successor of $x_{t-1}$ under the same forcing and $s_t=E(y_t)-E(x_t)-e_t$ the immediate saving after effort. Write
$$
 D_t=E(x_t-z_t),\quad B_t=E(y_t-z_t),\quad
 I_t=D_t-B_t,\quad C_t=\langle z_t,y_t-z_t\rangle,\qquad D_0=0 .
$$
We have the exact identity
$$
 J-J_0=\sum_{t=1}^{H}(B_t+C_t-s_t).
$$
The alignment term $C_t$ has either sign. A large separation alone does not force a loss. The cumulative history term $\sum B_t$ has another exact expression. During the two free advances at time $t$, denote by $\delta$ the difference of the two stage fields, by $N$ the retained inviscid advection, and by $V$ the viscous operator. With the same four Runge--Kutta stages and weights as the solver, integrate
$$
 T_t=\int\langle\delta,N(Y)-N(Z)\rangle,\qquad
 V_t=\int\langle\delta,V\delta\rangle,\qquad
 R_t=B_t-D_{t-1}-T_t-V_t.
$$
Here $\int$ denotes stage quadrature over all substeps in one period. The common drive cancels from the difference equation. It still changes the trajectory on which transport acts. In dealiased arithmetic the advective integrand is also $-\langle\delta,v(\delta)\cdot\nabla Z\rangle$ because $v(Y)$ is divergence free and $\delta$ is in the retained space. Viscous work is nonpositive. $R_t$ includes the finite-step energy defect and roundoff. With $w_t=H+1-t$, telescoping the distance recurrence yields
$$
 \sum B_t=\sum [w_t(T_t+V_t+R_t)+(w_t-1)I_t].
$$
The displacement from the command enters at the end of the period, after its free alternative has been compared. This accounts for the different weights. These terms can be large and cancel. They are an accounting identity on the realized paths. Subtracting one term without simulating the changed policy need not recover an intervention effect.

## Decisions and checks

1. Count first strict violations $B_t>D_{t-1}$ and guarded violations $B_t-D_{t-1}>|R_t|+10^{-9}\max(1,B_t,D_{t-1},E(z_t),E(y_t))$. A guarded violation implies that the positive advective quadrature exceeds the magnitude of the viscous term. The guard is a sensitivity to the observed defect, not a continuum error bound. Compare these events with the first period whose paid charge exceeds $E(z_t)$ and with the first cumulative loss. Report both orders and ties. Include zero commands.
2. For each path give the excess, sums in both identities, local saving, price, displacement, counts, first times, failure indicators and accumulated absolute error checks. Count persistent loss only by the actual horizon-500 sign. Identify losses with no guarded violation and losses that occur strictly before the first guarded violation. Do not infer global contraction from their absence.
3. For branches with full immediate margin, check a weaker, retrospective scalar condition. Put $Q=\sum B_t/\sum D_t$ when the denominator is positive and $\rho=\sum e_t/(2\sum E(x_t-y_t))$ when defined. In the square identity of the fixed-system bound, aggregate margins and aggregate price suffice and the distance residual vanishes at $q^2=Q$. If $0<Q<1$ the inequality therefore applies on this path. $Q=0$ together with the savings implies no loss directly. Handle coincident trajectories separately. Report coverage and how often the resulting upper bound is at most two. These inputs use the actual rollout and give no a priori guarantee.
4. Preserve all starts in event denominators and tabulate missing comparisons. Suppress unconditional means involving invalid paths. Report raw contributions and contributions divided by the same untreated cumulative cost. Give descriptive paired intervals by resampling the 32 entire blocks 20,000 times with seed 20261217, across all schemes. Publish every scheme and branch. Results do not increase the sample size of the parent study.
