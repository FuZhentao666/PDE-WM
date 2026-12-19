# Can every two-period comparison favor the executed command?

This note specifies an additional descriptive analysis of the [margin panel](WAVE10_MARGIN_PROTOCOL.md), recorded 19 December 2026 before opening the veto, margin or independent previous-command results. It follows the mathematical study of steady shear and the design of the two-period selector. The original protocol, jobs, admissible policies, recorded decisions, evaluation fields, registered hypotheses and primary comparisons stay fixed. These calculations use only alternatives that the simulation already saves. They imply no additional independent draws.

## Following a single pulse with zeros

Index the actual controlled states by $x_0,\ldots,x_H$. Write $F_t$ for the period-$t$ zero-input map at the realized drive, $y_t=F_t(x_{t-1})$, $z_t=F_t(z_{t-1})$ and $z_0=x_0$. Use field cost $E$ and actual effort $e_t$. Let $F_{i:j}=F_i\circ F_{i-1}\circ\cdots\circ F_j$, with an empty composition the identity. For a positive comparison length $m$, score a pulse at $t$ against zero from the same state and then use zero on both continuations. Truncate at the scoring horizon $h$.

$$
 A_t^{(m,h)}
   =-e_t+\sum_{i=t}^{\min(t+m-1,h)}
       \left[E(F_{i:t+1}(y_t))-E(F_{i:t+1}(x_t))\right].
$$

A pulse is the one actual command under evaluation. These are separate hypothetical continuations. No subsequent nonzero command is optimized inside this comparison. Holding $h$ fixed gives the exact identity

$$
 J_0(h)-J(h)=\sum_{t=1}^h A_t^{(m,h)}
  +\sum_{i=m+1}^h\left[E(z_i)-E(F_{i:i-m+1}(x_{i-m}))\right]. \tag{1}
$$

At a fixed $i$, sum the contributions of the pulses $t=\max(1,i-m+1),\ldots,i$. Every negative alternative at $t$ cancels the positive one at $t+1$. This leaves the field after dropping the last $\min(m,i)$ actions minus the actual field cost. Subtracting each effort once gives (1). When $m\ge h$ the last sum is empty. For a shorter window it measures the difference between no control from the start and removing just the last $m$ actions. This term can have either sign. The summands in the first term are not disjoint segments of the achieved gain.

At $m=2$ a negative cumulative saving despite a nonnegative two-period comparison at every step must start after decision two. If the sum of two-period advantages is strictly positive despite an overall loss, dropping the two most recent commands must leave a positive excess field cost at some later stage. This is a finite-path accounting statement. There is no stability assumption, stationary load or smoothness requirement.

## Additional endpoint calculations

For both C and the privileged current-field readout, use the immediate full-margin and the two-period selectors. These four branches save the five next-step values. No new simulation. Use all 32 assigned blocks of 16 starts on low, wide and fine, retaining the original ordering and missingness rules. For each prefix $h$ in 20, 50, 100, 200 and 500 compute the following.

* Compare each executed command against the zero option for the current period. For $t<h$ also compare their summed two-period costs using their separate next-period zero continuations. Use the true cost paid in the current period and the next zero-action field cost. Use just the immediate improvement for $t=h$. The policy at that step can have used a longer lookahead when $h<500$. The scored comparison never extends beyond the prefix.
* Record the sum of immediate savings, the added next-step savings, the sum of the two-period comparisons, the last sum in (1), the realized relative gain, the minimum summed advantage and the count of strictly worse two-period comparisons. Normalize cumulative contributions only by the same start's untreated prefix cost. Report raw savings and gain separately. Also count the next-period field comparisons which alone favor zero.
* A joint reversal requires valid comparisons, no worse immediate or summed two-period charge at any decision, strictly positive sums of both types of saving, and a strictly greater cumulative cost than the untreated path. An additional event requires that no individual next-period field comparison favors zero. Comparisons use stored double precision. Missing comparisons are non-events. Keep their count and invalidate the affected unconditional means. A finite alarm remains in these calculations. Evaluate the intersections by ordered start across all three schemes, with a majority only for a complete block and strictly more than half its starts.
* A full-margin policy that only checks immediate costs can have a negative summed two-period advantage at a decision. The continuation policy cannot, because the zero choice is feasible. Verify this directly on the independently calculated objective. Do not infer that the next-period field cost alone always improves.
* The same free successor can be calculated by different Fourier batches. Compare the first local zero with the first untreated state, the first two-zero successor with period two on the untreated path, and every selected continuation with the local zero at the next period. Report the absolute sum of these differences, the signed closure residual and the largest single discrepancy. Also report the reversal rate when the two-period sum and the long-run excess each exceed that absolute sum plus $10^{-9}\max(1,J_0,J)$. This guard only addresses the observed accounting discrepancies. It does not bound the error of the numerical solution.

Use descriptive percentile intervals with 20,000 matched whole-block resamples and seed 20261217. There is no new directional test. This analysis cannot decide whether the policy uses less computation, improves sensor-only control, predicts the hidden load, or gives a continuum guarantee. In particular, stronger local agreement and a favorable closed-loop ranking are different claims.
