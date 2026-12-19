# When the sign follows the drive

These analyses came **after** the [registered one-period comparisons](WAVE10_CROSSING_RESULTS.md). We saw the large marginal effect of removing the drive before asking whether it held at the same start across all combinations. Neither the time selection nor the trials have been changed. All estimates use the original matched records. Intervals are pointwise descriptive 95% intervals based on the same 20,000 whole-block resamples. The 191 earlier directional comparisons are unchanged.

![Matched signs and an example of two changes](../results/wave10_figures/drive_switches.png)

## All eight equations on one pair of incoming states

For each period selected by the original study, label the difference between the local and untreated charges positive only if it exceeds the stated tolerance at both step sizes. A negative label requires the reverse separation. Require a clear sign in all eight equations. Track missing and ambiguous cases independently. All selected comparisons passed this criterion. We repeat the calculation on free advances and charges after a renewed veto.

The sign follows the drive if it is positive in each equation retaining the drive, and negative in each equation omitting it. This requires all four settings of advection and viscosity to agree on the very same start. We likewise test the opposite direction and the analogous patterns for the other two terms.

The following results use Turb, C with veto, cutoff 42 and half steps, with the original denominator of 2,048 starts in every row. The free and paid comparisons can differ. The timing rows overlap.

| Time rule | Selected | Follows drive, free | Follows drive, paid | Paid share of all starts (%) | Opposite paid sign |
|---|---:|---:|---:|---:|---:|
| First excess | 2,047 | 1,800 | 1,683 | 82.18 [80.52, 83.74] | 0 |
| First excess with strict loss | 1,413 | 1,249 | 1,166 | 56.93 [54.15, 59.81] | 0 |
| Decision 50 | 2,048 | 57 | 53 | 2.59 [2.05, 3.17] | 10 |

The single deletion from the full equation removes the first paid excess on 1,375 of the 1,413 strict loss histories. Requiring consistency across all four settings leaves 1,166. The other 247 histories have sign patterns that depend on at least two of the three switches. At the fixed time, 813 are positive and 1,123 negative in every equation. Timing has a large effect on which question is being answered.

The [sign tables](../results/wave10_archive/crossing/truth.csv) give all 72 comparisons. In the [pattern counts](../results/wave10_archive/crossing/patterns.csv), bits from least to most significant correspond to no terms, F, V, VF, A, AF, AV, AVF, with A for advection, V for viscosity and F for the drive. For example code 170 selects precisely the four laws containing F.

## Interpolating the external drive without advection

Set advection to zero, keep or remove viscosity, hold the incoming fields and proposal fixed, and let $s$ vary from zero to one times the original drive. Call the untreated successor $z+s f$, the controlled history advanced without action $x+s f$, and the successor under the proposal $x+v+s f$. These formulas hold because the mode evolution is affine over that period. All three states share the same drive response $f$. Use $E(w)=\|w\|^2/2$ and a fixed proposal fee $e$. For $j=0,1$ the gap relative to the untreated successor satisfies

$$
g_j(s)=E(x+jv)-E(z)+je+s\langle x+jv-z,f\rangle.
$$

Thus we can recover both lines from the exact modewise endpoints alone. Interpolate the **gaps** because the individual charges also contain the quadratic term $s^2 E(f)$. The ideal minimum $g(s)=\min_j g_j(s)$ is concave. Its strictly positive set is an interval, possibly empty. Each of the two candidates needs to cost more than the untreated state inside that interval.

Define $\epsilon$ as $10^{-9}$ times the largest of one and the six endpoint charges. By convexity each charge at every intermediate amplitude is bounded by its endpoint maximum. The veto therefore yields an excess between $g(s)$ and $g(s)+\epsilon$. Values of $g>\epsilon$ and $g<-2\epsilon$ certify clear positive and negative signs under the comparison tolerance. For the free calculation use $g_0$ alone.

When $g(0)<-2\epsilon$ and $g(1)>\epsilon$, the minimum crosses zero once. For $c$ between $-2\epsilon$ and $\epsilon$ the first point with $g\ge c$ is

$$
r(c)=\max\left(\{0\}\cup
\left\{\frac{c-g_j(0)}{g_j(1)-g_j(0)}:g_j(0)<c\right\}\right).
$$

Every included denominator is strictly positive. A line starting above $c$ stays at least as high as $c$ throughout. This proves the formula and confines any near-zero ambiguity to $[r(-2\epsilon),r(\epsilon)]$. Numerical intervals describe the algebraic model reconstructed from the saved double-precision endpoints. They do not quantify integration error in the original trajectory.

With viscosity retained, of the 1,413 Turb C strict-loss pairs, 1,247 meet the upward condition. One changes in the opposite direction, 34 are positive at both endpoints and 131 negative at both. Among those 1,247 upward crossings the median $r(0)$ is 0.54572 and the quartiles are 0.33645 and 0.76239. The widest ambiguity band is below 0.000011. The [amplitude tables](../results/wave10_archive/crossing/amplitudes.csv) also report both viscosity settings, all tasks, time rules, grids, policies and endpoints, including the counts at 25%, 50% and 75% drive. A second reader uses bisection to check the explicit threshold calculation. Quantiles describe the selected pairs only.

## Why two endpoints can mislead

For one of the 131 pairs with two negative endpoints a positive interval occurs strictly inside. This is a selected illustration from job 181, block 26, start 43 at period 3 (zero-based job, block and start). In thousandths of the charge, the free gap runs from −0.35685 to 1.18297, while the proposal gap runs from 0.56976 to −0.63626. At either endpoint one option is cheaper than the untreated charge. Between approximately 0.23175 and 0.47243 of the drive both are more expensive, with a peak minimum of 0.16278 thousandths near 0.33746. The original veto tolerance is below $4.82\cdot10^{-9}$ in charge units. The retained fraction between 0.232 and 0.472 gives a clear positive excess throughout. The [example reader](../scripts/wave10_drive_curves.py) obtains these numbers directly from the unrounded records.

The interpolation is exact for the auxiliary linear equation. It cannot establish a strength threshold for nonlinear advection, trajectories generated with other forcing histories, or a policy selected again under another fluid law.
