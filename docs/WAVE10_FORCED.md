# When a bounded greedy controller is safe against every additive drive

This analysis concerns a modeled plant and comparison with zero from the **same initial state**. The safety claim below concerns cumulative quadratic cost only. It imposes no field or state limits. We first characterize true greedy control, then modify its feasible set, and finally check the result with exact arithmetic on a forced Navier–Stokes shear. The construction was developed after looking at earlier experiments. It contributes no new statistical tests.

## A finite-horizon criterion

For $t=1,\ldots,H$ let

$$
 y_t=A_tx_{t-1}+f_t,\quad x_t=y_t+B_tu_t,\quad
 c_t=\tfrac12\|x_t\|^2+u_t^\top R_tu_t .
$$

The untreated state is $z_t=A_tz_{t-1}+f_t$ with $z_0=x_0$. Each $B_t$ has full column rank, $R_t\succeq0$ is symmetric, and $U_t$ is closed and convex with zero in its interior. The exact greedy command uniquely minimizes $c_t$ over $U_t$, given $y_t$. Consider a fixed horizon and fixed matrices and sets. No positivity, contraction or symmetry of $A_t$ is required.

**Proposition.** The greedy sum is at most the untreated sum for every additive sequence $f_1,\ldots,f_H$ if and only if all three conditions below hold. The initial state can even be fixed in advance. Necessity uses arbitrary real, possibly large, additive inputs.

1. For each $t\ge2$ there is a matrix $F_t$ such that $A_tB_{t-1}=B_t F_t$. The lift is unique.
2. For every $t<H$,

$$
 Q_t=R_t+\tfrac12 B_t^\top B_t-F_{t+1}^\top R_{t+1}F_{t+1}\succeq0 .
$$

Set $Q_H=R_H+B_H^\top B_H/2$.
3. Initialize $v_1=0$. For **every** history $u_i\in U_i$, let $d_i=v_i-u_i$ and $v_{i+1}=F_{i+1}d_i$. Require $v_t\in U_t$ for every $t$. The command $u_t=v_t$ would return the controlled state to the untreated state at that step.

These same conditions imply the guarantee for every prefix. The last quadratic term for a shorter prefix drops a negative semidefinite summand.

**Proof.** Write $g_t=B_t^\top x_t+2R_tu_t$. Optimality is equivalent to $g_t^\top(w-u_t)\ge0$ for every $w\in U_t$. For any prescribed feasible commands we can choose $x_t$ to realize any desired compatible gradients, since $B_t^\top$ is onto. The required inputs $f_t=x_t-A_tx_{t-1}-B_tu_t$ can then be fixed before the rollout. Components of $x_t$ perpendicular to the columns of $B_t$ are free.

If the first condition holds, induction gives $z_t-x_t=B_td_t$. Since $v_t=u_t+d_t$, expansion gives

$$
 \tfrac12\|z_t\|^2-c_t
 =g_t^\top d_t+d_t^\top(R_t+\tfrac12 B_t^\top B_t)d_t
 -v_t^\top R_tv_t .
$$

Summing cancels the propagated terms, leaving

$$
 J_0-J=\sum_t\left(g_t^\top d_t+d_t^\top Q_t d_t\right).
$$

The third condition makes the first term nonnegative by optimality. The second signs the other term.

For necessity, suppose first that $A_tB_{t-1}$ maps some input outside the columns of $B_t$. Apply a small such input at $t-1$ and zero elsewhere. Realize zero gradients throughout. The gap at $t$ has a nonzero component perpendicular to $B_t$. Choose $x_t$ arbitrarily large opposite that component. All state gaps are independent of the common drive. Later controlled states can still be fixed at zero by choosing their drives. Thus the stage saving tends to minus infinity while all other terms stay fixed.

Now suppose the lift exists but $Q_i$ has a negative direction. Choose only $d_i$ nonzero, small in that direction. This requires $u_i=-d_i$, $u_{i+1}=F_{i+1}d_i$, and zeros elsewhere, feasible by interiority. Realize zero gradients. The sum is strictly negative. Finally, if some feasible history produces $v_t\notin U_t$, take $u_t$ to be its Euclidean projection onto $U_t$. Realize $g_t=L(u_t-v_t)$ for $L>0$ and all other gradients zero. Projection certifies optimality. The term $-L\|u_t-v_t\|^2$ dominates as $L$ grows. This proves necessity. □

### What changes when we clip

For fixed matrices and a symmetric box with radii $b$, the third condition reduces to the componentwise inequality

$$
 \sum_{j=1}^{H-1} |F^j|b\le b
$$

with entrywise absolute values **after** taking powers. Each row maximum is attained by choosing the signs of all past commands independently. In a scalar mode with effective actuator one and $|q|<1$, the quadratic condition always holds. The box condition becomes $\sum_{j=1}^{H-1}|q|^j\le1$. Uniformly over finite horizons and all drives the boundary is **$|q|\le1/2$**. With an unbounded command this condition disappears. With no external drive and one actuator the [autonomous theorem](WAVE10_GREEDY.md) has different quantifiers and a different threshold.

The bound is for the worst drive, with no claim of necessity under restricted forcing. For a viscous mode $q=\exp(-\nu k^2\Delta)$ the scalar threshold is exactly $\nu k^2\Delta\ge\log 2$. The square-integrable periodic shear in the example below permits arbitrary scalar forcing along its mode.

## A causal modification for an invariant actuator image

Assume the first two conditions. Instead of allowing arbitrary history, restrict the command at $t$ to

$$
 U_t'=\{u\in U_t:F_{t+1}(v_t-u)\in U_{t+1}\}.
$$

Use $U_H$ at the final step, or keep the restriction for a continuing process. Induction proves feasibility because $v_t$ itself belongs, gives $d_t=0$, and resets the displacement. This test uses the matrices, action limits and past commands. There is no need to simulate $z_t$ or know $f_{t+1}$. For exact greedy minimization over the restricted set, the comparison to $v_t$ suffices for the same prefix guarantee. This restriction can exclude zero or the unconstrained one-step minimizer. If $F_{t+1}U_t\subseteq U_{t+1}$, zero always remains feasible.

Let $h_t=B_t^\top y_t$ and suppose an observer supplies $\widehat h_t=h_t+\epsilon_t$. On the restricted set minimize

$$
 \widehat h_t^\top u+\tfrac12u^\top(B_t^\top B_t+2R_t)u
       +\eta_t\|u-v_t\|,\qquad \eta_t\ge0.
$$

The directional derivative toward $v_t$ gives $g_t^\top d_t\ge(\eta_t-\|\epsilon_t\|)\|d_t\|$, including the case $d_t=0$. If $\eta_t$ covers the projected error, every prefix is again safe. If $Q_t\succeq\lambda_t I$ with $\lambda_t>0$, completing the square gives

$$
 J-J_0\le\sum_t\frac{(\|\epsilon_t\|-\eta_t)_+^2}{4\lambda_t}.
$$

The error that matters in this bound is **projected one-period error**. A small full-field average error does not certify a uniform radius, and unbounded Gaussian noise does not supply one. Failure of image invariance breaks the identity itself. No such assumption has been proved for sparse nonlinear Turb, Jets or KS.

## Exact shear with a zero-mean drive

![Cumulative cost under bounded true greedy control and the reset constraint](../results/wave10_figures/forced.png)

On the periodic square take vorticity $x\sqrt2\cos(4y)$, viscosity $-\log(0.9)/16$ and period one. Advection vanishes. The physical input on this mode is $(16\nu)/(1-0.9)$ times $f_t+u_t$, held over the period. This implements $x_t=0.9x_{t-1}+f_t+u_t$ exactly and the spatial mean energy is $x_t^2/2$. Use $x_0=0$, $|u|\le0.1$, $R=0.01$, and repeat $(1.028,0.101,-1.129)$, which sums to zero.

With the current drive known, true greedy clips $-y_t/1.02$ at the box. It lowers the current charge strictly relative to local zero at every decision. Gains are +29.49% at H20 and −17.12% at H500. The cumulative sign changes at 69, 70, 72, 74 and 75. It stays negative **at every horizon from 75 on**. With the reset constraint it gains 16.40% at H500. With no bound the one-step controller gains 94.88% at H500 but exceeds the available actuation.

The limiting greedy cycle is $(0.01,0.01,-1.02)$ with actions $(-0.1,-0.1,0.1)$. From zero the transient in the first sequence adds $1.02(0.9)^t$. On the first two phases it reinforces clipping, and even on the first third phase the command stays clipped. Induction gives this formula for the full trajectory. The free and controlled costs per limiting cycle are $1170813/2710000$ and $2603/5000$. Hence the limiting gain is −20.50%. For $n\ge75$ the change in the next triple of savings relative to a limiting cycle is bounded by $3(1.1)^2(2q^{n+1}+q^{2(n+1)})$, smaller than the limiting loss. The negative prefixes at 75, 76 and 77 cover all three residues. The limiting statement uses average costs, not subtraction of two divergent infinite sums.

Two complex128 Fourier–Galerkin integrations of the full vorticity equation on grids 16² and 32² used one grid point at zero, four and eight RK4 steps per period, and physical-space energies. All three policies agreed with the exact prefix signs at every horizon 1 through 500. The respective maximum gain errors were below $4\times10^{-7}$ and $4\times10^{-8}$ percentage points. These integrations use the current drive. The next check with unknown drive is entirely rational.

## Known period, hidden forcing and noisy point observations

Give the policy the period three but hide all forcing values. The sensor is the value at zero divided by $\sqrt2$, with additive error $m_s-x_s$ bounded by 0.02 in these coefficient units. Take zero action in the first three periods. For $t\ge4$ use

$$
 \widehat y_t=q m_{t-1}+m_{t-3}-q m_{t-4}-u_{t-3}.
$$

The extra terms estimate the previous appearance of the current drive. Their error together with the current reading is bounded by $\eta=(1+2q)0.02=0.056$. Only three past readings and prior commands are used. The observer receives neither a future drive nor the untreated field.

| H500, every admissible sequence of sensor errors | Gain or enclosing interval (%) |
|---|---:|
| Box minimizer from the estimate | [−18.220, −8.489] |
| Half of its clipped command | +0.727 |
| Quarter of its clipped command | +2.737 |
| Reset constraint, no error penalty | +16.118 |
| Reset constraint, error penalty 0.056 | +16.118 |

The interval is deterministic, not a confidence interval. The two reset policies have identical actions on this example at every admissible sensor error up to H500. There is no empirical advantage of the added penalty here. It supplies a sufficient condition for a broader class of drives.

**Verification.** Use $v_t=qd_{t-1}$, $z_t=y_t+v_t$ and $e_t=\widehat y_t-y_t$. For the reset rule,

$$
 d_t=\operatorname{clip}\left(
 \frac{\operatorname{soft}(z_t+e_t+2R v_t,\eta)}{1+2R},
 [v_t-b,v_t+b]\cap[-b/q,b/q]\right),
$$

where $\operatorname{soft}(x,a)=\operatorname{sign}(x)(|x|-a)_+$ and $b=0.1$. The unpenalized rule sets the soft threshold to zero. Terms involving $z_t$ only express the proof. The controller computes the numerator's argument from $\widehat y_t+(1+2R)v_t$. The update is increasing in $v_t,e_t$ in the weak sense. For a scaled clipped rule with scale $\alpha\in[0,1]$ the update is $v_t+\alpha\,\operatorname{clip}((z_t+e_t-v_t)/(1+2R),[-b,b])$, also monotone in these variables. We propagate both endpoints with $e_t=\pm0.056$ independently. This covers all possible sensor histories. The resulting state intervals collapse to singletons in four of the five cases. For non-singletons we enclose the concave saving $z_td_t-d_t^2/2$ and subtract effort bounded between zero and $R(\alpha b)^2$. An independent causal controller reads past observations and actions. The script checks every prefix with alternating maximal sensor errors against these enclosures.

### Can a different constant control weight or action scale explain it?

At **this drive and horizon**, even perfect knowledge of $y_t$ gives less than 15% gain for every fixed rule

$$
 u_t=\operatorname{clip}(-k y_t,[-a,a]),\qquad 0\le k\le1,\quad 0\le a\le0.1.
$$

The family includes arbitrary nonnegative internal quadratic penalties with the original box, shrinking the command before or after clipping, and any combination of those changes. It includes actions from the first period, or the same three zero actions followed by exact feedback. Zero measurement error is admissible in the unknown-drive setting, so this comparison also bounds the best **worst-case** gain for the same observer followed by a fixed rule. It says nothing about a different estimator designed to encode a policy, time-varying gains, offset commands, longer planning horizons or higher-gain laws. The comparison does not bound performance of every fixed rule for each individual noisy realization.

The bound is an interval certificate over a continuum. For a rectangular parameter cell, the update $v+\operatorname{clip}(k(z-v),[-a,a])$ is nondecreasing in $v$ and $z$ since $k\le1$. At either endpoint of the input interval the sign selects the extreme $k$ and $a$. Round all updates outward to units of $10^{-12}$ by integer floor and ceiling. Use the largest squared untreated field in its interval, subtract the squared distance between the intervals for $z_t$ and $d_t$, and ignore the nonnegative effort. For a positive target of 15%, compare this upper bound on twice the savings with 0.15 times a lower bound on twice the untreated cost. Bisect both parameters whenever this does not yet certify the desired strict inequality. Children cover their parent including all boundaries. A depth or work limit raises an error and yields no result. The complete covers used 1,333 final cells with three preliminary zeros and 2,305 with immediate access to the drive. There is no sampling or statistical significance claim.

This example deliberately uses one aligned sensor, one invariant mode, exact time constants, periodic forcing of known period, and bounded sensor errors. It establishes a possibility and a limitation on a specified controller family. The diagnostic should not be counted as a victory of any learned model in the main study.

## Reproduction

~~~bash
python -I -S paper/wave10/review/check_shear.py
python scripts/check_wave10_forced.py
python -m pytest -q tests/test_wave10_forced.py
~~~

The first command needs only the Python standard library. This [separate proof check](../paper/wave10/review/check_shear.py) advances the controlled state itself at a precision of one billionth, retains a lower bound on effort and uses a direct endpoint minimizer for the causal check. Its two covers use 1,324 and 2,209 leaves, respectively. Both give the same strict comparison to 15%.

The [implementation](../pde_wm/wave10_forced.py), [summary and rational upper bounds](../results/wave10_archive/theory/forced.json), [known-drive trajectories](../results/wave10_archive/theory/forced.csv) and [unknown-drive envelopes](../results/wave10_archive/theory/forced_causal.csv) are provided. CSV values round exact quantities for display. Every sign and interval decision in the analytic example uses integers or fractions. Spatial checks have their own tolerances. Related work includes [reference governors, predictive filters and safe baseline improvement](WAVE10_RELATED_WORK.md).
