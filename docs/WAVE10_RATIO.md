# How much can exact greedy feedback lose to zero?

**Sharp uniform bound.** In an unforced self-adjoint nonexpansive linear system, exact unconstrained one-step minimization can cost at most **29.842561% more** than no control over any finite horizon. This is a rounded-up universal limit. The least possible uniform constant is given below. Any number of inputs is allowed. Two viscous shear modes, one actuator and one specially aligned noiseless probe approach the limit. One finite example loses **26.236914% at 500 decisions**.

![The fixed example and the limiting family](../results/wave10_figures/ratio.png)

The [fixed-horizon inertia](WAVE10_HORIZONS.md) describes the existence of adverse initial states, not the size of a loss. A state that loses at every sufficiently late finite time can still have a difference that tends to zero. Here the system is allowed to change when taking the supremum. There is no claim that one fixed system has large losses at arbitrarily late times.

## Statement

Use $x_t=A x_{t-1}+B u_t$, with $A=A^\top$, $\|A\|\le1$, a fixed $B$, no drive and $R\succ0$. At each decision charge $\|x_t\|^2/2+u_t^\top R u_t$. The greedy rule minimizes exactly this expression given the previous state, without action limits. Denote by $J_g(H)$ and $J_0(H)$ the greedy cost and the cost at zero input from the same initial state. For every $H\ge1$,

$$
 J_g(H)\ \le\ (1+\kappa) J_0(H),\qquad
 \kappa=\xi e^{-\xi},\qquad
 e^\xi=1+\xi+\xi^2,\quad \xi>0 .
$$

The same constant works for bounded self-adjoint nonexpansive operators on a Hilbert space with finitely many inputs, using adjoints. For zero reference cost both trajectories have zero cost. The supremum of the ratios uses positive references only. We give an upper bound for each $H$ and sharpness **jointly** over plants and horizons. We do not claim the same constant is attained at a fixed finite horizon.

## A finite sum and a discounted sum

Let $P=(I+B(2R)^{-1}B^\top)^{-1}$, $D=P^{1/2}$, $C=DAD$ and $y=Ax_0$. As in the [greedy comparison](WAVE10_GREEDY.md), completing the square and iterating give

$$
 2J_g(H)=y^\top D S_H(C) D y,\qquad 2J_0(H)=y^\top S_H(A)y,
 \qquad S_H(T)=\sum_{j=0}^{H-1}T^{2j}.
$$

For $0\le\beta<1$ put $U_\beta(T)=(I-\beta T^2)^{-1}$. Direct inversion gives

$$
 [D U_\beta(C)D]^{-1}-U_\beta(A)^{-1}
    =P^{-1}-I+\beta A(I-P)A\succeq0.
$$

Consequently $D U_\beta(C)D\preceq U_\beta(A)$. This comparison holds for each discount even when $A$ and $P$ do not commute. It does not require $\|A\|<1$.

Choose $\beta=1-1/H$. For a scalar $r\in[0,1]$,

$$
 (1-\beta r)\sum_{j=0}^{H-1}r^j
 = 1+\frac1H\sum_{j=1}^H r^j-r^H .
$$

The excess over one is nonnegative. For $0<r<1$, write $r=e^{-x/H}$, $x>0$. An upper bound follows from the right Riemann sum of the decreasing function $s\mapsto e^{-xs}$,

$$
 \frac1H\sum_{j=1}^H r^j-r^H\le
 \int_0^1 e^{-xs}\,ds-e^{-x}
 =F(x)=\frac{1-e^{-x}}{x}-e^{-x}.
$$

At $r=0,1$ the excess is zero. The sign of $F'(x)$ is the sign of $(1+x+x^2)e^{-x}-1$. The latter expression starts at zero, has derivative $x(1-x)e^{-x}$ and tends to $-1$. It increases up to $1$, then decreases, crossing zero exactly once at $\xi>1$. Thus $\max F=F(\xi)=\xi e^{-\xi}$. In particular $1.7932821329007610<\xi<1.7932821329007611$.

Apply the scalar bound on the squared spectrum of $T$. We obtain $U_\beta(T)\preceq S_H(T)\preceq(1+\kappa)U_\beta(T)$ for any self-adjoint contraction. Combining the comparisons,

$$
 D S_H(C)D\preceq(1+\kappa)D U_\beta(C)D
 \preceq(1+\kappa)U_\beta(A)\preceq(1+\kappa)S_H(A).
$$

This proves the claimed upper bound without any commutation between the input and the system.

## A two-rate sequence approaching equality

Fix any scalar penalty $\rho>0$. Take integer $n\ge2$, $H=n^4$, and

$$
 A=\operatorname{diag}(a,d),\quad a=e^{-n^{-8}},\quad d=e^{-n^{-2}},\qquad
 \theta=\frac{\xi}{2n^2},\quad
 w=(\sqrt{1-\theta},\sqrt\theta)^\top,\quad
 b=(-\sqrt\theta,\sqrt{1-\theta})^\top .
$$

Set $B=b$, $p=2\rho/(1+2\rho)$, so $P=ww^\top+pbb^\top$. Use $y=S_H(A)^{-1}w$ and $x_0=A^{-1}y$. Normalize the initial state if desired. Write $g(t)=1/S_H(t)$. Weighted Cauchy–Schwarz on $J_g$ and $Dw=w$ imply

$$
 \frac{J_g}{J_0}\ge
 \frac{w^\top S_H(A)^{-1}w}{w^\top S_H(C)^{-1} w}.
$$

For the numerator, $H g(a)\to1$ and $n^2 g(d)\to2$. Hence $H[(1-\theta)g(a)+\theta g(d)]\to1+\xi$.

In the basis $(w,b)$ the upper left entry of $C$ is $\alpha=(1-\theta)a+\theta d$. The lower right entry is at most $p$. The off-diagonal entry has absolute value $\sqrt{p\theta(1-\theta)}(a-d)=O(n^{-3})$. For large $n$, $\alpha>p$. The larger eigenvalue is at least $\alpha$. The squared overlap of $w$ with the smaller eigenvector is at most the squared off-diagonal entry divided by $(\alpha-p)^2$, by the lower eigenvector equation. Both eigenvalues are positive. Since $g$ decreases on $[0,1]$ and is at most one,

$$
 w^\top S_H(C)^{-1}w
 \le g(\alpha)+\frac{p\theta(1-\theta)(a-d)^2}{(\alpha-p)^2}.
$$

Now $2H(1-\alpha)\to\xi$, so $H g(\alpha)\to \xi/(1-e^{-\xi})$. The remaining term times $H$ is $O(n^{-2})$. The lower limit of the ratio is at least

$$
 (1+\xi)\frac{1-e^{-\xi}}{\xi}=1+\kappa.
$$

Together with the upper bound this proves sharpness. The construction lets the two free rates and the ratio of actuator components vary. No penalty tends to zero and the effective input has unit norm.

## A PDE, a single point measurement and a finite check

Use mean-free periodic vorticity fields depending on the transverse coordinate alone. Self-advection vanishes, so the exact evolution of each normalized shear mode is scalar heat decay. Use viscosity $\nu=n^{-8}$, unit decision period and frequencies $k_1=1$, $k_2=n^3$. For each $i$ write $a_i=e^{-\nu k_i^2}$. With $b_i$ from above choose

$$
 \phi_i(y)=\sqrt2\sin(k_i y+\arcsin(a_i b_i)),\qquad
 \text{held input shape}=\sum_i b_i\,\frac{\nu k_i^2}{1-a_i}\phi_i .
$$

The modes are orthonormal for the spatial mean, and integration gives exactly the input $b$. A point measurement at $y=0$ divided by $\sqrt2$ gives $b^\top A x$. The controller applies its negative divided by $1+2\rho$. This alignment is designed for this invariant subspace. Under unit initial norm the action magnitude stays below one, since $\|P A\|\le1$. In particular each lower-bound witness can run in the original action box. Outside the unclipped regime the upper-bound proof does not apply.

For a separate finite illustration take $H=500$, $\nu=1/250000$, $(k_1,k_2)=(1,106)$, $\theta=1/25$ and $\rho=1/100$. Use the same initial-state formula at 500 and do not retune the state for the shorter or longer comparisons. Frequency 106 rounds $500^{3/4}$, and $\theta$ rounds $\xi/(2\sqrt{500})$. The example was designed in the analysis, after inspecting the theoretical result. This is not a test-sample outcome.

* [Integer and rational intervals](../paper/wave10/review/ratio.py) bound the excess in percent at H500 between 26.23691382743369 and 26.23691382743370. The calculation uses alternating Taylor bounds on both heat factors and outward rounding to a grid with spacing $10^{-40}$. It evolves both controls in rescaled modal coordinates and includes action cost. A common rescaling of the initial state cancels from the ratio. The same calculation checks every prefix through 2,000. Each greedy action strictly improves the current stage relative to zero at the visited state. Cumulative cost is strictly higher at horizons 208 through 1,202 inclusive and strictly lower at all other checked horizons.
* [Spatial checks](../scripts/check_wave10_ratio.py) use independent Fourier grids of 256 and 512 points across the shear, a single probe, the integrated held input and a physical-space stage cost. Both match the interval calculation to better than $10^{-8}$ percentage points. The solver uses the invariant set. It does not test a perturbed turbulent trajectory.
* For the approaching family, the analytic lower estimates use $s=1/n^2$, $z-z^2/2\le1-e^{-z}\le z$ for $z=s,s^4$, $g(a)\ge1/H$ and $g(d)\ge1-d^2\ge2s-2s^2$. With $\delta_-\le1-\alpha\le\delta_+$ they use $g(\alpha)\le2\delta_+/(1-e^{-2H\delta_-})$. A positive Taylor partial sum bounds the reciprocal exponential. For $n=10^6$ the bound alone certifies more than 29.8425607524% excess. This large-$n$ calculation performs no long simulation.

## Audit

~~~bash
python -I -S paper/wave10/review/ratio.py
python scripts/check_wave10_ratio.py
python -m pytest -q tests/test_wave10_ratio.py
~~~

The [certificate](../results/wave10_archive/theory/ratio.json) separates analytic bounds from the [3,000-period finite illustration](../results/wave10_archive/theory/ratio.csv). These claims do not extend to time-varying operators, arbitrary exogenous loads, constrained greedy control, recurrent policies or an approximation to the correct one-step problem. The denominator is untreated cost. No competitive ratio relative to the optimal controller is implied.
