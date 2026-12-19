# Exact boundary for a forced two-mode predictor

Date of analysis 19 December 2026. The question is when a constant input can make the [anchored example](WAVE10_THEORY.md#3-a-sharp-counterexample-within-the-anchored-cell) grow without bound. This is a deterministic extension of a synthetic example. No holdout endpoints enter its construction. It adds no tests of treatment efficacy.

## Result

Let $h>0$ be the nominal model step, $t=h/2$, $\alpha>0$, $D=1+t\alpha$ and $\kappa>0$. Use $G=I$, constant input $(0,b)$ with $b\geq0$, no other supply and an isotropic damper $\alpha I$. Let $J$ be the positive quarter-turn matrix with first row $(0,-1)$. At $z=(x,y)$ the linear predictor is $z_p=(1-t\alpha)z/D+h(0,b)/D$. The skew operator is $\kappa z_{a,1}J$ at $z_a=(z+z_p)/2$. Solve

$$
z'-z=h\left[(\kappa z_{a,1}J-\alpha I)\frac{z+z'}2+(0,b)\right].
$$

These are legal parameters of one skew Galerkin factor in the explicit saturated port with $S_+=0$. Changing $h$ here changes the nominal linear identification matrices. It is different from calling a single fit with an off-nominal time increment. It also differs from adjusting the simulator's temporal resolution.

**Proposition.** Set $c=t\kappa/D$, $g=t(cb-\alpha)$. There exists an unbounded forward orbit from finite initial data **if and only if** $cb>\alpha$. More precisely,

* If $cb<\alpha$, each trajectory is bounded for all time.
* At equality, every trajectory approaches a possibly degenerate period-two orbit. The whole line $y=1/c$ is invariant and $x$ changes sign on every step.
* Above the threshold, all unbounded trajectories satisfy $H(z_n)=2gn/c^2+O(\log(1+n))$ with $H(z)=\|z\|^2/2$. Bounded trajectories still exist, including the fixed point $(0,b/\alpha)$. The conclusion is about existence of divergence. It does not predict the fate of every initialization.

For fixed $\kappa,\alpha,b$, crossing requires $\kappa b>\alpha^2$ and $h>2\alpha/(\kappa b-\alpha^2)$. The growth slope on the supercritical side is $h(cb-\alpha)/c^2$. For $b>0$ it is at most $hb^2/(4\alpha)$, with equality at $cb=2\alpha$. This recovers the sharp supply coefficient in the general finite-time estimate. This is a parameter threshold in this two-dimensional family only.

## Proof

Write $X=cx$, $Y=cy$, $S=Y-1+g$, $Q=X^2$, $K=D^2+Q$. The horizontal predictor average is $x/D$. The scaled midpoint solves

$$
\begin{pmatrix}D&X\\-X&D\end{pmatrix}
\binom{\bar X}{\bar Y}
=\binom{X}{S+D}.
$$

Its solution $(-XS/K,1+DS/K)$ gives

$$
X'=-X(1+2S/K),\qquad S'=2g+(2D/K-1)S. \tag{1}
$$

First bound the vertical state. Set $a=\max(0,2/D-1)<1$ and
$M=\max(|S_0|+2|g|,2|g|/(1-a))$.
For $g\ne0$ put $T=\operatorname{sign}(g)S$ and $d=|g|$. Then $T'=2d+pT$ for $p\in[-1,a]$. Evaluating the four corners shows $[2d-M,M]$ maps into itself. It contains $T_0$ and $|S|\le M$. At equality $g=0$, the same bound follows from $|p|\le1$.

Next,
$$
Q'-Q=4S+e,\qquad
e=-4D^2S/K+4QS^2/K^2,\qquad
|e|\le4(D^2+M)|S|/K.
$$

Let $B=4(D^2+M)M$ and $L=4M+B/D^2$. Then $|Q'-Q|\le L$. When $Q\ge2L$ we have $K'\ge K/2$. Using $S+S'=2g+2DS/K$ yields

$$
|Q''-Q-8g|\le (8DM+3B)/K. \tag{2}
$$

**Nonzero $g$.** Set $R=\max(2L,(8DM+3B)/(4|g|))$. At $Q\ge R$, the two-step drift has the sign of $g$ and magnitude at least $4|g|$. Below threshold in parameter space ($g<0$), each parity subsequence is bounded by $\max(Q_0+L,R+2L)$, since a visit below $R$ permits at most $2L$ increase over two steps. This proves boundedness.

If $g>0$, choose $S_0=0$ and $Q_0\ge R$ to obtain divergence. The bound $R$ depends on $S_0$ and the fixed parameters only. Any unbounded orbit must enter this region, since $S$ is bounded. From the first such entry one parity grows at least linearly. The one-step jump bound implies the same for the other parity. The right hand side in (2) is then $O(1/n)$. Summing gives $Q_n=4gn+O(\log(1+n))$. Divide by $2c^2$ and add the bounded vertical energy.

**Critical case.** Here $g=0$. Let $\eta=2\min(D,D^2-D)>0$. By (1),

$$
|S|-|S'|=\big(1-|2D/K-1|\big)|S|\ \ge\ \eta |S|/K.
$$

Hence $\sum |S|/K\le M/\eta$. Since $S+S'=2DS/K$, every partial sum of $S$ has absolute value at most $DM/\eta+M$. The formula for $e$ bounds $\sum |e|$ by $4(D^2+M)M/\eta$. Thus $Q$ is bounded even at the threshold. Now $K$ belongs to a compact subset of $(D,\infty)$, so $\sup|2D/K-1|<1$. The vertical deviation tends geometrically to zero. The increments of $(-1)^n X_n$ are absolutely summable by (1). This proves convergence to the announced two-cycle.

## Independent checks

The [executable check](../scripts/verify_wave10_threshold.py) refits the linear anchor to eight synthetic two-frame histories at each $h$. It sets one Galerkin coefficient in the production model. Six long sequences are computed from (1) in FP64. At nine checkpoints per sequence and four other states, the next state is compared to a direct FP64 solve built from the predictor, FP64 dense and Woodbury reconstructions using the fitted tensors, and the actual FP32 cell. This does not accumulate 65,536 FP32 steps. The separate [4,096-step experiment](WAVE10_THEORY.md#7-numerical-verification-and-reproduction) checks accumulated FP32 error. The [tests](../tests/test_wave10_threshold.py) verify the scaled linear system, enclosure and two-step drift with exact fractions and check more initializations numerically.

For $\alpha=0.02,\ \kappa=10.02,\ b=0.02$ the critical nominal step is 0.2. The first three rows use $z_0=(3,1)$ in the same physical coordinates. The other rows illustrate dependence on initialization and the sharp case.

| $h$ | $b$ | Initial state | $H_0$ | $H_{65536}$ | Mean energy increment |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.02 | (3,1) | 5 | 0.5000 | −0.00006866 |
| 0.2 | 0.02 | (3,1) | 5 | 5.0000 | 0 |
| 0.4 | 0.02 | (3,1) | 5 | 136.0710 | 0.00199998 |
| 0.2 | 0.02 | (−2,−7) | 26.5 | 26.4300 | −0.00000107 |
| 0.4 | 0.02 | (0,1) | 0.5 | 0.5000 | 0 |
| 0.2 | 0.04 | (3,1) | 5 | 267.1440 | 0.00400000 |

The rows have equal step counts and different model-time spans. Only the proof gives the long-time classification. A finite partial trajectory would be insufficient. Neither the constructed skew coefficients nor the critical step have been inferred for the trained policies.

[Humphries and Stuart (1994), Theorem 3.8](https://www.math.mcgill.ca/humphries/research/papers/0731075.pdf#page=14) analyze absorbing sets for algebraically stable Runge–Kutta schemes under their dissipativity hypotheses. The predictor used here freezes one state-dependent factor outside the solved midpoint and is not that fully implicit method. [Simo and Armero (1994)](https://doi.org/10.1016/0045-7825%2894%2990042-6) distinguish unforced energy stability and long-term dissipation for flow solvers. Our addition is the precise boundary for the stated anchored Galerkin family. No priority claim is made for the general distinction.

Recompute the [numbers](../results/wave10_archive/theory/threshold.json) with the following commands.

~~~bash
python scripts/verify_wave10_threshold.py
python -m pytest -q tests/test_wave10_threshold.py tests/test_wave10_theory.py
~~~
