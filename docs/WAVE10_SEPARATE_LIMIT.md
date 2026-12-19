# The sharp limiting problem for separate charges

Use the definitions and normalization of the [cumulative theorem](WAVE10_CRITICAL_WINDOW.md). The preceding upper bound for checking the last charge already separates the cumulative and pointwise rules. Here we characterize the optimal constant with **every** inspected charge checked separately. The answer is variational. It gives a convergent sequence of finite convex optimization problems. We distinguish this from the elementary integral formula in the cumulative case.

## A curve over the erased commands

Let $\alpha=\gamma+2\rho(1+\gamma)$, $\beta=1/\alpha$. Use real Hilbert spaces of unrestricted dimension. In the problem below the variable $s$ measures the fraction of a single window erased, not physical time. Choose a unit-vector curve $q(s)$ for $0\le s\le1$, vectors $v,Z$ in the same space and a number $g\ge0$. Use $u=\|v\|$ and $k(s)=\langle q(0),q(s)\rangle$. Require

1. $\langle v,q(0)\rangle=0$ and $\|q(s)-q(t)\|\le u|s-t|$.
2. Chords can only shorten under translation, $\|q(s+a)-q(t+a)\|\le\|q(s)-q(t)\|$ whenever $s,t,a\ge0$ and all arguments are in the interval.
3. $k(t)-k(s)\ge\int_s^t\langle v,q(x)\rangle\,dx$ for $0\le s<t\le1$.
4. $2\langle Z,v\rangle\ge g+\alpha u^2$ and $2\langle Z,q(s)-q(t)\rangle\ge g(t-s)$ for $s<t$.

The third condition concerns the first increment. It prevents using an arbitrary initial velocity followed by an incompatible turn. It does not require a derivative at the origin.

Define the convex nonincreasing function
$$
 G(A)=\sup\{g-A\|Z\|^2:\text{the four requirements hold}\},\qquad A>0.
$$
It is finite since $g\le4\|Z\|$, nonnegative by the constant curve with $Z=v=0$, and zero for $A\ge\beta$ by the first inequality of condition 4. Thus it is continuous on $(0,\infty)$. For small $A$ it is of order $1/A$. For a direct lower bound take $q(s)=(\cos s,\sin s)$, $v=(0,-1)$ and $Z=t(0,-1)$. The third condition is an equality. We can take $g=2t\cos1$ for all sufficiently large $t$. Set $t=\cos(1)/A$.

**Theorem.** Under nonexpansive free maps and the immediate margin, if $m/\sqrt H\to l\in(0,\infty)$, then $W_{\rm pt}(H,m)/H$ converges to the unique $C_{\rm pt}\in(0,\beta)$ satisfying
$$
 T(C_{\rm pt})=1,\qquad
 T(c)=\frac c\beta+c\int_0^\beta
 \frac{dA}{A^2+c A G(A)/l^2}.
 \tag{1}
$$
Finite-dimensional systems with scalar commands of magnitude at most one, unit input vector and price $\rho$ suffice to approach the limit. For full margin, each action can be the unique greedy minimizer. The dimension and the time-varying free maps may depend on the horizon. There is no assertion of a matching construction with one fixed PDE.

The time in (1) increases strictly and continuously from zero to a value above one at $c=\beta$. The small-$A$ bounds on $G$ justify continuity there by domination, using the integrand including its factor $c$. Equivalently, $T(c)$ is the time to divergence when integrating backwards from $P(1)=0$ under
$$
 -P'=1+P G(c/P)/l^2.
 \tag{2}
$$
Use zero for the second term at $P=0$. The right side is continuous and positive, so separation of variables suffices.

## Upper bound by averaging histories

As in the cumulative proof let $\sum_t\|z_t\|^2=1$, $D_t=z_t-x_t$, $d_t=\|D_t\|$, $\Delta_t=d_t^2-d_{t-1}^2$, and $Q_t^j$ be the gap to the history whose last $j$ commands have been erased. Then $Q_t^0=D_t$, $Q_t^1=D_t-r_t$ and $Q_t^j=0$ for $j\ge t$. Extend everything by zero at nonpositive times. We use the same uniform estimates
$$
 \max_t d_t^2+\sum_t(|\Delta_t|+\|r_t\|^2+|\langle D_t,r_t\rangle|)=O(1),
 \qquad J/J_0=\sum_t d_t^2+O(\sqrt H).
$$

Fix a nonnegative Lipschitz weight $h$ vanishing at one, write $h_t=h(t/H)$ and use the following direct sums over $1\le t\le H$:
$$
 Q_j=(\sqrt{h_t/H}\,Q_t^j)_t,\qquad
 Z_H=(m\sqrt{h_t/H}\, z_t)_t,\qquad V=m(Q_0-Q_1),\qquad
 g_H=\frac{m^2}{H}\sum h_t\Delta_t .
$$
All norms and $g_H$ are uniformly bounded. The following estimates hold uniformly over $0\le j\le m$ and over the trajectories.

* The squared norms of all $Q_j$ differ from $\|Q_0\|^2$ by $O((\sqrt H+m)/H)$. Indeed $\|Q_t^j\|^2\le d_{t-j}^2$ bounds the sum of positive excesses over $d_t^2$ by $j\sum|\Delta_t|$. At deadline $H$ the cumulative comparison with length $j$ bounds $\sum(d_t^2-\|Q_t^j\|^2)$ above by $O(\sqrt H)$ by Cauchy–Schwarz. This proves the estimate in absolute sum before weighting.
* For $j\ge1$, $\|Q_t^{j-1}-Q_t^j\|\le\|r_{t-j+1}\|$. Shifting $h$ back yields $m^2\|Q_{j-1}-Q_j\|^2\le\|V\|^2+O(m/H)$. Further $\langle V,Q_0\rangle=O(m/H)$. Applying a common free step to both histories gives $\|Q_{i+1}-Q_{j+1}\|^2\le\|Q_i-Q_j\|^2+O(1/H)$.
* For $1\le j\le m$,
$$
 m^2(\|Q_{j-1}\|^2-\|Q_j\|^2)
 \ge\frac{m^2}{H}\sum_{t<H}(h_t-h_{t+1})\|Q_t^{j-1}\|^2
 = g_H+o(1).
$$
The inequality uses $\|Q_t^j\|\le\|Q_{t-1}^{j-1}\|$, and the equality uses the absolute sum estimate and $|h_t-h_{t+1}|=O(1/H)$. The separate charge inequalities now give
$$
 2m\langle Z_H,Q_{j-1}-Q_j\rangle\ge g_H+
 \mathbf 1_{\{j=1\}}\,\alpha\|V\|^2-o(1).
$$

Linearly interpolate the $Q_j$ at $j/m$. Along a subsequence all mutual inner products of this curve, $V$ and $Z_H$, and the real numbers $g_H$, have limits. To see this first extract on a countable dense grid. The uniform norm and Lipschitz bounds extend convergence to the whole interval. Each finite limiting Gram matrix is positive semidefinite. Taking the span of the formal vectors, quotienting zero lengths and completing gives a common Hilbert space.

Write $S=\lim\|Q_0\|^2$. For $S>0$ divide limiting vectors by $\sqrt S$ and $g=\lim g_H/S$. The preceding estimates give requirements 1 and 2 by iteration, since $m/H\to0$. They give requirement 4 by summing over any subinterval and keeping the immediate inequality separately. For requirement 3 use the one-step chord estimate with $i=0$ and $Q_1=Q_0-V/m$:
$$
 \|Q_0-Q_{j+1}\|^2-\|Q_0-Q_j\|^2
 \le (2/m)\langle V,Q_0-Q_{j+1}\rangle+O(1/H).
$$
Sum from $s$ to $t$ on the mesh and pass to the limit. If $g<0$ no comparison is needed. If $S=0$, summing requirement 4's discrete inequalities and dividing by $m$ yields $\lim g_H\le0$. In every case the compactness argument proves, for fixed $A>0$,
$$
 \frac{m^2}{H}\sum h_t\Delta_t
 \le A\,\frac{m^2}{H}\sum h_t\|z_t\|^2
 +\frac{G(A)}H\sum h_t d_t^2+o(1).
 \tag{3}
$$

For $c>C_{\rm pt}$ equation (2) gives a bounded Lipschitz $P$ on $[0,1]$. Take $h=P$ and $A=\min(\beta,c/P)$. This variable coefficient is legitimate in (3). Apply (3) with weights $P$ times nonnegative piecewise linear hat functions forming a partition of unity, using the node values of $A$. Take $H$ to infinity with fixed mesh and then shrink the mesh. Both $A$ and $G(A)$ are uniformly continuous on the range used and the sums they multiply stay bounded. Multiply (3) by $H/m^2$. The reference term costs at most $c$. On the left summation by parts gives $\sum(-P'(t/H))d_t^2/H+o(1)$. Equation (2) cancels the last term on the right. Thus $\limsup W_{\rm pt}/H\le c$.

## Simultaneous realization of the comparisons

Take a feasible local choice with $g>0$. Replace $g$ by $0<g'<g$ to give slack. We now realize this rate at the stated reference cost up to an arbitrarily small perturbation. The initial increment needs special care.

### A finite list whose shift is nonexpansive

Put $\delta=1/m$ and sample $p_j=q((j-1)\delta)$ for $j=1,\ldots,m$. Adjoin a unit vector $w$ orthogonal to all data and set
$$
 p_0=\frac{q(0)+\delta(v+B w)}{\sqrt{1+\delta^2(u^2+B^2)}} .
$$
The scalar $B$ ranges over a fixed bounded interval to be specified. Chords with indices at least one obey the shift condition. For $x=(j-1)\delta$ the remaining comparisons need $k(x+\delta)\ge\langle p_0,q(x)\rangle$. Requirement 3 gives
$$
 k(x+\delta)\ge k(x)+\delta\langle v,q(x)\rangle-\tfrac12 u^2\delta^2.
$$
Expansion of the normalization and $1-k(x)\le u^2x^2/2$ show that the deficit is at most $O(\delta^2 x^2+\delta^3)$ uniformly. This estimate alone would not justify a nonexpansive map.

Use an independent plane with unit vectors $n_j$ at angle $(j-1)\delta$ for $j\ge1$ and $n_0$ at angle $-2\delta$. In that plane the overlap after the shift exceeds the original by
$$
 \cos(x+\delta)-\cos(x+2\delta)\ge c_0\delta(x+\delta)
$$
for an absolute $c_0>0$ and all sufficiently large $m$. For fixed $0<\tau<1$ set
$$
 U_j=(\sqrt{1-\tau}\,p_j,\sqrt\tau\,n_j),\qquad
 Z'=(Z/\sqrt{1-\tau},0).
$$
The extra overlap dominates the deficit for large $m$ at every index, uniformly in bounded $B$. Thus the unit vectors $U_0,\ldots,U_m$ have nonincreasing chord lengths under a shift.

There is a common nonexpansive map taking every required nonnegative multiple of $U_j$ to the same multiple of $U_{j+1}$ for $0\le j<m$, fixing zero. Indeed for lengths $b,c$ the squared distance equals $(b-c)^2+bc\|U_i-U_j\|^2$, so these prescriptions are consistent and nonexpansive. Only finitely many lengths in the finite span are needed. The following proof recalls why one may extend to the entire span. To add $x$ to a finite set of pairs $x_i\mapsto y_i$, minimize $\max_i(\|y-y_i\|^2-\|x-x_i\|^2)$ over $y$. A minimizer exists by coercivity. It is a convex combination of the active $y_i$, since otherwise moving toward their convex hull strictly reduces every active term. For these same weights the average squared distance to $y_i$ is half the weighted pairwise mean of squared distances. This is at most the corresponding input variance, which is at most the average squared distance from $x$. Thus the attained maximum is nonpositive. Extend to a countable dense subset in succession and then by continuity.

### A growing phase

Let $b=\exp(-g'/(2m^2))$ and $d_t=d_{t-1}/b$. Starting with gap $d_{t-1}U_0$, use $z_t=d_t Z'/m$. Apply the preceding map $M$ to gaps, so $F_t(x)=z_t-M(z_{t-1}-x)$. Choose displacement $r_t=d_t(U_0-bU_1)$ to return to direction $U_0$. Pay $e_t=\rho\|r_t\|^2$. The immediate margin is an equality if
$$
 2m\langle Z',U_0-bU_1\rangle -m^2(1-b^2)-\alpha m^2\|U_0-bU_1\|^2=0 .
$$
Uniformly on bounded intervals of $B$, the left side tends to
$$
 2\langle Z,v\rangle-g'-\alpha[(1-\tau)(u^2+B^2)+4\tau].
$$
For sufficiently small fixed $\tau$ this is positive at zero and negative at some finite $B$. Continuity gives a root for every sufficiently large $m$. With a scalar command of magnitude $\|r_t\|$ and direction $-r_t/\|r_t\|$, the displaced point is therefore the unique unconstrained one-step minimizer when $\gamma=1$.

For $1\le j<m$ the two trial gaps at date $t+j$ are $d_tU_j$ and $b d_t U_{j+1}$. Twice the saving on that single date, multiplied by $m^2/d_t^2$, equals
$$
 2m b^{-j}\langle Z',U_j-bU_{j+1}\rangle-m^2(1-b^2)
 \ge g-g'+o(1)>0
$$
uniformly, by requirement 4. End each phase with $m$ free decisions continuing its reference and maps. Actual distance is preserved in this unused tail. Choose the actuator perpendicular to the free successor on free decisions, so that doing nothing is optimal. At the next phase identify the entering gap with its new initial direction by a fixed orthogonal change of coordinates. The free maps may vary by date. Output coordinate rotations, with the inverse rotation on the next input, allow the actuator to be fixed throughout. Zero rates and zero reference cost are implemented by holding the gap with a free translation. A common rescaling enforces the command cap. Each finite construction uses only finite-dimensional spans.

Over any fixed positive fraction of $H$ this implements, in normalized time, squared gap $R$ with
$$
 R'=g'R/l^2,\qquad E=R\|Z'\|^2/l^2,
$$
where $E$ integrates to the sum of squared reference norms in the limit. Indeed the squared gap multiplies by $\exp(g'/m^2)$ per active decision. The final $m$ decisions occupy $o(H)$ time and incur $O(1/m)$ reference cost. A finite succession of phases gives the piecewise version by direct geometric sums. Its doubled cost divided by $H$ converges to $\int R$ because displacements and references are $O(1/m)$.

### Why a finite menu suffices

Fix $0<c<C_{\rm pt}$. The solution of (2) diverges at a positive time $s_0=1-T(c)$. At a date $s>s_0$, the value $P(s)$ can be made arbitrarily large by choosing $s$ close to $s_0$. Use the [startup construction](WAVE10_CRITICAL_WINDOW.md) on $\lfloor sH\rfloor$ steps to reach distance one. Its cost in squared reference norms is bounded by a constant $K$ uniform for $s$ in a small right neighborhood of $s_0$ since $s_0>0$. That construction passes the separate tests because after each nonzero command both freely continued states are held fixed during the inspected part of the same constant-reference block. Choose $P(s)>cK+1$.

On $[s,1]$ the continuous maximum to approximate is
$$
 P G(c/P)=\sup (Pg-c\|Z\|^2).
$$
At $P=0$ use the constant choice. By compactness and continuity, a finite selection of feasible controls approximates this upper envelope uniformly to arbitrary absolute accuracy. For example choose near-maximizers locally and take a finite subcover. Discard actions never beating the zero choice. Every active choice then satisfies $\|Z\|\le4P(s)/c$ and $g\le16P(s)/c$. Use the upper envelope of the finite collection of lines as a function of $P$. Since $P$ is strictly decreasing, only finitely many switches occur. Approximate these phases as above, reducing rates and increasing reference costs arbitrarily little. For $R(s)=1$ the total multiplicative growth is uniformly bounded at fixed $s,c$. Differentiation gives
$$
 (P R)'=-R+c E-\frac{R}{l^2}
 [P G(c/P)-(P g'-c\|Z'\|^2)].
$$
The bracket can be made uniformly as small as desired. With $P(1)=0$, integration yields $\int_s^1(R-cE)>cK$. The startup numerator is nonnegative. Hence the limiting ratio divided by $H$ exceeds $c$ for this implementation. Taking $c$ up to $C_{\rm pt}$ proves (1).

## A decreasing sequence of finite upper problems

For $n=1,2,4,\ldots$ set $\delta=1/n$ and use one positive semidefinite Gram matrix for $q_0,\ldots,q_n,v,Z$ and one scalar $g$. Write $u^2=\langle v,v\rangle$. Maximize $g-A\|Z\|^2$ subject to $g\ge0$ and

* $\|q_j\|^2=1$, $\langle v,q_0\rangle=0$ and $\|q_0-q_1\|^2\le\delta^2 u^2$.
* $\langle q_{i+1},q_{j+1}\rangle\ge\langle q_i,q_j\rangle$ for $0\le i<j<n$.
* $\langle q_0,q_{j+1}-q_j\rangle\ge\delta\langle v,q_j\rangle-\delta^2u^2/2$ for $0\le j<n$.
* $2\langle Z,v\rangle\ge g+\alpha u^2$, $2\langle Z,q_j-q_{j+1}\rangle\ge\delta g$ for $0\le j<n$.

All conditions are linear in the entries, apart from positive semidefiniteness. Sampling a feasible curve gives feasibility, including the third line by the integral and speed bounds. Conversely the first two lines bound every adjacent distance by $\delta u$. Retaining even nodes of a finer grid gives a feasible coarser grid. In the third line, summing two constraints costs at most another $\delta^2 u^2$ from moving the second sample back by one fine step, exactly within the doubled-mesh allowance.

Write $G_n(A)$ for the optimum. It can be taken nonnegative. Then $A\|Z\|^2\le g\le4\|Z\|$ and $\alpha u^2\le2\|Z\|u$ bound all entries. Compactness gives an optimizer. Along the nested meshes the same Gram limit argument as for (3) gives a curve satisfying all four requirements. The integrated error in the third line vanishes as $O(\delta)$ at fixed $A$. Consequently $G_n(A)\downarrow G(A)$. Each $G_n$ is continuous on $(0,\infty)$ and zero for $A\ge\beta$. Inserting $G_n$ into (1) gives roots decreasing to $C_{\rm pt}$ by dominated convergence and strict monotonicity. These are facts about the exact programs. A floating-point optimizer alone does not certify a rigorous upper bound.

## Explicit lower bound from a moving vector

Here is a feasible family with an algebraic value. First use $\alpha=1$ and $0<A\le1$. For $K,U>0$ set $a=(1+U^2/K^2)^{-1}$ and $\lambda=U^2/(2a)$. Work in the orthogonal sum $\mathbb R\oplus L^2[0,1]\oplus\mathbb R$ and use $\mathbf 1$ for the unit constant function. Set
$$
 \phi(t)=(e^{-\lambda t},\sqrt{2\lambda}\,e^{-\lambda(t-x)}\mathbf 1_{0\le x\le t},0),
 \qquad q_0=(0,\sqrt a\,\mathbf 1,\sqrt{1-a}),\qquad
 q(s)=q_0-U\int_0^s\phi(t)\,dt .
$$
Then $\langle\phi(s),\phi(t)\rangle=e^{-\lambda|s-t|}$ by integration. Hence all translated chords have identical lengths, and the speed is $U$. Moreover
$\langle q_0,\phi(t)\rangle=U(1-e^{-\lambda t})/\lambda$,
so $\langle q(t),q'(t)\rangle=0$. The curve has unit norm. Write
$$
 \chi=(0,\sqrt{1-a}\,\mathbf 1,-\sqrt a),\quad
 v=U(\phi(0)+\chi),\quad
 Z=(K/U,\; K\mathbf 1/(2\sqrt a),\; -U/(2\sqrt a)).
$$
Here $\chi$ is a unit vector perpendicular to $\phi(0),q_0$, and
$\langle \chi,\phi(t)\rangle\ge0$. Thus $\langle v,q(s)\rangle\le
-U^2(1-e^{-\lambda s})/\lambda=k'(s)$. This is precisely the required inequality at the first increment. Also $\langle Z,\phi(t)\rangle=K/U$ and $\langle Z,\chi\rangle=U$. Thus all inequalities in requirement 4 hold with equality for $g=2K$, with
$$
 \|v\|^2=2U^2,\qquad \|Z\|^2=K^2/U^2+(K^2+U^2)^2/(4K^2).
$$

Take $1\le x<\sqrt2$, $A=x(2-x^2)$, $K=x^3/(2-x^2)$ and $U^2=Kx$. Then $A(g-A\|Z\|^2)=x^4(x^2-1)$. For general $\alpha$ multiply $Z,g$ by $\alpha$ and set $A/\beta=x(2-x^2)$ to obtain
$$
 A G(A)\ge x^4(x^2-1).
 \tag{4}
$$
This is an attainable family in the local problem. It gives a lower bound on the limiting ratio since it gives an upper bound on the comparison time. No optimality of this particular curve is assumed.

For a positive test value $c$ the resulting time bound, after substituting $x$, reads
$$
 T(c)\le\frac c\beta+\int_1^{\sqrt2}
 \frac{c\beta(3x^2-2)\,dx}
 {\beta^2x^2(2-x^2)^2+(c/l^2)x^4(x^2-1)}.
 \tag{5}
$$

## An upper bound using three comparisons

Fix $0<A<\beta$ and $\eta=A/\beta$. An optimizer exists by the compactness argument for the decreasing grid problems. Its $g$ is positive by (4). Let $W$ be a weak subsequential limit of $(q(1-h)-q(1))/h$ as $h\downarrow0$. These vectors are bounded and lie in a separable closed span. The unit norm and speed bounds give $W\perp q(1)$ and $\|W\|\le u$. Test the first increment, the whole interval and the last increment. Their respective upper bounds on $g$ are
$$
 2\langle Z,v\rangle-\alpha u^2,\qquad
 2\langle Z,q(0)-q(1)\rangle,\qquad 2\langle Z,W\rangle .
$$
For $0<r<1$ set $U=Ar^2$, $B=A(1-r^2)$ and choose the positive weights
$$
 a=\eta r^2(1+r)/2,\qquad c=\eta r(1-r^2)/2,\qquad
 b=1-a-c=1-\eta(r^2+r)/2 .
$$
Here $a\alpha=a^2/U+c^2/B$. Weight the three bounds by $a,b,c$ in order. Completing squares gives
$$
\begin{aligned}
 b^2(1/U+1/B)-G(A)
 &\ge U\left\|Z-\frac{av+bq(0)}U\right\|^2
 +B\left\|Z-\frac{cW-bq(1)}B\right\|^2\\
 &\quad +\frac{c^2}B(u^2-\|W\|^2).
\end{aligned}
$$
Equality with zero would require all three bounds to be tight, both squares to vanish and $\|W\|=u$. Write $K=g/2$. By requirement 4 on both subintervals, tightness over the whole interval implies $\langle Z,q(0)-q(t)\rangle=Kt$ at every $t$. The first square gives
$$
 \langle v,q(0)-q(t)\rangle
 = (U/a)Kt-(b/a)(1-k(t))\le(U/a)Kt .
$$
Requirement 3 now gives $1-k(h)\le(U/a)Kh^2/2$. Compare the last chord to the first by requirement 2 and take the weak limit. Since the first increment is tight,
$$
 \|W\|^2\le(U/a)K
 =\left(1-\frac{\alpha U}{2a}\right)u^2<u^2 .
$$
This is a contradiction.

The resulting upper bound on $A G(A)$ is $b^2/[r^2(1-r^2)]$. Differentiating gives the unique minimum where $\eta=(4r^2-2)/(r^2(r+1))$. The expression on the right increases from zero to one on $(1/\sqrt2,1)$ and the bound diverges at either endpoint of $(0,1)$. Using a fresh parameter $x=1/r$ gives
$$
 \eta=\frac{2x(2-x^2)}{x+1},\qquad
 A G(A)<\frac{x^2(x-1)(x+2)^2}{x+1}.
$$
The substitution in (1) yields the strict lower time bound
$$
 T(c)>\frac c\beta+c\beta\int_1^{\sqrt2}
 \frac{2(3x^2+2x^3-2)\,dx}
 {4\beta^2x^2(2-x^2)^2+(c/l^2)x^2(x^2-1)(x+2)^2}.
 \tag{6}
$$

## Certified bounds for finite window scales

For each row we enclose the limiting coefficient. The bracket concerns the ratio divided by the horizon as $H$ grows. It does not enclose the ratio at any fixed horizon.

| $\beta$ | $l$ | Lower | Upper |
| --- | ---: | ---: | ---: |
| 1 | 1/2 | 0.77575 | 0.80043 |
| 1 | 1 | 0.53735 | 0.56188 |
| 1 | 2 | 0.26232 | 0.27226 |
| 25/26 | 1/2 | 0.75092 | 0.77444 |
| 25/26 | 1 | 0.52428 | 0.54813 |
| 25/26 | 2 | 0.25883 | 0.26878 |

Both endpoints are strict. For the lower endpoint, extend (5) to $1414213562374/10^{12}>\sqrt{2}$. Its integrand remains positive on the added interval. Partition into 2,048 equal panels. Let $N=3x^2-2$ and write $D$ for the denominator in (5). Bound $0<a\le D\le b$ on each panel using the decrease of $x(2-x^2)$, accounting for the possible zero under squaring, and the increase of $x^4(x^2-1)$. The chord bound $1/D\le(a+b-D)/(ab)$ lets us integrate $N$ and $ND$ exactly, rounding each contribution up in multiples of $10^{-29}$. Each resulting upper time bound is strictly below one. For the upper endpoint use (6) with 1,024 equal panels through $1414213562/10^9<\sqrt2$. If $N,D$ denote its numerator and denominator, then $\int N/D\ge(\int N)^2/\int ND$ per panel. Integrate both polynomials exactly and round each quotient down in multiples of $10^{-29}$. The resulting lower time bound is above one in every row. These arithmetic certificates require no optimizer.

The [rational reader](../paper/wave10/review/critical.py) checks both sides. The [tests](../tests/test_wave10_critical.py) compare numerical quadrature, a direct Gram construction, prescribed shifts and the actual pulse costs. The coupled curve problem determines the sharp constant. The endpoints in this table are analytic bounds and need not be optimal.

For [affine free maps](WAVE10_AFFINE_LIMIT.md), stationarity of the limiting Gram matrix and equality in the third condition impose additional restrictions. A rational upper certificate gives a strict separation from the general pointwise coefficient at every positive finite scale.
