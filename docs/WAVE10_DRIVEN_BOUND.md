# Sharp cost ratios with a common drive

The [unforced comparison](WAVE10_LOCAL_MARGIN.md) controls the size of the free state relative to the origin. A common drive may break that assumption even when it leaves the distance between trajectories unchanged. This note quantifies the resulting difference. It also places the [constant-load shear](WAVE10_PREVIEW.md) in a larger class. No general contraction assumption is made for turbulent feedback experiments.

## What is compared

Use $x_0=z_0$, and let $z_t=F_t(z_{t-1})$, $y_t=F_t(x_{t-1})$ be the two zero-action successors under the same exogenous input, with $x_t$ the result of the selected action. Write $J_0=\sum\|z_t\|^2/2$ and $J=\sum(\|x_t\|^2/2+e_t)$ through $H$. The following conditions concern the actual outcomes on the pair of trajectories.

1. $\|y_t-z_t\|\le q\|x_{t-1}-z_{t-1}\|$ with $q\ge0$. In particular a common additive force of any size is allowed on a $q$-Lipschitz free map. The origin need not be fixed.
2. $e_t\ge\rho\|x_t-y_t\|^2$ with $\rho\ge0$. For example a unit-norm sampled single input at price $\rho$ meets this with equality. A charge on a command does not directly specify this parameter without its effective state response.
3. At every step the realized local saving satisfies

$$
 \frac{\|y_t\|^2-\|x_t\|^2}{2}-e_t
 \ \ge\ \gamma\left(\frac{\|x_t-y_t\|^2}{2}+e_t\right), \qquad 0\le\gamma\le1.
$$

For affine action response with quadratic effort, $\gamma=1$ means minimization on the segment from zero to the chosen command. For $\gamma<1$ the class may include deliberately excessive responses. These are worst cases for the specified inequality. We do not assert they will be chosen by a true cost minimizer over a larger control set.

## Exact worst case in dimension two

**Theorem.** The smallest factor $K$ such that $J\le K J_0$ for all such histories has the following representation. Put

$$
 \alpha=\frac{2}{(1+\gamma)(1+2\rho)},\qquad p=1-\alpha,\qquad
 g=p^2+2\rho\alpha^2=1-\frac{2\gamma\alpha}{1+\gamma}.
$$

For each $0\le k\le H$, define a linear map $M_k$ on scalar sequences $v_1,\ldots,v_H$. Start with $d_0=0$, and compute $Y_t=v_t+q d_{t-1}$. Use

| Steps | Output $(M_k v)_t$ | Update $d_t$ |
| --- | --- | --- |
| $t\le k$ | $\sqrt{g}\,Y_t$ | $pY_t-v_t$ |
| $t>k$ | $Y_t$ | $Y_t-v_t$ |

Then

$$
                  K=\max_{0\le k\le H}\|M_k\|_2^2 . \tag{1}
$$

Here the norm is the Euclidean operator norm. A linear system in two dimensions with common affine forcing, a fixed unit input and at most one quarter turn attains the bound. Its rule uses $2/(1+\gamma)$ times the true one-step optimizer. At $\gamma=1$ this is exact greedy control. Scaling the initial state and drive can satisfy any given positive action cap. For $q=0$ or $H=1$ the factor is one.

The index $k=0$ yields the identity. This covers $H=1$ by taking zero action. For $q=0$ a common free successor suffices for dominance. In the remainder take $H\ge2$ and $q>0$.

### Direction and size of the response

Fix one step. If $y-x\ne0$, set $b=(y-x)/\|y-x\|$. Rearranging the local condition gives

$$
 2\langle y,y-x\rangle\ge(1+\gamma)(\|y-x\|^2+2e).
$$

Thus $x=y-\delta\langle b,y\rangle b$ for $0<\delta\le\alpha$. Also

$$
 a^2=\|x\|^2+2e \le \|y\|^2-\frac{2\gamma}{1+\gamma}\delta\langle b,y\rangle^2 .
$$

The zero-displacement case has $e=0$, $\delta=0$. For any $P\ge0$ the right side plus $P\|x-z\|^2$ is convex in $\delta$. Its maximum is bounded by the larger endpoint value. At $\delta=0$ the solution does nothing. At $\delta=\alpha$ the parallel coordinate is multiplied by $p$ and contributes $g$ times its free square to the charge $a^2$. Both endpoints attain the corresponding local bounds with effort $\rho\|x-y\|^2$.

### A scalar recurrence

To test a prospective ratio $\lambda>1$, start with $P_0=0$. At a step with $h$ decisions left put $P=P_{h-1}$ and $w=y-z$. The expression to bound is

$$
           a^2-\lambda\|z\|^2+P\|x-z\|^2 . \tag{2}
$$

At the zero endpoint, or in a coordinate perpendicular to $b$, maximizing over its scalar $z$ in $(z+w)^2-\lambda z^2+P w^2$ gives $T_0(P) w^2$. In the parallel coordinate at the other endpoint maximize

$$
 g(z+w)^2-\lambda z^2+P(pw-\alpha z)^2 .
$$

If $D_h=\lambda-g-\alpha^2P>0$, these calculations give

$$
 \begin{aligned}
 T_0(P)&=P+\lambda/(\lambda-1),\\
 T_1(P)&=g+p^2P+(g-\alpha pP)^2/D_h
        =\frac{g\lambda+P(\lambda p^2-g)}{\lambda-g-\alpha^2P},\\
 P_h&=q^2\max(T_0(P),T_1(P)).
 \end{aligned} \tag{3}
$$

The maximizing scalar $z$ is $w/(\lambda-1)$ or $(g-\alpha pP)w/D_h$, respectively. Thus (2) is at most $P_h\|x_{t-1}-z_{t-1}\|^2$. Backward induction or summation telescopes the differences. At the first decision $w=0$, so $D_H=0$ is also allowed there.

### Existence of the critical value

For $H\ge2$, $q>0$ the sharp value is the unique $\lambda>1$ satisfying $D_H=0$ with all earlier pivots strictly positive. The uniqueness uses the following facts.

* At fixed $\lambda$ the larger of the two functions is strictly increasing in $P$ on its domain. The derivative of $T_1$ is $(p\lambda-g)^2/D_h^2$. If it vanishes, $T_1$ is constant and $T_1(0)=g\lambda/(\lambda-g)\le T_0(0)$.
* At fixed $P$ both maxima are nonincreasing in $\lambda$ by their variational form. Thus each $D_h$ is continuous and strictly increasing on the interval where all preceding pivots are positive. It diverges positively at infinity, since the coefficients remain bounded for each fixed $h$.
* $P_1=q^2\lambda/(\lambda-1)$, so $D_2$ has a root above one. Suppose $D_h$ has its root with all earlier pivots positive. At that root $P_{h-1}>P_{h-2}$, since $P_1>0$ and (3) is strictly increasing in the incoming $P$. Near the root from above, the limiting $P_h$ is strictly larger than $P_{h-1}$ at the root. To see this even if the limit diverges, evaluate (3) at a fixed intermediate argument between $P_{h-2}$ and $P_{h-1}$. Hence $D_{h+1}$ starts negative and has exactly one zero further to the right.

### One change of direction suffices

In backward order the parallel endpoint can become better only once. Multiply $T_1(P)-T_0(P)$ by the positive denominator $D_h$. The result is a quadratic in $P$ with positive leading coefficient $\alpha^2$ and nonpositive value at zero. Hence on the nonnegative domain the region of strict positivity is a suffix. At ties choose the perpendicular endpoint. The coefficients $P_j$ increase in backward order, so in **forward** order the parallel steps form a prefix.

At the critical value choose $z_1$ along the actuator, of unit norm. Then $w_1=0$ and the first value in (2) is zero since $D_H=0$. Thereafter choose $w_t$ along the better direction with magnitude $q\|x_{t-1}-z_{t-1}\|$ and use the scalar maximizing $z_t$ above, with its sign matched to the signed $w_t$. Every step in the upper bound is then an equality. This choice is feasible with a fixed unit input along the first coordinate, free linear part $qI$ except for $q$ times a quarter turn at the first transverse step, and offsets $f_t=z_t-A_tz_{t-1}$ fixed before execution. Take $x_0=z_0=0$. A parallel history stays on the first axis until the quarter turn and then stays on the second axis. These are precisely the two rows in (1). Conversely each such matrix is realized by these choices with any prescribed scalar sequence $v$. This proves both the upper bound and its attainability.

The construction uses a known current offset. It does not require access to a future realized disturbance. In a worst-case comparison, designing the sequence in advance is allowed. Restricting the offsets to a particular random generator would change the question.

## Two elementary endpoints

### Local non-increase alone

Take $\rho=\gamma=0$. Write $D_t=\|x_t-z_t\|$ and $a_t^2=\|x_t\|^2+2e_t$. Then $a_t\le\|z_t\|+qD_{t-1}$ and $D_t\le2\|z_t\|+qD_{t-1}$. With $S$ the lower shift on $H$ entries this gives the upper bound

$$
 K\le\|(I+q S)(I-q S)^{-1}\|_2^2 .
$$

Equality follows by reflecting $x_t=-y_t$ in a scalar system $F_t(x)=-q x+f_t$ with $z_t$ nonnegative. Indeed $x_t-z_t$ remains nonpositive and both inequalities are equalities. A nonnegative maximizing input exists by the entrywise nonnegative matrix. A reflection has zero saving. Scaling its response slightly toward zero makes savings strict on nonzero commands and approaches the same factor.

At $q=1$ the matrix is the transpose of the triangular matrix of [Davies and Simon (2006), Theorem 2](https://arxiv.org/pdf/math/0603098). Its squared norm is $\cot^2(\pi/(4H))$. To see this directly, set $w_0=0$ and maximize $\sum(w_j+w_{j-1})^2/\sum(w_j-w_{j-1})^2$. For a generalized eigenvalue $\lambda$, put $c=(\lambda-1)/(\lambda+1)$. The equations give $w_{j+1}+w_{j-1}=2cw_j$ in the interior and $w_{H-1}=cw_H$. Hence $w_j=\sin(j\theta)$, $c=\cos\theta$, $\cos(H\theta)=0$. The smallest positive angle $\pi/(2H)$ gives the maximum.

### Full margin

Let $\gamma=1$ with no additional effort floor, $\rho=0$. Then $p=g=0$ in (3), so

$$
                     K=\sum_{j=0}^{H-1}q^{2j} .
$$

Here is an alternative proof that also handles a shortfall in the measured margin. Suppress the time index. Let $\sigma=\langle x,y\rangle-a^2$, $\eta=(-\sigma)_+$. In an enlarged Euclidean space put

$$
 X=(x,\sqrt{2e},\sqrt{|\sigma|}),\quad Y=(y,0,2\sqrt\eta),\quad
 Z=(z,0,2\sqrt\eta).
$$

Then $\langle X,Y\rangle=\|X\|^2$. Let $P$ be the orthogonal projection onto the span of $X$, so $X=PY$. With $D_t=\|x_t-z_t\|$, $A_t=\|PZ\|$, $B_t=\|(I-P)Z\|$ we have

$$
 D_t^2\le\|X-Z\|^2\le q^2D_{t-1}^2+B_t^2,\qquad
 \|X\|\le A_t+qD_{t-1}.
$$

Summation gives $\sum q^2 D_{t-1}^2\le(K-1)\sum B_t^2$. By the triangle inequality and Cauchy--Schwarz,

$$
 2J+\sum|\sigma_t|\le
 \left(\sqrt{\sum A_t^2}+\sqrt{(K-1)\sum B_t^2}\right)^2
 \le K\left(2J_0+4\sum\eta_t\right).
$$

At zero shortfall this implies the claim. Equality in the uniform factor is possible with $k=1$, $v_1=1$, $v_t=-q^{t-1}/(K-1)$ for $t\ge2$. The extra coefficients on the shortfall are only sufficient.

## Fixed positive price or margin

For $q=1$ and $\alpha<2$, the exact asymptotic growth is

$$
             \lim_{H\to\infty}\frac{K}{H}
             =\beta=\frac{\alpha}{2-\alpha}
             =\frac{1}{\gamma+2\rho(1+\gamma)} .
$$

With a displacement along a unit direction $b$, write $w=y-z$. In that direction the outgoing gap is $(1-\delta)w_b-\delta z_b$. For $\delta\in[0,\alpha]$, completing the square gives

$$
 ((1-\delta)w_b-\delta z_b)^2\le w_b^2+\beta z_b^2 .
$$

Other directions are unchanged. Thus $D_t^2\le D_{t-1}^2+\beta\|z_t\|^2$. By $a_t\le\|z_t\|+D_{t-1}$, $\sqrt K\le1+\sqrt{\beta(H-1)}$. Conversely choose $k=\lfloor\sqrt H\rfloor$ in (1), $v_t=p^{k-t}$ through $k$ and zero thereafter, with $p^0=1$. The gap at $k$ is $-\alpha\sum_{j=0}^{k-1}p^{2j}$, and every subsequent output is this same gap. The tail alone gives $K\ge(H-k)\beta(1-p^{2k})$. The limit follows. With neither margin nor effort floor the factor instead grows quadratically in $H$.

For positive price at full margin the finite case often needs only the first aligned step. Whenever $k=1$ is optimal, let $T=\sum_{j=1}^{H-1}q^{2j}$. The ratio is the larger root of

$$
             (\lambda-g)(\lambda-1)=\lambda\alpha^2 T .
$$

Indeed with $v_1=1$ each later output equals $v_t-\alpha q^{t-1}$. Maximizing the ratio yields $v_t=-\alpha q^{t-1}/(\lambda-1)$. The formula supplies a lower bound even when more than one aligned step would help.

## Realization on a shear

For $0<q\le1$ the two directions can be the normalized cosine and sine of one spatial frequency. Use $\omega=\sqrt2(x_1\cos y+x_2\sin y)$, viscosity $\nu=-\log q$, and unit periods. During the first half set the uniform transverse speed to $\pi$ for the single rotation period, and to zero otherwise. Set it to zero during every second half. This is a prescribed time-dependent uniform velocity, which can be sustained by a spatially uniform body force. It is excluded from vorticity cost. The rotation can also be achieved by a smooth prescribed speed of the same integrated angle. The free map on the two coefficients is $qI$ or $q$ times a quarter turn.

Apply the control and exogenous vorticity profiles only in the second half, each multiplied by $\nu/(1-e^{-\nu/2})$ or by 2 at $\nu=0$. Their integrated effects are $b u_t$ and $f_t$ in the normalized coordinates. In the first half the Fourier mode decays by $\sqrt q$. Thus a single reading at $y=0$ after the transport, together with the known current load, yields the free cosine coefficient $\sqrt{q/2}\,\omega(0)+f_{t,1}$. The controller chooses the scalar command at that point. This is a fixed sampled unit actuator with the same pulse timing in every period. The sensor timing and prescribed mean flow differ from the [constant-load example](WAVE10_PREVIEW.md). Neither setup is a model of sparse, noisy turbulence measurements.

## Verification and scale

Use $H=500$. The table gives the **worst cumulative cost ratio** over the stated class. The final column is the number of aligned periods in a realization attaining the lower bracket at $q^2=62499/62500$.

| Margin $\gamma$ | Effort floor $\rho$ | $q=1$ | $q^2=62499/62500$ | Aligned periods |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 405284.06790 | 403972.70926 | 499 |
| 0 | 0.01 | 22682.19918 | 22598.07125 | 47 |
| 0.5 | 0 | 993.88114 | 989.93501 | 3 |
| 0.5 | 0.01 | 938.21169 | 934.48722 | 3 |
| 1 | 0 | 500.00000 | 498.00929 | 1 |
| 1 | 0.01 | 480.64279 | 478.72938 | 1 |

The last row has exactly the response price of the constant-load example. At its $q$ the constant case reaches a ratio of 182.76626, about 38.2% of the sharp bound allowing arbitrary common loads and rotations. The $q=1$ column includes inviscid transport. At zero margin, the maximizing policy spends the full available stage saving. Large numbers in this row give no estimate of the performance of a cost-minimizing policy. None of the displayed maxima is an observed frequency or a statistical estimate.

* The [independent integer comparison](../paper/wave10/review/driven.py) brackets each ratio between rationals of width $2\times10^{-7}$. The candidate brackets come from double precision, but the comparisons use integer products, including selection of each branch. The lower test fails only at the final pivot, so its selected sequence witnesses the lower bound.
* [Independent singular value calculations](../scripts/check_wave10_driven.py) enumerate 12,192 schedules for $2\le H\le8$ over two values of $q$, three margins and four prices. For every configuration the best ordered sequence matches the unrestricted maximum over axis schedules. The proof addresses arbitrary directions as well.
* For the twelve 500-period cases we solve for a leading eigenvector of the appropriate $M_k^\top M_k$, build the offset sequence in advance, then propagate the two-dimensional system with action charges. We also integrate the sampled shear fields on 16 and 32 points with exact spectral subflows. The command discrepancy is below $10^{-10}$ and the absolute prefix ratio discrepancy divided by $\max(1,\text{ratio})$ is below $10^{-9}$.

[Brackets and checks](../results/wave10_archive/theory/driven.json) · [Two-coordinate paths](../results/wave10_archive/theory/driven.csv).

### Relation to prior results

[Davies and Simon](https://doi.org/10.1016/j.jat.2006.03.006) already derive the cotangent norm. [Shi and Chen](https://doi.org/10.1016/j.automatica.2013.04.042) study finite-horizon induced norms of switched linear systems, including restrictions on the worst switching laws. [Goel and Hassibi](https://arxiv.org/abs/2107.13657) study competitive control against an informed comparator. Here the denominator is the cost of a common untreated history, and the admissible policy class is specified by the observed local margin and price. The reduction from this class to an ordered two-axis system, and its realization on a shear, are the claims to examine. We have no priority claim on induced-norm computation or the underlying matrix identities.

~~~bash
python -I -S paper/wave10/review/driven.py
python scripts/check_wave10_driven.py
python -m pytest -q tests/test_wave10_driven.py
~~~
