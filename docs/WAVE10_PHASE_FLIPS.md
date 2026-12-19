# Strictly cheaper decisions, a majority of wins and a negative mean gain

We use a single viscous Fourier mode to separate three ways of reporting performance on the same population. All comparisons use the same initial state, action price, forcing magnitude and time horizon. The controller needs a single point measurement, has a unit input cap and is the true one-period minimizer. It never sees the successive signs of the applied force.

At 500 decisions the following are **population values**. There are exactly 32,768 possible load histories. The solution uses no fitted parameters, empirical starts, Monte Carlo draws or learned predictors.

| Quantity | Result |
| --- | ---: |
| Mean cost without control | 782.7662 |
| Mean cost with greedy control | 602.9990 |
| Reduction in mean cost | +22.9656% |
| Histories improved | 19,334 / 32,768 = 59.0027% |
| Mean percentage gain over histories | −61.7386% |
| Probability of positive mean percentage gain in 256 independent histories | less than 0.0001 |

Each executed command strictly beats zero from its own state. No path fails. Both the cost difference and the percentage gain give the same winner **on each individual path**. They give opposite answers on averaging. Among the lowest eighth of untreated costs, control wins on only about 5% of paths. That eighth contributes roughly −57.5 points to the mean percentage gain but only −9.9 points to the reduction in mean cost. See the [eight groups](../results/wave10_archive/theory/flip_groups.csv).

![Weighting each path equally or by its untreated cost](../results/wave10_figures/sign_aggregation.png)

## Why the scores differ

With $R=J_g/J_0$ and $G=1-R$, for $J_0>0$ and finite moments,

$$
  1-\frac{\mathbb E J_g}{\mathbb E J_0}
  =\frac{\mathbb E[J_0G]}{\mathbb E J_0}
  =\mathbb E G+\frac{\operatorname{Cov}(J_0,G)}{\mathbb E J_0}.
$$

The two scores answer different questions. A reduction in expected expenditure weights the normalized score of an expensive untreated path more heavily. A mean of per-path percentages gives every path the same weight. The difference between averaging ratios and forming the ratio of averages is familiar, for example in [Brown (2011)](https://researchonline.jcu.edu.au/53020/). Our point is to exhibit the effect under tightly constrained control dynamics and to give both an exact finite law and a nondegenerate limit.

The units here are the pathwise charge in a specified simulator. A different weighting cannot be selected after the fact to promote an otherwise losing comparison. The primary experiment retains its paired percentage gain.

## An empirical check on the original endpoints

This is a **post hoc sensitivity**, carried out after seeing the original results. For each C-versus-B comparison put $G=(J_B-J_C)/J_0$. Compare its mean with $\sum(J_B-J_C)/\sum J_0$ and with the fraction of starts having $G>0$. A block fails under all three rules if any required trajectory is unusable or alarmed. The last rule needs a strict majority. There are no new formal tests.

| Task | Comparator | Original block wins | Wins by lower mean cost | Wins by majority |
| --- | --- | ---: | ---: | ---: |
| KS | zero / S / D / FIR | 32 / 14 / 9 / 32 | 32 / 14 / 9 / 32 | 32 / 17 / 9 / 32 |
| Jets | zero / S / D / FIR | 32 / 32 / 20 / 32 | 32 / 32 / 20 / 32 | 32 / 31 / 20 / 32 |
| Turb | zero / S / D / FIR | 0 / 31 / 11 / 31 | 0 / 31 / 10 / 31 | 0 / 31 / 9 / 31 |

The raw-cost rule changes only **one** of 384 entries, C versus D on Turb, dataset 513342 and fit label 635. Its paired mean is +0.04018 points, the pooled difference −0.10981 points and the fraction improved 126/256. The majority rule changes ten entries, including instances where losses and gains in the count cancel. None of the twelve counts changes sides of the original 26-win cutoff. The 384 entries reuse paths. They are not 384 independent replications.

All eight available crossed means retain their signs. For example the Jets comparison with zero moves from +52.16 to +53.19 points. The Turb costs still have a missing endpoint. See [crossed estimates and counts](../results/wave10_archive/evidence/weights.csv) and [each block](../results/wave10_archive/evidence/weight_blocks.csv). The example below demonstrates a risk of changing the estimand. It does not account for the principal experimental loss in Turb.

## Exact finite construction

Use the [steadily driven shear](WAVE10_PREVIEW.md), changing only the sign of its load. A sign change shifts the single spatial frequency by half a wavelength. In two real coordinates take

$$
 n=H-2,\quad h=n^{-1/2},\quad r=1-2/H,\quad s=2\sqrt n/H,\quad
 A=\begin{pmatrix}r&-s\\s&r\end{pmatrix},\quad
 z=a(1,-h)^\top,\quad f=(I-A)z=-a(0,s+(1-r)h)^\top.
$$

Here $H\ge4$, $a=1/3$ and $\rho=0.01$. Start at $x_0=z$, step to $x_{t+1}=Ax_t+\sigma_t f+e_1u_{t+1}$ and pay $\|x_{t+1}\|^2/2+\rho u_{t+1}^2$. Split the horizon at $t_j=\lfloor jH/k\rfloor$ for $j=0,\dots,k$. Use sign $+1$ on the first segment and draw an independent symmetric sign for each later segment. Hold that sign throughout the segment. Consecutive signs may agree.

Since $f_1=0$, the one-step optimum is $u_{t+1}=-(Ax_t)_1/(1+2\rho)$. The known point sensor from the shear construction supplies the numerator. It needs neither the current sign nor a forecast. To check the cap, set $p=2\rho/(1+2\rho)=1/51$ and write $x/a=(X,Y)$. The first successor has $(X,Y)=(p,-h)$. Thereafter the region

$$
 |X|\le3p,\qquad |Y|\le(1+3p)\sqrt n+h
$$

is invariant for every sign. Indeed $|rX-sY|\le(2+9p)r+2/H<3$, and $s(1+3p)+(1-r)h$ equals $(1-r)$ times the second bound. Thus the greedy rule stays within the cap and its cost advantage over zero from the reached state is $(1/2+\rho)u_{t+1}^2$.

At $H=500$ take $k=16$. In rational coordinates $x/a=(X,hY')$, the exact updates on either path are

$$
 X^+=\frac{249X-Y'}{250L},\qquad
 (Y')^+=\frac{498X+249Y'-499\sigma}{250},
 \qquad L=1\text{ for zero},\quad L=51\text{ for greedy}.
$$

The charge is $[498L(X^+)^2+((Y')^+)^2]/(18\cdot498)$ because the greedy command is $-50a X^+$. To see strictness, multiply the greedy coordinates at period $t$ by $12750^t$. The first pair of numerators is $(250,-12750)$. From time one onward, the second numerator is divisible by 17 and the first remains nonzero modulo 17 since 249 is invertible modulo 17. Thus no command vanishes.

The initial condition is carried by the coefficient of the first sign, which is fixed to one. Propagate both coordinates as linear forms in the sixteen signs. Accumulate costs as quadratic forms with common denominator $18\cdot498\cdot12750^{1000}$. The [integer reader](../paper/wave10/review/flips.py) enumerates each pair of numerators, checks all strict wins and bounds each ratio by consecutive multiples of $10^{-15}$. It also checks that averaging cancels every mixed term. An independent [complex-mode recurrence](../scripts/check_wave10_flips.py) gives the same signs on all 32,768 histories and costs within $1.5\times10^{-14}$ relative error on the development CPU. A third calculation using only propagated second moments recovers both population costs.

### From single-path wins to a 256-path block

Let $G_i=1-R_i$ denote independent draws with replacement. Markov's inequality gives

$$
 \Pr\left(\sum_{i=1}^{256} G_i\ge0\right)
 \le\left(\mathbb E\exp(G/5)\right)^{256}
 \le\left(\mathbb E\left[\left(\frac{40}{39+R}\right)^8\right]\right)^{256}.
$$

This uses $e^x\le(1-x/8)^{-8}$ for $x<8$, with $x\le1/5$. Rounding each ratio down increases the last integrand. Rounding that result up to the next $10^{-15}$ bounds the expectation from above by less than $0.963$. Thus the probability is below $0.963^{256}<10^{-4}$. The exponent and order eight are just choices for the inequality. Nothing in the experiment requires the same distribution, absence of alarms or a fixed controller across refitted blocks.

## A limit with random signs and fixed spatial frequency

A sign **draw** means selecting a sign independently, not forcing a change. Let $H$ grow as in the steady-shear family above. Set $k=k_H$ with $\sqrt{H}/k\to\tau$ for a fixed $0<\tau<\pi$, excluding $\pi/2$. Thus the typical time between draws is asymptotic to $\tau\sqrt H$. The plant parameters change with $H$. This is distinct from running a fixed plant longer.

Let $B_0,B_1,B_2$ be independent standard Brownian motions on $[0,1]$. Define

$$
 \beta=2+8\rho,\quad
 R(t)=\int_0^t e^{-\beta(t-v)}dB_0(v),\quad
 U=\int_0^1 R(t)^2dt,\qquad
 V=\frac12\int_0^1\big(B_1(t)^2+B_2(t)^2\big)dt .
$$

**Theorem.** The two costs, with the *same* sign history, have the joint limit

$$
  \frac{2}{a^2 H k}\,(J_0,J_g)
    \ \Longrightarrow\ (4\sin^2\tau\,V,\ 4\tau^2 U).
$$

The limiting variables are independent despite the common input. Put $b=(\tau/\sin\tau)^2$, $C=\sum_{j=0}^\infty(-1)^j/(2j+1)^2$ (Catalan's constant) and

$$
 \mu=\frac{1-(1-e^{-2\beta})/(2\beta)}{2\beta}.
$$

Then
$$
 \lim_{H\to\infty}\frac{\mathbb E J_g}{\mathbb E J_0}=2\mu b,
 \qquad \lim_{H\to\infty}\mathbb E\frac{J_g}{J_0}=4 C\mu b,
 \qquad \lim_{H\to\infty}\Pr(J_g<J_0)=\Pr(V>bU).
$$

Taking $\tau=1.4$, these give a **25.93% reduction in mean cost**, a **−35.70% mean pathwise gain** and a **60.64% chance of winning**. The difference is not restricted to a finely chosen finite horizon. The numerical zero crossings for the two gains are near 1.64602 and 1.06956, respectively. The win probability crosses one half near 1.64762. These values are evaluations of limiting formulas. No continuity in the plant at the excluded resonance is assumed.

### 1. The untreated mode rotates while the controlled mode relaxes

Identify the two coordinates with a complex number, let $\lambda=r+is=q e^{i\theta}$ and write $\zeta=1-ih$. We have $q^2=1-4/H^2$, $\theta\sqrt H\to2$ and $q^t=1+O(1/H)$ uniformly for $0\le t\le H$. Use $\ell_j=t_{j+1}-t_j$ for the segment lengths and $\epsilon_j$ for the random sign on segment $j$. In units of $a$, the change in the untreated state after removing the rotation and decay, between boundaries $t_j$ and $t_{j+1}$, is exactly
$$
 \lambda^{-t_{j+1}}(1-\lambda^{\ell_j})\zeta\,\epsilon_j.
$$
For $\psi_H=\theta H/k$, the coefficient is uniformly
$(1-e^{2i\tau})e^{-i(j+1)\psi_H}+o(1)$. The mean-square error of the partial sums divided by $\sqrt k$ tends to zero uniformly in probability by the martingale maximal inequality, since the random signs are independent. The fixed first segment and fixed initial state contribute $O(1/\sqrt k)$.

For each $j\ge1$ form a three-dimensional increment
$$
 \frac{\epsilon_j}{\sqrt k}
 (1,\cos((j+1)\psi_H),-\sin((j+1)\psi_H)).
$$
The jumps vanish. The partial covariance matrices up to segment $\lfloor kt\rfloor$ converge uniformly to $t\,\mathrm{diag}(1,1/2,1/2)$. Indeed, partial sums of the first and second harmonics are bounded by geometric summation because neither $e^{2i\tau}$ nor $e^{4i\tau}$ equals one. The [multidimensional martingale functional central limit theorem, Whitt (2007), Theorem 2.1](https://arxiv.org/pdf/0712.1929) gives independent limits $B_0,B_1/\sqrt2,B_2/\sqrt2$. This step is why a half-turn per segment has been excluded. Undoing the rotation preserves the norm. A final incomplete segment contributes a uniformly bounded amount before normalization. The resulting integrated squared norm is $4\sin^2\tau\,V$ after scaling.

Greedy feedback replaces $A$ by $M=\mathrm{diag}(p,1)A$. Its characteristic equation is
$$
 (pr-w)(r-w)+p s^2=0 .
$$
One eigenvalue approaches $p$. The other is
$w_H=1-(2+4p/(1-p))/H+O(H^{-2})=1-\beta/H+O(H^{-2})$.
The slow spectral projection approaches $e_2e_2^\top$ with error $O(H^{-1/2})$ and both projections are uniformly bounded for large $H$. On the fast mode the state is bounded by a geometric series. On the slow mode each segment contributes
$$
  \left(\sum_{d=0}^{\ell_j-1} w_H^d\right) P_H f/a\,\epsilon_j
   =(-2\tau e_2+o(1))\epsilon_j
$$
with $P_H$ the slow projection. At later boundaries $t_i$ the multiplier is $w_H^{t_i-t_{j+1}}$, uniformly approximated by $\exp(-\beta(i-j-1)/k)$.

For clarity, factor this multiplier into $w_H^{t_i}$ and $w_H^{-t_{j+1}}$. The latter is bounded and uniformly tends to $\exp(\beta(j+1)/k)$. Replacing the coefficients in the weighted partial sums has vanishing maximal error after scaling by $\sqrt k$, by the same martingale estimate. Summation by parts applied to the continuous limiting kernel now gives $-2\tau e_2R(t)$. The $O(1)$ motion due to the drive within a segment vanishes under the scaling. The multiplicative change in that segment on the slow mode is $O(k^{-1})$. Since the command is bounded, its total effort divided by $Hk$ also vanishes. Continuous mapping to the squared integral yields $4\tau^2 U$, jointly with the preceding untreated limit. Segment and calendar time agree asymptotically since $|t_j/H-j/k|\le1/H$.

### 2. Why expectations of ratios converge here

Weak convergence alone would leave the paired score unsettled. We give a lower-tail bound on $Z=2J_0/(a^2 H k)$. All constants in this paragraph may depend on $\tau$.

Within a group of $m\ge8$ consecutive whole segments, condition on its incoming state and earlier signs. At each period of the second half of the group the untreated state includes contributions from at least $m/4$ completed independent segments (the first fixed sign, if present, is omitted). Each such contribution has magnitude bounded below in units of $a$. This follows from $q^H\to1$ and $|1-\lambda^{\ell_j}|\to2\sin\tau>0$. Thus its conditional expected squared norm is at least $c_1m$ in those units. The total $T$ of squared norms in the group satisfies
$$
 \mathbb E[T\mid\text{past}]\ge c_2m^2 H/k,\qquad
 \mathbb E[T^2\mid\text{past}]\le3\big(\mathbb E[T\mid\text{past}]\big)^2.
$$
For the second bound, view the entire group path as a single vector, a deterministic shift plus a sum of vectors times independent signs. The deterministic shift can be symmetrized by a further independent sign without changing the norm distribution. Expansion of the fourth power and Cauchy–Schwarz give the factor three.

Consequently each group has conditional probability at least $p_*=1/12$ of contributing at least $c_2m^2 H/(2k)$ by the second-moment inequality. Use $d=\lfloor k/m\rfloor$ disjoint groups. For the number $N$ of such contributions, conditional iteration yields $\mathbb E e^{-N}\le[1-p_*(1-e^{-1})]^d$. Hence $\Pr(N<p_*d/2)\le e^{-c_3d}$. When $m\le k/2$, outside this event $Z\ge c_4m/k$ for some $c_4>0$.

For $1/k\le x\le x_0$ take $m=\lceil Kxk\rceil$ with a sufficiently large fixed $K$ and small fixed $x_0$. It follows that $\Pr(Z<x)\le e^{-c_5/x}$. At smaller $x$ use the exponential bound at $1/k$ and $Z\ge1/(Hk)\ge c_6 k^{-3}$ since the first free successor is the equilibrium. Integrating these bounds gives uniformly bounded inverse moments of any fixed positive order.

The second moments of both scaled costs are uniformly bounded. For each period the state is a bounded deterministic part plus at most $k$ sign contributions of uniformly bounded size, by the geometric sums for each mode. The fourth-moment estimate above and bounded effort suffice. Hölder's inequality therefore bounds the $4/3$ moment of $J_g/J_0$ uniformly. This proves uniform integrability and justifies all expectation limits.

### 3. Constants and win probability

Direct integration gives $\mathbb E U=\mu$ and $\mathbb E V=1/2$. For $D=\sqrt{\beta^2+2t}$,
$$
 L_U(t)=\mathbb E e^{-tU}
 =\left[e^{-\beta}\left(\cosh D+\frac{\beta}{D}\sinh D\right)\right]^{-1/2},
 \qquad L_V(t)=\operatorname{sech}\sqrt t .
$$
For the first formula, solve the backward equation with remaining time $v$, generator $\partial_{xx}/2-\beta x\partial_x$ and killing rate $tx^2$. In the form $\exp(-a(v)x^2/2-b(v))$, the coefficient equations are $a'=2t-2\beta a-a^2$ and $b'=a/2$ with zero initial values. Setting $a=y'/y$ gives $y''+2\beta y'=2ty$ and $y(0)=1,y'(0)=0$, which yields the displayed transform. This bounded solution can be verified directly by Itô's formula. The second transform uses two independent copies at zero damping and half the argument. See also [Dankel (1991)](https://doi.org/10.1137/0151029) for the integrated squared Ornstein–Uhlenbeck process. Tonelli's theorem then gives
$$
 \mathbb E[V^{-1}]=\int_0^\infty \operatorname{sech}\sqrt{x}\,dx
    =2\int_0^\infty y\operatorname{sech}y\,dy=4C.
$$

The transform of $V$ is also that of the first exit time of a standard Brownian motion from $(-1/\sqrt2,1/\sqrt2)$ starting at zero, by solving the constant-coefficient exit equation. Expanding the survival probability for the heat equation on this interval in Dirichlet eigenfunctions gives, for $v>0$,
$$
 \Pr(V>v)=\frac4\pi\sum_{j\ge0}
 \frac{(-1)^j}{2j+1}\exp\!\left(-\frac{\pi^2(2j+1)^2 v}{4}\right).
$$
In particular the law is continuous. The terms decrease in magnitude and the partial sums are bounded. Independence and dominated convergence yield
$$
 \Pr(V>bU)=\frac4\pi\sum_{j\ge0}\frac{(-1)^j}{2j+1}
 L_U\!\left(\frac{\pi^2(2j+1)^2 b}{4}\right).
$$

The numerical reader uses 24 terms. The absolute truncation error is at most the next term and is below $10^{-23}$ for $b\ge1$. This statement concerns series truncation only. The threshold locations above use ordinary floating point. The probability decreases as $b$ increases by the continuous exit-time law, and $(\tau/\sin\tau)^2$ increases on $(0,\pi)$. The excluded point is not assigned a value by this argument.

## Finite moment verification without enumerating a long horizon

The [scaling table](../results/wave10_archive/theory/flip_scaling.csv) uses $k$ nearest to $\sqrt H/1.4$. It is possible to compute variances and cross moments even when enumerating sign histories is impractical. On one segment write the transition as $x^+=Fx+b\epsilon$ and sum the charges within the segment as a quadratic form in $(x,\epsilon)$. Both matrices can be obtained by repeated squaring, accumulating the pulled-back charges. The future expected charge is quadratic in $x^+$ plus a constant since later signs are symmetric. On combining the two, let $l$ be the vector such that the terms odd in this segment's sign are $\epsilon l^\top x$. The remaining quadratic part gives the backward update for the future matrix.

Revealing a sign contributes exactly $\epsilon l^\top x$ to the martingale of conditional expected total cost. Thus the covariance between two costs is the sum, over the random segments, of $l_1^\top\mathbb E[x_1x_2^\top]l_2$. Propagate the cross moment forward with the *same* sign on both paths. Omit the first, deterministic segment from the covariance sum. At $H=500$ this method agrees with direct population covariance to relative tolerance $10^{-11}$ and absolute tolerance $10^{-8}$.

For the normalized variables $2J_0/(4a^2Hk\sin^2\tau)$ and $2J_g/(4a^2Hk\tau^2)$ the limiting variances are $1/6$ and approximately $0.0243244$. Indeed the Gaussian square covariance is twice the square of the covariance. For the second variable this gives
$$
 4\int_0^1
 \left(\frac{1-e^{-2\beta v}}{2\beta}\right)^2
 \frac{1-e^{-2\beta(1-v)}}{2\beta}\,dv .
$$
Moment convergence follows from bounded higher moments of normalized independent sign sums. For instance, each centered coordinate divided by $\sqrt{k}$ has moment generating function bounded by $\exp(Ct^2)$, using $\cosh x\le e^{x^2/2}$ and the uniform coefficient bounds. Jensen's inequality transfers the moment bounds to the time averages. The measured correlation moves from −0.22310 at 500 to −0.00083 at 32,768,000 periods. This checks the calculation. Small correlation alone cannot prove independence.

## Reproduction and limits

~~~bash
python -I -S paper/wave10/review/flips.py
python scripts/check_wave10_flips.py
python scripts/check_wave10_weights.py
python -m pytest -q tests/test_wave10_flips.py
~~~

The first command uses the Python standard library. The second validates against the spectral recurrence and independent moment propagation. See the [numerical checks](../results/wave10_archive/theory/flips.json), [limiting values](../results/wave10_archive/theory/flip_limit.csv) and [archived comparison reader](../paper/wave10/review/weights.py). The auxiliary law holds a random sign on a specified grid. It does not reproduce the jump-time distribution, actuator array, nonlinear transfers, noisy observations or online state estimate of Jets or Turb. A ratio of expectations, a mean percentage and the probability that one path wins all have legitimate uses. Our inference concerns the probability of winning an entire refitted test block under a fixed protocol.
