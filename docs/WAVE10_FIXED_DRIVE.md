# A sharp bound at fixed viscosity and fixed forcing

Can an entire negative result be an artifact of changing the system with the scoring horizon? Here each lower bound uses **one** system, with constant transport, constant forcing, constant price and the same initial condition at every horizon. Compare with the [finite-horizon result](WAVE10_DRIVEN_BOUND.md) allowing an arbitrary common drive. The sharp factor below is uniform in the scoring horizon. Its cost denominator is zero control from the same initial state.

## The full immediate margin

For $0<q<1$, let $x_0=z_0$ and write $z_t$ for the untreated path, $x_t$ for the controlled state and $y_t$ for its one-period untreated alternative. Each is a post-step state. Let $r_t=y_t-x_t$, and let $e_t$ denote the charge for the command. Suppose

$$
 \|y_t-z_t\|\le q\|x_{t-1}-z_{t-1}\|,\qquad
 e_t\ge \rho\|r_t\|^2,\qquad
 \langle x_t,r_t\rangle\ge 2e_t,\qquad \rho\ge0 .
$$

The last inequality is the full immediate margin. It follows from minimizing the true one-step charge along the segment back to zero with affine state response and quadratic effort. More generally it can be checked from the realized local saving, displacement and effort. Write $2J=\sum_t(\|x_t\|^2+2e_t)$ and $2J_0=\sum_t\|z_t\|^2$.

**Theorem.** The least factor valid over every scoring horizon is

$$
 J\le L J_0,\qquad
 \boxed{L=1+\frac{q^2}{(1-q^2)\{1+2\rho(1+q^2)\}}}. \tag{1}
$$

There is a fixed two-dimensional system with free norm $q$, true greedy control, one unit scalar input and a constant load for which the ratio tends to $L$. It can be implemented on one viscous shear mode with an aligned point probe and bounded commands. The forcing and actuator shape are fixed in time. The same pair of equilibria works starting at either one. In particular, the sequence of finite optimal factors from the [operator formula](WAVE10_DRIVEN_BOUND.md) tends to (1).

For $q=0$ the factor is one. For $q=1$ a finite factor uniform in the horizon is impossible. Any prescribed arbitrarily large factor can already be exceeded with some fixed $q<1$ near one. A particular fixed strictly contracting system always has a finite bound.

### A square identity

Use uppercase letters $X,Y,Z,R$ for the stacked sequences, $D=Z-X$, $E=\sum e_t$, $T=1/(1-q^2)$ and

$$
 \mathcal D=q^2\|D\|^2-\|D-R\|^2,\quad
 \mathcal M=2\langle X,R\rangle-4E,\quad
 \mathcal P=E-\rho\|R\|^2.
$$

All three are nonnegative. In fact $\mathcal D\ge q^2\|z_H-x_H\|^2$ because $D-R=Z-Y$ and the initial states coincide. Direct expansion gives

$$
 2(L-1)(LJ_0-J)
 =\|LZ-X-TR\|^2+TL\,\mathcal D
   +(L-1)\{T\,\mathcal M+2(2T-1)\mathcal P\}. \tag{2}
$$

The coefficient cancellation uses $(L-1)[T+2\rho(2T-1)]=T(T-1)$. This proves the upper bound, even when the untreated cost vanishes. The identity remains true without the inequalities. One may use measured slacks of either sign, including empirical departures from the contraction condition. Checking only an aggregate condition after observing the paths would be a retrospective explanation. It could not certify an unseen rollout.

### Equality in the long run

Put $b=2\rho$ and take a real plane, identified with the complex numbers. Use

$$
 g=\frac{T-(L-1)b}{L}=\frac{1+b}{1+b(1-q^4)},\qquad
 h=\sqrt{(2g-1)T-g^2},\qquad d=g+ih,\qquad \mu=1-1/d .
$$

These quantities are real where required. Indeed $1\le g\le T$ and $h^2=T(T-1)-(g-T)^2>0$. We have $|\mu|=q$ since $|d-1|^2=q^2|d|^2$. Define two equilibria

$$
 Z_*=(b+g)-i h/(L-1),\qquad X_*=Z_*-d.
$$

Use $F(x)=Z_*+\mu(x-Z_*)$ and add a real command $u$ at cost $\rho u^2$. At $X_*$ the incoming free successor is $X_*+1$. Its real part is $1+b$. Thus the unique one-step optimum $u=-\operatorname{Re}F(x)/(1+b)$ keeps the state exactly at $X_*$. At this pair of equilibria $L Z_*-X_*=T$, all the stage slacks in (2) vanish and $|X_*|^2+b=L|Z_*|^2$.

Of course both policies must start from the **same** point. From any such start, zero control tends to $Z_*$ at rate $q$. Greedy feedback composes a $q$-contraction with the map that multiplies the real coordinate by $b/(1+b)$ and leaves the imaginary coordinate unchanged. It therefore tends to $X_*$ with the same upper bound on rate. The ratio of cumulative costs tends to $L$ by averaging. This also works with small perturbations to the initial state. A common scaling of states, offset and commands preserves ratios. For either stated equilibrium as start, a scale $1/(2+2|d|)$ keeps the commands strictly inside the unit interval, since the unscaled magnitudes never exceed $1+q|d|/(1+b)$.

As in the [steady shear construction](WAVE10_ROLLOUT.md), set the viscosity to $-\log q$ and the transverse transport angle to $\theta=\arg\mu$ per unit period. The sampled cosine and sine coefficients obey the stated affine step by integrating constant held inputs. The multipliers converting the offset $(1-\mu)Z_*$ and the unit command to physical forcing are both $(\log q+i\theta)/(\mu-1)$. The probe at $-\theta$ measures the incoming real component up to the known scale and offset. The proof needs no access to future disturbances. It does use the chosen geometry and exact calibration.

## What can repeated exact checks miss?

Now start at $X_*$ in both histories. The chosen action is always $-1$ in our normalization. Write $C=(|X_*|^2+b)/2$ for its charge and $W_j=|Z_*-\mu^j d|^2/2$ for the untreated charge $j$ periods from this start. Recheck the command followed by zero versus pure inaction at every decision.

* At length one the saving is $W_1-C=(1+b)/2$.
* The separate saving at offset $j\ge1$ is $W_{j+1}-W_j$. The cumulative saving through length $m$ is $W_m-C$. Indeed the action restores $X_*$, so the remainder is the original free trajectory delayed by one period.
* Repeating the decision throughout the scoring horizon saves $\sum_{m=1}^H (W_m-C)$. The first unfavorable additional charge, the first unfavorable sum for one pulse, and the first unfavorable sum for the repeated policy are therefore three different questions.

At offset $j\ge1$ the individual saving is also
$$
 p_j=\operatorname{Re}(\overline{Z_*}\mu^j)-(g-1/2)q^{2j}. \tag{3}
$$
For a trial command $-v$ the full immediate margin is equivalent to $0\le v\le1$. Each additional saving is concave quadratic in $v$, with derivative at one equal to $p_j-q^{2j}/2$. The immediate derivative is zero. If these individual derivatives are nonnegative, the same greedy action minimizes every inspected charge over that segment. Nonnegative partial derivative sums suffice for minimizing each inspected sum. An unrestricted two-period minimizer can leave this segment.

![Two starts and delayed crossing](../results/wave10_figures/fixed_drive.png)

At $\rho=0.01$ all lengths below count the initial charge. The first two columns of lengths give the largest number of strictly favorable periods before the first failure. The next two require optimality over the full-margin segment. Here a sum condition means all shorter sums pass as well. An onset is the first decision at which total cost is higher than under no control from the start.

| $q^2$ | Separate | Sums | Separate minima | Sum minima | Onset from $X_*$ | Cost ratio at 500 from $X_*$ | Cost ratio at 500 from $Z_*$ | Common limit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.750000 | 2 | 3 | 1 | 1 | 6 | 3.78857 | 3.86219 | 3.89855 |
| 0.960000 | 5 | 9 | 1 | 1 | 14 | 10.94332 | 22.35164 | 24.09469 |
| 0.990000 | 10 | 19 | 2 | 2 | 29 | 4.78680 | 67.85243 | 96.21062 |
| 0.998000 | 24 | 43 | 4 | 7 | 64 | 1.56598 | 81.14296 | 480.82615 |
| 0.999984 | 267 | 483 | 50 | 86 | 710 | 0.99826 | 1.27842 | 60096.21080 |

In particular the sharp **uniform** factor for the last row is unchanged by imposing all 267 separate checks, or all 483 cumulative checks, on each visited state. This conclusion follows because a single fixed trajectory both obeys those checks and approaches the original bound. It does not say where the bound must first improve in the entire class. The last row from $X_*$ has a small **positive** gain at decision 500. It loses from decision 710 on and its ratio at 1,000 is $1.00444016$ to eight decimals. The long-run number is inappropriate as a loss estimate at 500. The same constant inputs from $Z_*$ give a much earlier first loss at 442. All the extra pulse checks quoted in the table refer only to $X_*$.

**Checking the infinite tail.** Write $Q=q^2$. Algebra gives
$$
 (L-1)|Z_*|^2-|d|^2
 =\frac{b[b(1+Q)^2+2Q+1]}{1+b(1-Q^2)}\ge0 .
$$
Hence $C-W_j>0$ once $j(1-q^2)|d|>2|Z_*|$. Indeed
$q^{-j}-q^j=2\sinh(-j\log q)\ge j(1-q^2)$, and the oscillatory term in $2W_j$ has magnitude at most $2q^j |Z_*||d|$. The exact reader verifies this sufficient inequality beyond 1,000 and the single crossing through that time for each of the five controlled starts.

## The three time scales for weak damping

Here only we compare members of the fixed-system family by taking $q$ up to one at fixed price. Write $\delta=1-q^2$, $B=1+2b$ and let $\theta=\arg\mu$. The construction gives
$$
 g\to 1+b,\qquad h\sim\sqrt{B/\delta},\quad
 \theta\sim\sqrt{\delta/B},\quad Z_*\to B,\qquad L\sim 1/(B\delta).
$$
Multiply each of the first three crossing times by $\theta$. Their limits are

| First failure | Limit | Equation |
| --- | ---: | --- |
| Individual additional charge | $1.047198$ | $\cos t=1/2$ |
| Sum for one command | $1.895494$ | $\sin t=t/2$ |
| Repeated feedback | $2.783115$ | $t=2\sqrt{2}\sin(t/2)$ |

Each equation uses the first strictly positive root. To prove the limits, take $j\theta$ in any bounded interval. Then $q^j\to1$ uniformly, so (3) equals $B[\cos(j\theta)-1/2]+o(1)$ uniformly. The first saving is positive. The first zero of this limiting curve is a strict crossing. Summing the later charges, multiplying by $\theta$, and taking a Riemann sum gives $B(\sin t-t/2)$ for the pulse sum. Repeating the same argument with scale $\theta^2$ for feedback gives $B(1-\cos t-t^2/4)$. Convergence is uniform on each compact time interval in these coordinates. Neither of the two sums can cross at arbitrarily small positive rescaled time, because all initial individual savings are positive through a fixed interval there. The first positive zeros again change sign with nonzero slope. This proves the limits. In the same way, for $b>0$, the two derivative boundaries instead use $\cos t=(1+b)/B$ and $\sin t/t=(1+b)/B$. These thresholds for optimality apply to the stated action segment.

The time after which the tail argument guarantees every stage is adverse has rescaled limit two. Thus for $q$ sufficiently close to one, the cumulative first loss in this example persists forever. One can keep all parameters fixed for arbitrarily long simulations once $q$ is chosen. In particular, for any fixed finite number of future checks and any finite desired loss factor, a choice of fixed system suffices to pass those checks while eventually exceeding that factor.

## Other margins and the reflection endpoint

There is a closed form for all $0\le\gamma\le1$ in the [more general comparison](WAVE10_DRIVEN_BOUND.md), where the immediate saving must be at least $\gamma(\|r_t\|^2/2+e_t)$. Keep $T=1/(1-q^2)$ but now use
$$
 b=\frac{(1+\gamma)(1+2\rho)}2-1,\qquad
 A=T\gamma+2\rho\{T(1+\gamma)-1\},\qquad g_0=\frac{1}{1+q}.
$$

* If $A>0$, try $L=1+T(T-1)/A$ and $g=[T-(L-1)b]/L$. If $g\ge g_0$, this is the sharp uniform factor.
* If $A=0$ or the proposed $g$ is below $g_0$, the sharp factor is $L=(b^2+2\rho)/(b+g_0)^2$. Use $g=g_0$ in the construction. In particular, when $\rho=\gamma=0$ we recover $[(1+q)/(1-q)]^2$.

**Proof.** For any $\lambda>1$, the expansion (2) now reads
$$
\begin{aligned}
 2(\lambda-1)(\lambda J_0-J)
 &=\|\lambda Z-X-TR\|^2+T\lambda\mathcal D\\
 &\quad+(\lambda-1)\{T\mathcal M_\gamma+
    2[T(1+\gamma)-1]\mathcal P\}\\
 &\quad+\{(\lambda-1)A-T(T-1)\}\|R\|^2,\\
 \mathcal M_\gamma&=2\langle X,R\rangle+
          (1-\gamma)\|R\|^2-2(1+\gamma)E .
\end{aligned}
$$
The margin gives $\mathcal M_\gamma\ge0$ and $\langle X,R\rangle\ge b\|R\|^2$. The first branch follows immediately. Also $\|D-TR\|^2\le T(T-1)\|R\|^2$ by $\mathcal D\ge0$, so $\langle D,R\rangle\ge g_0\|R\|^2$. Projecting the square term onto $R$ bounds it below by
$$
 [(\lambda-1)b+\lambda g_0-T]_+^2\,\|R\|^2 .
$$
When $R=0$ the same inequality holds directly. The sum of the two coefficients to check is therefore
$$
 G(\lambda)=[(\lambda-1)b+\lambda g_0-T]_+^2+
                   (\lambda-1)A-T(T-1).
$$
It starts negative at one. The affine term inside the positive part increases through zero since $g_0+b>0$. If the first branch fails, its square becomes active before the root. On the active branch direct expansion gives
$G(\lambda)=(\lambda-1)[\lambda(b+g_0)^2-(b^2+2\rho)]$,
using $(1-g_0)^2=q^2g_0^2$. The root above one gives the second factor.

For sharpness take $h,d,\mu,Z_*,X_*$ as before with the appropriate $b,g,L$. The first branch has $g_0\le g\le T$ so $h^2\ge0$ by the same circle condition. In the second $h=0$ and $\mu=-q$. At $X_*$, subtracting one on the real axis keeps the state fixed and meets the margin with equality. The untreated path still converges to $Z_*$. The stationary cost ratio is $L$, by the square identity in the first branch and direct division in the second. For $\gamma<1$ the unit command is $2/(1+\gamma)$ times the unconstrained optimum. Only the full-margin result claims a true greedy policy.

## Relation to existing results and checks

The zero-price case has a familiar special structure. For a linear update and an unconstrained actuator, exact greedy control projects the incoming field onto a subspace. Stacking over time gives an original and a projected fixed-point equation. The classical error estimate reviewed by [Yu and Bertsekas (2010), Eq. 4](https://web.mit.edu/dimitrib/www/errbound_MOR.pdf#page=2) gives the same square-root factor for error relative to the best projection. In that setting, write the orthogonal projector as $P$. Then
$\|Z-X\|^2\le\|(I-P)Z\|^2+q^2\|Z-X\|^2$, and
$\|X\|\le\|PZ\|+q\|Z-X\|$.
Cauchy–Schwarz gives (1) at zero price. We do not claim that constant as new.

Two-dimensional geometry for incremental gain and sector inequalities has a substantial literature, including [Chaffey, Forni and Sepulchre](https://arxiv.org/abs/2103.13971). Competitive control can instead minimize a ratio against an optimal controller given the future, as in [Goel and Hassibi](https://arxiv.org/abs/2107.13657). Here the reference is fixed inaction. We ask what follows from a prescribed local decision condition. The specific claims to compare are the exact price and margin dependence including the endpoint, the fixed shear attaining it in long-run cost and the comparison lengths on this plant.

[Integer evidence](../results/wave10_archive/theory/fixed_drive.json) uses denominators of $10^8$ for all ratio brackets. The [independent evaluation](../scripts/check_wave10_contraction.py) reconstructs the probe and the trajectories directly and checks the stationary examples and the finite-horizon recurrence over [180 parameter combinations](../results/wave10_archive/theory/fixed_cases.csv). The two computations use different coordinate conventions. See also the [plotted paths](../results/wave10_archive/theory/fixed_paths.csv).

~~~bash
python -I -S paper/wave10/review/contraction.py
python scripts/check_wave10_contraction.py
python -m pytest -q tests/test_wave10_contraction.py
~~~
