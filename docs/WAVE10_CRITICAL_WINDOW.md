# The sharp transition for cumulative pulse checks

How much protection does an extra future check buy if the present action is already optimal? At a fixed effort price the answer changes when the number of periods checked is of order the square root of the scoring horizon. A separate bound for each requirement does not give the sharp answer in that range. Here we combine the two inequalities before optimizing over possible histories.

## Statement

Use a real Hilbert space with its given norm. The actual successor after decision $t$ is $x_t$, the free successor from the same incoming state is $y_t=F_t(x_{t-1})$, and the reference is $z_t=F_t(z_{t-1})$ with $x_0=z_0$. The same sequence of nonexpansive maps is used in every comparison. The charge is $\|x_t\|^2/2+e_t$, zero command has no fee, and $r_t=y_t-x_t$. Require

$$
 e_t\ge\rho\|r_t\|^2,\qquad
 \frac{\|y_t\|^2-\|x_t\|^2}{2}-e_t
 \ge\gamma\left(\frac{\|r_t\|^2}{2}+e_t\right)
$$

for constants $\rho\ge0$ and $0<\gamma\le1$. At every decision compare that single pulse with zero from exactly the same state, continuing both under zero commands. The pulse must cost no more for **every** cumulative length from one through $\min(m,H-t+1)$. Write $W(H,m)$ for the supremum of total cost divided by the untreated cost over these systems and paths with positive reference cost. Put

$$
 \alpha=\gamma+2\rho(1+\gamma),\qquad \beta=1/\alpha .
$$

**Theorem.** If $m/\sqrt H\to l$ with $0<l<\infty$, then $W(H,m)/H\to C$, where $0<C<\beta$ is the unique solution of

$$
 \mathcal T(C)=\frac C\beta+C\int_0^\beta
 \frac{dA}{A^2+4C(1-A/\beta)/l^2}=1. \tag{1}
$$

The same limit holds with two state coordinates, scalar commands bounded by one, unit input direction and quadratic price $\rho$. At $\gamma=1$ the examples can take the unique unconstrained one-step minimizer at every decision. Their free maps are nonlinear. The upper bound also applies when each future charge is checked separately. The equality argument here uses cumulative checks.

For $\gamma=1,\rho=0,l=1$ the coefficient is about 0.58457. Combining the two separate upper bounds by taking their minimum gives 1. At $l^2=2/(3\beta)$ the coefficient is exactly $2\beta/3$. Equation (1) gives a limit of worst ratios divided by $H$. It is not a certified finite factor at $H=500$. In particular, it gives no numerical estimate for the switching vorticity experiments. Their free maps [can expand distances](WAVE10_EXPANSION.md).

To evaluate (1), put $a=4C/(l^2\beta^2)$. Changing variables by $u=\beta/A-1$ gives $\mathcal T=(C/\beta)(1+I(a))$ with

$$
 I(a)=\int_0^\infty\frac{du}{1+a u(1+u)}
 =\begin{cases}
  2\arccos(\sqrt a/2)/\sqrt{a(4-a)},&0<a<4,\\
  1/2,&a=4,\\
  2\operatorname{arcosh}(\sqrt a/2)/\sqrt{a(a-4)},&a>4 .
 \end{cases}
$$

The time $\mathcal T$ is continuous and strictly increasing in $C$ by the integrand in (1), starts at zero and exceeds one at $\beta$. As $l$ tends to zero, $C\to\beta$. As $l$ tends to infinity, $I(a)\sim\pi/(2\sqrt a)$ gives $C\sim16/(\pi^2 l^2)$. These match the two [outer regimes](WAVE10_JOINT_BOUND.md). The argument below concerns a fixed positive finite $l$.

## Upper bound

Normalize lengths and fees by a common scale so that $\sum_{t=1}^H\|z_t\|^2=1$. Set $D_t=z_t-x_t$, $d_t=\|D_t\|$, $\Delta_t=d_t^2-d_{t-1}^2$, and $D_s=0$ for $s\le0$. Define $L_t=d_{t-1}^2-\|z_t-y_t\|^2\ge0$ and $w_t=z_t-\alpha r_t$. The immediate condition gives

$$
 \Delta_t+L_t\le 2\langle z_t,r_t\rangle
             -\gamma\|r_t\|^2-2(1+\gamma)e_t
 \le \beta(\|z_t\|^2-\|w_t\|^2). \tag{2}
$$

It follows that $d_t^2\le\beta$, $\sum|\Delta_t|\le2\beta$, $\sum L_t\le\beta$ and $\sum\|w_t\|^2\le1$. Consequently $\sum\|r_t\|^2\le4\beta^2$ and $\sum e_t=O(1)$ by the first inequality. The ratio of total costs is $\sum d_t^2+O(\sqrt H)$ by Cauchy–Schwarz. These bounds are uniform in the admissible system.

### Combining deadlines

Let $Q_t$ be the difference between $z_t$ and the state obtained by following the realized controls through $t-m$, then using zeros. Take $Q_t=0$ for $t\le m$. Nonexpansion gives $\|Q_t\|\le d_{t-m}$. For each deadline $k$, sum every pulse comparison through that deadline, cutting each one off at length $m$. At a fixed calendar date the free alternatives cancel in pairs. The two uncancelled charges give

$$
 \sum_{t\le k}(\|x_t\|^2+2e_t)\le\sum_{t\le k}\|z_t-Q_t\|^2.
$$

For any nonnegative nonincreasing Lipschitz function $h$ on $[0,1]$ with $h(1)=0$, weight these inequalities by successive decreases of $h_t=h(t/H)$. Expanding squares gives

$$
 \sum_t h_t(d_t^2-d_{t-m}^2)
 \le 2\sum_t h_t\big(\langle z_t,D_t\rangle+\|z_t\|d_{t-m}\big).
$$

After division by $m$ the left side is $\sum h_t\Delta_t+O(m/H)$, by extending $h$ by zero beyond one and averaging its next $m$ weights. On the right replace $d_{t-m}$ by $d_t$ at cost $O(1/\sqrt m)$ since $\sum (d_t-d_{t-m})^2\le m\sum|\Delta_t|$. Finally $\langle z_t,D_t\rangle=\langle w_t,D_t\rangle+\alpha\langle r_t,D_t\rangle$ and $2\langle r_t,D_t\rangle=\Delta_t+L_t+\|r_t\|^2$. The last three sums are bounded absolutely. Thus

$$
 \sum h_t\Delta_t\le \frac2m\sum h_t d_t(\|z_t\|+\|w_t\|)+o(1). \tag{3}
$$

### A scalar comparison equation

For $0<A\le\beta$ take $b=A/(2\beta-A)$. Completing two squares in the nonnegative variables $Z,U$ gives

$$
 b\beta(Z^2-U^2)+2(1-b)(Z+U)d/m
 \le A Z^2+4(1/A-1/\beta)d^2/m^2 . \tag{4}
$$

At $A<\beta$, equality uses $Z=2d/(mA)$ and $U=(1-A/\beta)Z$. This is the gain from combining (2) and (3) prior to optimizing.

Choose $C'>C$ and solve

$$
 -P'(s)=1+\frac4{l^2}P(s)\big(P(s)/C'-1/\beta\big)_+,\qquad P(1)=0. \tag{5}
$$

The time to blow up going backwards is $\mathcal T(C')$ by separation of variables, using $A=C'/P$ when $P>C'/\beta$. Thus $P$ is bounded on $[0,1]$. Put $A(s)=\min(\beta,C'/P(s))$, using $\beta$ at the right endpoint, and $b(s)=A(s)/(2\beta-A(s))$. The weight $h=P(1-b)$ has all required properties. Sum (2) with weights $P b$ and add (3). Apply (4) at $s=t/H$ with $Z=\|z_t\|$, $U=\|w_t\|$ and $d=d_t$. This yields

$$
 \sum P_t\Delta_t\le C'+\frac4{m^2}\sum P_t(1/A_t-1/\beta)d_t^2+o(1).
$$

By summation by parts the left side is $H^{-1}\sum(-P'(t/H))d_t^2+o(1)$, including a negligible final endpoint. Use (5) and $m^2/H\to l^2$ to cancel the common terms. This gives $\limsup W/H\le C'$ for every $C'>C$.

## Lower bound

We next realize the geometry of (4). A free step preserves distance to the reference while shortening the angular distance between two earlier histories. The resulting comparison can spend an initial saving on later costs.

### A phase with a constant growth rate

Fix $0<A\le\beta$ and $0<\varepsilon<1$. Put
$$
 \eta=A/\beta,\quad \theta=\arccos(\eta-1),\quad u=2\tan(\theta/2),\qquad
 g_*=\alpha u^2=\frac{4(2-\eta)}A,\quad g=(1-\varepsilon)g_*.
$$

Let $n(v)=(\cos v,-\sin v)$ and $e=n(0)$. For a nonzero vector $p$ define
$$
 M(p)=\|p\|\, n\!\left(\min\{\theta,\angle(p,e)+u/m\}\right),\qquad M(0)=0.
$$
Here the unsigned angle belongs to $[0,\pi]$. The angle between the two outputs is at most the original angle by the triangle inequality for angular distance. Since lengths are preserved, $M$ is nonexpansive. The free map is $F_t(v)=z_t-M(z_{t-1}-v)$.

Start with $D_{t-1}=d_{t-1}e$ and prescribe $D_t=d_t e$ with $d_t=d_{t-1}/b_m$, $b_m=\exp(-g/(2m^2))$. For large $m$ the required displacement is $r_t=d_t R_m$ where $R_m=e-b_m n(u/m)$. Use $z_t=d_t Z_m/m$ and fix
$$
 (Z_m)_1=-2\cos\theta/A,\qquad
 \langle Z_m,R_m\rangle=\tfrac m2(1-b_m^2+\alpha\|R_m\|^2). \tag{6}
$$
The second coordinate exists uniquely for large $m$ because $(R_m)_2>0$. With input direction $R_m/\|R_m\|$ and effort $\rho\|r_t\|^2$, (6) gives equality in the immediate margin. At $\gamma=1$ this is the true minimizer on the entire action line. In general the chosen displacement is $2/(1+\gamma)$ times the minimizing one. Taylor expansion gives
$$
 Z_m=Z+O(1/m),\qquad Z=\tfrac2A(-\cos\theta,(1-\varepsilon/2)\sin\theta).
$$

### All shorter lengths pass

For a pulse in this phase, propagate the two states under the same free maps. Let $n_j=n(\min\{\theta,ju/m\})$. At lag $j$ the respective differences from the reference are $d_t n_j$ and $b_m d_t n_{j+1}$. For a length $1\le k\le m$ denote twice its cumulative saving divided by $d_t^2$ by $S_k$. Then
$$
 \begin{aligned}
 S_k
 &=\frac2m\sum_{j=0}^{k-1}b_m^{-j}\langle Z_m,n_j-b_m n_{j+1}\rangle
       -k(1-b_m^2)-2\rho\|R_m\|^2\\
 &=\frac2m\langle Z,n_0-n_k\rangle-\frac{k g+2\rho u^2}{m^2}+O(k/m^3).
 \end{aligned} \tag{7}
$$
This error is uniform in $k$ at fixed $A,\varepsilon$. Indeed $n_j-n_{j+1}=O(1/m)$, $1-b_m=O(1/m^2)$ and $b_m^{-j}-1=O(1/m)$.

For $0\le s\le1$,
$$
 \cos((\theta-us)_+)-\cos\theta\ge (1-\cos\theta)s.
$$
On $[0,\theta/u]$ the derivative of the difference of the two sides starts positive since $u\sin\theta=2(1-\cos\theta)$. It first increases weakly, then decreases, so the minimum is at an endpoint. Both endpoint values are nonnegative since $u\ge\theta$. The rest follows from $s\le1$. Both coordinate contributions to the chord product in (7) are nonnegative, so $2\langle Z,n_0-n_k\rangle\ge(1-\varepsilon/2)g_* k/m$. This proves $S_k>0$ for all sufficiently large $k$ and $m$. For the finitely many shorter lengths, $m^2 S_k\to(\alpha k-2\rho)u^2>0$ for each fixed $k$. Thus **every** cumulative check passes.

At a change of phase reserve $m$ periods with zero controls. Continue the old maps and the prescribed geometric reference through these periods. This lets the last pulses complete all their checks. The actual distance stays constant under these free maps. For the next phase choose coordinates putting that distance vector on the first axis. Zero commands can be true one-step optima by choosing the input perpendicular to the free successor. A change of orthonormal coordinates at each date can make the input axis fixed for the whole construction. This changes neither costs nor the free Lipschitz bounds.

### Starting from a common initial state

For fixed small $\delta>0$, reserve $\lfloor\delta H\rfloor$ periods to create a desired initial gap of size $d$. We can do this for reference squared norm summed over the startup period of at most $O_l(d^2/\delta)$, uniformly for large $H$.

Use $L=\lfloor\delta H/(2m)\rfloor$ blocks of $2m$ periods. In each block let the reference be constant with amplitude $B$, alternating sign between blocks on the first axis. The free map translates by the change in the reference. During the first $m$ decisions turn the free vector by $\pi/m$ per decision, contracting its norm by the factor $h_m$ at each turn. With $\kappa=1/(1+2\rho)$ choose the larger root of
$$
 h_m^2-(2-\kappa)\cos(\pi/m)h_m+1-\kappa=0.
$$
It equals $1-O(m^{-2})$ and is in $(0,1)$ for large $m$, by the simple root at 1 for zero angle. For $x=h_m\operatorname{Rot}(\pi/m)y$ the equation is exactly $\|y-x\|^2=\kappa\langle y,y-x\rangle$, so the command along $y-x$ is the greedy one. All checked future charges improve since free evolution within the block is the identity. Take zero for the next $m$ steps. Each entry norm after the first is the preceding exit norm plus $2B$. Hence the final gap is at least $L h_m^{mL}B$. As $L/m$ is bounded for $0<\delta\le1$, the power is bounded away from zero uniformly for large $H$. Rescale $B$ to obtain exactly $d$. Then $2mL B^2=O_l(d^2/\delta)$. Any unused startup periods can be filled with zeros before the first block.

### Assembling the trajectory

Use (5) at $C'=C$. Its solution is finite for $s>0$ and diverges at zero. On $0<s<s_*=1-C/\beta$ put $A=C/P$. Define a target squared distance $R$ by
$$
 R(s_*)=1,\qquad
 \frac{R'}R=\frac{4(2-A/\beta)}{l^2 A}\quad(0<s<s_*).
$$
Use $R=1$ after $s_*$. The limiting reference squared norm per unit of rescaled time is $E=4R/(l^2 A^2)$ on the active part and zero thereafter. Direct differentiation gives
$$
 (P R)'=-R+C E .
$$
Near zero $A'=A^2/C+4(1-A/\beta)/l^2$, hence $A=4s/l^2+O(s^2)$ and $R'/R=2/s+O(1)$. Thus $R$ is of order $s^2$, $PR\to0$ and $E$ is bounded. Integrating gives $\int_0^1 R=C\int_0^1 E$.

Start at $\delta<s_*$ with distance $\sqrt{R(\delta)}$, costing $O_l(\delta)$ in reference squared norm as proved above. Partition $[\delta,s_*]$ into finitely many intervals and fix $A$ at a sampled value on each. In each interval ending at $s_i$ run its active phase from the preceding endpoint up to $m$ periods before $\lfloor Hs_i\rfloor$, then use the reserved free steps. After the last phase set the reference and actions to zero and preserve the gap. For this fixed partition and $\varepsilon$, each phase fits for large enough $H$. The $m$ free steps per interval contribute $O(m/H)$ in normalized time and $O(1/m)$ in reference squared norm.

On an interval of length $\tau$ the squared gap is multiplied in the limit by $\exp(g\tau/l^2)$, and $H\|z_t\|^2$ tends to the corresponding squared gap times $\|Z\|^2/l^2$. These statements follow from the geometric formulas and $m^2/H\to l^2$. The actual sum of doubled charges divided by $H$ on this portion tends to the integral of the squared gap, since the commands and reference are $O(1/m)$. First take $H\to\infty$, then $\varepsilon\downarrow0$ and the mesh to zero. On $[\delta,1]$ the resulting integrals are precisely those of $R$ and $E$, by continuity on the active interval. Startup charges in the numerator are nonnegative. Taking $\delta\downarrow0$ disposes of its reference cost and proves $\liminf W/H\ge C$. A common scaling at every time enforces any fixed positive command cap.

The construction is deterministic and may be prescribed before the run. The free maps use time-dependent translations and fold angles at a threshold. They are not claimed to be Navier–Stokes evolution. In particular this equality does not establish the same constant for linear free dynamics, a fixed autonomous plant, or separate checks of each future charge.

## Recomputing the coefficient and the examples

![Combined guarantees and prescribed trajectories](../results/wave10_figures/critical_window.png)

For a full immediate margin, no effort floor and $m/\sqrt H\to1$, the coefficient is in $(0.584570150,0.584570151)$. With effort floor $0.01$ it is in $(0.570091704,0.570091705)$. The [integer calculation](../paper/wave10/review/critical.py) brackets [48 cases](../results/wave10_archive/theory/critical.csv). The two endpoint columns are in units of $10^{-9}$. In $I(a)$ put $v=1/(1+2u)$ to obtain the integral of $2/(a+(4-a)v^2)$ over the unit interval. Subdivide into dyadic panels until the normalized denominator on each is $1+p x+q x^2$ for $-1\le x\le1$ with $|p|+|q|\le1/2$. The geometric tail above power 72 is bounded in absolute coefficient sum by $2^{-72}$. Compute coefficients through degree 144 by integer recurrence. The first omitted degrees are all in that tail. Rounding errors of the recurrence are below two units of $10^{-29}$ per coefficient. Add a unit per integrated even coefficient for the division. Each final bracket has strict opposite signs. A [separate calculation](../scripts/check_wave10_critical.py) uses the elementary integral formula and solves the differential equation for $A$ to check the switching time.

We tested the finite construction at $\gamma=1$, $\rho=0.01$, $H=m^2$. Our first code preflight used the wrong coefficient 2 instead of $1+h_m^m$ in the startup recurrence and failed the unit-distance check before scoring. The corrected calculation sets the distance after startup to one. Neither calculation uses any fitted policy. Two complementary checks follow.

* [Direct integration](../results/wave10_archive/theory/critical_direct.csv) fixes $\delta=0.12$, four active phases and $\varepsilon=0.06$. Each input is solved by projection, and each nonzero pulse is explicitly continued for all $m$ inspected lengths. The shortest case, $m=32$, violates 183 of 8,192 cumulative checks. The asymptotic proof only guarantees eligibility for sufficiently large lengths. This case stays in the table with eligibility zero. Across the eight other lengths from 48 to 256 all 10,097,008 comparisons pass, even though 4,071,012 of their individual charges increase. Zero inputs incur identical costs by construction.
* [Grouped calculation](../results/wave10_archive/theory/critical_grouped.csv) sums the powers of the growth factor within a phase. Formula (7) gives a common list of the $m$ normalized comparisons for all active pulses in one phase. The direct and grouped calculations agree on all nine direct cases, including the count of failed sums, the ratio and the largest command. For a larger illustration we take $m=2^j$ from $j=7$ through 17, $\delta=\varepsilon=1.5/\sqrt m$ and the nearest integer to $m^{0.3}$ phases. All 11 illustrations pass. The last has ratio divided by horizon 0.55223 against the limiting coefficient 0.57009. We evaluate the phases analytically with floating point arithmetic. These rows are not runs of billions of simulator steps. The theorem uses successive limits and makes no claim about convergence speed along this particular schedule.

~~~bash
python -I -S paper/wave10/review/critical.py
python scripts/check_wave10_critical.py
python -m pytest -q tests/test_wave10_critical.py
~~~

## Separate charges give strictly better asymptotic protection

Even at the square-root scale, the distinction between checking the cumulative saving and checking each individual charge has a provable effect on the leading coefficient. It suffices to check just **one additional charge per full-length comparison**. Keep every cumulative test. For each pulse that has $m$ periods available, also require that its last inspected charge by itself not increase.

Let
$$
 f(\eta)=1-\frac{\eta}{4(1+\sqrt{2-\eta})},\qquad
 \mathcal T_+(C)=\frac C\beta+
 C\int_0^\beta\frac{dA}{A^2+4C(1-A/\beta) f(A/\beta)^2/l^2}.
$$
Let $C_+$ be the root $\mathcal T_+(C_+)=1$. If $W_+$ is the worst ratio with the extra constraint and $W_{\rm pt}$ checks every charge separately, then
$$
 \limsup W_{\rm pt}/H\le\limsup W_+/H\le C_+< C .
$$
The strict inequality follows since $0<f(\eta)<1$ on $0<\eta\le1$ and the same monotonicity argument applies to both integrals. We do not claim sharpness for $C_+$. At $l=1$ and $\beta=1$ it is less than $9/16=0.5625$, compared with the sharp cumulative coefficient above $0.58457$. For $\beta=25/26$ it is below $0.549$, against a cumulative coefficient above $0.57009$.

### What the last charge controls

Use $Q_t^j$ for the gap to the path omitting the last $j$ commands, so $Q_t^0=D_t$, $Q_t^m=Q_t$ and $Q_t^j=0$ for $t\le j$. Write $V_t=Q_t^{m-1}-Q_t$, $q_t=Q_t/m$ and $E_t=\|Q_t^{m-1}\|^2-\|Q_t\|^2$. At $m\ge2$, the last inspected charge has no effort term. The extra condition and nonexpansion give
$$
 E_t\le2\langle z_t,V_t\rangle,\quad
 \|V_t\|\le\|r_{t-m+1}\|,\quad
 2\langle Q_t,V_t\rangle=E_t-\|V_t\|^2,
$$
where earlier displacements are zero. The same inequalities hold trivially for $t<m$.

For any nonnegative Lipschitz weight $h$ with $h(1)=0$, now without a monotonicity assumption,
$$
 \sum h_t E_t\ge\sum h_t\Delta_t-o(1).
$$
Indeed $\|Q_t\|\le\|Q_{t-1}^{m-1}\|$ by applying a free step. Therefore the left side is at least $\sum_{t<H}(h_t-h_{t+1})\|Q_t^{m-1}\|^2$. To replace these squared norms by $d_t^2$, the unweighted deadline inequality at $H$ gives $\sum(d_t^2-\|Q_t\|^2)=O(\sqrt H)$ by Cauchy–Schwarz and the uniform bound on distances. This also bounds the sum with $Q^{m-1}$ from above by the same order. Moreover the positive excesses of $\|Q_t^{m-1}\|^2$ over $d_t^2$ sum to at most $(m-1)\sum|\Delta_t|$ by nonexpansion. Thus the sum of absolute differences is $O(\sqrt H+m)$, which costs $o(1)$ after weighting by successive changes of $h$.

For a bounded nonnegative Lipschitz function $\nu$ use the same argument with $h\nu$ and the identity for $2\langle Q_t,V_t\rangle$. The weighted sum of $E_t$ is bounded below and $\sum\|V_t\|^2=O(1)$. Hence
$$
 \sum h_t\Delta_t\le 2\sum h_t\langle z_t+\nu_t q_t,V_t\rangle +o(1). \tag{8}
$$
If the erased gap is antiparallel to the reference, the new vector can be made smaller by a positive choice of the scalar weight. This lets the last charge tighten the earlier bound.

### Combining three bounds

Use the backwards equation (5) with $C'>C_+$, multiplying its second term by $f(A/\beta)^2$. Keep $A=\min(\beta,C'/P)$, $\eta=A/\beta$. At each sampled date use
$$
 r=(2-\eta)^{-1/2},\quad
 a=\eta r^2(1+r)/2,\quad c=\eta r(1-r^2)/2,\quad b=1-a-c,
 \qquad U=A r^2,\quad B=A(1-r^2),\quad \nu=b/B .
$$
These scalar weights are unrelated to the vector displacement $r_t$. Use continuous extensions at $\eta=1$, where $a=1$, $b=c=B=0$ and $\nu=7/(4\beta)$. All weights are Lipschitz since $P$ is bounded and $A$ stays positive. In particular $b=2(1-r^2) f(\eta)$ decreases with $\eta$, so $P b$ is nonincreasing.

Use (2) with weight $P a$. In the deadline argument leading to (3), keep the inner products and the last gap $q_t$ without applying Cauchy–Schwarz. With weight $P b$ this bounds the increment by $2\langle z_t,D_t/m-q_t\rangle$ in the weighted sum up to $o(1)$. Use (8) with weight $P c$. Suppressing subscripts on the scalar coefficients, the terms involving $q_t$ and $V_t$ obey
$$
 -2b\langle z_t,q_t\rangle + 2c\langle z_t+\nu q_t,V_t\rangle
 \le B\|z_t\|^2+b\nu\|q_t\|^2+(c^2/B)\|V_t\|^2 .
$$
Take $c^2/B=0$ at the endpoint. After summing with weight $P$ the two squared norms on the right can be replaced for an upper bound by $d_t^2/m^2$ and $\|r_t\|^2$ respectively, up to $o(1)$. This uses the bounds at the shifted indices $t-m$ and $t-m+1$, Lipschitz weights, $m/H\to0$, $\sum d_t^2/m^2=O(1)$ and $\sum\|r_t\|^2=O(1)$.

The identity $a\alpha-c^2/B=a^2/U$ allows completion of a square with $w'_t=z_t-(a/U)r_t$. Replace $z_t$ by $w'_t$ in $2b\langle z_t,D_t/m\rangle$ at total cost $o(1)$ as for (3). Bound the resulting product by $U\|w'_t\|^2+(b^2/U)d_t^2/m^2$. The squared $w'_t$ terms cancel. The final bound is
$$
 \sum P_t\Delta_t \le
 \sum P_t\left[A_t\|z_t\|^2+
 4(1/A_t-1/\beta)f(A_t/\beta)^2 d_t^2/m^2\right]+o(1),
$$
because $U+B=A$ and $b^2(1/U+1/B)=4(1/A-1/\beta)f(\eta)^2$ by continuity. Finish with the modified equation (5) as before.

### Rational verification of the strict examples

Put $a=4C/(l^2\beta^2)$ and $v=\sqrt{2-A/\beta}$. Then $\mathcal T_+(C)=(C/\beta)(1+\int_1^{\sqrt2} N(v)/P(v)\,dv)$ with
$$
 N=2v(4+4v)^2,\qquad
 P=(2-v^2)^2(4+4v)^2+a(v^2-1)(v^2+4v+2)^2 .
$$
On each of 256 equal rational subintervals from 1 through $1414213562/10^9<\sqrt2$, the integral is at least $(\int N)^2/\int NP$ by Cauchy–Schwarz. Direct polynomial integration followed by rounding each quotient down in units of $10^{-29}$ gives $\mathcal T_+(9/16)>1.000013$ at $\beta=l=1$ and $\mathcal T_+(549/1000)>1.00036$ at $\beta=25/26,l=1$. The omitted strip has positive integral. These two strict tests are included in the same integer reader.

### Checking every individual charge

The [separate-charge limit](WAVE10_SEPARATE_LIMIT.md) uses the entire sequence of erased histories. It characterizes the sharp coefficient for that stronger rule and gives strict two-sided enclosures. Its realization permits the dimension to grow. The upper bound proved above for checking the last charge alone does not require all those tests.

The [affine result](WAVE10_AFFINE_LIMIT.md) shows that no sequence of affine free maps attains this leading coefficient, even with unbounded dimension and a time-varying drive.
