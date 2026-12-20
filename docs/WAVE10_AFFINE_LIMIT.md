# How the linear part of a forced system changes the sharp limit

The [outer regimes](WAVE10_JOINT_BOUND.md) allow a driven linear system to attain the worst leading term already in two dimensions. In the transition between them the answer changes. The nonlinearity of the free map matters even when the input is scalar and perfectly known.

## Result

Use the [critical-window assumptions](WAVE10_CRITICAL_WINDOW.md) with $\alpha=\gamma+2\rho(1+\gamma)$, $\beta=1/\alpha$ and $m/\sqrt H\to l\in(0,\infty)$. Restrict the free steps to
$$
 F_t(x)=L_t x+c_t,\qquad \|L_t\|\le1.
$$
There is no restriction on the common drive $c_t$. We treat both the rule checking all cumulative lengths through $m$ and the rule checking each charge separately. In each rule we compare one command with zero from the reached state and continue both branches freely. Keep the immediate margin and effort floor in both cases.

**Theorem.** In this affine class the sharp cost ratio divided by $H$ converges to $C_{\rm sum}^{\rm aff}$ or $C_{\rm pt}^{\rm aff}$, respectively. Writing $C_{\rm sum}$ and $C_{\rm pt}$ for the corresponding limits with arbitrary nonexpansive free maps,
$$
 0<C_{\rm pt}^{\rm aff}<C_{\rm pt}<C_{\rm sum}^{\rm aff}<C_{\rm sum}.
$$
The strict inequalities hold at **every** positive finite $l$. Orthogonal $L_t$, a fixed unit input direction, scalar actions of magnitude at most one and price $\rho$ suffice to approach each affine limit. For $\gamma=1$ the actions can be actual unique one-step minimizers. The dimension is finite at each $H$ but may grow. These are claims about worst ratios under a restriction on the free dynamics. They give no ordering of individual simulators.

## The two constants

As in the [curve formulation](WAVE10_SEPARATE_LIMIT.md), let $q(s)$ be unit vectors on $[0,1]$, with $v,Z$ in the same real Hilbert space, $u=\|v\|$, $k(s)=\langle q(0),q(s)\rangle$ and $g\ge0$. Use the following conditions.
$$
\begin{aligned}
 \langle q(s),q(t)\rangle &= k(|s-t|),&
 \|q(s)-q(t)\|&\le u|s-t|,\\
 \langle v,q(0)\rangle&=0,&
 k(t)-k(s)&=\int_s^t\langle v,q(x)\rangle\,dx,\\
 2\langle Z,v\rangle&\ge g+\alpha u^2. &&
\end{aligned}
$$
The remaining condition in the cumulative case is
$$
 2\langle Z,q(0)-q(t)\rangle\ge gt\qquad (0<t\le1).
$$
For separate charges instead require
$$
 2\langle Z,q(s)-q(t)\rangle\ge g(t-s)\qquad(0\le s<t\le1).
$$
In each case put $G(A)=\max(g-A\|Z\|^2)$ over these data. The corresponding coefficient is the unique root $0<C<\beta$ of
$$
 \frac C\beta+C\int_0^\beta\frac{dA}{A^2+C A G(A)/l^2}=1. \tag{1}
$$
For small $A>0$ the function $G$ is of order $1/A$. Indeed $g\le4\|Z\|$, and the unit circle $q(s)=(\cos s,-\sin s)$ with $v=(0,1)$, $Z=v\cos(1)/A$, $g=2\cos^2(1)/A$ works for sufficiently small $A$. The constant curve with $v=Z=0$ gives zero. The immediate inequality forces $G=0$ on $[\beta,\infty)$. At nonnegative objective the norms are bounded for fixed $A$. Compactness of Gram matrices on a dense grid and the common speed bound give attainment. Convexity gives continuity on $(0,\infty)$. The argument for (1) in the curve formulation applies.

A decreasing sequence of finite upper problems uses the same dyadic meshes of size $\delta=1/n$. Use a positive semidefinite Gram matrix of the $n+1$ unit vectors $q_j$, $v$ and $Z$. Require the curve block to be Toeplitz, retain the initial orthogonality, immediate inequality and speed bound on the first segment, and enforce the appropriate remaining comparisons on the grid. Use
$$
 |\langle q_0,q_{j+1}-q_j\rangle-\delta\langle v,q_j\rangle|
 \le\delta^2u^2/2.
$$
These constraints hold on samples by the speed bound. Adding two neighboring inequalities and moving the second sample back one step proves nesting. Gram compactness gives convergence just as for the general separate rule. The comparisons below use no numerical optimum.

## Why the Gram matrices become stationary

Use the notation and normalization in the upper proof for [separate charges](WAVE10_SEPARATE_LIMIT.md). In particular $Q_t^j$ is the gap to the history erasing the last $j$ commands, $d_t=\|Q_t^0\|$, $\Delta_t=d_t^2-d_{t-1}^2$, and $\sum\|z_t\|^2=1$. Use a nonnegative Lipschitz weight $h$ vanishing at one, $h_t=h(t/H)$,
$$
 Q_j=(\sqrt{h_t/H}\,Q_t^j)_t,\quad V=m(Q_0-Q_1),\quad
 Z_H=(m\sqrt{h_t/H}\,z_t)_t,\quad g_H=\frac{m^2}H\sum h_t\Delta_t.
$$
Both rules give the cumulative deadline comparison at each length, so
$\sum_t|\|Q_t^j\|^2-d_t^2|=O(\sqrt H+m)$ uniformly. Retain the speed and immediate estimates from that proof.

To allow $h$ to increase as well as decrease in the cumulative case, denote by $B_{t,k}$ twice the saving of a pulse at $t$ summed over its first $k$ periods, truncating at the horizon. It is nonnegative. By cancellation over pulses at deadline $H$,
$$
 0\le\sum_t B_{t,k}
 =\sum_s(\|z_s-Q_s^k\|^2-\|x_s\|^2-2e_s)=O(\sqrt H+m)
$$
uniformly for $1\le k\le m$. Weight each individual saving by its calendar weight $h_s$. Summation by parts within a pulse gives its last weight times $B_{t,k}$ plus the intervening successive weight decreases times $B_{t,j}$ for $j<k$. The sum over pulses is bounded below by $-O(k(\sqrt H+m)/H)$. Cancellation now uses the same weight at each calendar date. Hence
$$
 2m\langle Z_H,Q_0-Q_k\rangle\ge
 m^2(\|Q_0\|^2-\|Q_k\|^2)-O(k(\sqrt H+m)m^2/H^2)
 \ge k g_H-o(m).
$$
The last inequality sums the one-step free norm inequalities of the curve proof. After division by $m$ this gives every cumulative constraint in the limit. Under the separate rule the subinterval inequalities of the curve proof apply directly.

Linearity gives the additional information. Write $h_{H+1}=0$ and set
$$
 E_{ij}=\frac1H\sum_{t=1}^{H-1} h_{t+1}
 \langle Q_t^i,(I-L_{t+1}^*L_{t+1})Q_t^j\rangle,\qquad 0\le i,j<m .
$$
This matrix is positive semidefinite. This is the usual input and output Gram condition for linear contractions, also a special case of [Bousselmi, Hendrickx and Glineur, Theorem 3.1](https://arxiv.org/pdf/2302.08781#page=6). See the [published article](https://doi.org/10.1137/23M1575391). Since $Q_{t+1}^{j+1}=L_{t+1}Q_t^j$,
$$
 \langle Q_i,Q_j\rangle-\langle Q_{i+1},Q_{j+1}\rangle=E_{ij}+O(1/H).
$$
The error comes from shifting $h$ by one step. Telescoping gives $\sum_{i<m} E_{ii}=O((\sqrt H+m)/H)$. By $2|E_{ij}|\le E_{ii}+E_{jj}$ the sum of absolute errors on any diagonal tends to zero. This proves stationarity under a joint shift. On the first row we additionally have $E_{00}=O(1/H)$ by the immediate dissipation estimate $\sum_t(d_{t-1}^2-\|Q_t^1\|^2)\le\beta$. Thus
$\sum_{j<m}|E_{0j}|\le\sqrt{m E_{00}\sum_j E_{jj}}=o(1)$.
Substitute $Q_1=Q_0-V/m$ into the first-row identity and sum over any subinterval. After division by the limiting squared length $S>0$, this gives the integral **equality** for $k$. The zero-length case, the passage to a variable multiplier and the backwards equation giving (1) are unchanged.

## Realizing a stationary curve with orthogonal steps

Let $P$ be orthogonal projection onto the closed span of $q$, and put $D=Pv$. The right difference quotient $(q(0)-q(h))/h$ converges strongly to $D$. Indeed its inner products with $q(t)$ tend to $k'(t)=\langle v,q(t)\rangle$ by stationarity (also at $t=0$). The speed bound extends weak convergence to the span. Further,
$$
 1-k(h)=\int_0^h\langle v,q(0)-q(s)\rangle\,ds
 =\tfrac12 h^2\|D\|^2+o(h^2).
$$
Thus the norms converge as well.

One cannot just set $v=D$. Write $p=v-D$ and $Z_\perp=Z-PZ$. We may assume $\langle Z_\perp,p\rangle\ge0$ by changing the sign of $Z_\perp$ if needed. We must encode this additional initial increment without making any of the later comparisons worse.

Use $m$ independent coordinates with standard basis $e_i$. In these coordinates let $n_j$ have first $j$ entries $-1/2$ and all others $+1/2$, for $0\le j\le m$. Choose a new unit vector $w$ perpendicular to all earlier data, $p_B=p+Bw$ and set
$$
 a_m=\sqrt{1-\|p_B\|^2/(4m)},\quad
 U_j=(a_m q(j/m), n_j\otimes p_B/m),\qquad
 Z'=(PZ,e_1\otimes Z_\perp).
$$
Use only the finite span of these data. The $U_j$ are unit vectors. Their Gram matrix is Toeplitz since $\langle n_i,n_j\rangle=m/4-|i-j|/2$. The lists $U_0,\ldots,U_{m-1}$ and $U_1,\ldots,U_m$ have identical Gram matrices. Hence shifting is a well-defined linear isometry on their spans and extends to an orthogonal map $M$ on the finite space by completing orthonormal bases. The additional coordinates contribute $\langle Z_\perp,p\rangle$ to $m\langle Z',U_0-U_1\rangle$ and exactly zero to all the later increments.

Fix $0<g'<g$, $b=\exp(-g'/(2m^2))$ and $d_t=d_{t-1}/b$. Start the growing phase with gap $d_{t-1}U_0$. Take the reference $z_t=d_t Z'/m$, free map $F_t(x)=z_t-M(z_{t-1}-x)$ and pulse $r_t=d_t(U_0-bU_1)$ returning to direction $U_0$. Pay $\rho\|r_t\|^2$. The expression
$$
 2m\langle Z',U_0-bU_1\rangle-m^2(1-b^2)-\alpha m^2\|U_0-bU_1\|^2
 \longrightarrow 2\langle Z,v\rangle-g'-\alpha(u^2+B^2)
$$
is continuous in $B$ and converges uniformly on bounded intervals. The limit is positive at zero and negative for large fixed $B$, so a bounded choice gives equality in the immediate margin.

At lag $j$ twice the individual saving in units $d_t^2/m^2$ is
$$
 2m b^{-j}\langle Z',U_j-bU_{j+1}\rangle
 -m^2(1-b^2)-\mathbf1_{\{j=0\}}2\rho m^2\|U_0-bU_1\|^2 .
$$
The first term differs from $2m\langle Z',U_j-U_{j+1}\rangle$ by $O(1/m)$ uniformly since $\|U_j-U_{j+1}\|=O(1/m)$. Under the separate rule this gives a saving of at least $g-g'+o(1)>0$ at every positive inspected lag. Under the cumulative rule sum over $0\le j<k$. The products telescope, giving at least $k(g-g')-O(k/m)-O(1)$ including effort. This works for all sufficiently large $k$. For each remaining fixed positive lag, stationarity gives $m\langle PZ,q(j/m)-q((j+1)/m)\rangle\to\langle Z,D\rangle$. To see this, take inner products with the dense family $q(t)$ as above, using the derivative at zero on the other side for $t=0$. The cumulative condition at zero gives $2\langle Z,D\rangle\ge g$. The immediate margin already handles lag zero. Thus every shorter length also passes.

The startup in the [cumulative proof](WAVE10_CRITICAL_WINDOW.md) uses translations, and free tails of $m$ periods continue the orthogonal map. Translations can hold the gap during idle phases. Rotations of coordinates between steps let one scalar actuator have a fixed direction. The finite menu and rescaling argument in the [separate proof](WAVE10_SEPARATE_LIMIT.md) now gives (1) with $\|Z'\|=\|Z\|$.

## Why cumulative checks have a strictly better guarantee in the affine class

For $0<A<\beta$ set $\eta=A/\beta$, $b=\eta/(2-\eta)$, $W=Z-\alpha v$. The immediate comparison and the cumulative comparison at one give
$$
 g\le b\beta(\|Z\|^2-\|W\|^2)+2(1-b)(\|Z\|+\|W\|).
$$
Here $\langle Z,q(0)\rangle=\langle W,q(0)\rangle$. Completing squares as in the cumulative proof gives $G(A)\le4(1-\eta)/A$. At equality, attained by compactness if possible, $\|Z\|=2/A$, $\|W\|=(1-\eta)\|Z\|$, $q(1)=-Z/\|Z\|$ and $q(0)=W/\|W\|$. Consequently
$$
 q(1)=\cos\theta\,q(0)-(\sin\theta/u)v,\qquad
 \cos\theta=\eta-1,\qquad u=2\tan(\theta/2)>\theta,\quad \pi/2<\theta<\pi.
$$
Take inner products with $q(s)$. The affine identities force
$$
 k'(s)=\frac u{\sin\theta}\big(\cos\theta\,k(s)-k(1-s)\big).
$$
Differentiating once and reusing the equation at $1-s$ gives $k''=-u^2k$. With $k(0)=1$, $k'(0)=0$, this forces $k(s)=\cos(us)$. At one both value and derivative give $u=\theta+2j\pi$ for some integer $j\ge1$. But then $q(2\pi/u)=q(0)$, contradicting the cumulative check at that shorter length since $g>0$. Hence $G(A)<4(1-\eta)/A$ throughout. Equation (1) gives $C_{\rm sum}^{\rm aff}<C_{\rm sum}$.

To separate the two affine rules, take $\theta=9/5$, $q(s)=(\cos(\theta s),-\sin(\theta s))$, $v=(0,\theta)$, $Z=\alpha v$, $g=\alpha\theta^2$. This passes all cumulative checks by concavity of sine on $[0,\theta]$ and $\sin\theta>\theta/2$ (already the degree-seven Taylor lower bound suffices). Thus $A G_{\rm sum}^{\rm aff}(A)\ge\eta(1-\eta)\theta^2$. The general separate upper bound in the [three-comparison argument](WAVE10_SEPARATE_LIMIT.md) has $A G_{\rm pt}(A)\le (3+o(1))(1-\eta)$ as $\eta\uparrow1$, by differentiation of its rational parametrization at $x=1$. Since $(9/5)^2>3$, this is a strict gap on an open interval. Elsewhere the two affine values are ordered by inclusion. This proves $C_{\rm pt}^{\rm aff}<C_{\rm sum}^{\rm aff}$.

## Certificate for a strict gap with separate checks

The affine pointwise local value is at most the unrestricted pointwise value everywhere. It suffices by continuity and (1) to exhibit **one** strict local comparison. Scale $Z,g$ by $\alpha$ to reduce to $\alpha=1$ with parameter $\eta$. At $\eta=1/2$ the [moving-vector example](WAVE10_SEPARATE_LIMIT.md) with $K=26/5$, $U^2=33/5$ gives
$$
 G_{\rm pt}(1/2)\ \ge\
 2K-\tfrac12\left(\frac{K^2}{U^2}+\frac{(K^2+U^2)^2}{4K^2}\right)
 =\frac{13920847}{4461600}>3.12 .
$$
For the affine upper bound take $n=24$, $q_j=q(j/n)$. Use these nonnegative expressions.
$$
\begin{aligned}
 S&=2\langle Z,v\rangle-g-u^2,\qquad
 R=u^2/n^2-2+2\langle q_0,q_1\rangle,\\
 T_j&=2n\langle Z,q_j-q_{j+1}\rangle-g,\qquad 0\le j<n,\\
 H_j(e)&=\frac{|e|u^2}{4n}
 -e\left(n\langle q_0,q_j-q_{j+1}\rangle+
          \tfrac12\langle v,q_j+q_{j+1}\rangle\right).
\end{aligned}
$$
For the last line the scalar function $\langle v,q(\cdot)\rangle$ is $u^2$-Lipschitz. On the left and right half of each cell approximate its integral by the corresponding endpoint value. The resulting error in the cell average is at most $u^2/(4n)$. Apply the integral equality for $k$.

Use the integer lists in the [rational reader](../paper/wave10/review/critical.py) divided by $10^9$ for $e_j$ (AFFINE_STEPS), $t_j$ (AFFINE_TESTS, all nonnegative) and the two rows $r_i$ (AFFINE_SQUARES). Write $Y=(q_0,\ldots,q_{24},v,Z)$. Expand
$$
 g-\|Z\|^2/2+\frac{397689285\,S+17746925163\,R}{10^9}
 +\sum_j(t_j T_j+H_j(e_j))+\sum_{i=1}^2\left\|\sum_k r_{ik}Y_k\right\|^2.
$$
The expression dominates the desired objective. Replace all curve products by the corresponding lag products, $k(0)$ by one, and $\langle v,q_0\rangle$ by zero. For a nonnegative objective, $\|Z\|\le8$, $u\le16$ and $g\le32$ by the immediate and whole-interval tests. Bound every remaining coefficient by its absolute value times the product of the norm bounds, or 32 for $g$. The constant and error are respectively
$$
 \frac{1547679329340424841}{500000000000000000},\qquad
 \frac{8837254047233}{750000000000000000}.
$$
Their sum is below $3.10$. The coefficients were found by a numerical semidefinite relaxation and retaining two squared norms. Only the rational expansion is used in the proof. This proves $C_{\rm pt}^{\rm aff}<C_{\rm pt}$. The numbers $3.10$ and $3.12$ compare local objective values, not the limiting ratios in (1).

The [tests](../tests/test_wave10_affine_limit.py) independently compare the polynomial expansion with direct vector expressions, realize sampled orthogonal shifts and replay pulse costs over all shorter lengths. The [comparison of the two middle constants](WAVE10_CRITICAL_ORDER.md) completes the strict ordering. That step requires an extra bound using the first and last chords, and explicit affine constructions. It does not follow by inclusion.
