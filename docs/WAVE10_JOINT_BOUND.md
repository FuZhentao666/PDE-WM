# What does a one-step optimum buy when we also check its future?

There are two ways a local test can be strengthened. Demand a larger saving **now**, or compare more of the **future** after applying the command. Neither change alone characterizes the effect of doing both. We give a sharp answer in two limiting regimes and an exact finite answer for a two-period comparison. No fitted models or simulation outcomes enter the proofs.

## Results

Use the notation of the [pulse comparison](WAVE10_WINDOW_BOUND.md). The actual successor is $x_t$, the alternative under zero from the same state is $y_t=F_t(x_{t-1})$, and the separate untreated path is $z_t=F_t(z_{t-1})$. The initial states agree. Each $F_t$ is 1-Lipschitz and may include an arbitrary common drive. The state charge is $\|x_t\|^2/2$. The effort $e_t$ is nonnegative, with zero effort under zero control. For $r_t=y_t-x_t$ impose

$$
 e_t\ge\rho\|r_t\|^2,\qquad
 \frac{\|y_t\|^2-\|x_t\|^2}{2}-e_t
 \ge\gamma\left(\frac{\|r_t\|^2}{2}+e_t\right).
 \tag{1}
$$

At each decision, a pulse means using the actual command once and then using zeros, compared with using only zeros from the same state. Demand a nonnegative cumulative saving for every length through $m$, truncated at the scoring horizon $H$. For the **pointwise** version require every individual inspected charge to be no greater. These conditions refer to the actual free continuations at the realized common drive. They impose no requirement to replan all the remaining actions.

Write $W$ for the supremum of $J/J_0$ over the cumulative class with $J_0>0$ and $W_{\rm pt}$ for the pointwise class. Let $K(H,m)$ be the [exact factor without the additional margin](WAVE10_WINDOW_BOUND.md) at $q=1$. For fixed $0<\gamma\le1$ and $\rho\ge0$ put

$$
 c=\frac{(1+\gamma)(1+2\rho)}2,\qquad
 a=1/c,\qquad b=2-a,\qquad
 \beta=\frac{a}{b}=\frac{1}{\gamma+2\rho(1+\gamma)}.
$$

**Theorem.** The following statements hold as $H\to\infty$.

| Comparison length | Asymptotically sharp ratio, for both classes |
| --- | --- |
| $m=o(\sqrt H)$ | $W_{\rm pt}/H,\ W/H\to\beta$ |
| $m/\sqrt H\to\infty$ | $W_{\rm pt}/K(H,m),\ W/K(H,m)\to1$ |

In the second row, if also $m=o(H)$, the common equivalent is $16H^2/(\pi^2m^2)$. When $m$ is proportional to $H$ the finite remainder in $K$ matters. The result includes $m=H$, for which the factor is one. When $m$ is comparable to $\sqrt H$ the construction below gives matching order at any fixed price, as does the [steady shear example](WAVE10_ROLLOUT.md) at its chosen price. A [separate analysis](WAVE10_CRITICAL_WINDOW.md) now gives the exact leading constant for cumulative checks in the general nonexpansive class. Its equality examples use nonlinear free maps. The [separate-charge limit](WAVE10_SEPARATE_LIMIT.md) and the [ordering of the four system and check combinations](WAVE10_CRITICAL_ORDER.md) are now known in variational form.

The same asymptotic lower bounds hold with a scalar command of magnitude at most one in a two-dimensional affine system, $e_t=\rho u_t^2$ and unit input direction. Every inspected charge can improve **strictly at every decision**. At $\gamma=1$ all commands are the unique true one-step optima. In the short-window construction at $\gamma<1$ they are scaled by $2/(1+\gamma)$ relative to the unconstrained one-step optimum. These systems depend on the horizon. They have time-dependent transport and prescribed forcing. They give no frequency-of-occurrence statement for turbulent data and no deterioration rate for a particular fixed plant.

**Finite corollary.** For $\gamma=1$ the full immediate margin and the cumulative comparisons imply

$$
 J\le \Lambda_{H-m}J_0,\qquad
 \Lambda_n=\frac{n+2+\sqrt{n^2+4n}}{2}.
 \tag{2}
$$

For **$m=2,\rho=0$** this is exact for every $H\ge2$. Thus at $H=500$ a second comparison changes the worst factor from 500 to about 499.998. This particular finite equality uses a cumulative tie. It does not assert a factor of 499.998 for pointwise tests or positive prices. At other lengths use the smaller of (2) and the other available bounds.

## Upper bounds and the two-period case

Write $d_t=\|x_t-z_t\|$ and $w_t=y_t-z_t$. From (1), $2\langle y_t,r_t\rangle\ge 2c\|r_t\|^2$. Hence

$$
 d_t^2\le d_{t-1}^2-(2c-1)\|r_t\|^2+2\langle z_t,r_t\rangle
 \le d_{t-1}^2+\beta\|z_t\|^2.
$$

For $A_t=\|x_t\|^2+2e_t$ we have $\sqrt{A_t}\le\|z_t\|+d_{t-1}$. Taking the Euclidean norm over time gives
$W_{\rm pt}\le W\le \min\{K(H,m),(1+\sqrt{\beta(H-1)})^2\}$.
The [exact single-period bound](WAVE10_DRIVEN_BOUND.md) can improve the latter factor.

For (2) let $n=H-m>0$, $\lambda=\Lambda_n$ and $C=\lambda/(\lambda-1)$. Then $1+nC=\lambda$.
For $0\le P\le\lambda$,

$$
 A_t+P d_t^2\le\lambda\|z_t\|^2+(P+C)d_{t-1}^2.
 \tag{3}
$$

Indeed, without a displacement this is the squared triangle bound
$\|z+w\|^2\le\lambda\|z\|^2+C\|w\|^2$.
Otherwise separate the coordinate parallel to $r_t$. In that coordinate $r=\delta y$, where $0<\delta\le1$ and $2e_t\le yr-r^2$ by the full margin. Thus $x^2+2e_t\le(1-\delta)y^2$. The squared difference from $z$ is a convex function of $\delta$. Bound the left side on this coordinate by the convex combination of its endpoint bounds. At zero use the squared triangle bound. At one it contributes at most $Pz^2$. Orthogonal coordinates are unchanged. Here $\|w_t\|\le d_{t-1}$.

Summing (3) over the last $n$ steps with $P=(H-t)C$ leaves $nC d_m^2$ on the right. In the first $m$ steps every pulse comparison through time $m$ is nonnegative. Summing them cancels the intermediate trajectories, so $\sum_{t\le m} A_t\le\sum_{t\le m}\|z_t\|^2$. Since $\beta\le1$, the same bound holds for $d_m^2$. This proves (2), including the undivided case $J_0=0$. For $m=H$ just use the prefix argument.

For equality at $m=2$ and $H>2$, take $z_0=0,z_1=e_1,z_2=0$ and $z_t=e_2/(\lambda-1)$ thereafter, with $e_1,e_2$ unit coordinate vectors in this example. Use $F_t(x)=z_t+R_t(x-z_{t-1})$ with $R_t=I$ except for $R_2e_1=-e_2$ under a quarter turn. Actuate coordinate one with zero price. The true greedy policy gives $x_1=0,x_2=e_2$ and $x_t=z_t+e_2$ thereafter. Its only nonzero command saves $1/2$ immediately and loses $1/2$ in the next charge. Both prescribed cumulative tests pass. Every other action is zero. The ratio is
$[1+n(1+1/(\lambda-1))^2]/[1+n/(\lambda-1)^2]=\lambda$.
For $H=2$ use any nonzero untreated path with zero actions optimal.

## The exact price of missing only the final charge

An especially simple result holds at the other end of the horizon. Allow $0<q\le1$ as a common Lipschitz bound for free steps. Take $H\ge3,\ m=H-1$ and permit $0\le\gamma\le1$. Retain $c$ from (1), put $g_0=\gamma(1+2\rho)$ and define
$$
 N=\sum_{j=1}^{H-2}q^{2j},\qquad Q=q^{2(H-1)}.
$$

**Theorem.** The exact worst ratio in each class is $1+\xi$, where $\xi$ is the positive root of $A\xi^2-P\xi-Q=0$.

| Criterion | $A$ | $P$ |
| --- | --- | --- |
| Every cumulative comparison | $c^2+(N-g_0)^2/(4N)$ | $Q$ |
| Every charge separately | $c^2+N/4$ | $Q-g_0$ |

For $q=0$ there is no loss. For $\gamma=1$ a true greedy policy attains the table with ties allowed. At $H=500$, $q^2=62499/62500$, $\rho=0.01$ and $\gamma=1$ the two factors are $1.09332428$ and $1.08895875$. For fixed prices at $q=1$ the excess in both is asymptotic to $2/\sqrt H$. Even as this excess vanishes, demanding all but the final charge leaves a larger possible loss than an order $1/H$ approximation would predict.

**Proof.** Denote the path using just the first action by $\hat x_i$ and let $d_i=\|z_i-\hat x_i\|$. At every decision after the first the tested lengths include the entire remaining horizon. Summing those full continuations bounds the actual cost by the cost of this one-pulse path. Let $p=d_1$, $d=d_H/q^{H-1}$, $u=\|z_H\|$, $Z=\sum_{i<H}\|z_i\|^2$, and let $S$ be twice the immediate saving at time one. Let $B$ be twice the cumulative saving of that pulse through time $H-1$. Then $p\ge d$, $B\ge0$, and
$$
             2(J-J_0)\le Qd^2+2\sqrt{Q}\,du-B .
 \tag{8}
$$
For $p=0$ there is no possible gain over unity in this bound. Otherwise
$$
 S\ge g_0p^2,\qquad \|z_1\|^2\ge
        \frac{(S+(1+2\rho)p^2)^2}{4p^2}\ge c^2p^2 .
$$

In the pointwise class $B\ge S$. Each $\|\hat x_i\|\le\|z_i\|$ before the last charge implies $\|z_i\|\ge d_i/2$ for $2\le i<H$. Since $d_i\ge q^{i-1}d$, this gives $Z\ge A d^2$ with the second row's $A$. Using $B\ge g_0d^2$ gives its $P$. Finish with
$P d^2+2\sqrt Q\,du\le\xi(A d^2+u^2)$ by the quadratic equation.

For the cumulative class put $\eta=(N-g_0)/(2N)$ and $T=\sum_{i=2}^{H-1}d_i^2$. Since $Nd^2\le T\le Np^2$, expanding the square of $z_i-\eta(z_i-\hat x_i)$ gives
$$
 Z\ge \|z_1\|^2-\eta S+(\eta-\eta^2)T+\eta B
 \ge A d^2+\eta B .
$$
Indeed, the lower bound on $\|z_1\|^2$ minus $\eta S$ increases in $S$ from $S=g_0p^2$ since $c\ge1/2\ge\eta$. At that endpoint it is $(c^2-\eta g_0)p^2\ge0$. Use the lower bound on $T$ for $\eta\ge0$ and the upper bound for $\eta<0$, then $p\ge d$. This gives $A=c^2-\eta g_0+N(\eta-\eta^2)$ as in the first row. In (8) we may discard $-(1+\xi\eta)B$ after applying the same quadratic inequality to $Ad^2+u^2$. For $\eta<0$ this uses $\sqrt Q\le N<g_0\le c$ and
$$
 \xi|\eta|\le \left(\frac{\sqrt Q}{c}+\frac{Q}{c^2}\right)
                         \frac{g_0-N}{2N}
 \le\frac{(c+N)(c-N)}{2c^2}\le\frac12.
$$

**Equality.** Work on a line, with $z_0=0$ and $F_i(x)=z_i+q(x-z_{i-1})$. Use $z_1=c$, displacement $r_1=1$, effort $\rho$ and no subsequent commands. Set $z_i=\eta q^{i-1}$ for $2\le i<H$ in the cumulative case, or $z_i=q^{i-1}/2$ there in the pointwise case. Set $z_H=-\sqrt Q/\xi$. The gap is $q^{i-1}$ at each period. In the cumulative case inspected savings start at $g_0/2$ and exhaust it in proportion to the partial sums defining $N$. All cumulative comparisons are nonnegative. In the pointwise case all subsequent inspected charges for the first pulse tie. In either case every bound used is exact. A second, initially idle coordinate allows a unit actuator which turns perpendicular to the line after the first decision. With $\gamma=1$ the resulting zero actions are genuinely optimal. The coordinate change at the end of this note makes the actuator fixed.

For strict comparisons at $\gamma=1$, increase the intermediate reference coefficient slightly so the previously tight inspected conditions have slack. In the pointwise example use $1/2+\varepsilon<1$. In the cumulative example take $\eta+\varepsilon<1/2$. The nominal free successor of later decisions has negative first component at every step. Each continuation sees either zero additional translation or a final negative translation. Select a unit direction with strictly positive, arbitrarily small projection on this successor and positive dot product with the negative coordinate axis, as in the holding-step construction below. Then the later commands are nonzero and strictly improve every charge they inspect. The normalization $q^{i-1}$ simply contracts the two states by the same positive factor before the last translation. Taking the perturbations to zero proves the supremum claim.

## Exact full-margin factor over the last half of the horizon

The cancellation in the cumulative comparison can be combined with the immediate margin. The following improvement uses the margin on each of several truncated paths, including at steps where the reference action takes over. Assume $\gamma=1$ and no additional lower bound on the effort price. Let $m\ge H/2$, $m\ge2$, $n=H-m$, $G_s=\sum_{i=0}^{s-1}q^{2i}$ and $G=G_m\ge2$, with $0<q\le1$.

**Theorem.** Put $A=G^2/(4(G-1))$, $Q=q^{2m}G_n$. The sharp cumulative ratio is $1+\xi$ with $A\xi^2-Q\xi-Q=0$ and $\xi\ge0$. For $q=1$ this means $A=m^2/(4(m-1))$ and $Q=H-m$. Greedy control with a single nonzero action attains the bound.

For positive price floors the theorem gives an upper bound. At $q=1,\rho=0$ the ratio is at most two exactly when $8(H-m)(m-1)\le m^2$ in the stated range. A weaker test can be much easier to satisfy. The isolated pulse described below determines the sharpness, including the point at which all of the first saving is spent.

### A bound for each prefix followed by zero

Assume $n>0$. For each $1\le k\le n$ define $X_i^k$ through time $m$ using the first $k$ actual actions and then zeros. We have
$\sum_{i=1}^m\|X_i^k\|^2\le B=\sum_{i=1}^m\|z_i\|^2$
by summing the first $k$ pulse comparisons through the end of period $m$. They cancel exactly, and effort is nonnegative. The full immediate margin is preserved along the resulting path. Up to $k$ this is the actual path. Subsequently the displacement is zero.

Suppress the superscript and put $D_i=\|X_i-z_i\|$, $r_i=F_i(X_{i-1})-X_i$. The full margin gives $\langle X_i,r_i\rangle\ge2e_i\ge0$. Hence for any $u\ge0$,

$$
 \begin{aligned}
 D_i^2-q^2D_{i-1}^2
 &\le 2\langle z_i-X_i,r_i\rangle-\|r_i\|^2\\
 &\le 2\langle z_i+u X_i,r_i\rangle-\|r_i\|^2
 \le\|z_i+u X_i\|^2 .
 \end{aligned}
$$

Iterate from $D_0=0$, sum over the prefix and expand. For $D=\sum_{i=1}^mD_i^2$ this yields
$$
 D\le G\sum_{i\le m}\|z_i+uX_i\|^2
   \le G[(1+u)^2 B-uD].
$$
At $u=1-2/G$ it gives $D\le4(G-1)B/G$.

### Distributing the last $n$ gaps

Let $p_j$ be the distance to $z_{m+j}$ at time $m+j$ after removing the last $m$ actions, $1\le j\le n$. For every $i\le m,k\le n$ take $j=\min(i,k)$. Continuing freely from $X_i^k$ leads to exactly the state defining $p_j$. Thus
$p_j\le q^{m+j-i}\|X_i^k-z_i\|$.

Use independent indices $I,K$ on $1,\ldots,m$ and $1,\ldots,n$. Give $I$ masses $q^{2(i-1)}/G_m$ and $K$ survival probabilities
$$
 \Pr(K\ge k)=\frac{1-G_{k-1}/G_n}{1-G_{k-1}/G_m}
 \quad(1\le k\le n).
$$
These probabilities decrease from one. The minimum has masses $q^{2(j-1)}/G_n$ by multiplying the survival probabilities. Thus after squaring the preceding comparison, dividing by $q^{2(j-1)}$ and averaging,
$$
   \sum_{j\le n}p_j^2 \le \frac{q^{2m}G_n}{G_m}
          \mathbb E_K\sum_{i=1}^m\|X_i^K-z_i\|^2
       \le \frac{Q}{A} B .
$$

Finally sum the actual pulse comparisons of maximal available length. At each calendar time the surviving alternative path omits just the most recent $m$ actions, or all actions in the first $m$ periods. For $Z=\sum_{j=1}^n\|z_{m+j}\|^2$ the squared triangle bound gives
$$
   2J\le B+\left(\sqrt Z+\sqrt{QB/A}\right)^2
      \le (1+\xi)(B+Z).
$$
The last step is a two-by-two quadratic inequality.

### A useful family of single-pulse lower bounds

More generally, with any admissible price and margin take the **one missing charge** construction above, now spending the initial saving over periods $2,\ldots,m$ instead of $2,\ldots,H-1$. Put $N=G_m-1$ and $Q=q^{2m}G_{H-m}$. Use the same $A,P$ table with these $N,Q$. For $i>m$ set $z_i=-q^{i-1}/\xi$, where $\xi$ is the resulting positive root. There are no other nonzero actions. The tail excess in doubled charges equals $Q(1+2/\xi)$, giving $1+\xi$ as an attained ratio for either class, now generally a lower bound. For the cumulative class with $\rho=0,\gamma=1$, $A=1+(N-1)^2/(4N)$ agrees with the upper bound just proved. For $m=H$ the exact answer is one directly. This completes the proof.

### Including a fixed positive action price

There is a sufficient condition for the same single-pulse family to remain exactly worst at $\gamma=1$ and price floor $\rho>0$. In this paragraph use $N=G-1$, $c=1+2\rho$, $n=H-m\ge1$ and suppose $N\ge c$. Define
$$
 u=\frac{N-c}{N+c},\qquad
 L=[1+(1+u)(c-1)]^2+2\rho u(1+u),\qquad
 w=\Pr(K=1)=\frac{G-G_n}{G_n(G-1)} .
$$
If $w\ge(L-1)/(L+Gu)$, the cumulative factor is exactly the root given by $A=c^2+(N-c)^2/(4N)$, $P=Q=q^{2m}G_n$. This condition is sufficient. A failure of the condition does not preclude equality.

To see it, let $p=\|z_1-X_1\|$ and retain the effort when bounding each cut's total cost. Define $R_i=\|z_i+uX_i\|^2+2u(1+u)e_i$. Then
$\sum R_i\le(1+u)^2B-uD$
and $D\le G\sum R_i$. Moreover $R_1\ge Lp^2$ by $z_1=X_1+r_1$ and $\langle X_1,r_1\rangle\ge2\rho p^2$. In the iteration for $D$ use the exact first distance $p$, giving
$$
 D\le G\left[p^2+\sum_{i=2}^m R_i\right],\qquad
 D\le G\frac{(1+u)^2B-(L-1)p^2}{1+Gu}.
$$
For $K=1$ one also has $D\le Gp^2$ by free continuation. Put $V=(1+u)^2B/(L+Gu)=B/A$. If $p^2\ge V$, the second bound is at most $GV$. Otherwise its excess over $GV$ is $G(L-1)(V-p^2)/(1+Gu)$, while the cut at one saves at least $G(V-p^2)$. The condition on $w$ gives $\mathbb E_K D\le GV$ in both cases. Apply the same final-gap argument and the matching one-pulse construction.

## Exactly how many comparisons guarantee a factor of two?

For a **pointwise** test, full immediate margin, $q=1$ and no positive price floor, the smallest sufficient $m$ is
$$
                m_{\rm pt}(H)=\left\lceil(8H-7)/9\right\rceil .
$$

For the lower bound, the pointwise single-pulse family at $q=1,\rho=0,\gamma=1$ has $A=1+(m-1)/4$, $P=H-m-1$ and $Q=H-m$. It exceeds two exactly when $2(H-m)>2+(m-1)/4$. This includes $m=1$ by taking an empty intermediate segment.

For sufficiency take $m\ge m_{\rm pt}(H)$, $n=H-m\le m$ and assume $n>0$. Keep $p_j$ as above and put $U_j=\max_{\ell\le j}p_\ell^2$, $U_0=0$. For $j\le t\le m$, the path through action $j$ followed by zeros has norm at time $t$ no greater than $\|z_t\|$. This follows by telescoping the separate charge at $t$ over the first $j$ commands. Its distance to the reference there is at least $p_j$ by nonexpansion of its remaining free steps. Thus $4\|z_t\|^2\ge U_{\min(t,n)}$. Moreover $\|z_1\|^2\ge\|r_1\|^2\ge U_1$ and the saving in the first doubled charge is at least $U_1$ by (1).

The first $m$ doubled charges sum to at most $B-U_1$. Each remaining doubled charge is at most $(\|z_{m+j}\|+p_j)^2\le2\|z_{m+j}\|^2+2U_j$ by the pointwise comparisons for the final $m$ commands. It suffices to show
$$
 2\sum_{j=1}^n U_j\le B+U_1 .
$$
The right side is at least
$$
 \left(2+\frac{m-1}4\right)U_1
 +\sum_{j=2}^n\frac{m-j+1}{4}(U_j-U_{j-1}).
$$
The first coefficient dominates $2n$ by assumption. At $j=2$ the coefficient dominates $2(n-1)$ by exactly the same condition. At each subsequent index the coefficient decreases by $1/4$ while the required contribution decreases by two. This proves sufficiency. The upper guarantee also holds for smaller $q$ and higher effort floors.

**Concrete distinction at $H=500$.** At the fixed positive price $\rho=0.01$ with $q^2=62499/62500$ and true greedy control, the same pointwise threshold of 444 is still necessary. The pointwise single-pulse path at 443 attains more than $2.0058$. For cumulative comparisons, 444 still allows more than $2.0016$, while 445 suffices by the upper bound. Thus the exact thresholds are 444 and 445, respectively, even with this price and contraction. The guarantee is uniform over the stated class. A shorter check can work on an individual plant. The proof uses a different input sequence from the experiments.

### Sharp pointwise factors near the guarantee

We can also certify the pointwise single-pulse value as the exact supremum, for a range of lengths including the threshold above. Keep $\gamma=1$, allow any $\rho\ge0$ and $0<q\le1$, and assume $1\le n=H-m\le m$, $m\ge2$. Let $E$ be the pointwise single-pulse excess $\xi$ above, with $N=G_m-1,\ Q=q^{2m}G_n$. A sufficient condition for equality is
$$
  \frac14G_{m-1}+\frac12
       \ \ge\ \frac{1+1/E}{E}\,q^{2m}G_{n-1}. \tag{9}
$$

For the proof use doubled charges. Let $S_t=\|z_t\|^2-\|x_t\|^2-2e_t$ and $w_t=q^{2(t-1)}$. At $t\le m$ the separate comparisons imply $S_t\ge\|r_t\|^2$ by erasing earlier actions and using the full immediate margin for the last one. Define two running maxima
$$
 U_t=\max_{j\le\min(t,n)}\frac{p_j^2}{w_{m+j}},\qquad
 R_t=\max_{j\le\min(t,n)}\frac{\|x_j-z_j\|^2}{w_j}
$$
with initial values zero. Here $p_j$ is the unnormalized gap after erasing the last $m$ actions as in the last-half proof. Hence $R_t\ge U_t$, and $4\|z_t\|^2\ge w_t U_t$ for $t\le m$, by the same pointwise cancellation and $q$-Lipschitz continuation.

At a new record of $R_t$ let $d=\|x_t-z_t\|$, $v=\|x_t+z_t\|$ and $r=\|r_t\|$. Then $d^2\ge w_t U_t$ and
$$
 w_t(R_t-R_{t-1})\le d^2-q^2\|x_{t-1}-z_{t-1}\|^2
     \le 2vr-r^2
$$
by $\langle x_t,r_t\rangle\ge0$. The parallelogram identity gives
$\|z_t\|^2=(d^2+v^2)/4+S_t/2+e_t$.
Using $v^2/4+r^2/2\ge (2vr-r^2)/2$ therefore yields
$$
 \|z_t\|^2+S_t/E\ \ge\ w_t U_t/4+w_t(R_t-R_{t-1})/2 .
$$
It also holds without a new record. At time one $\|z_1\|^2+S_1/E\ge(c^2+c/E)R_1$. Thus we can add $(c^2+c/E-3/4)R_1$ to the lower bound there.

Summing over $t\le m$, the decreasing weights permit replacing $R$ by $U$ on the right by summation by parts. In the resulting expression, the coefficient of $U_1$ is $c^2+c/E+N/4=(1+1/E)Q/E$ by the root equation. For $2\le j\le n$ the coefficient of $U_j-U_{j-1}$ is $w_j(G_{m-j+1}/4+1/2)$. It dominates $w_{m+j}(1+1/E)G_{n-j+1}/E$ by (9), since both $G_{m-j+1}/G_{n-j+1}$ and $1/G_{n-j+1}$ increase weakly in $j$. Thus
$$
 E B+\sum_{t\le m}S_t\ \ge\ (1+1/E)\sum_{j\le n} w_{m+j}U_j.
$$
Each remaining doubled charge is at most
$(1+E)\|z_{m+j}\|^2+(1+1/E)p_j^2$
by erasing the final $m$ commands and applying the squared triangle bound. Summation proves $J\le(1+E)J_0$. This condition covers every $419\le m\le499$ in the displayed finite experiment. It is not claimed necessary.

## Short comparisons can leave the entire leading loss

Here is a construction for $m=o(\sqrt H)$. A first phase builds a transverse displacement. A second phase increases that displacement at the limiting efficiency in the upper bound. A final phase steadily reduces the commands and untreated state while retaining the transverse displacement in the controlled state.

Let $R(\theta)$ be a counterclockwise rotation. Use a scalar command on the first coordinate and free evolution

$$
 F_t(v)=z_t+R(\theta_t)(v-z_{t-1}),\quad x_t=F_t(x_{t-1})-p_t e_1,\quad
 z_0=x_0=0,\qquad e_t=\rho p_t^2 .
$$

The quantities below specify the entire drive and all rotations in advance. They require no change to the drive in a hypothetical comparison. Write $S_t=z_t-x_t=(B_t,V_t)$ and $S_0=0$. Our positive numbers $p_t$ are command magnitudes, before a common rescaling. At each step choose

$$
 S_t=R(\theta_t)S_{t-1}+p_t e_1,\qquad z_{t,1}=B_t+(c-1)p_t .
 \tag{4}
$$

Then $y_{t,1}=cp_t$, which gives equality in (1). The saving on the first charge is $\gamma(1+2\rho)p_t^2/2>0$. For a future period $i>t$, let $\phi=\sum_{\ell=t+1}^{i}\theta_\ell$. Removing the command at $t$ shifts the future field by $p_t R(\phi)e_1$. Subtracting the two free-continuation charges shows that strict improvement there is equivalent to

$$
        z_{i,1}\cos\phi + z_{i,2}\sin\phi > B_t-p_t/2.
 \tag{5}
$$

This formula uses the fixed continuation with zeros. It does not compare successive realized closed-loop charges.

### First phase

Use $\theta=1/(4m)$, $d=\cos\theta$, $s=\sin\theta$, and

$$
 T=m+1+\left\lceil 32m^2\log\big(\max(3,2/b)\big)\right\rceil .
$$

Take $\theta_t=\theta,\ B_t=1,\ z_{t,2}=1$ for $t\le T$. Set $p_1=1$ and then
$p_t=1-d+sV_{t-1}$. The recurrence gives

$$
 V_t=\cot(\theta/2)(1-d^{t-1}),\qquad
 p_t=2-(1+d)d^{t-2}\quad(t\ge2).
$$

Thus $0<p_t\le2$ and the first component of $z_t$ is positive. Since $d\le\exp(-\theta^2/2)$, the final $m$ commands of the phase have $p_t\ge a$. Put $D=V_T$. We have $4m<D\le8m$ by $1-d^{T-1}\ge2/3$ and the elementary sine and cosine bounds.

For $t<i\le T,\ i-t<m$ we have $p_i-p_t\le(i-t)\theta^2$ since each adjacent increase is at most $2(1-d)$, including the first change. Thus $z_{i,1}\ge1-p_i/2\ge1-p_t/2-\theta\phi/2$. In (5) the reduction from multiplying by $\cos\phi$ and from the last error is at most $\phi^2/2+\theta\phi/2\le\phi^2$. It is strictly offset by $\sin\phi$ since $0<\phi\le1/4$.

### Efficient increase and gradual decrease

For $j=t-T>0$ set
$$
 g=\sqrt{\frac{1+D^2}{(1-a)^2+D^2}},\qquad h=1-\frac1{4m},\qquad
 B_{T+j}=g^{\min(j,L)}h^{\max(0,j-L)},\quad p_t=aB_t,\quad z_t=(b B_t,0).
$$

Here $g>1$, $0<h<1$ and $L$ will be fixed below. At each step rotate $S_{t-1}$ to have first coordinate $(1-a)B_t$ and positive second coordinate. Then (4) holds. For the first $L$ such steps the rotated vector is $B_t(1-a,D)$, giving $V_t=D B_t$. The angle is at most $a/D$ by integrating the derivative of the polar angle along the horizontal segment at height $D$. During the subsequent decrease, $B_t=hB_{t-1}$, the target first coordinate is between $-B_{t-1}$ and $B_{t-1}$ and the height increases. Hence $V_{t-1}\ge D B_{t-1}$ and the rotation is at most $2/D$. In particular all angles are nonnegative and at most $1/(2m)$.

When $t>T$ the right side of (5) is $b B_t/2$. The left side is at least $bB_t h^m\cos(1/2)$, which is strictly larger because $h^m\ge3/4$. If $t\le T<i$ and $i-t<m$, the right side is at most $1-a/2=b/2$ and the same argument works with $B_t=1$. This proves every separate strict comparison, including those across the two changes of phase.

### Ratio

Put $N=H-T$ and $A=\sum_{j=1}^N B_{T+j}^2$, $U=\sum_{t=1}^T\|z_t\|^2$. For $t>T$,
$$
 \|S_t\|^2-\|S_{t-1}\|^2=ab B_t^2,\qquad
 \|x_t\|^2+2e_t=\|S_t\|^2+[(b-1)^2-1+2\rho a^2]B_t^2
 \ge\|S_t\|^2-B_t^2.
$$
The weighted mean of $j$ with weights $B_{T+j}^2$ is at most $L+1/(1-h^2)$. Indeed, all indices through $L$ satisfy this, and the subsequent weights are a truncated geometric sequence. Summing the last display gives

$$
 \frac{J}{J_0}\ \ge\
 \frac{\left[ab\left(N+1-L-\frac{1}{1-h^2}\right)-1\right]A}
      {U+b^2 A}.
 \tag{6}
$$

For $m=o(\sqrt H)$ set $L=\lceil\log(H/m^2)/(2\log g)\rceil$. Since $D$ is of order $m$ and $ab>0$ is fixed, $\log g$ is of order $1/m^2$. Thus $T+L=O(m^2(1+\log(H/m^2)))=o(H)$ and the phases fit for all sufficiently large $H$. Also $U=O(m^2)$ and
$$
 A\ge\sum_{j=1}^{L}g^{2j}=\frac{1+D^2}{ab}(g^{2L}-1)
       \ge \frac{1+D^2}{ab}(H/m^2-1).
$$
Consequently (6) is at least $\beta H-O(m^2(1+\log(H/m^2)))$. All constants here may depend on the fixed $\gamma,\rho$. Crediting the displacement gained in the decreasing phase matters when $m$ is bounded. Its total untreated cost may be a nonvanishing fraction of the whole. Multiplying all states, exogenous inputs and commands by $1/(2g^L)$ enforces the unit cap without changing the ratio.

## Long comparisons can still reach the leading reflection bound

Now fix $\rho\ge0$ and use exact greedy actions, which also satisfy every weaker margin in (1). In one plane we approximate a reflection by a sequence of small turns. Moving a vector by a chain of projections with little loss of norm is a classical construction. For example, see [Kopecká & Paszkiewicz (2017), pp. 4–5 of the preprint](https://arxiv.org/pdf/1508.05029#page=4). The conditions here also require a positive effort price when specified and a comparison that remains favorable beyond the current decision.

### One small turn

For a nonzero incoming free vector $y$, choose a unit scalar input direction $v$. The true greedy successor under price $\rho$ is $x=y-\alpha vv^\top y$ with $\alpha=1/(1+2\rho)$. For large enough integer $k$ take $\Delta=\pi/k$ and let $\ell$ be the larger root of
$$
 \ell^2-(2-\alpha)\cos(\Delta)\ell+1-\alpha=0.
$$
At $\Delta=0$ the roots are $1$ and $1-\alpha$. Thus for fixed price and sufficiently large $k$ the larger root is real, positive and $\ell=1-O(k^{-2})$. Set $x=\ell R(\Delta)y$. The quadratic is exactly $\|y-x\|^2=\alpha\langle y,y-x\rangle$, so $v=(y-x)/\|y-x\|$ realizes the desired greedy update. Repeat $k$ times with zero free drift. This yields $-d_k y$, where $d_k=\ell^k=1-O(k^{-1})$. Within these steps the norm never falls below $d_k\|y\|$.

### Scheduling the turns

Use notional blocks of length $M=m+k-1$, cutting the final one short at $H$. Let $L'=\lceil H/M\rceil$. Take exactly the sign-alternating piecewise constant untreated path that attains $K(H,M)$ in the [scalar proof](WAVE10_WINDOW_BOUND.md), embedded on the first coordinate. That is, give block $i$ amplitude $v_i/\sqrt{\ell_i}$ for a positive maximizing right singular vector $v$ and actual block length $\ell_i$. Set $F_t(x)=x+z_t-z_{t-1}$, starting at zero.

In each block turn through the first $k$ decisions that fit, then take orthogonal input directions for zero action. Every nonzero pulse sees a constant untreated level for the remaining inspected periods. Its first charge improves strictly by greedy optimality. Every later inspected field charge improves by the same positive drop in squared norm before effort, since the free step there is the identity. The argument includes the shortened final block.

Let $Y_i$ be the free norm at entry to block $i$, and $A_i$ its untreated amplitude. Then $Y_1=A_1$ and $Y_i=A_i+A_{i-1}+d_kY_{i-1}$ at subsequent entries. This follows because the previous controlled vector points in the direction of the new untreated level after the half turn. In the ideal reflection path $d_k$ is one. Induction shows $Y_i\ge d_k^{i-1}Y_i^{\rm ideal}$. The state charge alone therefore gives

$$
                 J/J_0 \ge d_k^{2L'} K(H,M). \tag{7}
$$

For $k=\lceil\sqrt H\rceil$ and $m/\sqrt H\to\infty$, $L'/k\to0$ and $M/m\to1$. Consequently $d_k^{2L'}\to1$. Also $K(H,M)/K(H,m)\to1$. To see this, if $H/m\to\infty$, sandwich $K$ between the factors for the complete blocks and for one more complete block. These are $\cot^2(\pi/(4j))$ with $j=\lfloor H/m\rfloor,\lceil H/m\rceil$, using the nonnegative entries of the triangular matrix. If $H/m$ is bounded, $K$ is a continuous function of this ratio. At each integer, a last edge of zero appends a scalar identity to the preceding matrix. Extend the function by one when the comparison covers the whole horizon. These arguments apply on subsequences and prove the claim for general $m/\sqrt H\to\infty$. If $m$ is comparable to $\sqrt H$, the right side of (7) still has order $H$ because $L'/k$ stays bounded. This proves matching order in the transition region for any fixed price.

### Strict improvements even on the holding steps

Inequality (7) used zero actions at the end of a full block. Here is why the same lower bound on the supremum survives if **all** inspected charges must improve strictly. Fix a finite horizon. At a holding step let $e$ point along the next change of the untreated level, or along the nominal post-turn vector if there is no such change. In the limiting construction $y$ points along $e$. For a small fixed $\varepsilon>0$, choose a unit input with $v^\top y=\varepsilon\|y\|$, taking the sign of the perpendicular component so $v^\top e>0$. This is possible whenever $y^\top e>0$. The resulting command is nonzero and changes the vector by at most $\alpha\varepsilon\|y\|$. The limit of every entry state as $\varepsilon\downarrow0$ is the earlier one, by induction over the finite path. In particular the required positive dot products hold for sufficiently small $\varepsilon$. Every continuation inspects at most one jump. After the jump the difference in field charges gains the positive inner product of $y-x$ with that jump. Before the jump it is the strictly positive greedy difference in field charges. During each turn use the original angle rule on the new incoming vector. The ratio tends to that of (7)'s construction. Directions can be computed sequentially in advance and fixed as part of the system. A common rescaling enforces the command cap.

## One actuator and positive viscosity

A change of orthonormal coordinates at each time makes the scalar input direction constant. Choose rotations $U_t$ taking each scheduled $v_t$ to the first coordinate. With $X_t=U_t x_t$ the free linear part becomes $U_t R_t U_{t-1}^\top$, still a rotation. The common translation is multiplied by $U_t$. This coordinate change also applies to all the hypothetical continuations. All charges and action comparisons are identical.

Finally multiply every field and command at decision $t$ by $q^t$ for $q=\exp(-1/H^2)$. The new free linear part is $q$ times the rotation and the known translation has factor $q^t$. Greedy optimality and (1) persist. Pointwise signs persist because each individual saving scales by the positive $q^{2t}$. The cost ratio changes by a factor between $e^{-2/H}$ and $e^{2/H}$. The [held shear implementation](WAVE10_DRIVEN_BOUND.md) realizes these rotations and translations on the sine and cosine coefficients of one viscous spatial mode with a scheduled background transport. With known time-dependent coefficients a single suitable incoming projection and the known first component of the translation suffice for each greedy decision. This construction allows the transport and the drive to vary. The [steady example](WAVE10_ROLLOUT.md) has the stronger restrictions of a fixed drive and a fixed transition.

## Finite checks at 500 decisions

![Changing drive and exact thresholds](../results/wave10_figures/joint_bound.png)

The dashed upper curve is the smaller of 500 and the pulse-window factor without the immediate margin. It is not asserted tight over all lengths in panel A. Each teal point is a separate prescribed system. The curves in panel B, by contrast, give the exact supremum for each of the two tests over that range. Every numerical example here has $\gamma=1,\rho=1/100$ and $q^2=62499/62500$. Thus the input price and damping agree with the [constant drive comparison](WAVE10_PREVIEW.md), while the scheduled rotations and forcing differ.

| $m$ | Changing drive, strict at every check | One pulse, separate charges | One pulse, all partial sums |
| ---: | ---: | ---: | ---: |
| 2 | 452.82215 | 385.59434 | 478.70068 |
| 8 | 231.43734 | 177.24347 | 213.43904 |
| 28 | 43.98385 | 62.19941 | 66.47200 |
| 100 | 2.87531 | 17.35245 | 17.70112 |
| 443 | Below 1 | 2.00582 | 2.01505 |
| 444 | Below 1 | 1.99247 | 2.00162 |
| 445 | Below 1 | 1.97913 | 1.98819 |
| 499 | Below 1 | 1.08896 | 1.09332 |

The last two columns are lower bounds from the single-pulse paths. The separate-charge column is sharp at least for $419\le m\le499$, and the cumulative column at least for $265\le m\le499$. At $m=500$ both classes have supremum one. The small-angle path for $m=2$ is already over 94% of the [single-step upper limit](WAVE10_DRIVEN_BOUND.md) of 478.72938, even under the separate-charge demand.

### Exact finite prescription

For the first column we use a shorter initial phase than in the asymptotic proof. Put $n=m-1\ge1$, $\tan(\theta/2)=2/(5n)$ so that $d=\cos\theta=(25n^2-4)/(25n^2+4)$. Set $T$ to the smaller of 500 and $m$ plus the least $j\ge0$ with $d^j\le1/2$. Use $z_{t,2}=1/2$ in the first phase. If the increasing phase fits, take the least $L$ with $n^2g^{2L}\ge500$, truncated at $500-T$. In the final phase use $h=1-1/(4n)$ and stop decreasing at $B_t=g^L/1000$, keeping that value to the end. The cap and fixed contraction are implemented by multiplying fields and inputs by $q^t/(2g^L)$.

The separate comparisons remain strict for this variant. Within the first phase, $z_{i,1}\ge1$ and $\phi<4/5$ so that $\cos\phi+\sin\phi/2>1$ for $\phi>0$. If a later phase occurs, $D\ge5n/4$ and the last $n$ initial commands have $p_t\ge a$. Since $a=50/51<1$, each later turn is between zero and $1/D$ radians. Indeed the target first coordinate is positive and no larger than the old one. The old vector has ratio of height to width at least $D$. Thus any inspected future rotation is at most $4/5$ radians, and the decrease of the width over that time is bounded by $h^n\ge3/4$. The required product is at least $(3/4)(1-(4/5)^2/2)=0.51>1/2$. The lower floor on width preserves this inequality. Equation (5) proves the sign for every inspected period. The ratio in this family exceeds one for $2\le m\le151$ and falls below it for $152\le m\le500$. This change is specific to that family.

### Reproducible arithmetic

The [integer reader](../paper/wave10/review/joint.py) uses a grid of $10^{-36}$ with directed rounding. The squared widths, squared height and charges are obtained from (4) and the increment $ab B_t^2$. No inverse trigonometric functions are needed. Every published interval endpoint in [the table](../results/wave10_archive/theory/joint_bound.csv) is an integer divided by $10^8$. The minimum first-period saving column uses the $10^{36}$ denominator. The two columns marked certified record whether the sufficient conditions prove exactness of the corresponding single-pulse factors. The $m=H-1$ intervals also have exact rational polynomial sign checks.

The [independent calculation](../scripts/check_wave10_joint.py) uses a complex Fourier amplitude, explicit forcing, incoming-state greedy projections and direct propagation of both hypothetical trajectories. Across 499 schedules it checks 41,791,250 individual charges, including the initial ones. It separately obtains the one-pulse ratios from a two-dimensional eigenproblem and checks [15 sequences of small turns](../results/wave10_archive/theory/joint_turns.csv). See [the audit summary](../results/wave10_archive/theory/joint_bound.json). These checks exercise finite examples. The infinite families and sharpness assertions require the arguments above.

```bash
python -I -S paper/wave10/review/joint.py
python scripts/check_wave10_joint.py
python -m pytest -q tests/test_wave10_joint_bound.py
```
