# Which matters more in the transition, the comparison or the free maps?

For a proposed action, compare acting once with taking zero, followed by zero on both branches. A **cumulative** check accepts if every inspected prefix saves or ties in total. A **separate** check requires this at every individual charge. Both include the same extra immediate margin and price floor. Allow the policy to act again at the next decision.

The [affine comparison](WAVE10_AFFINE_LIMIT.md) leaves one pair incomparable by inclusion. We obtain the following strict ordering at **every** fixed $0<l<\infty$ for $m/\sqrt{H}\to l$ under the [joint assumptions](WAVE10_JOINT_BOUND.md).

$$
 0<C_{\rm pt}^{\rm aff}<C_{\rm pt}
    < C_{\rm sum}^{\rm aff}< C_{\rm sum}.
$$

Each constant describes the supremum of the cost ratio divided by $H$ in its class in the limit. Checking every charge instead of the cumulative sums reduces this coefficient even if we also allow the free maps to become nonlinear. The maps remain nonexpansive. The comparison gives no ordering of policies on a particular system, no finite-horizon estimate and no bound for a turbulent simulator with an expanding free step. The construction may depend on $H$ and use increasing dimension.

Only the middle inequality is new relative to the [two affine separations](WAVE10_AFFINE_LIMIT.md). The proof compares local objectives throughout their common range. The accompanying [integer and rational checks](../paper/wave10/review/ordering.py) require Python alone. They cover the full continuum of parameters and times. An [independent test](../tests/test_wave10_ordering.py) integrates the original translated signals, evaluates the rotations on a finer grid and checks rejection of damaged certificates. Only the exact inequalities are used in the proof.

## 1. Common normalization

Use the [unit curve formulation](WAVE10_SEPARATE_LIMIT.md) for the general separate rule and the [stationary inner products](WAVE10_AFFINE_LIMIT.md) for the affine cumulative rule. Divide $Z,g$ by $\alpha=\gamma+2\rho(1+\gamma)>0$ and write $\eta=\alpha A\in(0,1)$. Drop the primes and set $K=g/2$. The scaled local objective $A G(A)$ is the supremum of
$$
 V=2\eta K-\eta^2\|Z\|^2.
$$
In either class $q(t)$ is a unit curve, $v\perp q(0)$, $u=\|v\|$ bounds speed and
$$
 \langle Z,v\rangle\ge K+u^2/2.
$$
The general separate class requires nonincreasing chord lengths under positive translation, $-k'(t)\le-\langle v,q(t)\rangle$ almost everywhere for $k(t)=\langle q(0),q(t)\rangle$, and
$$
 \langle Z,q(s)-q(t)\rangle\ge K(t-s)\quad(0\le s<t\le1).
$$
For the affine cumulative examples use a differentiable orbit of isometries and $v=-q'(0)$. This gives equality for the translated chords and the derivative relation. Only $s=0$ is required in the last display. In this proof $t$ measures the fraction of the window erased.

A strict inequality between the two suprema for all $\eta\in(0,1)$ implies the same order for the limiting coefficients. In equation (1) of the [curve formulation](WAVE10_SEPARATE_LIMIT.md), increasing $A G(A)$ decreases the time at any fixed positive trial coefficient. The time is strictly increasing in that coefficient.

## 2. Compare the first and last chords

We prove a stronger separate upper bound near zero. For $0<\eta\le1/6$,
$$
 V\le U_0(\eta)=(2-1.2535\eta)^2-\eta^2/4. \tag{1}
$$

Write $E=\langle Z,q(0)\rangle$, $B=-\langle Z,q(1)\rangle$ and $d=E+B-K\ge0$. If either projection is nonpositive, $\|Z\|\ge K$ gives $V\le1$. For $K\le10$ the bound $\|Z\|\ge K/2$ gives $V\le95/36$. Both suffice. Otherwise define
$$
 p^2=(\|Z\|^2-E^2)/K-2,\quad y=(\|Z\|^2-B^2)/K,\quad
 w=\sqrt{2+p^2}+p,\quad a=w^{-2},\quad b=\max(1/2,B/K).
$$
Take the nonnegative square root for $p$. Completing the square in the immediate condition gives $\|v-(Z-Eq(0))\|^2\le Kp^2$, so $p$ exists and $u\le w\sqrt K$.

Let $D(t)=1-k(t)$. The last chord of length $t$ has squared norm at most $2D(t)$. Projecting the last comparison along $q(1)$ and onto its orthogonal complement gives the left inequality below. For the right, the first projection is at most $Kt+d$ because the interval from $t$ to one must pass. Therefore
$$
 Kt\le bK D(t)+\sqrt{2KyD(t)},\qquad
 D'(t)\le \langle v,q(0)-q(t)\rangle
 \le Kt+d-E D(t)+p\sqrt{2KD(t)}.
$$
Use $2D(t)\le K w^2t^2$. Letting $t$ tend to zero gives $y\ge a$, and integration gives $D(t)\le Kw^2t^2/4+dt$ since $1+pw=w^2/2$.

Set $\lambda=5/6$. If $\lambda\sqrt{y/a}<1$, use
$$
 t=\frac{2(1-\lambda\sqrt{y/a})}{b K\lambda^2w^2}\in(0,1].
$$
The last comparison forces $D(t)\ge K\lambda^2w^2t^2/2$. Thus in all cases
$$
 d\ge\frac7{25b}(1-\lambda\sqrt{y/a})_+.
$$
If $a\ge7/30$, adding $y$ to the right side gives a nondecreasing function on $[a,\infty)$ by differentiation. Also $p^2+a=1/(4a)-1+2a\ge\sqrt2-1$. For $a<7/30$ this last expression already exceeds $\sqrt2-1+7/75$. Consequently
$$
 D_* = 2+p^2+y+d \ \ge\ 1+\sqrt2+\frac7{150b}.
$$

The projection identities give exactly
$$
 \|Z\|^2 = K^2/4+KD_*/2+d^2/4+
 \frac{(2+p^2-y)^2}{4(1+d/K)^2}.
$$
This is at least $K^2/4+1.2535K+1/4$. Indeed for $D_*\ge2.56$ use $K\ge10$. Otherwise $b\le1/2+1.28/K$ by $B-E=(2+p^2-y)/(1+d/K)$, whence $1/b\ge2-5.12/K$. Using $\sqrt2>1.4142$, the middle term $KD_*/2$ is at least $1.2535K-0.12$. The final term exceeds $1.44^2/(4\cdot 1.056^2)>0.46$. Maximizing the resulting upper quadratic in $K$ proves (1).

For larger parameters we use the earlier [three-comparison bound](WAVE10_SEPARATE_LIMIT.md) at any $z>1$ (set $r=1/z$ there),
$$
 V\le U_z(\eta)=\frac{(z^2-\eta(z+1)/2)^2}{z^2-1}. \tag{2}
$$

## 3. Affine examples for arbitrarily small parameters

A fixed finite list of rotations would leave an uncovered interval at zero. Use translated piecewise linear signals whose travel time grows as $\eta$ decreases. The five integer rows in `TAPS` of the [reader](../paper/wave10/review/ordering.py) specify the entire family.

Take $0<r\le1/10$, $T=1/r$, $z_0=1-0.73r$, $\eta=r(1-0.45r)z_0$. These values cover $(0,1/12]$ by continuity. Index the five rows $a_{ji}$ by the shifts $j=0.2,0.3,\ldots,0.6$ and cells $i=0,\ldots,45$. Put $N=\sum_j(\sum_i a_{ji})^2/4$. The function $f_j$ has height $10 a_{ji}/\sqrt N$ on cell $[i/10,(i+1)/10)$ and vanishes elsewhere. On $[0,T+j]$ define
$$
 h_j(x)=-\tfrac12\int_{\mathbb R} f_j+\int_0^x f_j,\qquad
 h_j(x+T+j)=-h_j(x).
$$
The endpoint values agree with the extension rule. In the direct sum of the five real $L^2[0,T+j]$ spaces set $b_t=(h_j(\cdot-t))_j$, $W=\|b_0\|^2$, $q(s)=b_{Ts}/\sqrt W$ and $v=-q'(0)$. Translation is isometric on these spaces with this extension. The derivatives exist in $L^2$ because the extended signals are continuous and piecewise linear. Write $b'_t$ for the derivative in travel time.

### Distances by integration

For each component use the zero-extended $f_j$ to form
$$
 R_j(t)=\int f_j(x) f_j(x+t)\,dx,\quad
 d_j(t)=\int_0^t(t-s)R_j(s)\,ds,\quad
 m_j=(\int f_j)^2.
$$
The correlation is piecewise linear, with values $10\sum_i a_{ji}a_{j,i+k}/N$ at $t=k/10$ (out-of-range entries are zero). Until $T+j-4.6$ there is no overlap from wrapping the derivative. Thus $d_j(t)$ is half the squared distance translated by $t$ on this range, by integrating the inner products of derivatives. Beyond $4.6$ the primitive has slope $m_j/2$. For the actual half squared distance, reflection from the other end replaces the distance at offset $s$ by $2\|h_j\|^2-d_j(s)$ for $s\le T+j-4.6$. Apply these identities at $(T+j)/2$ to obtain $W=T+L$, with
$$
 L=\sum_j((j/2-5)m_j/2+d_j(5)).
$$
The same formulas are valid when the straight portions have zero slope.

### Pulse and prefix checks

Set $c=0.75$, $e=-0.06$ and
$$
 X=b_0-b_T-c b'_0-e b'_T,\quad
 M(t)=\langle X,b_0-b_t\rangle,\quad
 Z=\frac{z_0 X}{\eta\sqrt W},\quad K=\frac{z_0 M(T)}{\eta W}.
$$
Here $e$ denotes a coefficient of a derivative, independent of the price in the original control problem. Use the sums
$$
 U=\sum_j R_j(0),\quad I=\sum_j R_j(j),\quad D=\sum_j d_j(j),\quad P=\sum_j d'_j(j).
$$
Differentiating the inner products gives $\langle b'_0,b'_T\rangle=-I$ and
$$
 \begin{aligned}
 M(T)&=4T+Q,\qquad Q=4L-2D+(c+e)P,\\
 2M(T)-\|X\|^2&=4W-C,\qquad C=2D+(c^2+e^2)U-2ceI.
 \end{aligned}
$$
The immediate condition reduces to
$$
 P+(c-1/2)U-eI-4+r(0.225 U-Q)\ge0.
$$
The reader verifies both coefficients, as well as $Q,L,C>0$.

For $0\le t\le4.6$ the profiles $M(t)$ and $M(T)-M(T-t)$ are sums of
$$
 \begin{aligned}
 &d_j(t)+d_j(j+t)-d_j(j)+c d'_j(t)+e(d'_j(j)-d'_j(j+t)),\\
 &d_j(t)+d_j(j+t)-d_j(j)+c(d'_j(j)-d'_j(j+t))+e d'_j(t),
 \end{aligned}
$$
respectively. The first sum is at least $(4+Q/10)t$, the second at most $4t$. These are the 92 rational cubic checks in `small`. The remaining interval has linear $M(t)$, since both distances are on their linear portions. Hence $M(t)\ge t M(T)/T$ throughout $[0,T]$ as required. The scaled objective exceeds (1) because
$$
 z_0^2(4+(4L-C)r)+2z_0(1-z_0)(4+Qr)-(1+Lr)U_0(\eta)>0
$$
for $0<r\le1/10$. This is one degree-seven polynomial with value zero at the left endpoint.

For all polynomial checks the reader converts exact samples to Bernstein coefficients using forward differences at equally spaced points. The degree bounds follow from the displayed formulas. The basis functions are nonnegative and sum to one. Nonnegative coefficients with positive last coefficient suffice away from the left endpoint. The reader also checks the first coefficient where strict positivity at the left is required, subdividing rationally if needed.

## 4. Rotations for the remaining parameters

For $1/12\le\eta\le0.93$ the 17 rows in `HARMONICS` give consecutive subintervals. The ends are specified in units of $1/3000000$. Each row supplies $K$ and a choice of bound (1) or (2) through $z$, both in units of $10^{-7}$, using zero for (1). Each rotation supplies frequency $\omega_i$ and coordinates $x_i,y_i$ in units of $10^{-8}$ and a positive integer mass. Normalize the masses to probabilities $p_i$. Set
$$
 q(t)=\bigoplus_i\sqrt{p_i}(\cos(\omega_i t),-\sin(\omega_i t)),\quad
 Z=\bigoplus_i\sqrt{p_i}(x_i,y_i),\quad v=-q'(0).
$$
Check the immediate inequality $\sum p_i\omega_i(2y_i-\omega_i)\ge2K$. The difference between the achieved objective and the chosen upper bound is concave in $\eta$. At both ends of every interval it exceeds $10^{-6}$ by rational substitution. It remains to justify the comparisons at **every** $t$.

Set $S(t)=\langle Z,q(0)-q(t)\rangle-Kt$, $B_2=\sum p_i(|x_i|+|y_i|)\omega_i^2$. On $n=4096$ equal subintervals, the linear interpolation error is at most $B_2/(8n^2)$ since $|S''|\le B_2$. On the first subinterval the error is at most $B_2 t/(2n)$ and $S(0)=0$. The reader checks the nonzero nodes against the first error bound and the first nonzero node against $B_2/(2n^2)$.

For each rotation approximate its first increment by the degree-ten Taylor polynomial and truncate each coordinate in units of $10^{-18}$. The angle is below $1/50$, so the coordinate errors are below $2\cdot10^{-18}$. Iterate complex multiplication with both outputs rounded down to the same scale. The norm error after $j$ steps is at most $8j\cdot10^{-18}$ by induction, since the exact factor has norm one, the approximate factor error is below $3\cdot10^{-18}$, and the arithmetic adds at most $2\cdot10^{-18}$ per step. Each coordinate error is thus below $10^{-12}$. Subtract $10^{-12}\sum p_i(|x_i|+|y_i|)$ before the node tests.

Finally, for $0.93\le\eta<1$ take a single frequency $\theta=15/8$, $Z=v=(0,\theta)$, $K=\theta^2/2$. Concavity of sine and the seventh-degree Taylor lower bound at $\theta$ give $\sin(\theta t)\ge t\sin\theta>t\theta/2$ for $t>0$. The objective is $\theta^2\eta(1-\eta)$. Choose $1<z\le21/20$ solving $\eta=2z(2-z^2)/(z+1)$ as in the [three-comparison bound](WAVE10_SEPARATE_LIMIT.md). Strict improvement over (2) follows by canceling positive factors and checking
$$
 2\theta^2(2-z^2)(2z^2+2z-1)-z(z+1)(z+2)^2>0
$$
on $[1,21/20]$. This is the last polynomial check. The pointwise strict gap and the monotonicity argument in section 1 prove the ordering.

## Reproduction and scope

~~~bash
python -I -S paper/wave10/review/ordering.py
python -m pytest -q tests/test_wave10_ordering.py
~~~

The pulse coefficients were found by numerical linear optimization of correlation samples and spectral factorization. The rotations were selected numerically using second-order cone problems and a search over frequencies. The scripts check the resulting explicit witnesses independently of those optimizers. None of these searches used simulation trajectories. The strict ordering determines neither the exact numerical values of the middle coefficients nor a lower bound on their difference uniform in $l$.
