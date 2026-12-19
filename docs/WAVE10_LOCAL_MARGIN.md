# From a local margin to the worst cumulative cost

How much protection does a one-step acceptance rule buy? This note generalizes the [linear contraction result](WAVE10_TRANSPORT_BOUND.md) in two directions. First, we vary the margin between mere local improvement and exact optimality along the selected ray. Second, we allow nonlinear free dynamics. In the latter case bounding the size of the state and bounding the separation of two trajectories are distinct assumptions.

## Setup and main conclusions

Let $y_t=F_t(x_{t-1})$ be the free successor at the controlled state, $x_t$ the successor after acting and $z_t=F_t(z_{t-1})$ the untreated state with $z_0=x_0$. The cost is $\ell_t=\|x_t\|^2/2+e_t$ with any nonnegative effort $e_t$. Set

$$
 a_t^2=2\ell_t,\qquad P_t=\|x_t-y_t\|^2+2e_t,\qquad
 s_t=(\|y_t\|^2-a_t^2)/2 .
$$

For $0\le\gamma\le1$ require $s_t\ge\gamma P_t/2$. This is a condition on actual outcomes. At zero margin it asks for no increase in stage cost. At $\gamma=1$ it says $a_t^2\le\langle x_t,y_t\rangle$. With $x_t=y_t+B_t u_t$ and quadratic effort, the latter condition is necessary and sufficient for $\alpha=1$ to minimize the stage charge along $\alpha u_t$ for $0\le\alpha\le1$. It holds for an exact greedy action on a box containing zero. No such interpretation is assumed for an arbitrary nonlinear action map. All ratios compare cumulative charge with $J_0=\sum_{t=1}^H\|z_t\|^2/2$.

These are the least uniform factors in $J\le K J_0$ for each fixed $H$.

| Free map class | Local non-increase only | Exact ray condition |
| --- | ---: | ---: |
| Linear, $\|F_t\|\le1$ | $H$ | $(H+1)^2/(4H)$ |
| Nonlinear allowed, $F_t(0)=0$, 1-Lipschitz | $H$ | $H^2/(2H-1)$ |
| Only $\|F_t(x)\|\le\|x\|$ | $H$ | $H$ |

Time variation is allowed in the upper bounds. Time-invariant examples already give sharpness. With one input, a positive price approaching zero suffices. At $H=500$ the right column gives 125.5005, 250.25025 and 500. The [uniform 1.2984256 limit](WAVE10_RATIO.md) uses the much narrower self-adjoint fixed linear plant and fixed unconstrained exact feedback. Its sharpness is joint over plants and horizons. None of the ratios in this note bounds a general additively driven benchmark.

### A posteriori use

One can also require just $s_t\ge0$ and retain any deficit $\eta_t\ge0$ such that $s_t\ge\gamma P_t/2-\eta_t$. In the formulas below, $\eta_t=(\gamma P_t/2-s_t)_+$ is sufficient. The zero reference need not be used in the controller. It is needed for evaluation. The claims at zero reference cost are the inequalities before division. All constants are tight in the zero-deficit case. We do not claim optimal coefficients on the deficits.

## Linear maps with intermediate margins

Let $H\ge2$ and $0<\gamma\le1$. Define $\delta>0$ by $\delta(H-1+\delta)=H\gamma^2$. Then $\gamma^2\le\delta\le\gamma$. The sharp factor and a deficit bound are

$$
 C=\frac{(H+\delta)^2}{H(1+\gamma)^2},\qquad
 J\le C J_0+\frac{H+\delta}{1+\gamma}\eta_1+
 \sum_{t=2}^H (H-t+1)\eta_t .
$$

**Proof.** Write $b=(1-\gamma)/(1+\gamma)$ and $c=\gamma/(1+\gamma)$. Rearranging the margin gives

$$
 a_t^2\le b\|y_t\|^2+2c\langle x_t,y_t\rangle+\frac{2\eta_t}{1+\gamma}.
$$

Multiply by $\lambda_t\ge1$ and subtract $(\lambda_t-1)a_t^2$, using $a_t^2\ge\|x_t\|^2$ on the subtracted part. Use the same dissipation components $D_{t,k}$, shift identity and potential $W_t$ as in the [finite-horizon comparison](WAVE10_TRANSPORT_BOUND.md). For $h=H-t+1$ take

| Decision | $w_{t,k}$ | $\lambda_t$ |
| --- | --- | --- |
| $t=1$ | $Ck$ | $H+\delta$ |
| $t>1$ | $(h+\delta)k/(k+\delta)$ | $(1+\gamma)h$ |

The remaining inequality on component $k$ is positivity of

$$
 \begin{pmatrix}
 w_{t,k}-\lambda_t b&-\lambda_t c\\
 -\lambda_t c&\lambda_t-1-(h-1+\delta)(k-1)/(k-1+\delta)
 \end{pmatrix}.
$$

At the first step the first diagonal is $C(k-1+\delta)$ since $\lambda_1 b=C(1-\delta)$. The last diagonal is $(H-1+\delta)\delta/(k-1+\delta)$. The determinant vanishes by the defining identity of $\delta$.

Thereafter the diagonals are $h\gamma-\delta(h-k)/(k+\delta)$ and $h\gamma+\delta(h-k)/(k-1+\delta)$. The first is positive since $\delta\le\gamma$. The determinant is

$$
 \frac{\delta(h-k)\,[h\gamma-\delta(h-k)]}{(k+\delta)(k-1+\delta)}\ge0 .
$$

Summation over the $h$ components gives $a_t^2+W_{t+1}(y_{t+1})\le W_t(y_t)+2\lambda_t\eta_t/(1+\gamma)$. Telescoping proves the claim. For one period or zero margin the elementary estimate $a_t^2\le\|y_1\|^2$ suffices.

**Sharpness.** Use the normal shift construction in the [same note](WAVE10_TRANSPORT_BOUND.md) with fast direction $f$, slow packet $s$, input $(f-s)/\sqrt2$ and first free successor $f+\tau s$ where $\tau=\delta/(H\gamma)$. Apply $2/(1+\gamma)$ times the unconstrained greedy command at every step. For quadratic effort this gives equality in the margin condition. In the zero-price limit the first controlled coefficients are

$$
 x_s=\frac{1+\gamma\tau}{1+\gamma}=\frac{H+\delta}{H(1+\gamma)},\qquad
 x_f=\frac{\gamma+\tau}{1+\gamma}=H\tau x_s .
$$

With the fast rate tending to zero and unitary slow shift, later commands vanish by orthogonality. The ratio tends to $(x_f^2+H x_s^2)/(1+H\tau^2)=C$. The invertible approximation, normalization to any sufficiently small scale and point measurement on an advected viscous shear carry over. For $\gamma=0$ set $\tau=0$ and double the greedy command. The ratio tends to $H$.

## Nonlinear free evolution

Assume $\|F_t(v)\|\le\|v\|$ and $\|F_t(v)-F_t(w)\|\le L\|v-w\|$ with $L\ge1$. The second property need only hold between the two actual incoming states at each step. Define $M_i=L^{i-1}$. The sharp factor is

$$
 K=\frac{H}{1+\min_{d\ge0}\{\gamma d^2+\sum_{i=2}^H(1-M_i d)_+^2\}},\qquad
 J\le K\left(J_0+\sum_t\eta_t\right).
$$

At $L=1$ and $H\ge2$ the minimizer is $(H-1)/(H-1+\gamma)$ and $K=H(H-1+\gamma)/((1+\gamma)H-1)$. At $\gamma=1$ this becomes $H^2/(2H-1)$. At $L>1$ and $\gamma>0$ the minimizer is $\sum_{i=2}^j M_i/(\gamma+\sum_{i=2}^j M_i^2)$ where the positive parts are active through index $j$. A term exactly at its breakpoint can be included or omitted. The minimum at $\gamma=0$ is zero. For $H=1$ the factor is one.

### Proof

The sequence $a_t$ is nonincreasing because $a_t\le\|y_t\|\le\|x_{t-1}\|\le a_{t-1}$. Let $d_t=\|x_t-z_t\|$ and $D_0=0$. Update $D_t=\max(D_{t-1},d_t/M_t)$ until the first step with $M_t D_{t-1}\ge a_t$. At that step and thereafter keep $D_t=D_{t-1}$. Then

$$
 \|z_t\|^2+2\eta_t\ \ge\
 \gamma M_t^2(D_t^2-D_{t-1}^2)+(a_t-M_tD_{t-1})_+^2. \tag{1}
$$

Once the update stops both right-hand terms vanish. Otherwise $p=\|y_t-z_t\|\le B=M_tD_{t-1}<a_t$, including $p=0$ initially. If the maximum does not increase, use $\|z_t\|\ge\|y_t\|-p\ge a_t-B$.

For an increase, suppress the subscript and put $r=x-y$, $w=y-z$ and $\Delta=\|y\|^2-a^2-\gamma\|r\|^2\ge-2\eta$. Expansion gives

$$
 \|z\|^2-\gamma d_t^2
 =a^2+\Delta-2\langle y+\gamma r,w\rangle+(1-\gamma)p^2 .
$$

By convex combination, $\|y+\gamma r\|^2\le a^2+(1-\gamma)\Delta$. When $\Delta\ge0$, $\sqrt{a^2+(1-\gamma)\Delta}\le a+(1-\gamma)\Delta/(2a)$. Since $p<a$, the extra term after multiplication by $2p$ cannot exceed $\Delta$. When $\Delta<0$, use $\|y+\gamma r\|\le a$ and $-\Delta\le2\eta$. Thus

$$
 \|z\|^2+2\eta-\gamma d_t^2\ge a^2-2ap+(1-\gamma)p^2
 \ge (a-B)^2-\gamma B^2 .
$$

This proves (1). Sum it and use $D=D_H$, $M_t\ge1$ and $D_{t-1}\le D$ to obtain

$$
 2J_0+2\sum_t\eta_t\ge \gamma D^2+a_1^2+\sum_{t=2}^H(a_t-M_tD)_+^2 .
$$

Put $q=H^{-1}\sum a_t^2$. The functions $g_1(x)=x$ and $g_t(x)=(\sqrt{x}-M_t D)_+^2$ for $t\ge2$ are convex on $[0,\infty)$. When $q>0$, their derivatives at $q$ are nonincreasing in $t$, as are the $a_t^2$. Therefore $\sum g_t'(q)(a_t^2-q)\ge0$ by the rearrangement inequality. The supporting lines at $q$ give $\sum g_t(a_t^2)\ge\sum g_t(q)$. Divide by $q$ and put $d=D/\sqrt q$ to get the stated bound. When $q=0$ it is immediate.

### A three-coordinate model attaining the limit

Take $H\ge2$ and a minimizer $0<d\le1/L$, using $d=1/L$ when $\gamma=0$. Use unit input vector $v=(-\alpha,\sqrt{1-\alpha^2},0)$ with $\alpha=(1-\gamma)d/2$. Write $p=(p_1,p_2,p_3)$, $e=(1,0,0)$ and define

$$
 F(p)=\big(\max(0,\min(p_1,1+L(p_1-1),1-L\langle v,p-e\rangle)),\ p_3,\ 0\big).
$$

The first output lies in $[0,|p_1|]$. It is a minimum and maximum of functions of $(p_1,p_2)$ with Lipschitz constants at most $L$. The second output uses the separate input $p_3$ and has constant one. Hence $F$ is norm non-increasing and globally $L$-Lipschitz in Euclidean norm. It is continuous and piecewise linear up to constant offsets, implementable by a small ReLU network.

Set $x_0=(1-\alpha d/L,0,d\sqrt{1-\alpha^2})$. Then $y_1=F(x_0)=e+d v$, $F(y_1)=(1-Ld)e$ and $F(c e)=(1-L(1-c))_+ e$ for $0\le c\le1$. At zero price the command $-d$ leaves $x_1=e$ and gives exact equality in the margin condition. All later commands are zero. Thus

$$
 2J=H,\qquad 2J_0=1+\gamma d^2+\sum_{t=2}^H(1-L^{t-1}d)_+^2.
$$

A positive price $\rho$ and command $-p_3/(\sqrt{1-\alpha^2}(1+2\rho))$ based on a single incoming coordinate preserve the margin at the first step and produce zero thereafter. Let $\rho\downarrow0$. For $\gamma=1$ the control is exactly the greedy minimizer at every step for every $\rho$, including under a unit action cap on these paths. The third coordinate is sufficient. For smaller margins the later zero actions need not be optimal. Sharpness then concerns the margin test only.

Finally, if the only assumption on the free map is norm non-increase, then $a_t\le\|y_1\|$ gives $K=H$ even with no deficit. Taking $L\to\infty$ and $d=1/L$ in the last example gives $2J_0=1+\gamma/L^2$ and approaches that factor even under exact greedy control.

## Explicit fixed price and action cap

To avoid relying on an infinitesimal price for the difference between linear and nonlinear free maps, take $\rho=0.01$, $H=500$, $w=1+2\rho$, $d=(H-1)/(H-1+w^2)$ and

$$
 F(p)=(\max(0,\min(p_1,1+2\rho d-p_2)),p_3,0),\quad
 B=(0,1,0)^\top,\quad x_0=(1,0,wd)^\top .
$$

This globally 1-Lipschitz map fixes zero. With cost $\|x_t\|^2/2+\rho u_t^2$ and $|u_t|\le1$, act on the sole reading $p_3$ by clipping $-p_3/w$. The first optimal command is $-d$, all others are zero. The first controlled state is $(1,2\rho d,0)$ and all later ones are $(1,0,0)$. The first free state is $(1,wd,0)$ and the later ones $(1-d,0,0)$. Thus

$$
 \frac{J_g}{J_0}=\frac{H+2\rho w d^2}{1+w^2d^2+(H-1)(1-d)^2}
 =\frac{195352000682}{796314337}=245.320210\ldots .
$$

The absolute costs are 250.0102 and 1.0191. The local gain is strict on the first decision only. There is no turbulence, exogenous forcing, training, or integrator in this model. It is an example of what nonexpansiveness by itself fails to establish. By scaling the map by a constant below one and approaching one, strict contractions approach the same ratio by continuity for fixed $H$.

## Checks and context

The [single-file check](../paper/wave10/review/margins.py) uses rational coordinates for the nonlinear map and the substitution $r=\delta/\gamma$, $\gamma=r(H-1)/(H-r^2)$ for the linear proof. It checks 28,400 matrix inequalities, 128 nonlinear examples and both complete paths in the positive-price example. The [ledger](../results/wave10_archive/theory/margins.json) is separate from the [local margin experiment](WAVE10_MARGIN_PROTOCOL.md) on forced nonlinear flows. Only the local condition itself is used in those simulations. There is no assumption that the pair of states satisfies a global norm or separation bound.

Performance estimation for nonexpansive operators has a substantial literature. [Ryu, Taylor, Bergeling and Giselsson (2020)](https://doi.org/10.1137/19M1304854) study tight contraction factors for operator splitting. Here the two trajectories share an initial condition and the target is a ratio of cumulative costs under an intervention. No claim of a first worst-case analysis of nonexpansive operators is intended.

~~~bash
python -I -S paper/wave10/review/margins.py
python scripts/check_wave10_margins.py
python -m pytest -q tests/test_wave10_margins.py
~~~
