# What is an observation worth one decision earlier?

Two probes of a noiseless viscous shear give **the same first estimation error**. Each cuts it in half. Giving the controller probe A at the first decision costs **3.835% more** at 500 periods than waiting. Probe B saves **14.486%**. From decision two onward every controller gets both probes. Adding A to B gives perfect state information throughout and costs **4.485% more** than B alone at the first decision.

![Expected costs with two point readings](../results/wave10_figures/probe_choice.png)

The dynamics, prior, likelihood and action price are correct. The controller minimizes the conditional expected cost **of the current period** at each decision. Access to a richer exogenous experiment cannot raise the optimal *total* expected cost when a policy can ignore the extra signal. Here that policy need not minimize the current charge. The loss arises from committing to the latter decision rule. No learned model, action clipping, repeated fitting, bias in a state estimate or numerical instability is needed.

## Model and comparison

In finite real dimension let $x_t=A x_{t-1}+B u_t$, with $\|A\|\le 1$, fixed $B$, an arbitrary square-integrable random $x_0$, no additive drive or process noise, and
$$
 J=\sum_{t=1}^H\left(\tfrac12\|x_t\|^2+u_t^\top R u_t\right),\qquad R\succ0.
$$
For each history $\mathcal F_t$ available before acting, containing past commands, take the unique unconstrained conditional one-step minimizer
$$
 u_t=-(B^\top B+2R)^{-1}B^\top\mathbb E[A x_{t-1}\mid\mathcal F_t].
$$
Use the same prior and the same rule in both regimes. Denote the earlier and delayed histories by $\mathcal E_t,\mathcal D_t$. On a common probability space it suffices that
$$
 \mathcal D_t\subseteq\mathcal E_t\subseteq\mathcal D_{t+1}.
$$
At the last period one may artificially reveal the entire state source at $H+1$. This order concerns information about the common source, including any random signals. A count of probes, the age of the latest packet or the order of the reconstruction errors alone does not imply it.

There is a weaker sufficient condition. Write $Y=A x_0$, $\widehat Y_t=\mathbb E[Y\mid\mathcal F_t]$ and $M_t=\mathbb E[\widehat Y_t\widehat Y_t^\top]$ for each history separately. Set $M_0=0$, $M_{H+1}=\mathbb E[YY^\top]$. It suffices for the next theorem that
$$
 M^d_t\preceq M^e_t\preceq M^d_{t+1}\qquad(1\le t\le H).
 \tag{1}
$$
These are second moments, including the mean. The matrices are evaluated at the same uncontrolled first successor even if subsequent controlled states differ. Conditional orthogonality gives (1) for the nested histories above.

## Sharp factors

The least universal $K_H$ in $\mathbb E J_e\le K_H\,\mathbb E J_d$ is given below. It compares **expectations**, including the cost of effort. With a positive denominator this is a ratio of expectations. Individual paths can violate that bound.

Put $N_H(z)=\sum_{j=0}^{H-2} z^{2j}$, with $N_1=0$. Define
$$
 F_H(w)=1+\max_{0\le z\le 1}\frac{z^2 w(z) N_H(z)^2}{1+(z^2+w(z))N_H(z)}.
 \tag{2}
$$

| Fixed plant class | $K_H$ | $H=2$ | $H=500$ | Limit |
| --- | --- | ---: | ---: | ---: |
| Positive semidefinite self-adjoint | $F_H(z\mapsto z(1-z))$ | 1.060762 | 1.488476 | 1.5 |
| Self-adjoint, either sign | $F_H(z\mapsto 1-z^2)$ | 1.125 | 1.974277 | 2 |
| Any linear contraction | $(H+1)^2/(4H)$ | 1.125 | 125.5005 | Infinite |

Numbers are rounded. Each factor is one at $H=1$. A single bit received at decision one versus decision two, a fixed normal strict contraction and one actuator suffice to approach the corresponding supremum for each $H$. The plant may vary with $H$ or with the desired precision. The limiting price need not be bounded away from zero at fixed actuator norm.

![Information reliability, scoring horizon and sharp factors](../results/wave10_figures/earlier.png)

## An exact test for a fixed sensor change

Let
$$
 P=I-B(B^\top B+2R)^{-1}B^\top,\quad
 G_0=0,\qquad G_n=P+P A^\top G_{n-1} A P.
$$
Given a deterministic, fully known free successor $y$, the post-action state is $P y$ and twice the minimized charge is $y^\top P y$. Thus $G_n$ represents twice the total greedy cost with $n$ charges left, starting from that free successor. Delaying the first command one period gives the matrix $I+A^\top G_{n-1}A$. Define
$$
 D_t=(A^{t-1})^\top (I+A^\top G_{H-t}A-G_{H-t+1}) A^{t-1}.
$$
For any two histories, even when (1) fails,
$$
 2(\mathbb E J_d-\mathbb E J_e)=
 \sum_{t=1}^H\operatorname{tr}\!\left(D_t (M^e_t-M^d_t)\right).
 \tag{3}
$$
This formula separates how much was learned in a direction from the **signed** value of acting on it earlier. In particular there is no general positive weight on reconstruction error that recovers the sign.

### Proof by conditional increments

Set $\widehat Y_0=0$, $\widehat Y_{H+1}=Y$ and $\delta_t=\widehat Y_t-\widehat Y_{t-1}$. For $s<t$, $\mathbb E[\delta_t\delta_s^\top]=0$ by conditioning, also for the residual. Their second moments are $M_t-M_{t-1}$. Prior to action $t$ the conditional free successor is
$$
 A^{t-1}\widehat Y_t+\sum_{j<t} A^{t-j}B u_j .
$$
By linearity, each increment propagates untreated until it is revealed, then contributes exactly its full-state greedy response. Orthogonality kills all cross terms in expectation, including those in the effort. With $Q_s=(A^{s-1})^\top A^{s-1}$ define
$$
 T_t=\sum_{s<t}Q_s+(A^{t-1})^\top G_{H-t+1} A^{t-1},\quad
 T_{H+1}=\sum_{s=1}^H Q_s .
$$
Then $2\mathbb E J=\sum_t \operatorname{tr}(T_t(M_t-M_{t-1}))$. Summation by parts and $T_{t+1}-T_t=D_t$ give (3).

A useful consequence is that the full-state upper bounds against **zero** also hold in expectation for any such conditional greedy policy. Apply the deterministic bounds to each revealed suffix and keep the common earlier untreated costs. This yields the [self-adjoint uniform constant](WAVE10_RATIO.md) and the [general finite-horizon constant](WAVE10_TRANSPORT_BOUND.md). Full revelation retains sharpness. The comparator in (2) can already act from the next period, so the self-adjoint constant there is different.

### What can an ideal probe accomplish?

If the delayed rule sees nothing initially and both rules learn $x_0$ at decision two, take a centered prior with covariance $\Sigma$. Write $L=\Sigma^{1/2} A^\top D_1 A\Sigma^{1/2}$. When the whitened source on its support is spherically symmetric, the largest possible expected saving over *all* first signals is $\tfrac12\sum_{\lambda_i(L)>0}\lambda_i(L)$, and the smallest is the analogous sum over negative eigenvalues. Indeed the second moment of the whitened posterior mean lies between zero and identity. Observing its source coordinates in the positive or negative eigenspace attains the respective bound because the unobserved conditional mean is zero by reflection. Zero eigenvalues are immaterial. With a centered isotropic prior a noiseless rank-$r$ linear observation always cuts the expected squared error by the same amount at fixed $r$, while the trace in (3) selects the relevant directions. This last claim uses spherical symmetry as well as isotropy.

### When can earlier information never hurt?

For a fixed positive definite self-adjoint contraction $A$, a scalar actuator $b$ and $H\ge2$, earlier information is universally weakly beneficial for conditional greedy control **if and only if** $b$ lies in one eigenspace of $A$ (or is zero). The quantifier covers all priors and all one-period improvements. Sufficiency holds even for arbitrary nested improvements. When $A$ and $P$ commute, $G_n$ shares their eigenbasis. In it, $I-P+W-PWP$ is positive semidefinite for $W=A G_{n-1} A$ because every diagonal entry is $(1-p)+(1-p^2)W_{jj}\ge0$. Apply (3).

For necessity it suffices to compare the last two decisions. Then $W=APA$. The form $I-P+W-PWP$ vanishes on $b^\perp$. Positive semidefiniteness forces its cross terms with $b$ to vanish, so $W b$ must be parallel to $b$. But $W b=A^2 b-c A b$, where $c=b^\top A b/(\|b\|^2+2R)$ is strictly less than the largest supported eigenvalue. At that eigenvalue $a$ and any smaller supported positive $d$, the values of $z^2-cz$ differ by $(a-d)(a+d-c)>0$. A negative direction therefore exists. Invertibility lets us place the corresponding equiprobable signed state at the penultimate free successor by revealing the sign at $H-1$ versus $H$.

More generally, for multiple inputs the same necessity argument requires the range of $B$ to be invariant under $A$. Indeed $I-P$ has kernel $\ker B^\top$, so the cross block of $W$ between that kernel and its complement must vanish. Since $P$ also preserves the decomposition and is positive definite, the unique positive solution
$A=P^{-1/2}(P^{1/2} W P^{1/2})^{1/2}P^{-1/2}$
does too. Commutation suffices. These two conditions need not be equivalent for multiple inputs.

## Proof of the sharp factors

Under (1), resolve the second-moment increments into the common positive pieces $M^d_t-M^e_{t-1}$ at decision $t$ (including the common terminal residual), and $M^e_t-M^d_t$ at decision $t$ versus $t+1$. This is an identity of matrices inserted into traces. There is no need to couple individual innovations or to diagonalize all second moments together. By linearity it suffices to bound each displaced rank-one component. The untreated prefix is common and nonnegative. Thus we need only compare two deterministic suffixes from the same free successor $y$ with $n\le H$ periods left. The first applies greedy feedback immediately. The second waits one period and then does the same.

Pass to $\widetilde A=A\oplus 0$ and the orthogonal projection
$$
 \Pi=\begin{pmatrix}P&\sqrt{P-P^2}\\ \sqrt{P-P^2}&I-P\end{pmatrix}.
$$
Its first coordinate at $(y,0)$ is $P y$ and the squared norm after projection is $y^\top P y$. This accounts exactly for the effort. The next application of $\widetilde A$ clears the extra coordinate. Write
$$
 u=\Pi(y,0),\quad v=(I-\Pi)(y,0),\quad
 L=\Pi\widetilde A|_{\mathrm{ran}\Pi},\quad C=\Pi\widetilde A|_{\ker\Pi},
$$
$$
 S=\sum_{j=0}^{n-2}(L^*)^j L^j,\qquad X=S^{1/2}L,\quad Z=S^{1/2}C.
$$
Take $n\ge2$, since a single charge is immediate. Twice the two costs are
$$
 \|u\|^2+\|Xu\|^2,\qquad
 \|u\|^2+\|v\|^2+\|Xu+Zv\|^2.
$$
Allowing $v$ to vary freely only lowers the second cost. Minimization by completing the square gives
$$
 \|u\|^2+\langle Xu,(I+ZZ^*)^{-1}Xu\rangle .
 \tag{4}
$$

For self-adjoint plants $L=L^*$. Compressing $\widetilde A^2\preceq I$ gives $CC^*\preceq I-L^2$. For positive semidefinite plants $\widetilde A^2\preceq\widetilde A$ improves that to $CC^*\preceq L-L^2$. Thus $ZZ^*\preceq S w(|L|)$ in the corresponding class. Invert in (4) and diagonalize $L$. Each ratio is bounded by the maximum of
$$
 \frac{1+z^2N_n(z)}{1+z^2 N_n(z)/(1+w(z)N_n(z))}
$$
over absolute eigenvalues $z$. This gives (2). Each scalar excess increases weakly with $n$. With $t=1-z^{2n-2}$, the positive and general self-adjoint excesses respectively equal
$$
 \frac{z^2}{1+z}\,t\,\frac{z N_n}{1+zN_n},\qquad
 z^2\,t\,\frac{N_n}{1+N_n}.
$$
The finite envelopes are strictly below $1/2$ and $1$. Taking $z=1-1/\sqrt n$ attains the stated limits.

For general contractions $XX^*+ZZ^*\preceq S\preceq(n-1)I$. In (4) one may use $(nI-XX^*)^{-1}$ as a lower bound on the inverse. The singular vectors of $X$ reduce the ratio to the maximum over $0\le s\le n-1$ of
$$
 \frac{(1+s)(n-s)}{n},
$$
attained at $s=(n-1)/2$. This gives $(n+1)^2/(4n)$, increasing for $n\ge1$.

### A stronger general result for nested histories

The general contraction bound remains sharp even if $\mathcal D_t\subseteq\mathcal E_t$ with **arbitrary** lead and $A_t,B_t,R_t$ varying deterministically over time. Here use actual inclusion on a common probability space. On the Hilbert space of square-integrable state and effort vectors, a paid successor is $(x_t,\sqrt{2R_t}\,u_t)$. Conditional minimization projects the free pair $(A_t x_{t-1},0)$ onto the orthogonal complement of the closed subspace
$$
 \{(B_t a,\sqrt{2R_t}\,a):a\in L^2(\mathcal F_t)\}.
$$
Strict positivity of $R_t$ gives closedness. Call the projections $\Pi_t^d,\Pi_t^e$. The ranges satisfy $\mathrm{ran}\Pi_t^e\subseteq\mathrm{ran}\Pi_t^d$, so $\Pi_t^e\Pi_t^d=\Pi_t^e$. Use $\Pi_t^d(A_t\oplus0)$ as the free contraction. Its untreated path is the delayed paid trajectory. An extra projection $\Pi_t^e$ produces the early paid trajectory at each step and satisfies the equality case of the [one-step inner product condition](WAVE10_TRANSPORT_BOUND.md). The general contraction theorem now gives the same factor. This proof does not establish the smaller self-adjoint factors for arbitrary lags.

### Sharpness

Take $n=H\ge2$. First work at zero price with a unit actuator removing the last coordinate. In two dimensions take the positive projection and the reflection, respectively,
$$
 A=\begin{pmatrix}z&\sqrt w\\\sqrt w&1-z\end{pmatrix},\qquad
 A=\begin{pmatrix}z&\sqrt w\\\sqrt w&-z\end{pmatrix},
$$
using the corresponding $w(z)$. Select $z$ maximizing (2) and $y=(1,-z\sqrt w N_n/(1+wN_n))^\top$. Then (4) and the scalar bound are equalities. Use $(1-2\epsilon)A+\epsilon I$ for the projection and $(1-\epsilon)A$ for the reflection to obtain invertible strict contractions. The positive construction can also use heat factors $e^{-\nu},e^{-\nu k^2}$ in the same eigenbasis with $\nu\downarrow0$ and $\nu k^2\to\infty$. It thus fits a two-mode shear with the corresponding rotated held input.

For the general class use orthonormal $e_0,\ldots,e_{n-1},f$ and actuator $f$. Take the orthogonal map
$$
 A e_0=(e_1+f)/\sqrt2,\quad A f=(e_1-f)/\sqrt2,\quad
 A e_j=e_{j+1}\ (1\le j\le n-2),\quad A e_{n-1}=e_0.
$$
Choose $y=e_0-((n-1)/(n+1)) f$. Twice the early cost is $1+(n-1)/2$. With $a=(n-1)/(n+1)$ twice the late cost is $1+a^2+(n-1)(1-a)^2/2$. Their ratio is the claimed maximum. Use $(1-\epsilon)A$ for an invertible normal strict contraction.

For each perturbed plant $A_\epsilon$, charge $\epsilon u^2$ and take equiprobable $x_0=\pm A_\epsilon^{-1}y$. Reveal the sign at decision one versus decision two. The uninformed first action is zero. Continuity from $y$ gives the limiting ratios. Rescaling enforces any positive upper bounds on initial amplitude and commands without changing the ratio. For a shear, choose phases so that the slow or another nonzero modal component distinguishes the two signs with one point reading. The result does not impose a uniform lower bound on the size of the measured signal.

## Two finite viscous shears

On a $2\pi$-periodic domain, vorticity depending on one coordinate $s$ has zero nonlinear advection with the corresponding mean-free shear velocity. One unit period of $\partial_t\omega=\nu\partial_{ss}\omega+g u_t$ has modal factors $a_j=e^{-\nu k_j^2}$ in a spatial-mean orthonormal basis. To implement a desired response $b_j$, set $g_j=b_j\nu k_j^2/(1-a_j)$. Charge mean square vorticity divided by two plus $0.01u_t^2$ at each period. The physical calculations advance the entire periodic profile by Fourier multiplication, including the integral of a constant command. These are constructed invariant flows. They do not measure frequency of occurrence in a turbulent ensemble.

### Two sensors of exactly equal accuracy

Choose $k=(1,21)$, $\nu=-\log(999/1000)$ and $b=(5,12)^\top/13$. Write $p=(8,-15)^\top/17$, $v=(15,8)^\top/17$. Use basis functions $\sqrt2\cos(k_j s+\theta_j)$ with $\cos\theta_j=p_j$, $\sin\theta_j=v_j$. The rows at $s=0$ and $\pi/2$ are exactly $\sqrt2 p^\top$ and $-\sqrt2 v^\top$. For independent fair signs $\sigma,\tau$ the initial state $x_0=(\sigma p+\tau v)/\sqrt2$ has norm one. The readings are $\sigma,-\tau$. Missing signs have conditional mean zero. Both points are available starting at the second decision and exactly determine the controlled state.

| First readings | Initial MSE | First expected charge | Expected cost at 500 | Saving vs. waiting |
| --- | ---: | ---: | ---: | ---: |
| Neither | 1 | 0.352943 | 2.463258 | 0 |
| A at zero | 0.5 | 0.324091 | 2.557724 | −3.8350% |
| B at a quarter period | 0.5 | 0.259198 | 2.106426 | 14.4862% |
| Both | 0 | 0.230346 | 2.200892 | 10.6512% |

The effect of adding A is beneficial at horizons one through three, then harmful at every checked horizon through 500, with or without B. Adding B is beneficial at every checked horizon. The effects on absolute expected cost are additive because the initial signs are independent and their responses linear. The action magnitudes stay below 0.7. Replacing the prior with a uniform circle leaves this table unchanged by reflection symmetry and equal covariance. For that prior, the two extreme possible relative savings over all first signals from the eigenvalues above are approximately −3.8522% and 14.5034%. The fixed point probes are close to the extrema. No eigenvector fit or change of phases is needed to implement the tabulated readings.

### A large penalty for a single early bit

For an example near the positive upper bound choose $k=(1,750)$, $q=99999/100000$, $\nu=-\log q$, $A=\operatorname{diag}(q,q^{750^2})$, $b=(480,6391)^\top/6409$, $d=(6391,-480)^\top/6409$, $y=d/1280-9b/2560$. The prior is equiprobable $x_0=\pm A^{-1}y$, of norm below one. Use the slow cosine and the fast sine, each scaled by $\sqrt2$. A point at zero distinguishes the signs. If the first reading is missing or noisy, the next exact point reading identifies the sign after subtracting the known effect of the previous action.

* The early first expected charge is 6.5744% of the delayed one. The first larger cumulative cost occurs at 48 and the ordering persists through 500.
* At 500 the early expected cost is $2.751513\times10^{-5}$ and the delayed one $1.855945\times10^{-5}$, a ratio of 1.48254034. Both beat the untreated $7.252193\times10^{-5}$. The denominator is small. The largest command magnitude is below 0.003447.
* With a first sign flipped independently with probability $p$, followed by the truth at decision two, (3) gives $J(p)=J_d+(1-2p)^2(J_e-J_d)$ for **expected** costs. The same multiplier is the fraction of prior MSE removed by the first message. The controller is calibrated at each $p$.

### Reproduce

~~~bash
python -I -S paper/wave10/review/earlier.py
python scripts/check_wave10_earlier.py
python -m pytest -q tests/test_wave10_earlier.py
~~~

The [standalone reader](../paper/wave10/review/earlier.py) uses integers with outward rounding on a grid of spacing $10^{-85}$. For (2) it encloses the derivative numerator on each interval, removing the nonnegative factor $z^{p-1}t$ when differentiating $z^p t^2/V$. Here $p=3,V=(1+z)(1-z^2+zt)$ for the positive case and $p=2,V=1-z^2+t$ for the other case. On monotone intervals an endpoint suffices. Else the excess is bounded above by using the largest $z$ and largest $t$ separately, and intervals that can still improve by more than $10^{-12}$ are bisected. One- and two-period boundary identities are checked separately. Output brackets are rounded outward again.

The [field calculation](../scripts/check_wave10_earlier.py) enumerates all signs on grids 64 and 128 with all four observation schedules, and separately grids 2,048 and 4,096 with five bit channels. It checks each of 500 prefixes against the integer evolution with absolute cost tolerances $5\times10^{-12}$ and $10^{-13}$, respectively. The [intervals and sensor parameters](../results/wave10_archive/theory/earlier.json) include the numerically evaluated circular-prior spectrum as a separate pair of rounded values. The [prefix table](../results/wave10_archive/theory/earlier.csv) stores the modal expectations. This is a mathematical check with no sampling inference. The [tests](../tests/test_wave10_earlier.py) also compare direct generalized eigenvalues, non-Gaussian conditional calculations and the limiting constructions.
