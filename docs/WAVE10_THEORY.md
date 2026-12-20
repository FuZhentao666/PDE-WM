# Wave 10 · What the latent power balance guarantees

**The implemented Cayley step has a sharp finite-time energy bound. A bounded constant action can still make latent energy grow linearly.** The distinction comes from the point at which the learned operator is evaluated. A second, independent issue concerns control. Even an exact contraction can rank actions incorrectly if it uses the wrong input map.

This note corrects [Wave 9, §3](../results/wave9_analysis_report.md). It covers the code at `27ae684` and separates synthetic counterexamples, sufficient conditions and measurements. The counterexamples establish what the model class permits. Assigning a cause to a trained PDE trajectory requires time-aligned observations, executed-action replay and interventions.

![Synthetic counterexamples. A constant input grows latent energy in the original cell. Repeated optimization of a wrong-sign model lowers predicted cost and raises plant cost.](../results/wave10_archive/theory/synthetic_checks.png)

*Left* uses a fitted two-mode anchor, hand-set Galerkin coefficients and a constant action of norm 0.52. The modified solver is an analytical intervention. *Right* uses a separate scalar problem and the repository planner. Dots mark observations, with lines connecting them for readability. Neither panel uses PDE benchmark data.

## 1. The two evaluation points

Use column vectors, the Euclidean norm and its induced operator norm. Write $h>0$ for the **model** step, $t=h/2$, and $H(z)=\|z\|^2/2$. The solver's physical substep and the controller's sampling period are separate quantities. Refining the PDE solver at a fixed sampling period leaves $h$ unchanged.

[`build_method`](../scripts/run_experiment.py#L237-L376) constructs `res_ph_cayley` with a POD anchor, explicit positive term and saturation. [`fit_pod_dmdc_anchor`](../pde_wm/models/route_b_ph_wm.py#L102-L254) fits $Az+B a+f_d$ and constructs a generator at nominal step $h_0$. When the inverse exists and the regularized fallback is inactive,

$$
M_{\rm lin}=\frac{2}{h_0}(A-I)(A+I)^{-1}=J_0-R_0+S_+,\qquad
[G\ \ f]=\frac{1}{h_0}(I-\tfrac{h_0}2 M_{\rm lin})[B\ \ f_d].
$$

For an eigenvalue $\lambda$ of the symmetric part of $M_{\rm lin}$, the corresponding eigenvalues of $R_0$ and $S_+$ are $r=\max(-\lambda,\alpha)$ and $\lambda+r$. Hence $R_0\succeq\alpha I$ and $S_+\succeq0$. The code switches to a truncated pseudoinverse when `cond(A+I) > 500`. Exact recovery of $A$ by inverse transformation then needs a separate check.

The [anchored forward path](../pde_wm/models/route_b_ph_wm.py#L584-L642) first builds a predictor. With $d_w=m_{\rm env}\tanh(w)$, or zero for an inactive port, it uses

$$
\tilde z=Az+B a+f_d+h d_w,\qquad
z_{\rm pred}=z+\xi(\tilde z-z),\qquad z_a=(z+z_{\rm pred})/2,
$$

where $\xi=1$ for $|h-h_0|\le10^{-6}$ and $\xi=h/\max(h_0,10^{-6})$ otherwise. The disturbance enters the predictor and the supply. Its argument is in latent coordinates after any disturbance projection.

For $\sigma=\max(\texttt{z\_norm\_scale},0.5)$, set $v=z_a/\sigma$. The [Galerkin residuals](../pde_wm/models/route_b_ph_wm.py#L416-L430) and [explicit supply](../pde_wm/models/route_b_ph_wm.py#L469-L506) are

$$
\begin{aligned}
J_\theta(z_a)&=\sum_i (w_i^\top v)(p_i q_i^\top-q_i p_i^\top),\\
R_\theta(z_a)&=\sum_i (\tilde w_i^\top v)^2
(\ell_{1i}\ell_{1i}^\top+\ell_{2i}\ell_{2i}^\top),\\
M&=J_0+J_\theta(z_a)-R_0-R_\theta(z_a)=J-R,\\
b&=G a+f+S_+\,s(z_a)z_a+d_w,\qquad
s(z_a)=\big(1+(\|z_a\|/r_{\max})^4\big)^{-1/4}.
\end{aligned}
$$

Here $r_{\max}=\max(\texttt{z\_scale},1)$. The saturation acts on the positive port. The skew and damping coefficients continue to depend on the unbounded $v$. With these quantities frozen, production solves one dense linear system,

$$
(I-tM)z'=(I+tM)z+h b.
$$

Its equivalent update uses the **actual average** $\bar z=(z+z')/2$,

$$
\boxed{z'-z=h[M(z_a)\bar z+b(z_a,a,w)]}.
$$

Generally $z_a\ne\bar z$. Evaluating the Galerkin factors again at $\bar z$ changes the equation.

## 2. Corrected Theorem 1 and its scope

**Theorem 1.** Assume exact real arithmetic, finite inputs and parameters at each step, $J^\top=-J$ and $R\succeq\alpha I$ with fixed $\alpha>0$. The frozen linear solve has a unique solution. Every propagation step obeys

$$
\begin{aligned}
\Delta H_{\rm dyn}
&=h(-\bar z^\top R\bar z+\bar z^\top b)\\
&=\frac{h\|b\|^2}{4\alpha}
-h\alpha\left\|\bar z-\frac{b}{2\alpha}\right\|^2
-h\bar z^\top(R-\alpha I)\bar z.
\end{aligned}
$$

For a contiguous sequence of propagation steps,

$$
\boxed{H(z_T)\le H(z_0)+\frac{h}{4\alpha}\sum_{k=0}^{T-1}\|b_k\|^2.}
$$

**Proof.** The quadratic form of $D=I-tM$ satisfies $v^\top Dv\ge(1+t\alpha)\|v\|^2$, so its least singular value is at least $1+t\alpha$. Taking the inner product with $\bar z$ annihilates $J$ and gives the first equality. Completing the square gives the second. Summation proves the estimate. For variable positive steps replace $h$ by $h_k$ inside the sum.

This is a discrete dissipativity inequality with storage $H$ and supply $h\bar z^\top b$. If $\|a\|\le a_{\max}$, the saturated branch admits

$$
\|b_k\|\le \|G\|a_{\max}+\|f\|+\|S_+\|r_{\max}+\sqrt{d}\,|m_{\rm env}|=:B_{\max}.
$$

For a componentwise action cap $a_c$ and $m$ actuators, $a_{\max}=\sqrt m\,a_c$ suffices. The resulting bound is linear in $T$ for energy and of order $\sqrt T$ for norm. Square-summable supplies give a uniform energy bound. At zero supply the norm cannot increase.

| Branch or measurement | Valid interpretation |
|---|---|
| Explicit pH with saturation | Theorem 1 and the displayed $B_{\max}$ apply. |
| Explicit pH without saturation | The per-step identity still holds. A uniform $B_{\max}$ requires further assumptions. |
| Implicit $S_+$ | The power balance has the extra term $h\,s(z_a)\bar z^\top S_+\bar z$. Coercivity must be checked for $R-sS_+$. |
| Free residual, GRU or `linear_exact` | The pH decomposition in the proof is unavailable in general. A zero diagnostic placeholder has no evidentiary value. |
| Assimilated belief | Include the observation correction and any reset separately. |
| PDE solver, plant physics, control gain | Each requires its own evidence. Theorem 1 makes no assertion about these outcomes. |

**Finite precision.** For a computed step define $r_k=z'-z-h(M\bar z+b)$. Its energy identity gains $\bar z^\top r_k$. If the stored matrices lack perfect skew symmetry or coercivity, use $R_{\rm actual}=-(M+M^\top)/2$ and verify its smallest eigenvalue. Equivalently log the signed difference between the observed energy increment and the predicted power, and accumulate that difference. A bound on the inverse alone does not bound the condition number. In [Wave 9 E4](../scripts/run_wave9_long_closed_loop.py#L437-L476) the theorem check starts from privileged $z_0$, replays executed actions open loop, and marks the batch infinite after any nonfinite latent. A nonfinite action violates the finite-input assumption. Its downstream failure cannot distinguish solver error from nonfinite input. Preserve the affected trajectory, first failing module and last finite prefix.

## 3. A sharp counterexample within the anchored cell

Take $h=h_0=0.2$, $\alpha=0.02$, $D=1+t\alpha=1.002$, $R_0=\alpha I$, $S_+=J_0=0$, $R_\theta=0$, $G=I$, $f=f_d=d_w=0$ and

$$
A=\frac{1-t\alpha}{D}I,\qquad B=\frac{h}{D}I,\qquad
J_\theta(z_a)=\frac{D}{t}z_{a,1}
\begin{pmatrix}0&-1\\1&0\end{pmatrix}.
$$

These parameters are admissible with saturation enabled. A single active term uses $p=e_2$, $q=e_1$, $w=(D\sigma/t)e_1$. Additional modes and factors can be decoupled. [The numerical fixture](../scripts/verify_wave10_theory.py) obtains the linear tensors from the production ridge fit on eight synthetic two-frame trajectories with centered orthogonal state and input columns. The Galerkin coefficients are set by hand. This construction is an existence argument about the implementation.

Set $z=(x,y)$, $z_0=(3,1)$, $a=(0,b_0)$ with constant $b_0>\alpha$, $g=t(b_0-\alpha)$, and $s=y-1+g$. Here $s$ is a scalar coordinate local to the proof. Since $z_{a,1}=x/D$, the midpoint solves

$$
\begin{pmatrix}D&x\\-x&D\end{pmatrix}\bar z
=\binom{x}{y+t b_0},\qquad
\bar z=\binom{-xs/(D^2+x^2)}{1+Ds/(D^2+x^2)}.
$$

Using $z'=2\bar z-z$ gives

$$
x'=-x\left(1+\frac{2s}{D^2+x^2}\right),\qquad
s'=2g-\left(1-\frac{2D}{D^2+x^2}\right)s.
$$

**Growth proof.** Initially $s=g$ and $x^2=9$. In this region $0\le 1-2D/(D^2+x^2)<1$. Induction preserves $s\in[0,2g]$ and nondecreasing $|x|$. Also $s+s'\ge2g$, and

$$
x'^2-x^2=\frac{4x^2s}{D^2+x^2}
\left(1+\frac{s}{D^2+x^2}\right)\ge4\rho s,\qquad
\rho=\frac{9}{D^2+9}.
$$

Thus $x_T^2\ge9+8\rho g\lfloor T/2\rfloor$, proving divergence even for a constant input. The exact increment is $4s+O(1/x^2)$ and $s+s'=2g+O(1/x^2)$. Summing pairs and using the lower bound gives $x_T^2=4gT+O(\log(1+T))$. Since $y$ stays bounded,

$$
H(z_T)=h(b_0-\alpha)T+O(\log(1+T)).
$$

For $b_0=2\alpha$ the slope equals $h b_0^2/(4\alpha)$. Both the growth order and the coefficient in Theorem 1 are sharp over this model class. The numerical example with $b_0=0.52$ also exits the continuous-time radius $b_0/\alpha=26$.

**Why the evaluation point matters.** The midpoint tends to $(0,1)$ while $|z_{a,1}|$ diverges. For a fully implicit alternative that evaluates a locally bounded $M$ at $\bar z$, every nondecreasing-energy step would imply $\|\bar z\|\le B_{\max}/\alpha$. If $\|M\|\le L$ on that ball, then $\|z'\|\le(1+tL)B_{\max}/\alpha+tB_{\max}$ for every such step. Decreasing steps cannot enlarge the resulting global radius. This reasoning assumes that fully implicit solutions exist. The frozen predictor in our code loses the needed local bound on $M(z_a)$. The classical results on absorbing sets for algebraically stable Runge–Kutta discretizations address a different numerical scheme. See [Humphries and Stuart](https://epubs.siam.org/doi/10.1137/0731075).

**Exact boundary for the example.** The [two-mode threshold proof](WAVE10_THRESHOLD.md) generalizes this example to a fixed skew coefficient $\kappa$ and vertical input $b$. With nominal linear identification at each step $h$, the cell admits a divergent trajectory exactly when $h(\kappa b-\alpha^2)>2\alpha$. At equality, every trajectory approaches a possibly degenerate two-cycle. The proof bounds the vertical coordinate first, then controls the drift over two steps. The [numerical audit](../results/wave10_archive/theory/threshold.json) covers six initializations or parameter settings. Changing the sampling rate of an already fitted nonlinear model requires separate analysis.

## 4. Two ways to obtain a uniform estimate

### 4.1 Uniformly bounded operators in the original update

Suppose every reachable $M$ obeys $\|M\|\le L$ with an independently justified finite $L$. One way to enforce this in a modified model is to radially clip the argument of **both** Galerkin terms. Write $C_M=(I-tM)^{-1}(I+tM)$ and $D_M=I-tM$. For $y=C_Mx$ the midpoint is $D_M^{-1}x$, so

$$
\|y\|^2=\|x\|^2-2h(D_M^{-1}x)^\top R(D_M^{-1}x)
\le q^2\|x\|^2,\qquad q^2=1-\frac{2h\alpha}{(1+tL)^2}<1.
$$

Applying this at each realized $M$ yields

$$
\|z_T\|\le q^T\|z_0\|+\frac{h}{1+t\alpha}
\sum_{k=0}^{T-1}q^{T-1-k}\|b_k\|.
$$

For an external input $b$ this is an exponential input-to-state estimate. In the implemented model the total supply includes a bias and a state-dependent term. A bounded total supply gives a uniform radius. For input-to-state stability with respect to the action alone, a sufficient condition is $\|b(z,a)\|\le \ell\|z\|+\gamma(\|a\|)$, with $\gamma$ continuous, increasing and zero at zero, and $q+h\ell/(1+t\alpha)<1$. A permanent bias generally precludes treating the origin as the zero-input equilibrium. See [Jiang and Wang](https://www.sciencedirect.com/science/article/pii/S0005109801000280) for the discrete-time ISS framework.

The frozen-matrix norm bound compares each state with zero. For two initial states $z_1,z_2$ with the same inputs, subtracting their update equations gives

$$
D_{M_1}(z'_1-z'_2)=(I+tM_1)(z_1-z_2)
+h[(M_1-M_2)\bar z_2+b_1-b_2].
$$

On a common invariant set where $\|\bar z_i\|\le Z$ and the composite maps $z\mapsto M(z_a),b(z_a)$ have Lipschitz constants $L_M,L_b$, incremental contraction follows if $q+h(L_M Z+L_b)/(1+t\alpha)<1$. Uniform radial decay of the homogeneous matrices alone does not establish this stricter condition.

### 4.2 A modified solver allowing unbounded skew and damping

Keep the original predictor, $M$ and $b$ construction but replace the **final** solve by the classical off-centered $\theta$ formula, $1/2<\theta\le1$. This is a synthetic intervention in this note. The symbol $\theta$ here denotes the implicit weight and is independent of any learned parameters. For background on midpoint and $\theta$ schemes see [Burkardt and Trenchea](https://www.mathematics.pitt.edu/sites/default/files/midpoint3_technicalreport.pdf).

$$
z'-z=h(Mz_\theta+b),\qquad z_\theta=(1-\theta)z+\theta z'.
$$

The energy balance gains numerical damping,

$$
\Delta H=h(-z_\theta^\top Rz_\theta+z_\theta^\top b)
-(\theta-\tfrac12)\|z'-z\|^2.
$$

**Proposition 2.** For every frozen $J-R$ satisfying Theorem 1, with $c=h\alpha$, even when $\|M\|$ has no uniform upper bound,

$$
\|z'\|\le q_\theta\|z\|+\frac{h}{1+\theta c}\|b\|,\qquad
q_\theta=\max\left\{\frac{|1-(1-\theta)c|}{1+\theta c},\frac{1-\theta}{\theta}\right\}<1.
$$

**Proof.** Set $v=(I-\theta hM)^{-1}z$. For $v\ne0$ put $r=-v^\top Mv/\|v\|^2\ge\alpha$ and $s=\|Mv\|^2/\|v\|^2\ge r^2$. The two polynomials in $M$ commute. The ratio of squared homogeneous output to input is

$$
\frac{1-2(1-\theta)hr+(1-\theta)^2h^2s}
{1+2\theta hr+\theta^2h^2s}.
$$

At fixed $r$, a ratio of affine functions of $s$ with positive denominator has its supremum at $r^2$ or infinity. At $r^2$ the ratio is the square of $(1-(1-\theta)hr)/(1+\theta hr)$, a decreasing signed function before squaring. Taking the endpoints $r=\alpha$ and $r\to\infty$ gives $q_\theta^2$. The inverse bound follows as in Theorem 1. Scalar damping $M=-rI$ realizes the endpoint or approaches it in the limit. This proof allows nonnormal matrices.

If

$$
\theta\ge\theta_{\min}=\tfrac12\left(1+\frac{c}{1+\sqrt{1+c^2}}\right),
$$

the first endpoint dominates with positive numerator, $q_\theta=1-c/(1+\theta c)$. The resulting estimate is

$$
\|z_T\|\le q_\theta^T\|z_0\|+(1-q_\theta^T)B_{\max}/\alpha.
$$

The closed ball of radius $B_{\max}/\alpha$ is invariant, and any strictly larger ball eventually contains the trajectory. For $h=0.2,\alpha=0.02$, $\theta=0.501$ suffices. The midpoint choice $\theta=0.5$ gives only $q_\theta=1$ without further assumptions. Changing the final solve changes the learned model and potentially its accuracy. A controlled study should separate frozen-checkpoint intervention from retraining or refitting. For a refit intended to preserve the affine anchor, the corresponding inverse uses $M=(A-I)[(1-\theta)I+\theta A]^{-1}/h$ when invertible and $[G\ \ f]=(I-\theta hM)[B\ \ f_d]/h$. The explicit unsaturated split would also require the predictor stage $(1-\theta)z+\theta\tilde z$ at nominal step and zero disturbance.

## 5. Observation updates have their own energy budget

At physical time $k$, let $z_k^-$ be the propagated prior and $z_k^+$ the updated posterior. For the anchored observation map $C$, binary diagonal visibility mask $D_k$, finite measurements and a gain $K_k$, write

$$
\nu_k=D_k(y_k-Cz_k^-),\qquad \delta_k=K_k\nu_k,\qquad z_k^+=z_k^-+\delta_k.
$$

[The original adaptive filter](../pde_wm/models/route_b_ph_wm.py#L862-L978) predicts $P^-=A P_{\rm prev}^+ A^\top+Q$ even when the mean uses nonlinear dynamics. It uses $C_m=D_k C$, $R_m=D_k R_y D_k$,

$$
S=C_mP^-C_m^\top+R_m+I-D_k,\quad K=P^-C_m^\top S^{-1},
$$

and the Joseph update $P^+=(I-KC_m)P^-(I-KC_m)^\top+K R_mK^\top$. For binary masks, positive definite $R_y$ and positive semidefinite $P^-$ the visible block of $S$ is invertible, and missing coordinates have identity blocks.

- [Fixed gain](../pde_wm/models/route_b_ph_wm.py#L833-L850) takes the full-observation gain after 200 covariance iterations. Convergence is not tested. The legacy online path applies this matrix to masked innovations, returns $P_0$ as a placeholder and stores $\|\nu\|^2$ under `last_innov_mahal`. The adaptive path stores $\nu^\top S^{-1}\nu$. Comparing these two scalars as if both were normalized would confound the audit.
- The anchored `huber_innov` transform is applied after the mean update, for the disturbance branch. [Wave 10's `FrozenFilter`](../pde_wm/wave10/filters.py) explicitly clips innovations in `clip` mode before updating the mean. The nominal gain then differs from the effective correction per unit innovation. Its interpolated filters use a shared adaptive covariance for gain design. That matrix need not equal the error covariance of the mixed estimator.
- At initialization use the fitted pre-observation prior. [`filter_sparse_sequence`](../pde_wm/models/route_b_ph_wm.py#L1434-L1466) places the first posterior in element zero of the returned prior sequence. At `no_history` and `lmmse_alltime` resets, log the change to the fitted initial or all-time prior separately from learned propagation. A reset can move the mean during blackout.

The signed energy accounting is exact,

$$
\begin{aligned}
\Delta H_{{\rm dyn},k}&=H(z_k^-)-H(z_{k-1}^+),\\
\Delta H_{{\rm assim},k}&=(z_k^-)^\top K_k\nu_k+\tfrac12\nu_k^\top K_k^\top K_k\nu_k,\\
H(z_k^+)-H(z_{k-1}^+)&=\Delta H_{{\rm dyn},k}+\Delta H_{{\rm assim},k}.
\end{aligned}
$$

At initialization account only for assimilation. On reset substitute a reset term for the first line. If a counterfactual propagated prior is also computed, include the subsequent reset as a third term. A full blackout with finite inputs gives $\delta_k=0$ in the ordinary update. Strictly positive injection can accompany better estimation. For example $z^-=1$, $C=1$, $K=1/2$, $y=z^\star=3$ gives $z^+=2$, $\Delta H=1.5$, and halves the absolute error. Vanishing posterior covariance would not by itself prevent a large posterior mean.

**Controllable sufficient conditions.** Given an energy budget $E\ge0$ and proposed correction $\delta$, set $a=\|\delta\|^2$, $b=(z^-)^\top\delta$. For $a>0$ the largest admissible multiplier in $[0,1]$ is

$$
\gamma_{\max}=\min\left(1,\frac{\sqrt{b^2+2aE}-b}{a}\right).
$$

For $\delta=0$ use one. The result follows by solving $\gamma b+\gamma^2 a/2\le E$. For $b>0$ the equivalent fraction $2E/(\sqrt{b^2+2aE}+b)$ avoids cancellation. This cap can reject useful signals. Separately, if propagation satisfies $\|z^-\|\le q\|z_{\rm prev}^+\|+U$, $q<1$, and $\|\delta\|\le D_\delta$, the posterior obeys the same recursion with additive term $U+D_\delta$. An alternative sufficient condition uses $\|I-KD_k C\|\le m$, bounded $\|KD_k y\|$ and $mq<1$. Neither condition follows automatically from a Kalman update.

**Gain interpolation.** At one common prior set $\delta_\lambda=(1-\lambda)\delta_f+\lambda\delta_a$, $0\le\lambda\le1$. Direct expansion gives

$$
\Delta H(\delta_\lambda)=(1-\lambda)\Delta H(\delta_f)+\lambda\Delta H(\delta_a)
-\tfrac12\lambda(1-\lambda)\|\delta_a-\delta_f\|^2.
$$

This convexity is local. Different filters create different future priors, states and controls. There is no implied convexity of closed-loop risk in $\lambda$.

## 6. From reconstruction to decisions

### 6.1 Exact POD cost error and horizon propagation

Let $u$ denote a physical state, $N$ its flattened dimension and $\Phi$ the fitted unpadded POD basis with $\Phi^\top\Phi=NI$. The [encoder and decoder](../pde_wm/models/route_b_ph_wm.py#L1266-L1294) give $z^\star=\Phi^\top u/N$ and $\hat u=\Phi\hat z$. Define $e=\hat z-z^\star$, $\tau^2=\|u-\Phi z^\star\|^2/N$. Then

$$
\|\hat u-u\|^2/N=\|e\|^2+\tau^2,\qquad
\hat c-c=\beta(2(z^\star)^\top e+\|e\|^2-\tau^2).
$$

The latter identity uses the same action and [stabilization cost](../pde_wm/envs/spectral_control_envs.py#L103-L122) on both sides. Here $\beta=1$ for KS and $1/2$ for vorticity. The [2D cost](../pde_wm/envs/spectral_control_envs.py#L437-L446) uses enstrophy. Each time step includes $0.01\,\mathrm{mean}(a^2)$ once. Both identities follow by orthogonal projection. With padded zero columns replace $\|e\|^2$ by the active-coordinate norm in the field identities. A planner charging all padded coordinates would add the null-coordinate energy to its proxy. A learned readout requires a separate approximation error.

For a common candidate action sequence, let the predicted latent transition have Lipschitz constant $L_j$ on the relevant states, and one-step defect $\epsilon_j=\|\hat F_j(z_j^\star,a_j)-z_{j+1}^\star\|$ at the true projection. The defect includes unresolved modes, unobserved forcing and model error. For $E_j=\|e_j\|$,

$$
E_{j+1}\le L_j E_j+\epsilon_j,\qquad
|\hat J-J|\le\sum_{j=1}^{p}\beta(2\|z_j^\star\|E_j+E_j^2+\tau_j^2).
$$

These are post-transition sums over planning horizon $p$. [The original planner](../pde_wm/planners/latent_mpc.py#L64-L96) averages costs over $p$. Multiply by $p$ before comparing with the physical sum. Compare the forecast at $k$ with the true continuation of the same full sequence for an open-loop cost audit. For actual execution under replanning, compare only matching executed actions.

For an online measurement $y_k=Cz_k^\star+\eta_k$, including POD truncation in $\eta_k$, the exact error recursion gives

$$
\|e_k^+\|\le\|I-K_kD_k C\|(L_{k-1}\|e_{k-1}^+\|+\epsilon_{k-1})+\|K_kD_k\|\,\|\eta_k\|.
$$

If the coefficient multiplying $\|e_{k-1}^+\|$ is uniformly below one and the additive terms are bounded, iterating yields a geometric estimate. Decreasing one factor can increase the other. Sensor noise with unbounded support requires a probabilistic argument or a fixed finite realization. The model's energy estimate supplies none of the needed error constants on its own.

### 6.2 Candidate regret depends on cost differences

Fix one state and forcing realization, a **common** nonempty finite candidate set and finite physical costs $J_i$. Write $s_i=\hat J_i+r_i$ where $r_i$ is an internal planning regularizer. If $s_{\hat i}\le\min_i s_i+\varepsilon$, define $\mathrm{osc}(d)=\max_i d_i-\min_i d_i$. For $i^\star\in\arg\min_i J_i$,

$$
0\le J_{\hat i}-J_{i^\star}\le
\mathrm{osc}(\hat J-J+r)+\varepsilon
\le2\max_i|\hat J_i-J_i|+\mathrm{osc}(r)+\varepsilon.
$$

Subtract $s_{\hat i}$ from $J_{\hat i}$ and add $s_{i^\star}$ to obtain the first bound. Any shared offset cancels. For a unique best action with gap greater than the first upper bound, selection is exact. If any cost is nonfinite the finite-valued bound cannot be invoked. Report the event and its denominator separately. A finite-bank regret is relative to that bank. For gradient plans include the returned solution in the bank and measure its score deficiency directly.

### 6.3 Which directions matter

For an exact lifted affine horizon stack $Z=Fz+\mathcal G U+d$ and cost $J_z(U)=\|Z\|_Q^2+\|U\|_{R_u}^2$, take $Q\succeq0$, $R_u\succ0$ and define

$$
L=\mathcal G^\top Q F,\qquad
H_U=\mathcal G^\top Q\mathcal G+R_u,\qquad
W_c=L^\top H_U^{-1}L.
$$

The time-stacked candidate $U$ contains all $p$ actions. If only the initial estimate changes by $e$, expansion gives

$$
\begin{aligned}
\nabla_U J_{z+e}-\nabla_U J_z &=2Le,\\
(J_{z+e}(U)-J_{z+e}(V))-(J_z(U)-J_z(V))&=2(U-V)^\top Le.
\end{aligned}
$$

Thus an error in $\ker L$ leaves every ranking invariant. For $Q=\beta I$, [`projections`](../pde_wm/wave10/filters.py) computes $\mathcal G^\top F$ via the cached linear dynamics. Its error norm measures action-gradient distortion up to $2\beta$ for summed cost. It is a linear surrogate for nonlinear world models.

**Proposition 3.** Let $U^\star,\hat U$ minimize $J_z,J_{z+e}$ on the same nonempty closed convex action set. Then

$$
0\le J_z(\hat U)-J_z(U^\star)\le e^\top W_c e.
$$

For unconstrained optimization equality holds in the upper bound. To prove this, put $\Delta=\hat U-U^\star$. First-order optimality of $\hat U$ and the exact quadratic expansion give $J_{z+e}(\hat U)-J_{z+e}(U^\star)\le-\|\Delta\|_{H_U}^2$. Subtract $2\Delta^\top Le$ using the ranking identity, then complete the square. The unconstrained solution has $\Delta=-H_U^{-1}Le$. Box constraints preserve the inequality. A discrete candidate bank generally requires §6.2.

For differentiable nonlinear forecasts a local diagnostic uses $\nabla_z(\hat J_i-\hat J_j)$. If that gradient is $L_{ij}$-Lipschitz along the segment between estimates, the absolute linearization error is at most $L_{ij}\|e\|^2/2$. A weighted Gram matrix of these gradients measures a local mean squared change in margins. At a ranking boundary the selected action may jump. Simulation is still required to check the physical ranking.

### 6.4 When weighting cannot improve the filter

Control-weighted estimation has precedents in [LQG sensing and control co-design](https://arxiv.org/abs/1802.08376). The following elementary calculation sets the null hypothesis for gain interpolation. Condition on the pre-observation history and mask. Use only visible coordinates, assume finite second moments, and let $S_\nu=\mathbb E[\nu\nu^\top]\succ0$. The prior error is $e^- = z^- - z^\star$. For a gain fixed given this history and a positive semidefinite weighting matrix $W$ fixed at the same time, set

$$
K_\star=-\mathbb E[e^-\nu^\top]S_\nu^{-1},\qquad
\mathcal R_W(K)=\mathbb E\|e^-+K\nu\|_W^2.
$$

Then

$$
\mathcal R_W(K)-\mathcal R_W(K_\star)
=\operatorname{tr}\!\left[W(K-K_\star)S_\nu(K-K_\star)^\top\right]\ge0.
$$

The residual at $K_\star$ is orthogonal in expectation to $\nu$, eliminating the cross term. Correctly centered prior errors and uncorrelated measurement noise give the usual Kalman gain for the true moments. Gaussianity is unnecessary for this linear-gain calculation. Singular $W$ can admit ties. Under an exact linear Gaussian model with the true conditional mean, even a nonlinear function of the current observation cannot improve its expected fixed quadratic risk, by conditioning on the observation as well. These conclusions do not certify a nonlinear model's covariance approximation or its measured control regret.

**A reproducible single-sample reversal.** Take $A=0.9I$, input map $e_1$, $C=(0,1)$, observation variance $0.05$, prior mean zero, and

$$
P_0=\begin{pmatrix}0.5&-0.1\\-0.1&0.95\end{pmatrix},\qquad
P_\infty^-=\begin{pmatrix}0.1&0.1/19\\0.1/19&0.05/19\end{pmatrix}.
$$

Construct process covariance $Q=P_\infty^- - A P_\infty^+A^\top$ from the corresponding Kalman posterior. It is positive definite. For true state $(0.1,1)$, $y=1$, the original adaptive and fixed initializers give the following results using the same exact one-step controller and action coefficient $0.01$.

| Initialization | Posterior | State L2 error | Action | True gain vs zero | Regret |
|---|---|---:|---:|---:|---:|
| Adaptive | $(-0.10,0.95)$ | 0.2062 | +0.0891 | −2.941% | 0.03208 |
| Fixed | $(0.10,0.05)$ | 0.9500 | −0.0891 | +0.980% | 0 |

Only coordinate one enters $L$. Under the assumed population moments the fixed gain's expected weighted loss is **higher** by 0.03208. A single reversal proves possibility, while a population claim needs paired replicated evidence. In particular a persistent advantage of a fixed gain calls for tests of moment mismatch, unavailable forcing, model bias, range constraints, distribution shift and objective mismatch.

**Calibration hypothesis.** At fixed common priors, let $d_i=(K_a-K_f)\nu_i$, $e_{f,i}=z_{f,i}^+-z_i^\star$. The scalar least-squares solution on a dedicated calibration set is

$$
\lambda^\star=\operatorname{clip}_{[0,1]}
\left(-\frac{\sum_i d_i^\top W_i e_{f,i}}{\sum_i d_i^\top W_i d_i}\right).
$$

When the denominator vanishes all values tie. The result follows by expanding a one-dimensional quadratic. Rolling out with this gain changes the priors, so an independent closed-loop test must validate it. Compare $W_i=I$ with the linear control metric and simple action scaling. Privileged labels belong only on the calibration side. This proposal supplies a falsifiable baseline and carries no claim of novelty or of measured improvement.

### 6.5 A finite-horizon bridge to closed-loop risk

Fix one exogenous path, a deterministic plant with finite costs and a benchmark horizon $T$. Let $V_k^\star$ be the full-information optimum for the remaining steps, $V_T^\star=0$. Let $Q_k^\star(u,a)$ be the immediate true cost plus $V_{k+1}^\star$ at the actual next state. This is a hindsight oracle when future forcing is revealed. Along the executed trajectory of any controller,

$$
J_T^\pi-V_0^\star(u_0)=\sum_{k=0}^{T-1}
\left[Q_k^\star(u_k,a_k)-V_k^\star(u_k)\right].
$$

This telescopes exactly. At each $k$ include the selected plan in the common bank. Write $q_i=Q_k^\star(u_k,a_{i,0})$ and $J_i$ for its matched short open-loop cost. The summand is bounded by

$$
\underbrace{\min_i q_i-V_k^\star(u_k)}_{\text{first-action coverage}}
+\underbrace{\mathrm{osc}(\hat J-J)}_{\text{forecast and estimation}}
+\underbrace{\mathrm{osc}(J-q)}_{\text{continuation and horizon}}
+\mathrm{osc}(r)+\varepsilon.
$$

Apply §6.2 with reference values $q_i$, then use subadditivity of oscillation. The recursion in §6.1 links the forecast term to gain, noise and dynamics. Even exact short-term forecasts leave coverage and continuation errors. The latter quantities are typically unavailable for high-dimensional PDEs. A finite-budget true-solver MPC is a reference intervention and need not attain $V^\star$. This identity gives neither a deployment guarantee nor a numerical estimate of the unknown oracle cost.

**A separate planner counterexample.** The scalar pH predictor $\hat x'=0.9x-a$ and plant $x'=0.9x+a$ both contract at zero action. Starting at $x=1$, use one-step cost $(x')^2+0.01a^2$. With zero initialization, bound 1.2, nominal learning rate 0.02 and the original planner's step-dependent schedule, increasing the gradient budget from 1 to 40 reduces the forecast cost from 0.7744 to 0.0947 while the true cost rises from 0.8464 to 2.2480. Zero action costs 0.81. This isolates model exploitation without numerical failure. The sign error is deliberate. A similar trend in a trained model needs a matched trajectory and plan audit.

## 7. Numerical verification and reproduction

[`verify_wave10_theory.py`](../scripts/verify_wave10_theory.py) reconstructs the frozen factors independently from stored parameters, without calling the model's predictor or operator helpers for the reference. It computes both a direct FP64 solve and a Woodbury solve. If $M=M_0+UV^\top$, $D_0=I-tM_0$, $r=(I+tM)z+h b$, the latter takes the form

$$
x_0=D_0^{-1}r,\qquad X=D_0^{-1}U,\qquad
z'=x_0+tX(I-tV^\top X)^{-1}V^\top x_0.
$$

Substitution into $(D_0-tUV^\top)z'=r$ verifies the identity. For a skew factor of amplitude $a$, use the two left columns $ap,-aq$ with right columns $q,p$. For each damping factor of nonnegative amplitude $a$, use $-a\ell,\ell$ as a left–right pair. The anchored production path uses a dense solve. The [older unanchored path](../pde_wm/models/route_b_ph_wm.py#L644-L697) uses an Euler predictor and Woodbury with $M_0=-\alpha I$, $U=[U_0,-V_0,-L_0]$, $V=[V_0,U_0,L_0]$. The independent check reconstructs the appropriate predictor in each branch.

The [archived run](../results/wave10_archive/theory/verification.json) used PyTorch 2.7.1 CPU with one numerical thread. Each branch includes 3 seeds × 2 step sizes × 7 initial vectors, with nonzero disturbances. The small synthetic tests exercise both the nominal and override branches. The action gradients below are derivatives of next-state energy through the complete step, including the predictor.

| Maximum absolute discrepancy | Anchored dense production | Unanchored Woodbury production |
|---|---:|---:|
| Independent FP64 direct vs Woodbury state | 3.11e−15 | 1.78e−15 |
| FP64 power identity | 4.88e−15 | 5.88e−15 |
| FP32 production vs FP64 state | 1.06e−6 | 6.75e−7 |
| FP32 production vs FP64 action gradient | 1.55e−7 | 8.88e−8 |
| FP32 observed energy increment vs independently reconstructed power | 3.00e−6 | 4.06e−6 |
| Negative control, evaluating the operator and supply at $\bar z$ | 1.54e−2 | 4.17e−3 |

Across 128 nonnormal matrix and parameter cases the largest observed excess over the contraction bound was zero. Twelve masked filter cases gave maximum mean, covariance and signed energy discrepancies of $1.91\times10^{-7}$, $8.22\times10^{-8}$ and $6.47\times10^{-7}$ respectively. These finite tests are implementation checks. The algebra supplies the proofs.

The counterexample starts with $H_0=5$. Values after 4,096 steps are shown below.

| Constant input norm | FP32 production energy | FP64 scalar recurrence | Exact-arithmetic upper bound | Modified $\theta=0.501$, FP64 |
|---:|---:|---:|---:|---:|
| 0.52 | 414.698136 | 414.708653 | 2,773.896 | 13.000002 |
| 0.04 | 21.384455 | 21.383997 | 21.384 | not run |

**Rounding is visible in the sharp case.** At input norm 0.04 the FP64 recurrence uses 99.99998% of the allowed increase. The largest FP32 excess over the exact-arithmetic bound across prefixes is $4.56\times10^{-4}$. The accumulated signed power defect at step 4,096 is $+4.585\times10^{-4}$. The largest one-step absolute defect divided by $\max(1,H_k,H_{k+1})$ is $5.89\times10^{-7}$. The residual-adjusted bound holds on every recorded prefix. The archive retains both the raw excess and the correction.

Run from the repository root with PyTorch installed. The optional picture requires Matplotlib.

```bash
python -m unittest tests.test_wave10_theory -v
python scripts/verify_wave10_theory.py --output results/wave10_archive/theory/verification.json --figure results/wave10_archive/theory/synthetic_checks.png
```

[Unit tests](../tests/test_wave10_theory.py) also exercise the explicit and implicit branch distinction, signed updates at blackout, frozen gain interpolation, the linear action-gradient map, projected post-transition costs in the three internal environments, constrained regret and a small exhaustive receding-horizon problem. The archived source hashes normalize newlines. Hardware and library changes can perturb FP32 values. Compare the invariant checks and residual scales before interpreting a numerical difference.

The [feedback analysis](WAVE10_FEEDBACK_LIMIT.md) studies a separate, nonlatent load predictor. Its unit-root obstruction and command saturation result apply to differenced feedback under the assumptions stated there. They do not certify the dynamics or the controller studied above.

## 正反指令的代价与动作排序

[三点凸性、中点范数与有限决策遗憾](WAVE10_SIGNED_COSTS.md)给出正反动作和零动作的必要约束、可达到的误差下界以及候选集合改变时的反例。推理条件是固定同一真实初值和外力，并且三个候选使用同一预测函数。相位实验上的对应分析是事后诊断。

## 从局部节省到总成本的充分条件

[逐期保证与损失上界](WAVE10_STAGE_BOUND.md)把下一期的真实代价优势和后续无控制代价分开。在可达的仿射系统上，保证每一条局部节省的动作序列都不增加总成本，当且仅当每期执行器像落在该期后续能量矩阵的同一个特征子空间内，并与后续仿射项正交。固定脉冲的最坏损失公式可直接取到等号。二维周期剪切流给出了共频推论和两频率的严格反例。一般非线性闭环只使用[首次亏损时的能量排序证据](WAVE10_STAGE_ORDER.md)。二者均不需要修改已经锁定的控制器和真实评测目标。

## 单步最优反馈的期限边界

[精确贪心反馈](WAVE10_GREEDY.md)进一步要求每期取当前真实目标唯一的最小点。在无外力、自伴严格收缩、正定动作罚、最优动作无需裁剪的离散系统，贪心策略的无限时域代价不高于零控制。再限定状态算子正定、输入为单通道，存在对全部初态统一适用的有限期限，此后每个期限都不亏，当且仅当主动衰减速率不超过两个。对任意给定的有限期限 H ≥ 2，仍能构造两频系统使该期亏损。三频剪切流可以在每个 H ≥ 2 都亏，到无限时域恰好打平。无噪声单点观测在该子空间上足以计算贪心命令。带隐含驱动、噪声、裁剪或一般非线性对流的基准没有这种保证。

## 外力、限幅与历史观测

[有限时域判据和证明](WAVE10_FORCED.md)处理固定时变线性系统、任意加性输入和闭凸动作集。假设输入矩阵列满秩。将真实一步最优策略与同一初态的零控制比较，需要同时检查执行器像空间的传播、二次代价差以及消除轨迹差所需动作的可行性。单模态对称限幅时，对所有期限和所有驱动的分界为每周期剩余幅值不超过一半。无外力和动作不限幅的条件见[独立命题](WAVE10_GREEDY.md)。

在动作像封闭且二次差矩阵半正定时，可以限制本次动作，使下一期仍能精确回到无控制轨迹。再以投影估计误差的上界乘以离回归动作的距离加到内部目标，即可保证每个前缀累计代价不增加。误差超出半径时，正定余量给出平方误差上界。即使能证明累计代价性质，仍需单独检验状态和动作约束。对本项目一般二维湍流并未建立这些假设。

## 首次多读一个测点的代价

[提前一期获得观测](WAVE10_EARLIER.md)时，精确条件单步最优的期望代价差可按每期对共同初态的后验均值二阶矩变化与一个有符号的代价矩阵逐项相乘求迹。即使估计误差变小，代价也可上升。固定正定自伴非扩张转移、单输入、评价期至少两期时，对所有先验提前观测均无害当且仅当输入只支持一个特征值（含零输入的平凡情形）。允许任意多个输入，给出三类系统的精确最坏上界。对照是延迟获得信息的同一决策规则。此处无加性外力或过程噪声，正定动作费且无约束，必须优化当期条件期望代价。允许忽略额外外生信息的全程最优策略没有这种劣化。

## 无外力时的两个最坏代价比

[自伴线性收缩](WAVE10_RATIO.md)的精确无约束贪心控制至多支付零控制的 1.298425608 倍。这个上确界跨系统与期限。[一般线性收缩](WAVE10_TRANSPORT_BOUND.md)在给定 H 的精确上确界是 (H+1)²/(4H)，允许动作限幅。此结论用到沿实际动作方向的最优性条件。保留逐期节省、去掉该条件时，上确界变为 H。剪切加横向平移提供了正规算子、单输入、单点观测的构造。阈值涉及能量与动作费的和，均不提供受驱非线性模拟器上的相同保证。

## 2026-12-20 · Strong local decisions with multiple checks

The [joint bound](WAVE10_JOINT_BOUND.md) tightens the [earlier window result](WAVE10_WINDOW_BOUND.md) when each realized action also satisfies a specified one-period margin. It proves the sharp two-period cumulative factor at full margin and zero price floor. There is also a sharp cumulative formula in the final half of the horizon under the stated conditions, with separate equalities for positive prices, and an exact formula when only the last charge of one pulse is missing. The proof compares each prefix followed by zero with the untreated path over the first block. One can then use the full margin to bound the sum of squared distances on that prefix.

The finite result separates two uniformly sufficient lengths. At 500 decisions with squared Lipschitz bound 62499/62500 and effort 0.01 per squared unit command, the least length guaranteeing a factor of two is 444 if every charge must be non-increasing and 445 if only all partial sums are checked. Neither number is a recommended MPC horizon. Replanning several commands, as in [the preview example](WAVE10_PREVIEW.md), has a different information set and feasible set. The asymptotic estimates concern a worst case over a different system for each horizon. We have no contraction premise for the experimental turbulence simulator.

## Fixed rates and fixed drive

For $0<q<1$ the [exact uniform factor](WAVE10_FIXED_DRIVE.md) for the full immediate margin is
$1+q^2/\{(1-q^2)[1+2\rho(1+q^2)]\}$. A square identity exposes the finite deficit, including the terminal discrepancy. A single fixed, forced, viscous shear attains equality in the limit from a common start. An explicit reflection branch covers a weaker immediate condition. The zero-price projection special case shares its factor with classical projected fixed-point estimates.

From the controlled equilibrium, a one-step greedy command simply delays the subsequent untreated path by one decision. Differences of charges, sums for a single command and sums for repeated commands then have different crossing times. As damping vanishes in this family the first three times, multiplied by the rotation per decision, tend to $1.047198$, $1.895494$ and $2.783115$ respectively. The [exact examples](../results/wave10_archive/theory/fixed_drive.json) distinguish a large limiting factor from a small finite loss. No measured contraction premise on the switching environments is used.

## Two-field obstruction

The [distance example](WAVE10_EXPANSION.md) gives a counterexample to global nonexpansiveness of the free step for the continuous vorticity model and the two square Fourier cutoffs. For viscosity up to 0.01 and a fixed phase load of amplitude up to two in absolute value, a smooth initial pair of RMS distance one expands beyond $1+13t/40$ throughout $0<t\le0.1$. This statement holds for exact time evolution. It uses a residual estimate and a fourth degree polynomial. The 24 numerical examples use a separate full-complex flux solver. For statements restricted to the states visited by a controller, [different measurements](WAVE10_SEPARATION_PROTOCOL.md) are required.

## Inspection lengths on the scale of the square root of the horizon

With nonexpansive free maps, a fixed positive immediate margin and $m/\sqrt H\to l$ in $(0,\infty)$, the worst paid cost ratio divided by $H$ has a limit. The [cumulative result](WAVE10_CRITICAL_WINDOW.md) gives an elementary integral and a two-dimensional realization. The [separate comparisons](WAVE10_SEPARATE_LIMIT.md) give a variational problem on curves with nonincreasing translated chord lengths. The proof approximates its optimum by finite-dimensional systems whose dimension can grow. For full immediate margin, zero price floor and $l=1$, the respective limits are approximately $0.58457015$ and strictly between $0.53735$ and $0.56188$. All numerical bounds concern limits. The switching flows violate the global free-map assumption.

### The effect of restricting the free maps to affine dynamics

At this same positive finite scale, [affine dynamics with a common drive](WAVE10_AFFINE_LIMIT.md) have strictly smaller worst leading coefficients under **both** rules than general nonexpansive dynamics. This holds even when all linear parts and translations can vary with the date. In the limit, the Gram matrix of erased histories depends only on the difference in the numbers erased. Orthogonal shifts realize these constraints. For cumulative checks, matching the unrestricted value would require a rotation that fails a shorter check. For separate checks, a [rational certificate](../paper/wave10/review/critical.py) separates the local objectives at one point. Continuity gives the strict inequality for the limiting ratios. This comparison does not order a particular affine controller and a nonlinear controller.
