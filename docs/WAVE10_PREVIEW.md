# How long must an exact controller look ahead on a steadily forced shear?

Consider one smooth Fourier frequency in a viscous shear flow. The drive, transport speed and actuator are constant. The uncontrolled solution starts at equilibrium. The controller knows the plant and drive exactly, pays for action, and reoptimizes at each decision. Even here, every fixed planning horizon can give an arbitrarily large cumulative cost compared with doing nothing. The example has a transition on the scale of the square root of the evaluation horizon. This is a property of the family below, whose rotation and viscosity vary with the evaluation horizon.

## Specification and results

Let $H\ge4$, $n=H-2$, $h=n^{-1/2}$, $r=1-2/H$, $s=2\sqrt n/H$ and $b=(1,0)^\top$. Define

$$
 A=\begin{pmatrix}r&-s\\s&r\end{pmatrix},\qquad
 z=a(1,-h)^\top,\qquad f=(I-A)z=a(0,-s-(1-r)h)^\top .
$$

Use $a=1/3$ unless stated otherwise. Start from $x_0=z$ and advance by $x_{t+1}=Ax_t+f+b u_{t+1}$, charging $\|x_{t+1}\|^2/2+\rho u_{t+1}^2$ with $\rho=0.01$. The input vector is unit norm. The free map has Euclidean Lipschitz constant $q=\sqrt{1-4/H^2}<1$. The entire zero-input trajectory is $z$. Write $J_0=H\|z\|^2/2$.

At each of the $H$ decisions choose the first command of the unique minimizer of the next $m$ true charges with no terminal term or constraint. Keep $m$ fixed within a rollout, including at the end. The system continues indefinitely. Write $J_m$ for its cost over exactly $H$ periods. The analysis of $m>1$ uses an unconstrained quadratic plan with state information. The one-step result also holds with a unit cap and a single current point measurement.

**Theorem.** For this family the following limits hold.

* For every fixed integer $m\ge1$, $J_m/J_0\sim C_m H$ for an explicit $C_m>0$ below.
* If $m\to\infty$ with $m=O(\sqrt H)$, then $J_m/J_0\sim\coth^2(ms)$. In particular, for $m=o(\sqrt H)$ in this regime the ratio grows as $H/(4m^2)$. If $m/\sqrt H\to c>0$ it converges to $\coth^2(2c)$.

Thus any $o(\sqrt H)$ prediction horizon gives a diverging ratio, while an appropriate constant multiple of $\sqrt H$ suffices for any specified limiting ratio above one. We make no monotonicity claim for the finite ratios. We do not take a fixed plant and claim its ratio diverges in time. In particular $q$ tends to one. The rotations and held profiles have bounded spatial frequency throughout.

### Exact PDE realization

On the periodic interval $[0,2\pi)$ write $\omega(y)=\sqrt2(x_1\cos y+x_2\sin y)$. This field is also a vorticity shear on the two-dimensional torus with a uniform transverse velocity. The velocity induced by the vorticity is tangent to its level sets, so self-advection vanishes. The transverse mean velocity $U$ is specified separately. Use a unit decision period and

$$
 \partial_t\omega=-U\partial_y\omega+\nu\partial_{yy}\omega+G(y)+B(y)u,\qquad
 \nu=-\log q,\quad U=\operatorname{atan2}(s,r).
$$

Under $x_1+i x_2$, let $\lambda=-\nu+iU$ and $D=(e^\lambda-1)/\lambda$. The two held profiles have complex coefficients $G=(f_1+i f_2)/D$ and $B=1/D$. Integration gives exactly the matrix, input and offset above. The spatial mean of $\omega^2$ is $\|x\|^2$. The first component of the next free state is $Y=q\omega(-U)/\sqrt2$ because $f_1=0$. Thus $u=-Y/(1+2\rho)$ is the true one-step minimizer using only this reading. Two consecutive noiseless readings and the intervening command recover the state since the observation row $C=(\cos U,-\sin U)$ and $CA$ have determinant $-s$. This inversion becomes ill conditioned at small $s$. We give the longer planner the state explicitly. The noisy results below apply only to the single-step rule.

### A short proof for one-step control

Write $x_t=a(A_t,-v_t)^\top$ and $B_t=h(v_t-h)$, with $A_0=1$, $B_0=0$. Here subscripted scalars denote coordinates, distinct from the plant matrix $A$ and the held profile $B(y)$. The next free first coordinate divided by $a$ and the second-coordinate recursion are

$$
 Y_{t+1}/a=r A_t+2/H+2r B_t,\qquad
 B_{t+1}=rB_t+(2/H)(1-A_t). \tag{1}
$$

Set $p=2\rho/(1+2\rho)=1/51$. Greedy uses $A_{t+1}=pY_{t+1}/a$. By induction $0\le B_t\le1$, $0<A_t\le1$, and $A_t\le 3p$ for $t\ge1$. Therefore every action has $0<|u|<1$ and saves strictly at its current state. The linear part of this closed loop has norm at most $q$ as it is $\operatorname{diag}(p,1)A$.

For $t\ge1$, $B_t\ge(1-3p)(1-r^{t-1})$. The last $\lfloor H/2\rfloor$ periods have $B_t\ge(1-3p)(1-e^{-1})$. Using just the sine component of their cost gives

$$
 \frac{J_1}{J_0}\ \ge\
 \frac{\lfloor H/2\rfloor}{H}\frac{(H-2)^2}{H-1}(1-3p)^2(1-e^{-1})^2 .
$$

The first action removes much of the cosine component that had balanced the constant sine load through advection. Repeated actions keep doing so. The unequilibrated sine component accumulates energy. The large ratio does not require a vanishing denominator, amplified sensor noise, a learned model or a growing number of wave numbers.

## Fixed prediction horizon

We prove the first part of the theorem. Temporarily work in units of $a$. For a forecast from $(A_0,B_0)$ one may choose the future first coordinates $\mathbf A=(A_1,\ldots,A_m)^\top$ directly. Then (1) determines $B_j$, and the normalized commands are $A_j-r A_{j-1}-2/H-2rB_{j-1}$. The normalized loss is the sum of

$$
 \tfrac12 A_j^2+\tfrac12(h+B_j/h)^2+
 \rho(A_j-r A_{j-1}-2/H-2rB_{j-1})^2 .
$$

Let $D_m$ be the backward difference matrix with ones on the diagonal and minus ones below it on the first subdiagonal. Let $l=(m-1,m-2,\dots,0)^\top$, $P=I+2\rho D_m^\top D_m$, and $e_j$ the $j$th unit vector. For fixed $m$, the linear system for the optimum has limiting form

$$
 P\mathbf A=2\rho A_0 e_1 + B_0(4\rho e_m+2l). \tag{2}
$$

Indeed $\partial B_j/\partial A_k=-(2/H)r^{j-1-k}$ for $k<j$ and zero otherwise. In the derivative of the second term the factor $h^{-2}$ then gives $-2 B_0$ per later charge in the limit. The effort tends to $\rho\|D_m\mathbf A-A_0e_1-2 B_0\mathbf1\|^2$ with $D_m^\top\mathbf1=e_m$. All coefficient errors in the first-order equations are $O_m(1/H)$, including the constant term. Since $P\succeq I$, the first executed coordinate satisfies

$$
 A_{t+1}=\kappa A_t+\beta B_t+O_m(H^{-1})(1+|A_t|+|B_t|),
 \quad
 \kappa=2\rho(P^{-1})_{11},\quad
 \beta=e_1^\top P^{-1}(4\rho e_m+2l).
$$

The inverse is entrywise nonnegative by diagonal dominance and the sign of the off-diagonal entries. In particular $0<\kappa\le2\rho<1$ and $\beta>0$. Put $c_m=\beta/(1-\kappa)$ and $\gamma_m=1+c_m$. The iterates stay uniformly bounded up to time $H$. Indeed for large $H$ the coefficient of $A_t$ in absolute value is bounded away from one. Iteration bounds $|A_t|$ by a constant times $1+\max_{k<t}|B_k|$, and (1) then gives a growth factor at most $1+C_m'/H$ for $1+\max_{k\le t}|B_k|$. Consequently $B_{t+1}-B_t=O_m(1/H)$ and

$$
 A_t-c_m B_t=\kappa^t(A_0-c_mB_0)+O_m(1/H).
$$

In (1) this is Euler integration of $B'=2(1-\gamma_m B)$ on $[0,1]$, up to an accumulated error $O_m(1/H)$ from the summable transient and the first-order approximation. Thus $B_{\lfloor H\tau\rfloor}$ converges uniformly to $(1-\exp(-2\gamma_m\tau))/\gamma_m$. The remaining coordinates and commands are bounded. Since $v=h+B/h$, division by $H J_0$ gives the desired limit

$$
 C_m=\int_0^1\left(\frac{1-\exp(-2\gamma_m \tau)}{\gamma_m}\right)^2 d\tau
 =\frac{1-(1-e^{-2\gamma_m})/\gamma_m+(1-e^{-4\gamma_m})/(4\gamma_m)}{\gamma_m^2}.
$$

For $m=1$ we obtain $\gamma_1=1+4\rho=1.04$, $C_1\simeq0.365403$.

## Growing prediction horizon on the rotation scale

Let $m\to\infty$, $T=ms\le T_0<\infty$. Throughout this argument $O(\cdot)$ has constants uniform over these $m,H$, with $T_0$ fixed. In particular $1-r=O(s^2)$ and $h=O(s)$. We first analyze **one plan** from arbitrary coordinates $(A_0,v_0)$, setting $R=1+|A_0|+|v_0|$. Its future equations in the same units are

$$
 v_j=r v_{j-1}+s(1-A_{j-1})+(1-r)h,\qquad
 w_j=u_j/a=A_j-r A_{j-1}-s v_{j-1}.
$$

Write $S$ for the down shift on $m$ entries, $(Sx)_1=0$. Let $L_{jk}=r^{j-1-k}$ for $j>k$ and zero otherwise, $D=I-S$, $D_r=I-rS$, $V=(v_j)_{j=1}^m$, and $W=(w_j)_{j=1}^m$. The derivatives of $V,W$ with respect to $\mathbf A$ are $-s L$ and $D_r+s^2 S L$. Define

$$
 \pi_j=s\sum_{k=j+1}^m r^{k-j-1}v_k,\quad 0\le j\le m .
$$

In particular $\pi_m=0$ and $\pi_{j-1}=s v_j+r\pi_j$. The first-order equation is

$$
 \mathbf A-\pi_{1:m}+2\rho(D_r+s^2 S L)^\top W=0 . \tag{3}
$$

### Boundary correction and the first action

Zero commands give $\max_j(|A_j|+|v_j|)=O(R)$ on this forecast, because the unforced part is a contraction and the drive is $O(s)$ per period. Comparing costs gives $\|\mathbf A\|_2+\|W\|_2+\|V\|_2=O(\sqrt m R)$ at the optimum. The recursion for $v$ and the backward sum for $\pi$ give $\max_j(|v_j|+|\pi_j|)=O(R)$ and hence $|\pi_j-\pi_{j-1}|=O(sR)$. For example $s\sum |A_j|\le s\sqrt m\|\mathbf A\|_2=O(R)$.

With $P=I+2\rho D^\top D$, equation (3) now gives

$$
 P\mathbf A=\pi_{1:m}+2\rho A_0e_1+O_\infty(sR).
$$

Here $O_\infty$ bounds every entry. Indeed replacing $D_r$ by $D$ costs $O(s^2\sqrt m R)$ per entry. The term $s^2 (SL)^\top W$ is bounded by $s^2\sqrt m\|W\|_2=O(sR)$. Also $W=D\mathbf A-A_0 e_1+O_\infty(sR)$.

Because $P^{-1}$ is symmetric and entrywise nonnegative and $P\mathbf1=\mathbf1+2\rho e_1$, both its row and column sums are at most one. Use $D^\top D\pi_{1:m}=\pi_0 e_1+O_\infty(sR)$ to obtain

$$
 A_j=\pi_j+\chi_j(A_0-\pi_0)+O(sR),\qquad
 \chi=2\rho P^{-1}e_1,\qquad
 \sum_{j=1}^m|\chi_j|\le2\rho . \tag{4}
$$

In particular $|A_j|=O(R)$ also in maximum norm. The correction near the start of **each** plan cannot simply be dropped in receding-horizon control.

### A two-point boundary problem

Consider $v'=1-\pi$, $\pi'=-v$ on $[0,T]$ with the computed initial pair $(v_0,\pi_0)$. The two discrete recursions are forward Euler steps of size $s$, with total absolute errors $O(sR)$. For $v$, use (4) and bound the exceptional first step separately by $O(sR)$ since it uses $A_0$. Subsequent errors sum to at most $O(sR\sum|\chi_j|+ms^2R)$. For $\pi$, replace $v_j$ by $v_{j-1}$ using $|v_j-v_{j-1}|=O(sR)$. The ODE and its first two derivatives stay $O(R)$ on this bounded interval. Iterating with growth at most $(1+C s)^m$ proves an endpoint error $O(sR)$. The computed $\pi_m=0$ therefore implies

$$
 1+(\pi_0-1)\cosh T-v_0\sinh T=O(sR),\qquad
 \pi_0=1-\operatorname{sech} T+(\tanh T)v_0+O(sR).
$$

Substitution into (4) at $j=1$ gives the first-coordinate law. The true optimizer depends affinely on the incoming state, so its constant and two linear coefficient errors are $O(s)$ by evaluating at $(0,0),(1,0),(0,1)$. We can write the exact executed law as

$$
 A_{t+1}=k A_t+(1-k)(a_*+b_* v_t),\quad
 k=\chi_1+O(s),\quad
 a_*=1-\operatorname{sech}T+O(s),\quad b_*=\tanh T+O(s).
$$

Here $|k|$ stays bounded away from one. Moreover, $s/\tanh T\to0$ even if $T\to0$, because $m\to\infty$.

### Passing from one plan to the full feedback trajectory

The equilibrium of this affine law with the true transition has

$$
 \bar v=\frac{1+h^2-a_*}{b_*+h}\sim\frac1{\sinh T},
 \qquad \bar A=1-h(\bar v-h)=1+o(1).
$$

The deviations evolve by the matrix
$\begin{pmatrix} k&(1-k)b_*\\-s&r\end{pmatrix}$.
Its eigenvalues separate as $s\to0$. Expanding the roots of
$(\lambda-k)(\lambda-r)+(1-k)s b_*=0$ gives a fast root $k+O(sb_*)$ uniformly inside the unit disk and a slow root

$$
 \lambda_s=r-\frac{1-k}{r-k}s b_*+O((sb_*)^2)
           =1-(1+o(1))s \tanh T .
$$

The two spectral projectors stay bounded because the entries are bounded and the roots stay apart. Starting at $(1,h)$, the mean squared deviation from equilibrium over the $H$ steps is $O((1+\bar v^2)/(Hs\tanh T))=o(1+\bar v^2)$. Here $H s^2\to4$ and $\tanh T/s\to\infty$. The steady command $(1-r)\bar A-s\bar v$ is $o(1)$ in normalized units, and its deviations are fixed bounded linear combinations of the state deviations. Cauchy--Schwarz now gives

$$
 \frac{J_m}{J_0}\sim\frac{\bar A^2+\bar v^2}{1+h^2}
 \sim 1+\frac{1}{\sinh^2(ms)}=\coth^2(ms).
$$

The two limits address fixed and diverging $m$ separately. For an unbounded but nonconvergent sequence $m=o(\sqrt H)$, every subsequence has a further subsequence with either a fixed $m$ or $m\to\infty$, both giving divergence.

## Why finite-horizon savings can be transient

For an arbitrary command sequence put $d_t=x_t-z$ and $c=A^\top(I-A)^{-\top}z$. The inverse exists and $z^\top(I-A)^{-1}b=0$. Summing the recursion $d_t=Ad_{t-1}+bu_t$ and expanding each quadratic charge gives an identity at **every** prefix length $N$, even from a nonzero $d_0$:

$$
 J(u;N)-N\|z\|^2/2
 =\sum_{t=1}^N(\|d_t\|^2/2+\rho u_t^2)+c^\top(d_0-d_N). \tag{5}
$$

Thus any cumulative advantage starting at equilibrium comes entirely from the terminal linear term. For a fixed plant, bounded commands imply bounded $d_N$, so zero is optimal for long-run average cost. Adding $c^\top d_N$ to each plan recovers a positive definite tracking problem plus a constant. From equilibrium its unique optimal command sequence is zero for every $m$. This is a special case of cost rotation in economic MPC. It shows why choosing a terminal objective can change the comparison, without proposing a new controller for flows whose equilibrium and drive are unknown. Fixed-horizon replanning and executing one solution for all $H$ steps are different policies.

## Perturbed starts and bounded probe errors

For the greedy rule let $\alpha=1/(1+2\rho)$, and use the measured proxy $Y+\epsilon_t$ in place of the exact first free coordinate $Y$. Suppose the initial state is within distance $\delta$ of $z$ in this Fourier pair and the effective error is bounded by $\epsilon$. Compare with the nominal controlled path from equilibrium. Its state and command differences satisfy

$$
 \|\Delta x_t\|^2+2\rho|\Delta u_t|^2
 =p [(A\Delta x_{t-1})_1]^2+[(A\Delta x_{t-1})_2]^2+\alpha\epsilon_t^2
 \le \delta^2+t\alpha\epsilon^2 .
$$

This follows from completing the square in the action. The corresponding untreated deviations are at most $\delta$. Denote the nominal cumulative costs by $J_1^*,J_0^*$. The triangle inequality for stacked state and priced command vectors yields

$$
 \frac{J_1}{J_0}\ge
 \left(\frac{(\sqrt{2J_1^*}-\sqrt{H\delta^2+\alpha H(H+1)\epsilon^2/2})_+}
 {\sqrt{2J_0^*}+\sqrt H\,\delta}\right)^2 .
$$

A command deviates by at most $\alpha(\sqrt{\delta^2+(t-1)\alpha\epsilon^2}+\epsilon)$. We verify that the cap remains inactive. The perturbations may be arbitrary and temporally correlated within these limits. Noise is specified on $q\omega(-U)/\sqrt2$.

* With $H=500$, $\delta=\epsilon=0.001$, the ratio exceeds 180. At each period the nominal $Y_t^*$ exceeds $\sqrt{\delta^2+(t-1)\alpha\epsilon^2}+\epsilon$. Thus the actual local saving $\alpha(Y_t^2-\epsilon_t^2)/2$ remains strictly positive at every step.
* Let $\delta=0.1$ and suppose the probe error is at most $0.005$. Apply soft thresholding at $0.005$ to the measured proxy before the same greedy map. The effective error is at most $0.01$. The thresholded value has the true sign or is zero and its magnitude is at most $|Y_t|$. This underacts along the true greedy segment, satisfying the full margin. The first saving is strictly positive and the ratio exceeds 99. Some later commands may be zero.

These are uniform bounds on this specified subspace. They do not cover new spatial modes, unknown actuator geometry or unmodeled forcing directions.

## Numerical checks

![Prediction horizon and cost against an equilibrium trajectory](../results/wave10_figures/preview.png)

This is a designed stress test. We explored several rotation angles numerically before choosing the algebraically convenient family and evaluated every integer preview length from 1 to 500 on its $H=500$ member. The comparison is deterministic and supplies no new experimental votes.

* The one-step controller saves 97.8427% at its first decision. It beats the untreated path through 19 periods and loses on all prefixes from 20 to 500. Every one of its 500 local savings is strictly positive, the smallest about $8.20\times10^{-6}$. At 500 the charged total is 5087.03491 and the reference is 27.83356. The cost ratio lies between 182.766256235996964582691411 and 182.766256235996964582691412.
* The ratios for $m=2,4,10,20$ are 43.01091, 9.77152, 2.00792 and 1.11087. A fixed preview wins against the reference for $43\le m\le500$ and loses for $1\le m\le42$. The minimum is at $m=50$ with ratio 0.99948957. At $m=500$ the fractional improvement from repeatedly replanning is less than $4\times10^{-21}$. Solving once and executing all 500 commands gives 0.97764789. The latter benefits from the diminishing remaining horizon.
* All executed command magnitudes are below 0.560, and every planned command including those never applied is below 0.875. The constrained and unconstrained optima thus coincide for every plan on the reported paths, by strict convexity. This finite check does not impose a box in the asymptotic proof for $m>1$.
* The [standalone check](../paper/wave10/review/preview.py) scales the second coordinate by $-\sqrt{H-2}$. Initial state, dynamics and stage charges are then rational. It tracks the one-step trajectory exactly and checks (5) at every prefix. For all 500 previews the backward quadratic recursion uses integers and common denominators. With the resulting exact first-action laws it propagates state intervals on a lattice of step $10^{-80}$, rounding both endpoints outwards. The accumulated ratio intervals are narrower than $10^{-27}$ before export at 24 decimal places. The entire future plan consists of the first law and the previous shorter plan evaluated at the next state. We multiply these affine rows by the closed-loop matrix with outward rounding, evaluating them on a containing rectangle of all states visited under that preview. This verifies the bound on all 62,625,000 planned actions.
* A [separate calculation](../scripts/check_wave10_preview.py) in the physical cosine and sine coordinates also solves ten dense quadratic programs with all inputs as decision variables. The recovered plan matrices agree with dynamic programming to within $2\times10^{-10}$ per coefficient. All 500 first actions from equilibrium have magnitude below $10^{-12}$ when the linear terminal cost in (5) is included.
* The spatial verification samples the held fields and integrates the evolution with FFT differentiation and classical fourth-order Runge--Kutta at 16 and 32 points with 4, 8, 16 and 32 substeps. Greedy uses the point at $-U$. With 32 substeps the maximum absolute prefix ratio error is below $1.5\times10^{-10}$ on each grid. This tests the PDE realization on the invariant shear. It does not validate general turbulence numerics.
* For growing $H$ we propagate the affine law and accumulated quadratic cost by repeated squaring. The archived ratio uses 60-digit decimal arithmetic on the rescaled variables. At $H=10^8$ subtracting 1 to form the small relative errors had exposed a Linux and Windows difference of about $1.17\times10^{-9}$ in double precision. The archive check retained its original tolerances. A second calculation uses ordinary double precision in the unscaled physical variables, and the tests also compare 60 and 90 decimal digits. At $H=10^8$ the seven target multiples of $\sqrt H$ agree with their limiting ratios to relative error below 0.002. These numerical checks illustrate the regimes in the proof.

[Exact endpoints and planned magnitudes](../results/wave10_archive/theory/preview.csv) · [Trajectory costs](../results/wave10_archive/theory/preview_paths.csv) · [Asymptotic comparisons](../results/wave10_archive/theory/preview_scaling.csv) · [Verification record](../results/wave10_archive/theory/preview.json).

## Context

[Grüne (2013)](https://doi.org/10.1016/j.automatica.2012.12.003) gives performance guarantees for economic receding-horizon control without terminal constraints under controllability and turnpike conditions. [Faulwasser and Zanon (2018)](https://doi.org/10.1016/j.ifacol.2018.11.009) analyze linear terminal penalties and the role of adjoints. [Zanon and Grüne (2026)](https://doi.org/10.1016/j.automatica.2026.112871) consider terminal cost design for pre-dissipative linear quadratic problems. The correction in (5) uses a known idea. Our focus is the explicit loss relative to zero at a common equilibrium as the plant, scoring interval and number of predicted steps vary together. The analytic example has no uncertainty about the future drive, a unit-norm sampled response and a fixed effort price. It gives no prescription that the same horizon law holds in nonlinear turbulence.

~~~bash
python -I -S paper/wave10/review/preview.py
python scripts/check_wave10_preview.py
python -m pytest -q tests/test_wave10_preview.py
~~~
