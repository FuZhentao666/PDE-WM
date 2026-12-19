# When does a local veto guarantee a cheaper path?

A controller may compare its proposal with taking zero action from the same state. If a proposal is dearer over the next period, the controller takes zero. For which systems does this test guarantee that **every** such policy will spend no more than always taking zero? A finite-horizon calculation identifies the allowed actuator geometry. It also gives the maximum loss from one locally beneficial pulse and an exact viscous-flow counterexample.

The result concerns a non-strict cost check on a deterministic trajectory. A realized disturbance sequence may be fixed. The [empirical veto](WAVE10_VETO_PROTOCOL.md) also requires a small positive margin. The sufficiency result includes any stronger gate. The necessity proof allows arbitrarily small strict savings and does not, by itself, cover a fixed positive hurdle. The explicit shear example clears the experimental hurdle.

## 1. Measure the cost of a pulse followed by zero

Use periods $t=1,\ldots,H$ and a real Euclidean state. Let

$$
x_t=A_t x_{t-1}+f_t+B_tu_t,\qquad c_t=\tfrac12\|x_t\|^2+e_t(u_t),
\quad e_t(u)=u^\top R_t u,\quad R_t\succeq0 .
$$

Use common exogenous inputs, including the same $f_t$. A sequence is locally admissible when each $c_t$ is no higher than the next-state energy for a zero command at $x_{t-1}$. This comparison includes effort. Write $y=A_t x_{t-1}+f_t$, $d=B_tu_t$, $e=e_t(u_t)$ and $s=-y^\top d-\|d\|^2/2-e$ for the realized local saving.

The cost of state $w$ at $t$, including its energy now and all later untreated energies, has the form $V_t(w)=\tfrac12 w^\top M_t w+g_t^\top w+C_t$. Direct expansion gives

$$
M_H=I,\quad g_H=0,\qquad M_t=I+A_{t+1}^\top M_{t+1}A_{t+1},\qquad
g_t=A_{t+1}^\top(M_{t+1}f_{t+1}+g_{t+1}).
$$

Compare the actual action prefix through $t$ followed by zeros with the prefix through $t-1$ followed by zeros. Their difference is $L_t=V_t(y+d)-V_t(y)+e$. Summing these prefix differences telescopes **exactly** to the total controlled cost minus the total untreated cost. The identity also holds for a feedback policy along its realized path. Conditioning on a future input sequence for this analysis grants the controller no extra information.

For $d\ne0$, define $\lambda=d^\top M_t d/\|d\|^2\ge1$ and $r=M_t d-\lambda d$, so $r\perp d$. Then

$$
\boxed{L_t=-\lambda s-(\lambda-1)e+y^\top r+g_t^\top d.}
$$

The last two terms quantify the effect of anisotropic evolution and future forcing on this pulse. If $d=0$, local admissibility requires $e=0$, giving $L_t=0$.

## 2. A sharp loss bound

Fix the period, command and a local margin $s\ge m\ge0$. Suppose $\|y\|\le R$. Define $a=\|d\|^2/2+e+m$. The ball contains an admissible point if and only if $a\le R\|d\|$. On this set the largest possible increase in cumulative cost after this impulse and no later action is

$$
\boxed{\max L_t=
\|r\|\sqrt{R^2-a^2/\|d\|^2}+g_t^\top d-(\lambda-1)e-\lambda m.}
$$

Indeed the component along $d$ must be at most $-a/\|d\|$ in signed length. Increasing that component to the boundary increases the linear objective with slope $\lambda\|d\|$ and enlarges the admissible orthogonal radius. Allocate the entire remaining radius along $r$, or take zero orthogonal component if $r=0$. This constructs an attaining $y$. For a smaller reachable set the expression is still an upper bound. Summing per-period bounds over realized actions need not give an attainable path bound because successive states are coupled.

## 3. Exact characterization

**Theorem.** Fix the horizon and exogenous sequence. Assume the action set at each period contains a neighborhood of zero. Assume the untreated successor at each period, as the initial state varies under preceding zeros, can be any state. In finite dimension invertible $A_t$ suffice. Then the following are equivalent.

1. Every locally admissible command history from every initial state has total cost no greater than the all-zero history.
2. For each period there is a scalar $\lambda_t\ge1$ such that

$$
M_tB_t=\lambda_t B_t,\qquad B_t^\top g_t=0 .
$$

The image of the actuator must lie in a single eigenspace of the zero-continuation energy matrix. Agreement on each actuator separately with a different factor is insufficient because combinations are feasible. Other state directions can decay at arbitrary rates.

**Proof.** Under (2) each term $L_t=-\lambda_t s-(\lambda_t-1)e$ is nonpositive. This implication needs no reachability assumption. Conversely, suppose a vector $d_0=B_tv\ne0$ has an orthogonal residual $r_0\ne0$ or $g_t^\top d_0\ne0$. Reverse $v$ if necessary to make the affine term nonnegative. Take the single pulse $u_t=\epsilon v$, local margin $m=\epsilon^2$ and any fixed radius $R>0$. Its effort and $a$ scale as $\epsilon^2$, $\lambda$ stays fixed, and the maximum loss above divided by $\epsilon$ tends to $R\|r_0\|+g_t^\top d_0>0$. For small positive $\epsilon$ choose the maximizing reachable successor. The sole nonzero command decreases its local cost strictly and worsens the total, a contradiction. Thus $g_t$ is orthogonal to the image and each image vector is an eigenvector of $M_t$. The sum of two independent eigenvectors in this image must itself be an eigenvector, forcing identical eigenvalues. A zero image imposes no constraint. This proves (2). With dense reachability, strict inequalities persist on a neighborhood of the constructed point, so the argument also applies by approximation.

This is a characterization of a guarantee uniform over policies and initial states. Its failure does not predict the frequency, expected loss or behavior of a particular fitted controller. It compares with the untreated baseline. It need not compare with an optimal controller. For improvement at every prefix one can apply the criterion separately to each horizon. The matrices are horizon dependent.

## 4. An exact Navier–Stokes family

On the periodic two-torus take a smooth mean-free shear vorticity $\omega(y)$, viscosity $\nu>0$ and smooth mean-free shear actuator shapes. There is no exogenous force. Its velocity is horizontal and depends on $y$ only, so the vorticity advection term vanishes along every such controlled path. On the orthonormal sine and cosine modes with spatial mean-square normalization, the period-$\Delta$ heat operator has multipliers $q_k=\exp(-\nu k^2\Delta)$ for $k\ge1$. A constant command during one period multiplies a forcing coefficient by $(1-q_k)/(\nu k^2)$. This factor is strictly positive and therefore preserves its frequency support. Every finite trigonometric polynomial is reachable at a prescribed period from a suitable smooth initial shear under zero commands. That is a dense set in the mean-free shear space. The proof above needs only bounded operators and a finite-dimensional actuator image.

For $H\ge2$ and the same actuator shapes at each period, the guarantee holds for **all** initial shears and locally admissible actions exactly when every active actuator is confined to **one common absolute frequency**. For sufficiency, every $M_t$ acts as the scalar $\sum_{j=0}^{H-t} q_k^{2j}$ on that sine-cosine pair. For necessity use $M_{H-1}=I+A^\ast A$ with distinct factors $1+q_k^2$ on distinct positive frequencies. The zero actuator is trivial. This is an invariant family of the viscous incompressible PDE with exponentially decaying untreated states. There is no extension here to arbitrary two-dimensional flows or the benchmark Gaussian jets.

### A bounded single pulse

Use the basis $\sqrt{2}\sin y,\sqrt{2}\sin(2y)$, period 1, viscosity $\log 2$ and initial coordinates $(2,-88/5)$. A single scalar actuator has forcing coefficients $\nu k^2/(1-q_k)$ on these modes. Thus $A=\operatorname{diag}(1/2,1/16)$ and $B=(1,1)^\top$. Let $e(u)=0.01u^2$. Apply $u_1=1/25$ and zero thereafter. The first two rows give exact post-step coordinates.

| Period | Untreated | Controlled | Extra cost in that period | Cumulative excess |
|---|---|---|---:|---:|
| 1 | (1, −1.1) | (1.04, −1.06) | −0.002384 | −0.002384 |
| 2 | (0.5, −0.06875) | (0.52, −0.06625) | +0.01003125 | +0.00764725 |

The first action saves 0.002384, much more than the numerical veto margin. Every later command is zero. The extra field energy at time $t$ is $0.0408(1/4)^{t-1}-0.0432(1/256)^{t-1}$. It is positive for every $t\ge2$. The policy loses over **every horizon of at least two periods**. The slower mode gains energy, the faster mode loses more immediately and then dissipates too quickly to compensate. This mechanism does not require a state estimator, model mismatch, nonlinearity in the visited flow or numerical instability.

![Exact shear and local cost constraint](../results/wave10_figures/stage_bound.png)

## 5. Scope and prior work

Prefix telescoping is the familiar comparison behind [rollout policy improvement (Bertsekas, 2005, Sec. 4)](https://www.mit.edu/~dimitrib/ADP-MPC.pdf#page=11) and the [LQR cost difference lemma (Fazel et al., 2018, Lemma 10)](https://proceedings.mlr.press/v80/fazel18a/fazel18a-supp.pdf#page=2). A rollout comparison that prices the base policy's continuation already has this information. An immediate test discards it. The implication between two quadratic inequalities can also be analyzed through the [S-lemma (Pólik and Terlaky, 2007)](https://doi.org/10.1137/S003614450444614X) under its strict feasibility condition. No priority is claimed for these tools, completion of squares or Fourier decay. The particular statements used here are the sharp fixed-pulse ball bound, the explicit actuator-image criterion and its common-frequency consequence. A targeted search does not prove first discovery.

The scripts [compute the bound](../pde_wm/wave10_stage_bound.py) and [validate the exact example](../scripts/check_wave10_stage_bound.py). The synthetic verification includes both grid sizes and three time steps, plus exact rational arithmetic for the analytic costs. This has no bearing on the sample count of the registered studies. The [first-stage order test](WAVE10_STAGE_ORDER.md) uses the original nonlinear simulator trajectories without assuming the affine hypotheses.
