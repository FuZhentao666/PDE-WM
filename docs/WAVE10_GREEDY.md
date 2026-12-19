# When can exact greedy feedback lose to zero?

A local veto allows many commands. This note asks the stronger question in which the controller takes the **unique exact minimizer** of the next cost on every step. A single noiseless vorticity probe suffices for the examples. There is no exogenous forcing or learned model. Both the uncontrolled and controlled fields contract strictly. All results below are mathematical or synthetic. They do not change the registered experiments.

![Exact prefix savings at two and three decay rates](../results/wave10_figures/greedy.png)

For an unforced self-adjoint contraction the greedy controller always weakly improves the **infinite** undiscounted cost over zero. A fixed system with one scalar actuator has a finite horizon beyond which this improvement holds **uniformly over initial states** exactly when the actuator excites at most two distinct decay rates. With three or more rates one can choose a single initial state that loses at every sufficiently large finite horizon and ties in the infinite sum. The gap in such a persistent example must tend to zero. With two rates a finite loss can still be appreciable. Our first example saves 15.29% at one step and loses 3.79% at 500.

## 1. The fixed policy and its cost

Use a finite-dimensional real Euclidean space, $x_t=A x_{t-1}+B u_t$, and post-transition cost $\|x_t\|^2/2+u_t^\top R u_t$ with $R\succ0$. Assume $A=A^\top$ and $\|A\|<1$. For the result on decay counts additionally take $A\succ0$ and one input column $B=b$. We study the unconstrained minimizer. All explicit examples keep $|u_t|<1$, and any violating trajectory can be scaled toward zero to fit a box containing a neighborhood of zero. We make no uniform guarantee for clipped control at large amplitude.

Write $y=A x_{t-1}$ for the uncontrolled successor of the current state. Completing the square gives the unique action, controlled successor and realized stage cost

$$
u_t=-(B^\top B+2R)^{-1} B^\top y,\qquad x_t=P y,\qquad
c_t=\tfrac12 y^\top P y,\qquad P=(I+B(2R)^{-1}B^\top)^{-1}.
$$

The local saving is $y^\top(I-P)y/2\ge0$. Since $0\prec P\preceq I$, the state decays at least geometrically under either controller. Put $D=P^{1/2}$, $C=D A D$, $S_H(T)=\sum_{j=0}^{H-1}T^{2j}$ and now fix $y=A x_0$ at the first decision. The uncontrolled and greedy costs respectively are one half the quadratic forms in $y$ with matrices

$$
G_0(H)=S_H(A),\qquad G_g(H)=D S_H(C)D .
$$

Indeed the zero inputs give successors $A^j y$. Under greedy feedback the local free successor evolves by $A P$ and $D(AP)^j=C^jD$. The formulas include each effort charge in the minimized stage cost. They compare one fixed policy across horizons, without turning it into a multi-step optimizer.

**Infinite-horizon dominance.** Both series converge. Their inverses satisfy

$$
G_g(\infty)^{-1}-G_0(\infty)^{-1}
=P^{-1}-I+A(I-P)A\succeq0.
$$

Inversion reverses positive definite order, proving the first assertion. In particular the proof does not assume that $A$ and $P$ commute, and this part allows multiple inputs. For one actuator, the nullspace of the displayed difference is exactly the set of vectors $w$ such that $b^\top w=b^\top A w=0$.

## 2. The finite-horizon boundary

**Theorem.** Under the positive self-adjoint, single-input assumptions, let $m$ count the distinct eigenvalues of $A$ having a nonzero spectral projection of $b$. An $H_0<\infty$ with $J_g(H,x_0)\le J_0(H,x_0)$ for every $H\ge H_0$ and every $x_0$ exists if and only if $m\le2$.

**Proof.** Restrict to the span of the active projections. That space and its orthogonal complement are invariant under $A$, $P$ and $D$. The complementary dynamics incur identical costs. On the active space $A$ has simple eigenvalues $1>a_1>\ldots>a_m>0$, each with nonzero actuator component. The case $m=0$ is trivial. For $m=1$ each term of the cost series is smaller under the greedy rule. For $m=2$, $b$ and $A b$ span the active space. The inverse difference above is positive definite there. The infinite cost inequality is strict on that space away from zero. The finite matrices converge in operator norm, so the inequality holds uniformly there from some finite horizon onward.

For $m\ge3$ take $w$ on the first three active directions, orthogonal to $b$ and $A b$, with $w_1\ne0$. Such a vector exists because the last two of these three directions have distinct decay factors and nonzero actuator components. Set

$$
 y=(I-A^2)w,\qquad x_0=A^{-1}y.
$$

Both inverse cost matrices take $w$ to $y$, so the infinite costs agree. The untreated tail after $H$ is at least $(1-a_1^2)w_1^2 a_1^{2H}/2$. The greedy tail is at most $\|C\|^{2H}J_g(\infty)$ on the active space. In fact the summands after $H$ have squared norms $\|C^{H+j}D y\|^2/2$. We have $\|C\|<a_1$ on this space. Equality would require a unit maximizing vector preserved by $D$ and lying in the top eigenspace of $A$. The top active direction is not orthogonal to $b$. Thus the greedy tail is strictly smaller for all sufficiently large $H$. Subtracting the tails from the common infinite sum proves a strictly larger greedy cost at every such finite horizon. The initial state is fixed throughout. ∎

The same argument holds for a periodic heat semigroup on mean-free shear with a fixed smooth scalar actuator. The active space uses one projection per absolute frequency. Its closure can be infinite-dimensional. Compactness of the positive-time heat operator gives norm attainment for $C$, and the violating $y$ has only three nonzero modes, so no unbounded inverse on general heat states is needed.

## 3. How long can the two-rate failure last?

For **each** integer $H\ge2$ choose $q=1-1/(100H)$, $A=\operatorname{diag}(q,q^4)$, $b=(1,1)^\top$, and $R=0.01$. Let $g(t)=S_H(t)^{-1}$ and $v=(1,-1)^\top$. The explicit initial state $x_0=A^{-1}g(A)v$ loses at that chosen horizon. The system and start in this statement may vary with $H$. Section 4 instead uses fixed systems.

To see this, define $a_j=1-j/H$ and $r_j(t)=a_j-t a_{j+1}$, $j=0,\ldots,H-1$. Their inner product with $(1,t,\ldots,t^{H-1})$ telescopes to one. The least squared norm among vectors with that inner product is $g(t)$. Thus

$$
g(t)\le U(t)=\sum_j r_j(t)^2
=1/H+(1-1/H)(1-t)+c_H(1-t)^2,\qquad
c_H=\frac{(H-1)(2H-1)}{6H}.
$$

For $0\le d=1-t\le1/H$ the gap is at most $4H^3d^4$. Indeed it equals the squared distance from $r$ to the span of the power vector. Use the coefficient $\beta=1/H+(1-1/H)d$ on that vector. Taylor's inequality $0\le(1-d)^j-1+jd\le j(j-1)d^2/2$ and $\beta\le2/H$ give $|r_j-\beta(1-d)^j|\le2H d^2$.

Here $Dv=v$ and $P$ has eigenvalue $p=1/101$ along $b$. Applying the scalar majorant to $C$ by spectral decomposition and using the exact gap on $A$ gives

$$
v^\top[G_0(H)^{-1}-G_g(H)^{-1}]v
\ \ge\ \tfrac12 c_H(1-p)(q-q^4)^2
       -\sum_{t\in\{q,q^4\}}(U(t)-g(t)).
$$

The constant and linear terms cancel. In the quadratic term the difference is $c_H (Av)^\top(I-P)(Av)$. Write $\delta=1-q$. We have $c_H\ge H/8$, $q-q^4>2\delta$ and $1-q^4\le4\delta$. Hence the positive term exceeds $(1-p)H\delta^2/4$ while the subtracted sum is at most $1028 H^3\delta^4=0.1028 H\delta^2$. The strict gap follows. Since $y=G_0(H)^{-1}v$, weighted Cauchy–Schwarz yields

$$
y^\top G_g(H)y\ \ge\ (v^\top y)^2/(v^\top G_g(H)^{-1}v)
\ >\ v^\top y=y^\top G_0(H)y.
$$

Finally $q\ge0.995$ gives $\|x_0\|\le\sqrt2/[q^4(1+q^8)]<1$, so the unconstrained actions stay within the box. There is no common finite horizon for the entire two-rate family.

## 4. Fixed, physically realizable examples

Use unforced viscous two-dimensional Navier–Stokes vorticity on the periodic $2\pi$ torus restricted to mean-free shear $\omega(y)$. Its advection vanishes because the velocity is horizontal and $\partial_x\omega=0$. Use period one, viscosity $\nu=-\log q$, $a_k=q^{k^2}$ and the spatially orthonormal modes

$$
 \phi_k(y)=\sqrt{2}\sin(k y+\arcsin a_k).
$$

Actuate by a single shear shape with coefficients $\nu k^2/(1-a_k)$ in those modes. Integrating the held input over a period gives $B=\mathbf1$. On this finite invariant span a single noiseless reading at $y=0$ equals $\sqrt2\,b^\top A x$. For $m$ active modes the unique greedy action is $-\omega(0)/(\sqrt2(m+0.02))$. The probe is a sufficient statistic for that command on this span. The construction is intentionally aligned and makes no claim about a generic noisy probe, an unknown basis, a state outside this span or the Gaussian actuators in the benchmark.

**Two rates.** Use $q=999/1000$, modes 1 and 2 and $x_0=(2/5,-1)$. The effective actuator image is $(1,1)^\top$. The action bound follows from $\|x_t\|\le\|x_0\|$ and $|u|\le\sqrt{2}\|x_0\|/2.02<1$.

| Horizon | Zero cost | Greedy cost | Gain |
|---:|---:|---:|---:|
| 1 | 0.575854 | 0.487809 | +15.2894% |
| 245 | 68.941291 | 68.948689 | −0.0107% |
| 500 | 86.336026 | 89.612458 | −3.7950% |
| 1,031 | 97.067764 | 97.061904 | +0.0060% |
| Infinity | 102.159088 | 97.625124 | +4.4381% |

The exact integer recurrence represents each coordinate over $s_t=5(101\cdot1000^4)^t$ and costs over $100s_t^2$. It verifies positive local savings at all 1,200 checked steps, and exactly two changes of the cumulative sign at 245 and 1,031. The untreated cost at 1,200 exceeds the full infinite greedy cost by more than 0.91. Since the stage costs are nonnegative, no later prefix changes sign. For example, the sum of local savings through 500 is 0.08825 in cost units, whereas true cumulative cost increases by 3.27643. The amount saved locally is a different estimand.

**Three rates.** Take $q=1/2$, modes 1, 2 and 3, and $w=(31,-255,224)/131072$. The initial state is $A^{-1}(I-A^2)w$. Its norm is below one. Direct rational arithmetic verifies the two orthogonality conditions, a strict saving at the first step, and higher cumulative cost at every horizon from two to ten. The first gain is 0.01311%. At three steps it is −0.005565%. For the remaining tail use $\|C\|\le\operatorname{tr}(C)=29189/77312<1/2$. The ratio of the greedy tail upper bound to the untreated tail lower bound is at most 0.583 at ten and decreases thereafter. Thus this same policy loses on **every finite horizon from two onward** although the infinite costs agree. The asymptotic difference becomes arbitrarily small. Floating point differences cannot certify this conclusion.

## 5. Reproduction and interpretation

~~~sh
python scripts/check_wave10_greedy.py
python -m pytest -q tests/test_wave10_greedy.py
~~~

[Exact sign checks and certified bounds](../results/wave10_archive/theory/greedy.json) · [1,200 rounded readouts from the integer recursion](../results/wave10_archive/theory/greedy.csv) · [source](../pde_wm/wave10_greedy.py).

The second implementation integrates the two-dimensional vorticity field on grids of 16 and 32 points per axis with nonlinear Fourier–Galerkin RK4. It obtains the feedback from a single physical grid point and computes the mean squared field in physical space. For the smaller viscosity it uses one and two substeps. For the larger viscosity it uses 128 and 256. No prefix sign differs over the 1,200 and ten checked horizons, respectively. The largest observed absolute differences in gain were below $10^{-8}$ and $5\cdot 10^{-7}$ percentage points respectively. These error checks are specific to the examples.

[Hinze (2005)](https://doi.org/10.1137/S036301290241246X) studies instantaneous Navier–Stokes feedback and stabilization. [Köhler, Zeilinger and Grüne (2023)](https://doi.org/10.1109/TAC.2023.3235244) give stability and performance guarantees for sufficiently long MPC prediction horizons under additional assumptions. Here the **prediction horizon is always one**. The evaluation horizon varies, the benchmark is zero, and even the untreated system is contractive. We claim no priority for instantaneous control, the completion of squares or Lyapunov sums. The decay-count boundary, constructive finite-horizon examples and exactly implementable observation illustrate the specific guarantee under examination. They complement the [universal local criterion](WAVE10_STAGE_BOUND.md) for arbitrary admissible policies.

## 6. Fixed-system refinement

The [finite-horizon proof](WAVE10_HORIZONS.md) shows that with three or more active decay rates every horizon from two onward has a losing direction, with the system fixed. This direction can vary with the horizon. Section 2 gives one state that loses for all sufficiently late finite horizons. Section 4 supplies a specific three-rate system and one state that loses at every finite horizon from two onward.
