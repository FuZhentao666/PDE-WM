# A conditional finite-time sign test for the first forcing rotation

## Target and data rights

This is an audit on the released v6 jump development data. Each of the three historical fits supplies 64 starts per task. Low and fine grids share assignments. There are 384 distinct task-start pairs and 768 grid-specific replays. Substeps and amplitudes are repeated measurements.

At decision one the paid trajectory takes the stored bounded C proposal. The other trajectory takes zero. Both then use zero through the event after 7 to 12 completed periods. Write $y,z$ for the paid and free fields immediately before the event and $E(x)=\langle x,x\rangle/2$ in the spatial-mean inner product. Given an upcoming constant drive with coefficient vector $v$, let $G_j(v)=E(y_j(v))-E(z_j(v))$ after $j$ RK4 substeps. The question at the event is the sign of

$$
B_j=G_j(bu)-G_j(bu_0).
$$

The two channels of $u_0$ are the previous unit directions. Each channel of $u$ is obtained by rotating its own old direction by an independent admissible angle in $[\pi-a,\pi+a]$, $a=0.4\pi+2\cdot10^{-5}$. The common amplitude $b$ lies in the guarded support $[0.8-2\cdot10^{-6},1.3+2\cdot10^{-6}]$ or half of this interval. The two scenarios share $b$. A positive sign means that rotation increases the pulse-minus-zero energy gap relative to holding the old phases. Both histories incurred the same earlier charges in each scenario. The initial action fee cancels between scenarios.

The result is conditional on two privileged incoming fields, the previous phases, the support and the event occurring now. No observed replacement coefficient enters the interval computation. The event date is extracted using the known development schedule. A sensor controller generally lacks these fields and the date. Only the last substep is a charged period endpoint. A certificate there concerns one physical period, with no implication for the subsequent sum or H500 policy gain. The held comparator receives the replacement amplitude. Holding the entire original drive throughout an episode changes the histories and the estimand.

## Implementation and reconstruction

1. [Replay](../paper/wave10/review/risk_rkreplay.py) reads the complete, released rosters, checks attempt receipts, outcome hashes, model identity metadata, all Linux input hashes and the full start-level identities. In v6 no incoming paired fields were archived. A separate CPU flux-divergence integrator reconstructs them in complex128 using the exact stored first command. It checks every pre-event energy, action fee, local and cumulative paid gap, separation and four forcing projections. Repeated padding epochs in the original ledger are excluded from the pre-event sum.
2. [One-step audit](../paper/wave10/review/risk_rkguard.py) propagates the two fields separately over one substep. It uses a checked radix-two transform and a simple global bilinear bound.
3. [Work audit](../paper/wave10/review/risk_rkcert.py) encloses the paired RK4 energy response after each substep on both grids. It uses a localized residual bound and the signed energy work of the reference stages. Its read path accepts just the two incoming fields, old drive and solver settings. This is the primary finite-period computation.
4. [Independent diagnostic](../paper/wave10/review/risk_rkbound.py) uses SciPy FFTs in an advective formulation, either a terminal Gram-matrix or a corrected energy-work enclosure, and a fixed numerical guard. It then opens the outcome file and integrates the four scenarios using [the independent flux implementation](../paper/wave10/review/risk_impulse.py). The checks include the instantaneous right-hand side, all substeps and all eight individual endpoint energies. Diagnostic arithmetic has no directed-rounding claim.
5. [Report](../paper/wave10/review/risk_rkreport.py) checks the entire expected chunk roster, input lineage, both audited intervals, the diagnostic and all comparators. It links compact data back to the [original archived starts](../results/wave10_risk/jump/) by job, source, receipt, event time and actual one-period contrast.

The incoming state of the mathematical claim is the real Fourier polynomial represented by the recorded CPU coefficients. The audited code chooses positive horizontal frequencies and the positive vertical half of the horizontal-zero column, and fills their conjugates. This convention removes tiny Hermitian discrepancies. It does not propagate an enclosure from the original random draw through the pre-event integration. The GPU run, continuum PDE and alternative discretizations are separate numerical targets.

## Why a finite rotation can have a definite sign

Write $\dot x=Lx+N(x,x)+Fv$, with $L=\nu\Delta$ and $N(x,y)=-P(u(x)\cdot\nabla y)$ on the retained square $0<|k|_\infty\le K$. The two force channels are on $|k|^2=16$. Their directional norms are $\sqrt8$ and $\sqrt2$, so $\|Fv\|\le\sqrt{10}b$. All inner products use full Fourier norms or the equivalent weighted real transform. With $n>3K$, projected quadratic products on the collocation grid have no retained alias. In particular $\langle e,N(x,e)\rangle=0$ in the exact map.

Let $k_*=\sqrt2K$, $\lambda=2K^2/\mathrm{Re}$ and $\beta=k_*\sqrt{\tfrac12\sum_k |k|^{-2}}$. Cauchy in any physical velocity direction and square symmetry give $\|N(a,b)\|\le\beta\|a\|\|b\|$. The norm of $e\mapsto N(e,X)$ admits a more useful local bound

$$
\gamma_X=\min_{1\le l\le25}
\sqrt{\tfrac12\sum_{0<|k|^2<l}|k|^{-2}\,\|\nabla X\|_2^2+
\|\nabla X\|_\infty^2/l}.
$$

The low velocity modes use the directional Cauchy bound, and the high velocity modes have operator norm at most $1/\sqrt l$. Combine the two orthogonal input norms by Cauchy. The suprema need only cover the dealiased product grid. Consequently $\|N(X,e)+N(e,X)\|\le M_X\|e\|$ with $M_X=k_*\|u(X)\|_\infty+\gamma_X$. This argument allows local expansion.

### Affine reference and coupled residuals

Each history has stored affine coefficient fields $X(v)=Y+Uv$ and affine stage slopes $\widehat K_i(v)$. The slopes approximate the constant and linear terms of the RHS. Define the ideal reference stage $\bar X_i=X+h\sum_{j<i}a_{ij}\widehat K_j$ using the stored slopes in exact arithmetic. Write $e_i$ for the true RK stage minus $\bar X_i$, $H_i$ for the true slope minus $\widehat K_i$, and

$$
C_i(v)=L\bar X_i+N(\bar X_i,\bar X_i)+Fv-\widehat K_i.
$$

In exact affine propagation $C_i=N(U_i v,U_i v)$. The implementation bounds its norm by forming the four diagonal and six mixed quadratic terms on the physical grid, splitting the symmetric quadratic tensor into two diagonal $2\times2$ blocks and one cross block, then summing their Frobenius norms times $b_{\max}^2$. Orthogonal projection is contractive. Use the same operations on the paired difference and consecutive stage differences before taking norms. The roundoff budget below adds a slope discrepancy to these bounds.

Use $r_i\ge\|e_i\|$, $c_i\ge\|C_i\|$. Suppress $i$ when unambiguous. The residual equation yields

$$
m=(\lambda+M_{\bar X}+\beta r)r+c\ge\|H\|,
\qquad w=(\gamma_{\bar X}r+c)r\ge\langle e,H\rangle.
$$

For the difference $d=y-z$ the subscripts refer to differences of corresponding variables. Expanding $N(e_y,e_y)-N(e_z,e_z)=N(e_d,e_y)+N(e_z,e_d)$ gives the paired versions

$$
A=M_{\bar X_d}r_z+c_d,\quad
m_d=(\lambda+M_{\bar X_y}+\beta(r_y+r_z))r_d+A,\qquad
w_d=((\gamma_{\bar X_y}+\beta r_y)r_d+A)r_d.
$$

One may also cap $m_d$ at $m_y+m_z$. For each stage bound $r_i$ by the incoming radius plus $h\sum_{j<i} a_{ij} m_j$. The vector norm of an affine object is bounded by its constant norm plus the sum of its two column-block Frobenius norms times $b_{\max}$.

For a pair of consecutive stages use a prime for the preceding value, and let $p$ bound $\|e-e'\|$. For stages 2, 3 and 4 respectively one can take $h m_1/2$, $h\|\Delta H_2\|/2$ and $h(\|\Delta H_3\|+m_3)/2$ using upper bounds on all RHS quantities. Put $T=2\beta\|\bar X-\bar X'\|$. Consecutive slope differences satisfy

$$
\|\Delta H\|\le(\lambda+M_{\bar X}+\beta(r+r'))p+Tr'+\|\Delta C\|.
$$

For the coupled difference the corresponding RHS is

$$
(\lambda+M_{\bar X_y}+\beta(r_y+r'_z))p_d+
(M_{\bar X_d}+\beta r_d)p_z+\beta r'_d p_y+
T_y r'_d+T_d r'_z+\|\Delta C_d\|.
$$

These inequalities follow by adding and subtracting the two mixed bilinear products. Each can be capped by the triangle inequality from adjacent slopes.

### The RK4 identity and the charged polynomial

Let $b_{\rm RK}=(1,2,2,1)/6$ be the integration weights. For a generic RK update $x^+=x+h\sum b_i K_i$,

$$
\|x^+\|^2=\|x\|^2+2h\sum_i b_i\langle x_i,K_i\rangle+h^2 K^\top D K,\qquad
D=b_{\rm RK}b_{\rm RK}^\top-\mathrm{diag}(b_{\rm RK})A-A^\top\mathrm{diag}(b_{\rm RK}).
$$

Here matrix products contract field inner products. Since $D\mathbf 1=0$, write $K^\top D K=(\Delta K)^\top D_* \Delta K$ on the three consecutive differences. Direct multiplication gives

$$
D_*=\frac1{36}\begin{pmatrix}1&-3&-1\\-3&-3&-3\\-1&-3&1\end{pmatrix},\qquad
\mathrm{spec}(D_*)=\{-1/6,1/18,1/12\}.
$$

Apply this identity to the residual. With $s_H^2=\sum_{i=2}^4\|\Delta H_i\|^2$, the squared terminal radius is at most $r_0^2+2h\sum b_iw_i+h^2s_H^2/12$ before rounding the updated reference. Take the smaller of this norm bound and the direct triangle estimate.

For the true energy identity, transport vanishes in each stage inner product. Build a quadratic polynomial by accumulating $h\sum b_i\langle X_i,L X_i+Fv\rangle$ on the stored affine stages and the exact reference defect $h^2(\Delta\widehat K)^\top D_* \Delta\widehat K/2$. Subtract the free polynomial from the paid polynomial. For stage error radii $r$ relative to the stored stages, the error of the paired work in the quadrature is bounded by

$$
(\sqrt{10}b_{\max}+2\|L X_y\|+\lambda(r_y+r_z))r_d+2\|L X_d\|r_z.
$$

Indeed the linear terms in the errors are $\langle e_d,2 L X_y+Fv\rangle+2\langle e_z,L X_d\rangle$, and the quadratic term is $\langle e_d,L(e_y+e_z)\rangle$. Write $s_{\widehat K}$ for the norm of the consecutive reference slope differences. Using $\|D_*\|=1/6$ gives the following bound for the remaining paired defect

$$
\frac{h^2}{6}\left(s_{\widehat K_y}s_{H_d}+s_{\widehat K_d}s_{H_z}
+\frac12(s_{H_y}+s_{H_z})s_{H_d}\right).
$$

Accumulate the nonnegative work and defect allowances for each amplitude range. The reference polynomial is formed from pre-event fields alone. Its constant term cancels exactly between scenarios.

### Directional support

For one channel write the linear coefficient in the old phase frame as $(c,d)$. The new unit vector lies in $x^2+y^2\le1$, $x\le-c_*$ with $c_*=0.30899<(\sqrt5-1)/4-2\cdot10^{-5}\le\cos a$. For any $\mu\ge0$,

$$
c x+d y\le\sqrt{(c-\mu)^2+d^2}-\mu c_* .
$$

Use $\mu=\max(0,c+c_*|d|/\sqrt{1-c_*^2})$. A rounded feasible multiplier is still valid. Apply the bound to the negated coefficient for the lower end. Subtract $c$ per channel for the old phase, sum channels and take the outer interval over the two amplitude endpoints. In the quadratic term $v^\top Qv$, remove the isotropic part of each diagonal $2\times2$ block since it cancels between scenarios. The remaining contribution in absolute value is at most $b_{\max}^2(2\|Q\|_F+|u_0^\top Q u_0|)$. Add twice the accumulated residual allowance because there are two scenarios. A strictly positive lower bound or strictly negative upper bound decides the sign. All intervals touching zero abstain.

If the two pre-event histories coincide, every exact contrast vanishes. If the separation on the forcing shell is in quadrature to the old phase, rotations with opposite sines give opposite signs. On that shell the projected transport vanishes because vorticity is proportional to the stream function. For initial difference $\delta$, $a_0=16/\mathrm{Re}$ and $q=\sum_{j=0}^4(-a_0h)^j/j!$, the exact RK4 answer after $m$ substeps is

$$
B_m=q^m (1-q^m)\langle\delta,Fb(u-u_0)\rangle/a_0.
$$

This supplies both nonempty and necessarily undecidable deterministic tests.

## Numerical scope and error accounting

The inequalities above are real-arithmetic statements about the finite Galerkin RK4 map. The two audit implementations add forward roundoff allowances under the following arithmetic model. This is a conditional numerical audit. There is no formally verified library or hardware-level certificate.

* Binary64 nearest rounding is assumed for the individual real operations, square roots and complex components, with ordinary serial or pairwise sums and without reassociation that changes the algorithm. Unit roundoff is $2^{-53}$. The final endpoints are moved outward by one representable number after adding the analytical allowances. This last operation alone would not cover a computation performed in floating point.
* The supported grids have $n\le128$, a power of two, $4\le K\le42$, $3K<n$, $100\le\mathrm{Re}\le1000$, $h\le0.0051$ and at most 80 substeps. The work audit rejects affine coefficient norm sums above 128 and slope sums above 20,000. The one-step audit allows slope sums up to 100,000. Norm sums weight each nonconstant column by its maximum absolute drive coefficient. The amplitude interval is widened to $[0.799997,1.300003]$ before applying the scale. Failing range, input identity, recurrence or reference checks stops reduction.
* A self-contained radix-two transform avoids depending on a vendor FFT error model. Each real and imaginary twiddle component is checked within $2^{-52}$ of its target by exact integer half-angle enclosures at scale $2^{160}$. Each butterfly combines an approximate complex multiplication and two additions. Relative to its Euclidean operator norm $\sqrt2$, a $32u$ error budget per layer follows from the twiddle discrepancy and at most four products and four sums per output pair, with $u=2^{-53}$. Fourteen layers, physical multiplier formation and derivative multiplication fit within $\eta=2^{-42}$ in spatial RMS against the input Fourier norm, with the corresponding derivative gain for gradients. Synthesis is unscaled and analysis divides by the exact power $n^2$. Packing the two velocity components into one complex field uses the exact complex multiplier of magnitude $1/|k|$ before rounding. The gradient multiplier has magnitude $|k|$. The separate-component one-step version bounds each multiplier by $1$ and $K$.
* To bound products, use grid sup error at most $n$ times RMS error, true velocity sup at most $4\|X\|$, and per-component gradient norm at most $K\|X\|$. For affine norm sum $S$, the per-stage absolute allowance for all computed quadratic and affine advection coefficients together is $4\eta(n+10)K S^2$. Indeed each component product contributes at most $(n+4+n\eta)\eta K S^2$ for perturbed factors before pointwise arithmetic. The two component sums, inverse projection, cross-term accumulation and Hermitian symmetrization fit the remaining slack. Weighted sums of ordered input-column norm products equal $S^2$. Damping and exact sparse forcing use an additional $\eta(8+\lambda S)$.
* The work audit reserves $\sigma=2^{-36}$ for evaluating an affine RK combination, and $2\sigma$ for a paired difference. In these combinations each weighted term has norm sum at most $0.0051\cdot20000$, the base is below 128, and even 32 elementary rounding errors on the sum of their magnitudes are below $\sigma$. The slope discrepancy additionally covers $\sigma(\lambda+\beta(2S+\sigma))$. Changes between paired and adjacent stages add the corresponding allowances. For the gradient and velocity norm estimates add $10^{-5}$ and $10^{-6}$, respectively, covering the transform error in grid sup norm and the stage discrepancy. For example $128\sqrt2\cdot42(128\eta+\sigma)<10^{-5}$. The separate one-step implementation uses $2^{-34}$ for the larger update range, and the global nonlinear constant $6K$.
* Squared norms and dot products sum at most 16,384 real mode contributions. A factor $1+2^{-36}$ on nonnegative norms or the corresponding absolute inner-product error against the two factor norms exceeds the standard $\gamma_{2n^2+8}=(2n^2+8)u/(1-(2n^2+8)u)$. The work audit inflates scalar bounds by $1+2^{-30}$, and adds $2^{-30}S(\lambda S+8)$ per history and unit quadrature weight for the work matrices. It adds $2^{-30}h^2$ times the sum of squared consecutive reference slope majorants for the defect matrices. These budgets cover the weighted contractions and up to 80 accumulation steps. In the defect allowance one may use $\||D_*|\|_2\le1/4$ and the four-column absolute norm sum bounded by $\sqrt2$ times its block-Cauchy counterpart. Additive floors of $10^{-120}$ or $10^{-100}$ in norm majorants dominate underflow at these dimensions. The final angular and matrix arithmetic has absolute allowance $2^{-32}$, with total absolute nonconstant polynomial coefficients checked below 4 and old channel lengths between 0.7 and 1.4.
* The work audit sets the remaining intervals to the entire line for an amplitude if a preceding scalar state radius exceeds 4096. It keeps every earlier substep and the other amplitude. This rule prevents floating overflow of the bounding recurrence. Such an abstention does not indicate a failed physical trajectory.

The [tests](../tests/test_wave10_risk_rkbound.py) include the shell identity, the quadrature counterexample, zero separation, a 60-digit direct convolution on a nonshell field with two RK4 updates, analytical matrix eigenvalues, supported arc boundaries, transformation signs, full-bank extraction with deterministic fixtures, altered inputs, corrupt output, replay accounting and unbounded intervals.

## Development findings

All 12 original Linux input and record identities matched. The worst absolute discrepancy during independent pre-event replay was $2.843\cdot10^{-14}$ or less. The largest canonical coefficient adjustment was $6.051\cdot10^{-16}$. The largest reference rate or endpoint energy difference was below $8.0\cdot10^{-15}$. Comparing the one-period contrasts directly with the public reduction gave a maximum difference of $5.330\cdot10^{-15}$ or less. These numerical agreements are separate from the conditional enclosures.

Every row uses all 192 cases for its task and grid. The first five count columns give decisions at full amplitude. The final count is the same one-period work rule after scaling both drives by one half. The median width is for the full-amplitude, one-period work range in absolute energy units.

The v6 trajectories were already public and the fast diagnostic had been inspected when the work audit was implemented. These counts and the paired amplitude analysis are development results. The command sequence below separates the pre-event calculations from the outcome comparison for reproduction and later reuse.

| Task | Grid | Original instantaneous rule | Standalone first substep | Work first substep | Work half period | Work one period | Work one period at half amplitude | Median width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turb | 64 | 111 | 96 | 112 | 111 | 55 | 89 | 0.01494 |
| Turb | 128 | 111 | 108 | 112 | 110 | 34 | 65 | 0.02198 |
| Jets | 64 | 114 | 96 | 118 | 119 | 120 | 120 | 0.006365 |
| Jets | 128 | 114 | 114 | 119 | 119 | 120 | 120 | 0.006365 |

Across 57,600 case-substep-amplitude comparisons there were zero interval misses. Of these intervals, 31,322 excluded zero. No certified sign was wrong on its own substep. Seven intervals were the full real line, all on Turb fine at full amplitude, fit 2, zero-based start 2, substeps 74 through 80. Every case remains in the denominator. The three fit-level counts at full-amplitude period end were 16, 18, 21 for Turb low, 9, 10, 15 for Turb fine, and 43, 35, 42 for each Jets grid. There were no invalid original cases or alarms. These are descriptive counts for three development fits. No within-fit independence or nominal frequentist coverage follows.

At matched physical times, neither the observed signs nor the shared strict decisions disagreed across grids at the first low substep, half period or endpoint. The 34 fine Turb endpoint decisions were all among the 55 coarse decisions. The difference in coverage coexists with agreement of measured signs. Larger retained wave numbers increase the worst-case propagation constants. This observation alone cannot attribute the difference to discretization error. The standalone and work constructions also differ, so their decision counts are reported separately.

The fast diagnostic classified 35 Turb fine endpoint cases at full amplitude. The work implementation with a separate arithmetic analysis kept 34. Specifically fit 1, zero-based start 57 had diagnostic upper endpoint $-3.884\cdot10^{-6}$ and audited work upper endpoint $+3.441\cdot10^{-7}$. The latter abstains. The two methods use different energy and support calculations. A difference in their verdicts does not isolate a single source of numerical error.

One diagnostic chunk of four fine Turb cases originally stopped on floating overflow of a scalar residual bound. The recovery used unchanged inputs and precision, added the whole-line convention and replayed that chunk. The reducer verified that all other completed chunks stayed below the exhaustion condition before every update. [The compact ledger](../results/wave10_risk/rkbound/starts.json) preserves both diagnostic source hashes, the recovered chunk and the seven exhausted work intervals. The checked-radix work pass completed on all 192 chunks.

### A paired amplitude prediction

The [amplitude check](../paper/wave10/review/risk_rkscale.py) uses the same two directions and the same underlying $b$ in both comparisons. Write

$$
B(1)=L+Q+e_1,\qquad B(1/2)=L/2+Q/4+e_{1/2}
$$

for the shared unknown linear and quadratic contrast terms at a fixed substep. If $L\in[\ell,u]$, $|Q|\le q$ and $|e_s|\le r_s$ from the two work enclosures, then

$$
B(1)-B(1/2)\in[\ell/2,u/2]\ \pm\left(3q/4+r_1+r_{1/2}\right),
\qquad
|B(1/2)-B(1)/2|\le q/4+r_1/2+r_{1/2}.
$$

The first interval and the half-amplitude interval excluding zero on the same side suffice for a strict same-sign reduction of the absolute rotation effect. The implementation includes an extra numerical guard. This prediction uses shared phases. Independent draws at the two amplitudes invalidate the cancellation. Reduced magnitude of a negative contrast means losing some benefit, so it cannot be uniformly described as improved control.

This additional contrast was derived during development. It guaranteed a strict same-sign reduction in 14,334 of 28,800 paired substep cases. The endpoint counts at Turb low and fine were 37 and 14 of 192, respectively, and 120 of 192 on each Jets grid. There were zero wrong decisions. All 28,800 realized pairs showed this strict ordering, including the unresolved cases. This is a property of the measured draws. The guarantee over the whole support applies only to decided cases. The median absolute departure from exact halving at one period was $1.36\cdot10^{-7}$ and $1.37\cdot10^{-7}$ on Turb low and fine, respectively, and about $9.09\cdot10^{-10}$ on each Jets grid.

### Counterevidence at later charges

Reusing the one-period full-amplitude direction for the **sum over eight periods** gave six errors among 55 decisions on Turb low, one among 34 on Turb fine, and three among 120 on each Jets grid. These are extrapolation failures. The original instantaneous rule has different coverage, so raw error totals from differently sized decision sets are not a matched performance comparison.

The absolute-order prediction also cannot be applied to arbitrary longer sums. In the original [jump archive](../results/wave10_risk/jump/starts.npz), take zero-based job indices 4 and 10, start 53. These are the same Turb assignment, switch after nine periods and exactly the same eight-dimensional command. The first-period pair of full and half rotation contrasts on the low grid is about $(-0.002823,-0.001411)$. The cumulative eight-period pair is $(+0.0000719,-0.000621)$ on the low grid and $(-0.000856,-0.001033)$ on the fine grid. In both cases the smaller amplitude produces the larger absolute cumulative effect. Only one grid shows a sign reversal. The one-period strict amplitude rule abstained on this start. The example can be reproduced with `np.load("results/wave10_risk/jump/starts.npz")["next_excess"][[4, 10], :, :, 53]`.

### Audit outputs and budget

* [Decisions by fit, grid and substep](../results/wave10_risk/rkbound/counts.csv) include median and upper empirical 90th percentile widths. [Matched grids](../results/wave10_risk/rkbound/paired.csv) compare equal physical times. [Transfer](../results/wave10_risk/rkbound/transfer.csv) uses the archived future charges only after the period-level test.
* [Per-start intervals](../results/wave10_risk/rkbound/starts.npz) store six selected endpoints, signed decisions and observed signs for every substep, the original direction, switch and replay errors. The two sign arrays use $-2$ only for unused padding. The six slots are first, second, fourth, eighth, half-period and end, in that order for every grid. The [amplitude summary](../results/wave10_risk/rkbound/scale.csv), [paired bounds](../results/wave10_risk/rkbound/scale.npz) and [metadata](../results/wave10_risk/rkbound/scale.json) use the same rows.
* The stored successful chunk times sum to 607.3 worker-seconds for replay, 115.7 for the standalone check, 4197.5 for the work audit and 2011.0 for the faster enclosure plus independent flux validation. These are single-threaded elapsed times within successful CPU workers and exclude startup, scheduling, extraction, reductions and the failed attempt. No accelerator was used. Linear scaling at the same grid and task mix gives roughly 5.1 worker-hours for 2,048 pairs, or 31 minutes with ten workers before overhead.

## Reproduction and interface

Use Linux CPU workers with one numerical thread each, the original v6 project sources and the new review modules in an isolated directory. Reserve the working directory for audit outputs only. The original source revision is f1727f33ff54df8ffa02b8fcd25ad2ad4dc76b20. Set REVIEW to the directory containing these review scripts and risk_impulse.py. The commands below run the current overflow-safe implementation on every case.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
export PYTHONPATH="$PINNED_PROJECT:$REVIEW"
python -B "$REVIEW/risk_rkreplay.py" replay --prepare "$RELEASED_V6"
python -B "$REVIEW/risk_rkreplay.py" replay --chunks 4 > assignments.txt
mkdir replay/first replay/multi replay/flux
xargs -a assignments.txt -n3 -P10 python -B "$REVIEW/risk_rkreplay.py" replay --part
xargs -a assignments.txt -n3 -P10 python -B "$REVIEW/risk_rkguard.py" replay replay/first --part
xargs -a assignments.txt -n3 -P10 python -B "$REVIEW/risk_rkcert.py" replay replay/multi --part
xargs -a assignments.txt -n3 -P10 python -B "$REVIEW/risk_rkbound.py" replay replay/flux --part
python -B "$REVIEW/risk_rkreport.py" replay --size 4 --out compact
python -B "$REVIEW/risk_rkscale.py" replay compact --size 4
python -B "$REVIEW/risk_rkreport.py" compact --public "$RELEASED_COMPACT_JUMP" --transfer compact/transfer.csv
```

The [released-bank interface](../paper/wave10/review/risk_rkverify.py) also accepts the newer full-bank protocol. The in-memory call is `split_record(c, input_bank(c), records, summary)` with the unmodified jump configuration, actual stored first action in `records["action"]` and unmodified CPU tensor dictionary. It verifies the original 256 by 500 input assignment, its subset proof and every saved tensor hash. The original job has horizon 20 and either 256 starts on low or 16 on fine. It extracts the first 16 on each grid only **after** the bank draw. The return values are source arrays for independent reconstruction and a separate outcome dictionary. Pass `prepare_released(folder, jobs, revision, blocks=32)` a fully receipt-checked and released list of jump trials to create the immutable audit ledger. It requires exactly 32 paired refits per environment, 128 jobs and 2,048 grid-specific state pairs by default.

An equivalent CLI follows. Use it only after the complete collection has been released by its own protocol. No fresh confirmation file was accessed in this development audit.

```sh
export PYTHONPATH="$RELEASED_PROJECT:$REVIEW"
python -B "$REVIEW/risk_rkverify.py" paired --released "$RELEASED_FOLDER" --revision "$RELEASED_SHA"
python -B "$REVIEW/risk_rkverify.py" paired --chunks 4 > paired-jobs.txt
xargs -a paired-jobs.txt -n3 -P10 python -B "$REVIEW/risk_rkverify.py" paired --part
python -B "$REVIEW/risk_rkreport.py" paired --size 4 --out paired-compact
python -B "$REVIEW/risk_rkscale.py" paired paired-compact --size 4
```

Both work and standalone first-step audits run before the flux validator opens the outcome file in each chunk. Repeating a completed chunk verifies its receipts and reuses the existing files. A missing or corrupted record fails closed. The old v6 and future input paths are distinct because shrinking a random draw to 16 by 20 changes the assignment. The numerical routines themselves never call the random sampler.

From the project root, run `python -B -m pytest -q -p no:cacheprovider tests/test_wave10_risk_rkbound.py`. Torch is needed for the deterministic bank fixtures and for extracting original records. Worker chunks use NumPy and SciPy.

The pre-existing flux solver had CRLF line endings in the pinned Linux source archive and LF in the local working copy. Their LF-normalized SHA-256 digests both equal 922a4e56787ca5df46601f04132e562673fbfc4e614c92718b1efcceefd8d6fb. The ledger stores the actual bytes used on Linux.

All 15 new tests passed locally and the combined run with resolution, jump and impulse passed all 37 tests. The Linux v6 environment passed all 13 numerical and replay tests run there. The two bank-interface fixtures ran locally with the newer input-bank source since it did not exist in the frozen v6 code. The Windows development environment combined a Conda NumPy installation with Torch from a separate virtual environment. Two joint test invocations aborted in NumPy linear algebra. Using `MKL_THREADING_LAYER=SEQUENTIAL` in the test process resolved the runtime conflict. The Linux CPU experiment did not encounter it.
