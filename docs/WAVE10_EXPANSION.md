# Viscosity does not guarantee contraction between two free trajectories

The [pulse bound](WAVE10_WINDOW_BOUND.md) assumes a nonexpansive zero-input step. The [fixed-rate bound](WAVE10_FIXED_DRIVE.md) needs a contraction on selected pairs, or suitable aggregate inequalities on realized histories. Dissipation of a single flow's enstrophy cannot by itself supply either premise. Here we test the global hypothesis over the actual physical periods, without a time discretization.

## One analytic pair

Use mean-zero vorticity on the $2\pi$ torus with RMS norm. In the spatial convention of the solver let
$$
 v(w)=(\partial_y,-\partial_x)(-\Delta)^{-1}w,\qquad
 \dot w=B(w,w)+\nu\Delta w+F,\qquad B(u,w)=-v(u)\cdot\nabla w.
$$

**Proposition.** Take $0\le\nu\le0.01$. Hold
$F=-A[4\cos(4y+\phi_y)+2\cos(4x+\phi_x)]$ constant in time, with arbitrary phases.
For $X=x+\phi_x/4$, $Y=y+\phi_y/4$ set
$$
 c=-\sin X\sin(2Y),\qquad d=\cos X+\cos(2Y),\qquad w_\pm(0)=c\pm d/2.
$$
The initial distance is one and both initial enstrophies are $1/4$. For $0<t\le0.1$,
$$
 \|w_+(t)-w_-(t)\|>
 \begin{cases}
  1+13t/40 & |A|\le 2,\\
  1+3t/10 & |A|\le 3.
 \end{cases}
$$
This holds for smooth solutions and for exact-time Fourier--Galerkin projection onto any square cutoff $K\ge10$. The same fields work for all the stated amplitudes and viscosities at fixed phases. When $A=0$ and $\nu>0$, both individual enstrophies strictly decrease. In fact the two energies remain equal to each other by translation symmetry, with or without this drive.

At the two experimental periods $0.05$ and $0.1$ the first inequality gives factors above **1.01625** and **1.0325**. A single pair refutes a global hypothesis. These are constructed smooth fields. Neither is asserted to be reachable from the assigned starts or the feedback law. The inequalities give no frequency or gain estimate for the observed trajectories. The numerical time steppers have a separate check below.

## Initial transfer

Translation by $(\pi,\pi/2)$ preserves $F,c$ and negates $d$. Viscosity, advection and square Fourier projection commute with this translation. For the pair $u=w_+$ and $z=w_-$, the first derivative of $\|u-z\|^2/2$ is
$$
 -\langle d,v(d)\cdot\nabla z(0)\rangle-\nu\|\nabla d\|^2
 =3/8-5\nu/2 .
$$
Indeed advection of $d$ by $v(u)$ contributes zero, $B(d,d)=3\sin X\sin(2Y)/2$ and the cross term is $-\langle c,B(d,d)\rangle$. The drive cancels in the difference equation. This derivative alone does not guarantee expansion over the full period.

## A finite-time certificate

We can translate away both phases. Use the exact rational Fourier series of $P_0=c+d/2$ with the convention $e^{i(k_x x+k_y y)}$. Define $P(t)=\sum_{j=0}^4 t^j P_j$. In the following recurrence the coefficients themselves are polynomials in $A$ and $\nu$.
$$
 (j+1)P_{j+1}=\sum_{i=0}^j B(P_i,P_{j-i})+\nu\Delta P_j+\mathbf1_{j=0}F,\qquad 0\le j<4.
$$
The Fourier multiplier for the ordered product of modes $(i,j)$ and $(k,l)$ is $(jk-il)/(i^2+j^2)$ at the sum of their wave vectors. The denominator is nonzero since the fields have zero mean. Substitution gives a residual $R=B(P,P)+\nu\Delta P+F-\dot P$ of orders four through eight. The maximal coordinate frequencies in $P,R$ are 10 and 20. For a projection retaining $P$ the projected residual can only decrease in norm.

Write $e=w_+-P$. Taking the inner product with $e$ removes the term $B(w_+,e)$, while $\|v(e)\|\le\|e\|$ by zero mean. Dropping nonpositive viscous work yields
$$
 \frac{d}{dt}\|e\|\le\|\nabla P\|_\infty\|e\|+\|R\| .
$$
At zero error one may use an upper right derivative or regularize the norm. Orthogonal projection gives the same inequality for Galerkin trajectories. If $\|\nabla P\|_\infty\le M$ and $\int_0^t\|R(s)\|ds\le tL$, the error is at most $te^{Mt}L$. The other initial state has the same bound by translation.

For a reproducible short proof, write a subscript $j,a,b,k$ for the coefficient at $t^j A^a\nu^b e^{ik\cdot x}$ and put $W_{jab}=0.1^j A_{\max}^a 0.01^b$. The following finite sums suffice.
$$
 \begin{aligned}
 M&\ge\sum W_{jab}(|k_x|+|k_y|)|P_{jabk}|,\\
 L&\ge\sum W_{jab}|R_{jabk}|/(j+1),\\
 U&\ge\sum_{j\ge2,a,b}W_{j-1,a,b}|\langle d,P_{jab}-\tau P_{jab}\rangle|.
 \end{aligned}
$$
Here $\tau$ is the translation swapping the two starts. The third inequality bounds the higher orders of the projected separation divided by $t$. The first two follow from the triangle inequality on Fourier coefficients. All nonzero coefficients for phase zero are real. The [rational reader](../paper/wave10/review/expansion.py) computes these sums, checks the cancellation through cubic order and verifies the following rational upper allowances.

| $A_{\max}$ | $M$ | $L$ | $U$ | $e^{M/10}$ at most |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 11 | 0.0018 | 0.011 | $10/3$ |
| 3 | 14 | 0.0036 | 0.011 | 5 |

For $0\le r<1$, $e^{1+r}<3/(1-r)$ by the series for the exponential. Projecting the exact separation on the unit vector $d$ now gives
$$
 \|w_+(t)-w_-(t)\|\ge
 1+t[3/8-5\nu/2-U-2Le^{M/10}].
$$
The two bracketed lower bounds are $0.327$ and $0.303$. This proves the proposition. The estimate does not require convergence of the Taylor series, any assumed decay of higher frequencies, or a numerical integration of the exact solution.

## Numerical checks and scope

A [second program](../scripts/check_wave10_expansion.py) differentiates the flux with full complex FFTs. It reconstructs the residual after translation and advances the pair in each of the six task and solver settings at four amplitudes, once without forcing and three times at nonzero phases. Each number below is the RMS distance at the end of the physical period. All three schemes agree at this displayed precision.

| Task settings | $A=0$ | $A=1.5$ | $A=2$ | $A=-3$ |
| --- | ---: | ---: | ---: | ---: |
| Jets | 1.017640 | 1.017740 | 1.017818 | 1.018041 |
| Turb | 1.037955 | 1.039536 | 1.040764 | 1.044265 |

The [full ledger](../results/wave10_archive/theory/expansion.csv) and [certificate](../results/wave10_archive/theory/expansion.json) distinguish these finite-precision examples from the continuum proof. Tests also compare selected examples with the actual velocity-gradient implementation and the solver's original forcing basis. A different [trajectory audit](WAVE10_SEPARATION_PROTOCOL.md) asks about the pairs reached during feedback.

~~~bash
python -I -S paper/wave10/review/expansion.py
python scripts/check_wave10_expansion.py
python -m pytest -q tests/test_wave10_expansion.py tests/test_wave10_separation.py
~~~

## Context

Growth of differences between fluid trajectories is well established. [Boffetta and Musacchio (2001)](https://doi.org/10.1063/1.1350877) study predictability in a two-dimensional inverse cascade. [Fraternale and colleagues (2018)](https://doi.org/10.1103/PhysRevE.97.063102) study limits on vorticity growth for perturbations to channel flows. Residual estimates for approximate solutions, including checking time polynomials by computer algebra, also have prior art [Morosi, Pernici and Pizzocchero (2014)](https://air.unimi.it/handle/2434/252649). The narrow purpose of this calculation is to test one assumption for the actual period, force harmonics and norm in the comparisons. Neither transient growth nor the underlying proof technique is claimed as new.
