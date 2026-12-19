# Exact finite-horizon cost of greedy control under transport

For each length $H$, the sharp worst-case ratio to doing nothing is

$$
K_H=\frac{(H+1)^2}{4H}
$$

for exact greedy control of unforced linear contractions. The upper bound allows time variation, multiple actuators, quadratic effort and hard action limits. The lower examples need only a fixed normal strict contraction, one actuator, a positive effort price and no clipping. An advected viscous shear with one noiseless point measurement approaches the same supremum. The sharp [self-adjoint result](WAVE10_RATIO.md) is very different. Even normality, meaning that a fixed operator commutes with its adjoint, cannot replace self-adjointness there.

## What is being maximized?

Take real Hilbert space states $x_t$, fixed exogenous linear maps $A_t$ with $\|A_t\|\le1$, $y_t=A_t x_{t-1}$ and $x_t=y_t+B_t u_t$. Charge $\ell_t=\|x_t\|^2/2+e_t$, $e_t=u_t^\top R_t u_t$, $R_t\succeq0$. There is no additive drive. The untreated path uses the same $x_0$ and $A_t$ throughout. Use a one-step minimizer over any feasible set containing the segment from zero to the chosen input. A sufficient condition for the comparison is just

$$
 \|x_t\|^2+2e_t\le \langle x_t,y_t\rangle. \tag{1}
$$

Indeed differentiating the stage objective along $\alpha u_t$ from the left at $\alpha=1$ gives $\langle x_t,B_t u_t\rangle+2e_t\le0$. This also allows an exact line search along a proposed direction. Mere improvement over zero at the current state need not give (1).

For every path satisfying (1), $J(H)=\sum_t\ell_t\le K_H J_0(H)$. This inequality covers zero reference cost. For positive references $K_H$ is the least possible factor for each $H$, taking the supremum over systems and initial conditions. The plant may depend on $H$. The limiting example keeps a unit effective input and lets the positive effort price decrease. It does not assert the same sharp constant at a fixed price and fixed input norm.

## Proof by the energy lost at each future step

At decision $t$ write $h=H-t+1$. To a trial successor $v$ assign a free path $v_1=v$, $v_{k+1}=A_{t+k}v_k$ for $1\le k<h$. Form $h$ linear maps on $v$ by

$$
 D_{t,k}v=(I-A_{t+k}^* A_{t+k})^{1/2}v_k\quad(k<h),
 \qquad D_{t,h}v=v_h .
$$

Their squared norms are the successive losses of squared norm and the final remainder. Consequently

$$
 \sum_{k=1}^h\langle D_{t,k}x,D_{t,k}y\rangle=\langle x,y\rangle,\qquad
 \sum_{k=1}^h k\|D_{t,k}v\|^2=\sum_{k=1}^h\|v_k\|^2 .
$$

The first identity follows from telescoping and polarization. When starting one step later, $D_{t+1,k-1} A_{t+1}v=D_{t,k}v$ for $k\ge2$. No commutativity is used.

Define $W_t(v)=\sum_{k=1}^h w_{t,k}\|D_{t,k}v\|^2$ and use the following weights and multipliers.

| Decision | $w_{t,k}$ | $\lambda_t$ |
| --- | --- | --- |
| $t=1$ | $K_H k$ | $H+1$ |
| $t\ge2$ | $(h+1)k/(k+1)$ | $2h$ |

Set $W_{H+1}=0$ and take index-zero weights to be zero. In the following expression $w_{t+1,k-1}=h(k-1)/k$ also at $k=1$. Direct substitution gives

$$
 (\lambda_t-1)-w_{t+1,k-1}-\frac{\lambda_t^2}{4 w_{t,k}}
 =
 \begin{cases}
 0 & t=1,\\
 (h-k)/((h+1)k) & t\ge2 .
 \end{cases} \tag{2}
$$

Since $\lambda_t\ge1$, (1) gives $2\ell_t\le\lambda_t\langle x_t,y_t\rangle-(\lambda_t-1)\|x_t\|^2$. In the $k$th component apply
$\lambda\langle X,Y\rangle\le w\|Y\|^2+\lambda^2\|X\|^2/(4w)$
with $X=D_{t,k}x_t$, $Y=D_{t,k}y_t$. Equation (2) and the shift identity imply

$$
 2\ell_t+W_{t+1}(y_{t+1})\le W_t(y_t).
$$

The terminal term is interpreted as zero at $t=H$. Summation gives $2J\le W_1(y_1)=2K_HJ_0$, as claimed.

## A normal operator and one input suffice

Let $f$ be a unit fast coordinate orthogonal to a slow subspace. In the limit the plant kills $f$ and acts by an orthogonal shift $S$ on the slow subspace. Choose a slow unit vector $s$ with $s^\top S^j s=0$ for $1\le j<H$, for instance the first basis vector of an $H$-cycle. Let $b=(f-s)/\sqrt{2}$. Start the calculation on the first free successor $y_1=f+s/H$.

With no effort price the first greedy step projects out $b$, leaving $x_1=a(f+s)$ with $a=(H+1)/(2H)$. The other steps have zero action by shift orthogonality. Their successors are $a S^{t-1}s$. Thus

$$
 2J_g=(H+1)a^2,\qquad 2J_0=1+1/H,\qquad J_g/J_0=K_H .
$$

A zero fast eigenvalue cannot generate the chosen first free successor. Use instead the invertible normal operator $A_\epsilon=\operatorname{diag}(\epsilon,(1-\epsilon)S)$ and penalty $\epsilon u^2$ for $0<\epsilon<1$. Start at $A_\epsilon^{-1}y_1$. Each finite trajectory depends continuously on the plant and price when written from $y_1$, including the minimizing command $-b^\top y/(1+2\epsilon)$. The ratio converges to the value just calculated. Scaling the initial state to unit norm does not change it and keeps $|u_t|<1$. Each finite plant is a strict contraction. For $H=1$ equality is also possible directly with an initial free direction orthogonal to the actuator.

At a fixed price $\rho>0$ and unit effective input the same limiting experiment leaves slow amplitude $1/H+(1-1/H)/(2(1+2\rho))$. Consequently the supremum at that price is at least linear in $H$, with lower asymptotic slope $1/(4(1+2\rho)^2)$. Only the first intervention is needed in the limit. It transfers energy out of the rapidly lost coordinate into a slowly decaying packet transported away from the actuator.

## A measured advected shear

Consider a periodic two-dimensional incompressible shear with velocity $(V(y,t),U)$ and constant transverse mean $U$. For mean-free vorticity $\omega(y,t)$ the only remaining advection is $U\partial_y\omega$. Thus

$$
 \partial_t\omega + U\partial_y\omega=\nu\partial_{yy}\omega+g(y)u_t
$$

is exact on this invariant subspace, with constant command over each period of length one. Score vorticity in spatial mean square. The uniform transverse velocity has no vorticity and is present without an external drive. In particular this example allows nonzero mean velocity, which a vorticity solver fixing that mean to zero would omit.

For fixed $H$ take $L=\lceil H/2\rceil$ and $U=\pi/(2L)$. Use orthonormal cosine and sine pairs at $k_j=2j-1$, $1\le j\le L$. Write $S_j$ for the rotation through $k_j U$, $q_j=\exp(-\nu k_j^2)$, $S=\bigoplus S_j$ and $e_c=(1,0)^\top$. The free map on a pair is $q_j S_j$. Add a unit fast mode $f(y)=\sqrt{2}\cos(Ky+\phi)$ with $K=4Lr$, $r$ a positive integer. It returns to its original phase each period and decays by $d=\exp(-\nu K^2)$. Define

$$
 Z=\bigg(\sum_j q_j^{-2}\bigg)^{1/2},\qquad s_{\nu,j}=-q_j^{-1}S_j e_c/Z,\qquad
 b=(f-s_\nu)/\sqrt2,\qquad \cos\phi=d Z .
$$

Use parameters with $dZ\le1$. Under the real cosine-sine coefficient convention $a+ic$ for $\sqrt2(a\cos ky+c\sin ky)$, choose the held profile at each frequency by

$$
 g_k=b_k\,\frac{-\nu k^2+i k U}{\exp(-\nu k^2+i k U)-1}.
$$

This integrates exactly to $b$. Both fast quadratures are allowed in the held input. The sampled fast state stays in the single direction $f$. For all sampled states on the designated subspace,

$$
 b^\top A x=\frac{1}{\sqrt2}\left(d x_f+\frac{1}{Z}\sum_j x_{j,\cos}\right)=\frac{\omega(0)}{2 Z} .
$$

Therefore one fixed point supplies the exact greedy scalar for the command $-\omega(0)/(2Z(1+2\rho))$. The phases have been designed for this purpose.

To take the limit set $\nu=1/((4L)^2 r)$ and let $r\to\infty$. Then $d=e^{-r}\to0$, $q_j\to1$, and $s_\nu\to s$. The fast coordinate may be identified with the coefficient of $f$ at each $r$. For $1\le m<H$,

$$
 s^\top S^m s = \frac1L\sum_{j=1}^L\cos((2j-1)m\pi/(2L))=0
$$

by the finite cosine sum. Taking $y_1=f+s_\nu/H$ and $\rho=1/r$ now yields the same sharp ratio by finite-dimensional continuity. The held profile can have large norm, the fast spatial frequency grows, and normalizing $x_0$ can make untreated cost small. This is a supremum construction under a charge on the command. No uniform bound on the norm or bandwidth of the held profile is imposed.

## What the factor means

The constant is the classical [Kantorovich factor](https://doi.org/10.1016/j.laa.2005.03.022) at spectral endpoints 1 and $H$. In the limiting example, the first step on the span of $f,s$ projects onto $(f+s)/\sqrt2$. The remaining free cost weights the two coordinates by 1 and $H$. Maximizing the ratio for this single projection gives exactly their Kantorovich factor. The upper bound above explains why a whole sequence of greedy decisions, with possible clipping and varying dynamics, cannot do worse. No priority claim for the scalar inequality is warranted.

If only $2\ell_t\le\|y_t\|^2$ is checked, the sharp uniform factor is instead $H$. Indeed each stage costs at most $\|y_1\|^2/2$. To approach the factor start from $y_1=f$, map this first successor to $(1-\delta)s$ with a single scalar pulse using $b=(1-\delta)s-f$, pay $\rho<(\delta-\delta^2/2)$, then set all inputs to zero. Take an invertible diagonal contraction with free factors tending to zero on $f$ and one on $s$, and take $\delta,\rho\downarrow0$. The first saving is strict while the ratio tends to $H$. Even self-adjoint free dynamics allow this last example. It separates a check of local saving from (1).

## Numerical checks

![Two comparisons with and without advection](../results/wave10_figures/transport_bound.png)

The [arithmetic check](../paper/wave10/review/transport.py) verifies 7,860 two-by-two positive semidefinite forms with exact fractions, evaluates the ideal shift, then uses an invertible normal shift at positive price. At $H=500$ the upper bound is 125.5005. A shift with $\epsilon=\rho=10^{-7}$ has ratio in $[125.4942130334,125.4942130335]$. Each command gives strictly positive local savings in the positive-parameter example for $H>1$.

The separate [physical calculation](../scripts/check_wave10_transport.py) fixes $H=500$, $L=250$, $r=32$, $K=32000$, $\nu=\log(100)/K^2$, $U=\pi/500$, $d=\rho=0.01$ and a unit-norm initial field as above. The effective input norm is one. The held profile has root mean square about 143.65 because rapid advection strongly attenuates its fast component over a full period. This illustration is an analytical stress case with specially aligned modes. Its design included checking several bandwidths.

* A full-field rotation and decay computation gives $J_g/J_0=0.511765$ at one period and **102.475834** at 500. Absolute costs at 500 are about 0.005133 under control and 0.00005009 without. The denominator is small because most initial energy vanishes before the first scored state.
* Fourier grids of 65,536 and 131,072 points integrate a sampled held force and sample the single probe. Physical-space costs and commands agree with the full-field calculation within $10^{-12}$. Every prefix ratio agrees within $10^{-8}$. This checks the aligned readout and the spatial calculation. It does not validate a turbulence integrator.
* Remove the uniform drift, retaining the initial field, viscosity, price and a true one-step optimum with full information. The untreated energy profile is unchanged. Holding the sampled input response $b$ fixed requires changing the held profile and gives a 500-step ratio of **0.680459**. Holding the physical forcing profile $g$ fixed instead changes $b$ and gives **0.999898**. The point relation is specific to the original flow. These comparisons separate two choices of what to hold fixed when removing transport.

[Per-period values](../results/wave10_archive/theory/transport.csv) and [certificate](../results/wave10_archive/theory/transport.json) are available. The tabulated sharp bound maximizes separately at each horizon. All simulated points use the same plant and starting state.

~~~bash
python -I -S paper/wave10/review/transport.py
python scripts/check_wave10_transport.py
python -m pytest -q tests/test_wave10_transport_bound.py
~~~
