# How subtracting past commands can amplify them

This analysis concerns a controller that predicts forcing from six sensor increments. It describes a separate failure channel from the original latent pH planner. [Development simulations](../pde_wm/wave10_poles.py) use the same fixed, dataset-42 nominal moment filter W and supervised load predictor E as the [phase experiment](WAVE10_PHASE_PREREGISTRATION.md). Discovery of the threshold followed a gain sweep. The results below are exact algebra and numerical checks on those coefficients.

## 1. Related results

The relevant precedent is washout feedback. [Hassouneh, Lee and Abed, ACC 2004, Proposition 3 and Lemma 8](https://skoge.folk.ntnu.no/prost/proceedings/acc04/Papers/0708_FrA02.2.pdf) factor the closed-loop determinant at one into plant and filter factors and give a parity restriction. [Tian and Zhu, IFAC 2005](https://skoge.folk.ntnu.no/prost/proceedings/ifac2005/Fullpapers/01501.pdf) study a different class of discrete delayed feedback. [Pyragas et al., PRL 2002](https://doi.org/10.1103/PhysRevLett.89.244103) describe a related continuous-time obstruction involving unstable directions in a controller. We use this principle for sensor-major, multi-tap prediction with nominal action subtraction, output projection and saturation. The contribution under test is whether the fitted coefficients locate a consequential direction of feedback on forced PDE trajectories. The determinant sign argument has a long history.

## 2. The deployed update

Commands $a_t$ and observations $y_t$ are rows. Let $R$ map an executed command to the nominal sensor increment, $W_j$ map a sensor increment to the pre-gain actuator readout, $P$ be the actuator projection, and $g$ the scalar output gain. Here $j=0$ denotes the newest increment. Code stores taps oldest first within each sensor. For $L=6$ the fully observed rule is

$$
 d_t=y_t-y_{t-1}-a_{t-1}R,\qquad q_t=g\sum_{j=0}^{L-1}d_{t-j}W_j,\qquad a_t=-\mathcal S(q_t).
$$

$\mathcal S$ clips each component into $[-1.2,1.2]$, right-multiplies by $P$, then scales radially to satisfy that box. It is continuous, bounded, odd and exactly linear near zero, with derivative $P$ in row coordinates. We set $a_0=0$ and $d_s=0$ for $s\le0$. Zero padding differs from the missing-data completion of the [main load filter](WAVE10_LOAD_FILTER.md) at startup. A gain multiplying the final clipped command would give the same derivative at zero and different finite trajectories.

Holding the observation sequence fixed, perturbations in an unsaturated window obey
$\delta a_t=g\sum_j \delta a_{t-1-j} R W_j P$.
The code assembles the companion matrix in column coordinates with the newest command first. Its spectral radius measures sensitivity to command history under **prescribed observations**. In closed loop those observations also change.

## 3. Exact obstruction at an equilibrium

Consider a differentiable, finite-dimensional, time-invariant plant $x^+=f(x,a^\top)$, $y^\top=h(x)$ at a zero-command equilibrium. Denote its derivatives by $A,B,C$. There is no algebraic feedthrough from the current action to the current observation. Include the last observation, last command and $L-1$ old increments in the state. Let $J$ denote the resulting Jacobian and $M=R\sum_j W_jP$.

**Equilibrium identity.** Even if $I-A$ is singular,

$$
 \det(I-J)=\det(I-A)\det(I-gM).
$$

If the product is negative, $J$ has a real eigenvalue greater than one, so the equilibrium is unstable. For Schur $A$ the plant factor is positive. When $M$ has a largest simple positive real eigenvalue $\lambda_1$, $g_* = 1/\lambda_1$ is the first positive gain giving a unit eigenvalue from the controller. Between this crossing and the next positive crossing the filter factor is negative. These implications are one-sided. They allow other instabilities well before $g_*$.

**Proof.** In the residual system for $I-J$ use block row elimination to set the previous observation equal to the current one and each older increment equal to its successor. All eliminated pivots are identity matrices. The current innovation becomes $-a_{\rm prev}R$, and the action residual is $a_{\rm prev}(I-gM)$, independent of the current field. The field block has diagonal $I-A$. This yields the product with no plant inverse. The real monic characteristic polynomial is positive sufficiently far to the right. If negative at one, continuity gives a root beyond one. The linearized instability test applies at the differentiable equilibrium.

For a direct frequency-domain check define $H(z)=[C(zI-A)^{-1}B]^\top$, $G(z)=\sum_jz^{-j}W_j$, $m=\dim y$, $p=\dim a$. At $z\ne0$ off the plant poles the delay equations give $y=aH(z)$ and $d=a[(z-1)H(z)-R]/z$. The frequency residual is $aD(z)$ with

$$
 D(z)=I + \frac{g}{z}[(z-1)H(z)-R]G(z)P,\qquad
 \det(zI-J)=z^{Lm+p}\det(zI-A)\det D(z).
$$

Eliminating the stored delays contributes $z^{Lm+p}$. Applying the matrix determinant lemma to the remaining plant update gives the other two factors. The identity extends polynomially through removable singularities of the product. The implementation also constructs $J$ directly without a frequency transform.

**Counterexamples.** Take $A=0$, $B=3$, $C=1$, $g=W_0=P=1$ and $R=0$ in one dimension. The internal recurrence vanishes. The plant satisfies $x_{t+1}=-3x_t+3x_{t-1}$ with a real root below $-1$. A positive determinant likewise permits two roots above one. At equality a unit eigenvalue alone does not establish nonlinear instability. If $A$ already has an odd number of real roots greater than one the negative filter factor no longer forces the asserted sign.

## 4. Saturation and finite prefixes

The steady command map for constant observations is $T(a)=\mathcal S(g aR\sum_j W_j)$. When $\det(I-gM)<0$ there is at least one nonzero pair of opposite fixed commands. On a ball larger than the output bound, $I-sT$ has no boundary zero for $0\le s\le1$, so the Brouwer degree there is one. On a small ball around zero the degree of $I-T$ is the sign of its linear determinant, here minus one. Additivity and existence give a nonzero zero in the annulus. Oddness gives the opposite one. See [Benevieri et al. on degree in Euclidean spaces](https://arxiv.org/abs/2304.06463). These commands must hit a nonlinearity of the update. At exact singularity all sufficiently small commands on a left unit eigendirection are fixed. For an affine Schur plant every such constant input has a corresponding equilibrium. Neither attraction of the fixed commands nor existence of the corresponding nonlinear PDE equilibria follows from the degree calculation.

There is a related identity with no smoothness, plant or stationarity assumption. For $t=0,\ldots,T-1$ let $b_t=a_t+q_tP$ and $h_j=\max(0,T-1-j)$. Summing the filter and telescoping differences gives

$$
 \left(\sum_{t=0}^{T-1}a_t\right)(I-gM)
 =
 \sum_{t=0}^{T-1} b_t -
 g\sum_j\left[y_{h_j}-y_0+
  \left(\sum_{s=h_j}^{T-1}a_s\right)R\right] W_jP .
$$

The terminal action sum has at most $j+1$ elements. For bounded observations and commands, nonsingular $I-gM$ and negligible mean clipping defect, the mean command vanishes as $T$ grows. Its finite-prefix bound depends on $1/\sigma_{\min}(I-gM)$. Short high-amplitude bursts of either sign remain possible. The finite-prefix equality separates growth of measured signals, clipping and the command history, without treating a future forcing value as a controller input.

## 5. Targeted intervention

Let $u$ be a unit left eigenvector for $\lambda_1$, and $v$ an orthogonal unit vector in the two-dimensional forcing plane. Replace $R$ by $D R$, with $D=I-(1-r)u^\top u$ or $D=I-(1-r)v^\top v$. The former maps $uM$ to $r\lambda_1u$ under the new recurrence. In an orthonormal basis beginning with $u$, $M$ has first row $(\lambda_1,0,\ldots,0)$, so scaling this row preserves every other eigenvalue. The latter leaves the leading mode at $\lambda_1$. Both changes have Frobenius norm $1-r$ in the space of **command transformations**. Their changes in effective sensor response and realized effort need not match. The first transformation uniquely minimizes $\|D-I\|_F$ subject to $uD=ru$, by orthogonally decomposing each column along $u$ and its complement.

At $g=1.2g_*$ take $r=2/3$. This moves the leading steady factor from 1.2 to 0.8. Another intervention independently crosses output gain $0.8g_*$ or $1.2g_*$ with feedback product 0.8 or 1.2 by uniformly changing the multiple of $R$. Coefficients and all rounded diagnostics are in [poles.csv](../results/wave10_archive/poles/poles.csv). The orthogonal intervention leaves the steady factor fixed but can change transient poles. No part of the proof guarantees the sign of the H500 gain.

## 6. The rest-state plant changes the growth rate

For the **unforced** periodic vorticity solver linearized at zero on the zero-mean subspace, advection has zero derivative. Remove the constant Fourier coefficient of each action shape to impose this restriction. The implemented jets have tiny nonzero means from rounding. The full state contains a neutral mean mode. For each nonzero spatial frequency $\xi$, write $\nu=1/{\rm Re}$, $\delta$ for the substep size and $s$ for the number of substeps. With Fourier coefficients $\widehat U_\xi$ of the actuator shapes,

$$
 A_\xi=\left(\frac{1-\nu|\xi|^2\delta/2}{1+\nu|\xi|^2\delta/2}\right)^s,
 \qquad B_\xi=\frac{1-A_\xi}{\nu|\xi|^2}\widehat U_\xi .
$$

These are the Crank–Nicolson update and geometric sum of the constant input. Evaluate $H$ by inverse Fourier transform of $B_\xi/(z-A_\xi)$ and sampling the actual sensor locations. Let $u,v$ here denote left and right null vectors of $D(1)$ at the crossing, with $u$ a row. For a simple root and $\eta=g/g_*$,

$$
 \left.\frac{dz}{d\eta}\right|_{\eta=1}
 = \frac{uv}{uD'(1)v},\qquad
 D'(1)=g_* [(H(1)+R)G(1)+R\sum_j j W_j]P .
$$

This follows by implicit differentiation of the simple null direction. Setting $H=0$ recovers the clamped-observation slope. The following roots at $\eta=1.2$ are obtained by sign bracketing. The chosen real root of the PDE linearization need not be the fastest mode.

| Task and predictor | First crossing | Second | Slope, fixed sensors | Slope, rest plant | Fixed sensor radius | One real root at rest |
|---|---:|---:|---:|---:|---:|---:|
| Jets W | 1.574679 | 2.354855 | 1.15338 | 0.004507 | 1.22343 | 1.001120 |
| Jets E | 1.619738 | 2.084073 | 0.90094 | 0.004705 | 1.18633 | 1.001149 |
| Turb W | 1.515405 | 5.414005 | 0.37305 | 0.000760 | 1.07254 | 1.000193 |
| Turb E | 2.000080 | 7.137701 | 0.33206 | 0.000734 | 1.06424 | 1.000186 |

The near-crossing slope shrinks by factors of 191 to 491. A large fixed-sensor pole need not imply rapid growth with a responsive plant. Switched, nonlinear, noisy experiments have no common steady point. Even the linearized root alone cannot predict the onset or cause of a numerical failure in those experiments.

## 7. Reproduction

Run `python scripts/verify_wave10_poles.py` and `python -m pytest -q tests/test_wave10_poles.py`. The [small coefficients file](../results/wave10_archive/poles/coefficients.json) suffices for the calculation. It contains the two float32 filter matrices, nominal response and projected actuator geometry from the worker, with their source identities. The [implementation](../pde_wm/wave10_loop_theory.py) compares 64 direct delay-line Jacobians, a complex-frequency evaluation, real root residuals and nonzero steady command witnesses. Sixteen random systems have a negative product, all unstable. Forty more are unstable despite a nonnegative product. For all 32 negative filter determinants below $-10^{-6}$ away from the rounded boundary, iteration supplied a nonzero fixed command with residual below $10^{-11}$. These are algebra tests. The 32 cases are repeated perturbations of four fitted controllers. See [machine-readable diagnostics](../results/wave10_archive/poles/algebra.json).
