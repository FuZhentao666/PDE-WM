# Phase offsets, memory and action cost

18 December 2026, before viewing the independent [phase study](WAVE10_PHASE_PREREGISTRATION.md). The derivation followed the development sweeps. It adds a quantitative prediction for an idealized sensor model. The 32 registered tests, including the same causal sign boundary for both flows, remain in force. The new calculations are explanatory. There are no additional significance tests.

## The prediction and a way to falsify its use

For the privileged, one-step delayed controller, the exact positive crossing of the expected load proxy occurs at about 2.396 grid cells in both flows. Replacing that controller with the actual fixed six-lag readout in an ideal, noisy increment experiment moves the crossing to **2.945 in Jets and 3.163 in Turb**. This produces opposite signs at three cells. No parameters were fitted to gain curves. The calibrated readout already existed and the three-cell observation in development was known.

| Flow | Controller | Cost $K$ | Cosine coefficient | Sine coefficient | $S(2)$ | $S(3)$ | Positive root |
|---|---|---:|---:|---:|---:|---:|---:|
| Jets | Previous phase | .005666 | .009625 | −.0000053 | .001136 | −.001987 | 2.3959 |
| Turb | Previous phase | .023169 | .039360 | −.0000222 | .004647 | −.008127 | 2.3958 |
| Jets | Frozen sensor filter | .002596 | .006456 | −.0000042 | .001966 | −.000129 | 2.9445 |
| Turb | Frozen sensor filter | .003470 | .010771 | −.0000080 | .004141 | .000645 | 3.1629 |

Numbers use $j=0$, 500 periods including startup, the registered multi-jump generator, $64^2$ cells, forcing frequency 4 and the original half-step study's actuator matrices. Moving the actuators to $j=4$ changes all four positive roots by less than $10^{-5}$ cells. A continuous zero describes interpolation of the forcing phase. The experiment only moves hardware by integers.

$S$ is a saving per step in the nominal **forcing-only** quadratic. It omits the state, dissipation and transport. Even calculating this proxy with the actual actions can give a different sign from the ideal sensor model. With Turb development paths, $j=0$ and a three-cell displacement, the ideal sensor model gives about $+0.000645$, the proxy on executed actions is $-0.001057$, and the realized mean gain is positive. Thus even agreement between an ideal prediction and a closed-loop sign can conceal two errors. Report all three without assuming one mediates another. See the [development table](../results/wave10_archive/phase/development_policy.csv).

The descriptive comparison after all independent blocks close will show both layouts, every tested offset, the privileged lag controls and all registered outcomes. For each eligible frozen array, a paired pure-input replay will reuse that path's forcing, ordered sensor noise and weight file, without state dynamics. Compare theory, replay, the proxy on executed actions and actual saving in absolute cost. Keep pathwise percentage gains separate. Missing values and alarms follow the original protocol. This addition cannot make a failed registered event pass.

## 1. A shift law for arbitrary fixed controllers

Use row vectors. Let $b_t=A_t(\cos\phi_y,\sin\phi_y,\cos\phi_x,\sin\phi_x)$, $\omega=2\pi k/64=\pi/8$ and $E_g\in\mathbb R^{2\times4}$ have one copy of $(\cos(\omega g),-\sin(\omega g))$ in each of the two respective blocks. Let $M_j$ map coefficients to the true nominal actuator load $r_t=b_t M_j$ at actuator translation $j$. Put $H=H_j\succ0$ equal to the actuator Gram matrix plus the action penalty. Write $u=-a$ for the negative of the executed action. For $\langle u,v\rangle_H=uHv^\top$, the recorded proxy is

$$
s(u,r)=2\langle u,r\rangle_H-\|u\|_H^2.
$$

Consider a pure experiment with ordered increments after subtracting the exact response of previously executed actions,

$$
d_{t,g}= b_{t-1} E_g^\top Z^\top + \epsilon_t-\epsilon_{t-1}.
$$

The signs and weights of the original array are in $Z$. No absolute initial level is used. A fixed causal rule may use masks, interval sums across gaps, internal memory, time, clipping and independent randomness. Its input after correction must have no further dependence on $g$. The exact-response matrix may depend on $g$ only in forming that correction. Assume square-integrable inputs and controls. The path law of the phases must be invariant under adding the same constant rotation to both phases over the entire path, jointly with all non-phase inputs. Independent uniform initial phases, phase-independent jumps, noise and masks suffice. The rule need not be linear, or optimal, or adapted to the jump law.

**Proposition.** At a fixed actuator location and horizon, the population mean over times and starts has the form

$$
S(d)=-K+C\cos(\omega d)+D\sin(\omega d),\qquad d=g-j,\qquad K=\mathbb E\|u\|_H^2\ge0.
$$

**Proof.** Draw an entire latent phase path $\psi$. In experiment $g$ feed the phases $\phi=\psi-\omega g$ into the generator, keeping other inputs common. This is a coupling of the marginal laws. Now $b_t E_g^\top=A_t(\cos\psi_y,\cos\psi_x)$ is the same for every $g$. At startup the rule sees no increments. By induction, measured interval sums and the history of executed actions agree after the known response is subtracted, so $u$ is common to all $g$. The contemporaneous load has components linear in $\cos(\omega d)$ and $\sin(\omega d)$ by the angle subtraction identity at $\psi-\omega j-\omega d$. The proposed formula follows pathwise under this coupling and then in expectation. The registered PDE data instead couple the same **unrotated** forcing across arrays. The equality in law gives no sample identity under that coupling.

Consequently $S(d+16)=S(d)$ and $S(d)+S(d+8)=-2K$. A strictly positive aligned proxy forces a negative half-period proxy. Where $R=\sqrt{C^2+D^2}>K$, set $\mu=\operatorname{atan2}(D,C)$. The positive interval has center $\mu/\omega$ and half-width $\arccos(K/R)/\omega$ modulo 16. For any fixed positive rescaling $b$ of the final command in this pure experiment, the cost term scales by $b^2$ and the cross terms by $b$, provided no extra constraint intervenes and the rescaling leaves subsequent proposals unchanged. Shrinking action alone can widen the interval while reducing peak saving.

The law excludes an array-specific inverse, an uncorrected action response, a location-dependent absolute observation, a separately retrained readout, and a general PDE. Real observations include advection, diffusion and errors in the assumed action response. Symmetry of the phases alone cannot remove those terms. The argument also does not prove that the coefficient of the sine vanishes.

## 2. Exact finite renewal moments

Write $v=\mathbb E[A^2]/2$, $A\sim U[.8,1.3]$. A jump redraws $A$ and adds to each phase an independent signed angle with magnitude uniform on $[.6\pi,1.4\pi]$. Its conditional correlation is

$$
\kappa=-\frac{1.05^2}{2v}\frac{\sin(.4\pi)}{.4\pi}.
$$

Let $w_t$ denote the marginal probability of a jump at $t$. Start with a mass of one at zero and distribute each mass equally over the six possible next renewal times in increasing time order. The first holding time is uniform on 7 through 12, subsequent ones on 9 through 14. Exclude the initial mass from jump counts. For $0\le i,l\le\min(t,6)$ the interval joining $t-i$ to $t-l$ has at most one jump. Independence of amplitudes at renewals and symmetry of the angles give

$$
\mathbb E[b_{t-i}^\top b_{t-l}]=v\,G^{(t)}_{il} I_4,\qquad
G^{(t)}_{il}=1+(\kappa-1)\sum_{s=t-\max(i,l)+1}^{t-\min(i,l)}w_s.
$$

Uniform initial phases give zero cross-axis covariance even though the axes share amplitudes and jump times. One jump retains only the mean cosine factor in each block. Empty sums give the diagonal. The count for 499 transitions is 43.11972275 and the mean one-step coefficient is 0.84940151. The stationary approximation in the registration is 0.84845.

## 3. One lag with the actual actuator matrices

Let $N$ be the two-row readout taken from the original aperture, $P$ the actual stored forcing-span projector, $W=NP$. For the privileged lag at $d$, the negative action is $u_t=b_{t-1}E_{j+d}^\top W$, with $u_0=0$. Before projection, coordinate magnitudes are bounded by $1.3\max_i\sum_r |N_{ri}|$. Replace $N$ by $W$ for the second bound. Both are below 0.294 in the two systems, so clipping and radial scaling never intervene. Treat stored matrices as fixed real numbers, with no need for exact idempotence of $P$ or perfect actuator translation.

Define $(B,F)_H=\operatorname{tr}(B H F^\top)$ and $\bar\gamma$ as the mean lag-one coefficient above. Then

$$
K=\frac{T-1}{T}v(W,W)_H,\qquad
\frac{S(d)}K = -1 + 2\bar\gamma
\frac{ (W,E_jM_j)_H\cos(\omega d)+(W,E_{j+4}M_j)_H\sin(\omega d)}
{(W,W)_H}.
$$

This follows by substituting the moments and $E_{j+d}=E_j\cos(\omega d)+E_{j+4}\sin(\omega d)$. A second calculation integrates the actual constrained command over phases, both amplitudes and two independent signed angle changes. The one-step averages are then combined using finite renewal weights. Across 340 comparisons its maximum absolute difference is below $10^{-14}$.

## 4. Frozen six-step observer

For each history length $m=\min(t,6)$, find the effective linear readout of the actual filter by sending every unit increment through it with the correct startup mask. This works because at a fixed mask, its interval completion and linear output are linear maps. For a full window the completion is the identity. At shorter windows this procedure retains the effect of its trained iterative completion. Noise is independent on frames, so its adjacent **differences** have lag-one covariance $-\sigma^2 I$. Let $B_r$ map the two measured components at age $r=1,\ldots,m$ to the projected proposal, and $V$ map the independent standard Gaussian frame errors to that proposal including the noise scale. They depend on $m$ and do not vary with $g$. Before imposing either action constraint the negative action is

$$
u_t=\sum_{r=1}^m b_{t-r} E_g^\top B_r + \xi_t V.
$$

The shift law and the renewal identity yield the following coefficients, averaged over all $T$ decisions and set to zero at startup,

$$
K_t=v\sum_{r,l=1}^m G^{(t)}_{rl}(B_r,B_l)_H+(V,V)_H,\qquad
C_t=2v\sum_{r=1}^m G^{(t)}_{0r}(B_r,E_jM_j)_H.
$$

Use $E_{j+4}$ for $D_t$. This gives the table at the top. The noise term is 0.1822% of the nominal cost in Jets and 0.00649% in Turb. These are model-based shares for this sensor arrangement, with no claim that field-driven disturbances are small.

**Constraint error.** Both the pre-projection and linearly projected vectors have a bounded signal plus Gaussian noise. For a component $i$, use its corresponding coefficient sequence $B^{*}_r$. The signal is bounded by

$$
b_i=1.3\max_{q=0,\ldots,m}\Big(\big\|\sum_{r\le q}(B^{*}_r)_{:i}\big\|_1+
\big\|\sum_{r>q}(B^{*}_r)_{:i}\big\|_1\Big).
$$

This uses the single possible change point. Let $z$ be the smallest nonnegative standardized margin $(1.2-b_i)_+/\sigma_i$ across all 16 coordinates. A union bound gives probability $p\le\min(1,32\exp(-z^2/2))$ that the constrained proposal differs. No coordinate independence is needed. The $L^4$ norm of the projected vector in the $H$ metric is at most

$$
L=\sqrt{\|H\|_2}\left(\sum_{i\text{ projected}}(b_i+3^{1/4}\sigma_i)^2\right)^{1/2}.
$$

This uses the Gaussian fourth moment and the triangle inequality in $L^2$ for the sum of squared coordinates. The constrained norm is at most $B=1.2\sqrt{8\|H\|_2}$, while $R_0=1.3\sqrt{2\|H\|_2}\,\|M_j\|_2$ bounds the load. By Hölder's inequality the $L^2$ difference of negative actions is at most $(B+L)p^{1/4}$. Indeed, the two actions agree off the exceptional event. Expanding the quadratic then gives a mean proxy error at most

$$
\big[2(L+R_0)(B+L)+(B+L)^2\big]p^{1/4}.
$$

In the pure experiment the standardized margin exceeds 240 for every startup length and both systems. The bound computed in log space is below $10^{-100}$, far smaller than differences due to rounding. This is a mathematical calculation for continuous Gaussian noise and the real-valued matrices stored at simulation precision. It makes no prediction of the floating-point error in a solver or the chance of saturation on real PDE paths. All quantities are numerical evaluations of the formulas without directed rounding.

## 5. Connection to observed paths

Let $u$ be the pure-input proposal after constraints and let $u+e$ denote the negative action recorded in the PDE run at the same time and start. The following is an accounting identity,

$$
s(u+e,r)-s(u,r)=2\langle e,r-u\rangle_H-\|e\|_H^2.
$$

For any common finite sample, the absolute mean discrepancy is at most $2\|e\|_{L^2,H}\|r-u\|_{L^2,H}+\|e\|_{L^2,H}^2$. The first term before taking absolute values can have either sign. A separate residual is the actual zero-minus-controlled stage cost less $s(u+e,r)$. It includes accumulated differences between treated and untreated states, current-state terms, numerical evolution and the limitations of an instantaneous actuator approximation. Interpreting it as a single physical force would require additional evidence. This decomposition is descriptive, with no independence assumption about feedback.

## Reproduction

Run these commands from the repository root with the study's analysis environment.

~~~bash
python scripts/verify_wave10_phase_law.py
python scripts/verify_wave10_frozen_phase.py
python -m pytest -q tests/test_wave10_phase_law.py
~~~

The [public arrays](../results/wave10_archive/phase_law) contain both filter states and four sets of geometry matrices in NumPy format without pickle. Both state IDs are checked against the original registration. Matrix hashes and the control metric must match both development headers. Reconstructing the actuator response on Windows changed individual entries by up to $4.77\times10^{-7}$ relative to the original Linux values in absolute units. The calculations therefore use the original host matrices and a separate tolerance check against local generation. The [exporter](../scripts/export_wave10_phase_law.py) regenerates them from the two development checkpoints on the calibration host. The tests independently enumerate jump times, compare integrated direct quadratic costs and replay warmup with nonzero previous actions. The claims here are specialized to this sensor and forcing geometry. See [prior art and the one-increment regression](WAVE10_ALIGNMENT_PRIOR_ART.md) for existing offset, compensation and causal filtering results.

## 6. Development sweep and path audit

![Independent development datasets with both actuator shifts](../results/wave10_figures/phase_development.png)

The frozen prediction has the same sign as each of the 84 closed-loop **cell means** and 165 of 168 dataset-specific means. These counts reuse two sets of 64 starts, repeat phases modulo 16 and come from the same development runs that motivated the analysis. They supply no binomial evidence. All three exceptions are Turb, with $(j,d,\mathrm{dataset})=(0,19,202709)$ at −0.470%, $(4,3,202709)$ at −0.589% and $(4,13,42)$ at −0.161%. The proxy on actual actions agrees with the closed-loop sign in 78 of the 84 cells. Plot markers are displaced horizontally by ±0.075 cells for visibility only.

The [replay table](../results/wave10_archive/phase_replay/by_block.csv) uses all 6,656,000 development periods across 21 arrays and five lag controls. The observed proxy computed from raw actions agrees with the stored float32 quantity to a maximum absolute difference below $3\times 10^{-8}$. The largest single-component lag discrepancy is below $8\times 10^{-8}$. At $j=0,d=3$ in Turb the mean replay proxy is $0.000673$. The linear change term is $+0.003917$, the quadratic change is $-0.005647$, and the observed-action proxy is $-0.001057$. The true mean stage saving is $+0.209418$. This is an unusually large residual compared with the change in the proxy. It motivates studying the effects of accumulation and transport. No one-step equality with long-run control has been used.

Run the public phase suite through [the verification entry point](../scripts/reproduce_wave10.py). The compressed file in [phase_replay](../results/wave10_archive/phase_replay) holds every path contribution in its original order, with trace, input, state and action identifiers. Mean stage saving uses the same H500 cumulative costs as the registered protocol divided by 500, including any accumulation rounding error. The closure column is the residual in Section 5. Its bound column applies only to the change in the proxy. Independent intervals, when available, are pointwise descriptive intervals from 20,000 whole-block draws. No interval is reported on two development banks.
