# From a single controlled shear to interacting vorticity modes

This is a prospective numerical check of the [forced construction](WAVE10_FORCED.md), designed on 19 December 2026 after that result, the five-scheme signed replay and the initial internal holdouts. Aggregate results of the separate return-feedback and privileged-veto studies remain unread. These equations and the three-phase drive were chosen for mathematical analysis. The comparator gain 0.14 was chosen by inspecting the noiseless scalar example (the approximate optimum in the full-cap sweep). Neither the plant nor the fixed policies represent a new set of real-world tasks. The experiment adds no data to the original training records or test populations, contributes no directional tests and cannot establish a learned-method advantage.

## Question and paired intervention

How far does the causal reset rule transfer when advection can transport the actuator's effect outside the modeled mode? On the periodic square of side $2\pi$, let $\phi=\sqrt2\cos(4y)$, $\psi_\parallel=\sqrt2\sin y$, $\psi_\perp=\sqrt2\sin x$. Set $q=0.9$, period one, $\nu=-\log(q)/16$, and control the vorticity $\omega$ by

$$
 \partial_t\omega+V(\omega)\cdot\nabla\omega
 =\nu\Delta\omega+\frac{16\nu}{1-q}\,(f_t+u_t)\phi
                   +\nu A\psi,\qquad \omega_0=A\psi .
$$

Use no background or $A=1/16,1/4,1$ at each orientation. Within each pair the background starts at the same energy and wavenumber and vanishes at the probe. The background term exactly balances its isolated decay. The parallel case is a shear. In the transverse case the modes can couple by advection. Removing advection is an independent negative control. The sole experimental change in a pair is the common orientation of the initial background and its balancing input. This also changes the spatial relation to the actuator. A transfer result cannot identify all possible physical mechanisms.

Use all three cyclic rotations of the known period-three sequence $(1.028,0.101,-1.129)$ with no stopping based on outcomes. Enforce $|u_t|\le0.1$. Charge half mean square vorticity **after** each decision and $0.01u_t^2$. Simulate 500 decisions. Report cumulative raw field and action costs, gain over an untreated trajectory started from the same background, absolute savings, adverse frequency, failure, CVaR10 and worst ten percent at 20, 50, 100, 200 and 500.

## Information, controllers and numerical schemes

* The current-mode oracle observes the true coefficient $\langle\omega,\phi\rangle$ and all three current and upcoming scalar loads. It is still a surrogate controller for the interacting plant. Only the planner uses more than the first load.
* The lagged-mode diagnostic observes the true coefficient with no drive information except the known period. The point controller instead observes $\omega(0,0)/\sqrt2$. Use both noise-free readings and a separate panel of 32 sequences of independent equiprobable errors equal to $\pm0.02$ in the normalized units. Generate exactly the same 500 errors per sequence in all contexts using CPU PCG64 at seed 181083031. The noise histories are the only random replications.
* All controllers apply zero for the first three decisions. For a decision after the warmup, use each of the previous three measured increments $m_s-qm_{s-1}-u_s$ as the estimate of the drive three periods later. The observation indexed by $s$ is at the end of decision $s$. The first available estimate for decision 4 uses the increment ending at decision 1. No action sees the next observation or the untreated path.
* Compare the ordinary clipped scalar minimizer $-\widehat y/1.02$ where $\widehat y=qm_{t-1}+\widehat f_t$, its half and quarter scales **after** clipping, the clipped proportional rule $-0.14\widehat y$, the scalar reset constraint, that constraint with penalty $0.056|u-v|$, and an exact three-step bounded receding-horizon quadratic planner in the nominal mode. Use the same formulas at all information levels. The reset uses $v_1=0$, $v_{t+1}=q(v_t-u_t)$ and requires $|v_{t+1}|\le0.1$. Do not reset the physical field. The planner uses the three drive estimates, all three post-step energies and efforts, no terminal cost and applies only the first command. Check the optimum against box first-order conditions. All rules use the same effort in the actual cost.
* Run the independent complex128 Fourier--Galerkin RK4 solver with strict dealiasing. Use side 64, cutoff 21, 40 steps per period, then side 128, cutoff 42 at 40 and 80 steps. Use exact multiline Fourier inputs, double precision throughout, and the unchanged physical period. For each nonzero transverse background add the no-advection control at side 64, cutoff 21 and 40 RK4 steps. The $7\times3+3=24$ assignments each include all phases, seven rules at each information level and one untreated path per phase. Record all attempts. Only identical technical retries are permitted. Commit code, controls, lock and protocol before evaluating any designated interacting run. Check the full 24 before inspecting efficacy. Development tests may use synthetic arrays, small grids, short shear or no-advection checks.

## Pathwise accounting

For $x_t=\langle\omega_t,\phi\rangle$ and the untreated field $Z_t$, set $d_t=v_t-u_t$ and $y_t^*=q x_{t-1}+f_t$. The controlled and untreated fields need not have a difference in the actuator span. The true saving at each decision is exactly

$$
\begin{aligned}
S_t={}&(1/2+R)d_t^2-Rv_t^2 \\
 &+(\widehat y_t+(1+2R)u_t)d_t \\
 &+(y_t^*-\widehat y_t)d_t \\
 &+(x_t-y_t^*-u_t)d_t \\
 &+\tfrac12\|Z_t\|^2-\tfrac12\|\omega_t+\phi d_t\|^2 .
\end{aligned}
$$

Use the spatial mean-square norm and $R=0.01$. The terms measure the quadratic contribution, estimated first-order term, estimation discrepancy, one-step discrepancy and residual of the propagated displacement. The last two include discretization error. In the ideal scalar plant they vanish. In the interacting plant neither their signs nor a uniform error radius are assumed. Accumulate all five contributions, maximum distance from the predicted displacement, saturation, effort and projection errors. Validate closure against independent cost differences. Comparisons describe the controlled paths and do not independently randomize the five accounting terms.

## Eligibility and reporting

Count any nonfinite field, command, estimator or charge, energy above 100 times the larger of one and the initial energy, or monitored sensor, predicted quantity or displacement above 100 in absolute value as a failure. Include finite alarm costs. Keep all starts. Withhold unconditional means and tails for any invalid score or untreated denominator. Flag implementation errors in accounting or box conditions separately. Check that the zero warmup, common measurements on the untreated prefix, lag timestamps, commanded histories, feasibility, stage costs, untreated references and all solver pairings are intact. The noise-free and privileged paths are single deterministic records per phase and setting. Do not duplicate them to form uncertainty intervals.

Average phases equally. Report phase-specific results as well as equally weighted summaries. Resample 32 whole noise histories, shared across phases, actions, contexts and grids, for 20,000 paired percentile draws with seed 20261217. These pointwise intervals describe only sensitivity to the specified noise distribution on the fixed fields. Report all comparisons to zero, ordinary clipping, reset, proportional and planning controls, both orientations at each amplitude, the change in bandwidth and step size, and the no-advection controls. No pooled cross-task claim, solver convergence claim, or primary test will be based on this constructed example.
