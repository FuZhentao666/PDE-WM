# When finite growth is already incompatible with the input

These are diagnostic interventions on reconstructed CPU trials. They precede conclusions about control performance. The [historical replication](WAVE10_FAILURE_DIAGNOSIS.md) measures nonfinite values, finite threshold alarms and actual costs separately. Here we condition on the first **finite** interval that cannot be explained by an energy-dissipating unforced flow under the applied input.

![Reintegrating a single period at fixed state, action and forcing](../results/wave10_figures/step_intervention.png)

## A finite witness before overflow

Use the discrete mean inner product over the $64\times64$ grid, with induced RMS norm. The controlled state is vorticity $\omega$, so $H=\|\omega\|^2/2$ is enstrophy per unit area. Kinetic energy is a different statistic. If an absolutely continuous trajectory in this norm satisfies

$$
\frac{d}{dt}H \le \langle\omega,F\rangle ,
$$

then for a constant input $F$ over a control period $\Delta$,

$$
\|\omega(t+\Delta)\|-\|\omega(t)\| \le \Delta\|F\| .
$$

Apply Cauchy–Schwarz to the derivative of $\sqrt{\|\omega\|^2+\epsilon}$ and let $\epsilon$ decrease to zero. A dissipative Galerkin model with a skew advection term satisfies the hypothesis. It need not hold for the point samples of an under-resolved continuum field, the actual time-discrete implementation, or an arbitrary spatial discretization.

The exogenous term is $-A k_f(\cos(k_f y+\phi_y)+\tfrac12\cos(k_f x+\phi_x))$. The archived phase schedules have $|A|\le1.5$ and $k_f=4$, hence its norm is at most 9. The plant clips eight actuator coordinates at 1.5. For common actuator fields $U_i$, the maximum of the convex function $\|\sum_i a_i U_i\|$ over the box is attained at some vertex. This follows by expanding any point as a convex combination of vertices. Enumerating all 256 gives 25.190289. The conservative period allowances are 1.709514 in Jets and 3.419029 in Turb. The first **breach** uses an additional 1% buffer and requires two finite adjacent endpoints. A missing endpoint has separate numerical accounting. A fixed-action replay has no exposure after the first invalid action. A breach violates a necessary consequence of the above hypothesis. Its absence cannot establish numerical convergence.

The [complete E4 growth ledger](../results/wave10_archive/failure/growth_by_run.csv) covers 152 planar runs, 4,864 path records and 1,810,499 finite comparisons. It includes controls, repeated starts, interventions and replays. The original pH, GRU and Linear panels have 448 records per flow, comprising two schedules, 32 starts and seven training or fixed-model labels. These are dependent observations on a single dataset.

| Original panel | First finite breach | First nonfinite | Frozen warning with no breach |
|---|---:|---:|---:|
| Jets pH | 192/192 | 192/192 | 0 |
| Jets GRU | 101/192 | 100/192 | 70 |
| Jets Linear | 31/64 | 31/64 | 24 |
| Turb pH | 1/192 | 1/192 | 191 |
| Turb GRU | 0/192 | 0/192 | 192 |
| Turb Linear | 0/64 | 0/64 | 64 |

In Jets pH every first finite breach preceded the first nonfinite value. In 166 records it preceded the original physical alarm as well. The five and one first prediction failures in the two Jets pH schedules therefore do not rule out earlier finite plant contamination. A finite alarm and a nonfinite module report answer different questions.

## Hold the state fixed and reintegrate

The [worker](../pde_wm/wave10_step_audit.py) first verifies the original action trace and state history. It conditions on the exact initial field of the breach interval and, separately, the preceding interval. Action, forcing phases, load amplitude, spatial grid, arithmetic precision and control duration are kept. A second implementation reproduces the entire native endpoint tensor bit for bit. Each selected interval is then re-integrated with 2, 4, 8 and 16 times as many substeps. This experiment fixes the entering state even when prior numerical error may already have affected it.

For the reconditioned test the exact applied field $F$ is available. The excess is the measured RMS rise minus $\Delta\|F\|$, with no buffer. Its threshold is stricter than the selection envelope. The first two rows below overlap.

| Conditioned intervals | Count | Positive at native step | At half | At quarter | At eighth | At sixteenth |
|---|---:|---:|---:|---:|---:|---:|
| Original Jets pH | 192 | 192 | 0 | 0 | 0 | 0 |
| All original controllers | 325 | 325 | 0 | 0 | 0 | 0 |
| Entire diagnostic ledger, breach interval | 1,338 | 1,338 | 1 | 0 | 0 | 0 |
| Entire diagnostic ledger, preceding interval | 1,338 | 1,028 | 0 | 0 | 0 | 0 |

The one remaining half-step excess was in fixed-gain pH, Jets jumps, training label 42, zero-based path 14, period 189. The actual allowance was 0.781. Native, half and quarter RMS rises were 71.418, 1.625 and −0.387. The half-step result is already below the conservative selection envelope. Positive excesses in preceding intervals are possible for the same reason. In the original controllers the median RMS distance between the native and half-step endpoint fields was 5.352 and between the eighth and sixteenth refinements it was 0.046. Every endpoint in the selected repetitions was finite. These comparisons address numerical amplification within one period. Replanning from a different field changes future actions and cannot be inferred from the table.

## Which term supplies the enstrophy?

Write $N$ for the implemented masked nonlinear term, $L$ for viscosity and $\widehat\omega$ for the predictor of one substep of length $h$. With $\bar\omega=(\omega+\omega^+)/2$ and $\bar N=(N(\omega)+N(\widehat\omega))/2$, the update in exact arithmetic is

$$
\omega^+-\omega=h(L\bar\omega+F+\bar N).
$$

Multiplication by $\bar\omega$ gives a measured sum of input work $h\langle\bar\omega,F\rangle$, viscous dissipation $h\langle\bar\omega,L\bar\omega\rangle$, spatial production $h\langle\bar\omega,N(\bar\omega)\rangle$ and a temporal remainder $h\langle\bar\omega,\bar N-N(\bar\omega)\rangle$. The spatial term is retained because output masking and finite arithmetic need not conserve the quadratic quantity exactly. We evaluate the midpoint terms in double precision on actual single-precision endpoints. The temporal remainder includes stage-level rounding. The recorded residual also includes transformations between Fourier coefficients and grid fields.

Summing over substeps, divide each contribution by that interval's positive enstrophy change. The table gives the median and the 10th–90th percentiles of individual ratios across the 325 selected original intervals. Individual balances telescope. Marginal medians need not add to one.

| Signed contribution | Median share | 10th to 90th percentiles |
|---|---:|---:|
| Temporal remainder | +116.72% | +107.04% to +155.95% |
| Viscosity | −18.50% | −59.42% to −9.11% |
| Applied input | +1.54% | −0.11% to +5.84% |
| Spatial production | below 0.00001% in magnitude | −0.000034% to +0.000042% |

Across these 325 intervals the smallest temporal share is 97.33%. The largest absolute spatial share is below 0.00033%. The residual divided by one plus absolute change plus the sum of absolute contributions never exceeds $7.9\times10^{-6}$. For the broader 1,338 intervals the minimum temporal share is 94.20%. This decomposition and the local perturbation agree on the source of the abrupt increment. The upstream policy may still drive the system into a high-velocity regime.

## A deliberately limited stability diagnostic

Freeze velocity $v$ and consider a single retained Fourier component of constant advection and diffusion with no external input. Put $d=h|k|^2/(2\,\mathrm{Re})$, $b=h\,k\cdot v$ up to sign. The predictor multiplier is $(1-d+ib)/(1+d)$. Inserting this into the corrector gives

$$
r=\frac{1-d^2-b^2/2+ib}{(1+d)^2},\qquad
|r|^2-1=\frac{-4d(1+d)^2+d^2b^2+b^4/4}{(1+d)^4}.
$$

For $d>0$ the modulus exceeds one when $|b|$ exceeds $\sqrt{2(\sqrt{d^4+4d(1+d)^2}-d^2)}$. A constant mode has $b=d=0$ and multiplier one. At the four retained corners $(\pm21,\pm21)$ the largest absolute phase over corners and sites is $21h\max_x(|v_1|+|v_2|)$. With the saved Courant number this gives warning thresholds 0.45324 in Jets and 0.17686 in Turb. The [path ledger](../results/wave10_archive/failure/corner_paths.csv) stops at the first breach or the last available period. A warning includes the pre-action state of the breach period. It is not an out-of-sample prediction rule.

The warning occurs in every original breach history, with median lead 55 periods for Jets pH. It also occurs in **all 447** original Turb histories without a breach. On the selected half-step repetitions the frozen criterion is violated in 314 of 325 entering fields even though none has positive actual excess. A single frozen multiplier ignores the amplitude of each mode, mode coupling, viscosity at other frequencies, moving phases and the policy. It cannot certify collapse.

A separate experiment chooses substeps using the speed of the pre-action field. With $V=\max_x\|v(x)\|_2$, evaluate $d_*=h\,21^2/\mathrm{Re}$ and $B=h\sqrt2\,21V$. For nonzero retained $k$, upper-bound $|b|$ by $h|k|V$. Both $d b^2$ and $b^4/d$ after substitution are nondecreasing in $|k|$. Thus

$$
m^3 \ge \frac{d_*^2 B^2+B^4/4}{4d_*}
$$

suffices to make the frozen scalar modulus at most one at step $h/m$. This uses $(1+d/m)^2\ge1$. The regular clock takes the smallest dyadic $m\ge1$ meeting this upper bound. The strict clock doubles the cube-root lower bound before rounding. A cap of 64 is recorded when the requested factor exceeds it. A nonfinite field is still scored, with the implementation's fallback level recorded. This intervention changes the simulator, without sharing its privileged state with the policy. It supplies no nonlinear stability theorem. Control models, periods and exogenous signals are fixed.

## Evidence and replay

- [Per-interval budgets and refinements](../results/wave10_archive/failure/step_intervals.csv) include all preceding and breach periods, indices, net injection and distances to the next refinement. [Conditional step records](../results/wave10_archive/failure/steps.jsonl.gz) include source versions and input digests.
- The original runtime archive holds the full high-dimensional windows. The public ledger includes the scalar diagnostic data and hashes. Run the simulation replay to regenerate fields.
- Run `python scripts/audit_wave10_enstrophy.py`, `python scripts/summarize_wave10_step.py` and `python scripts/plot_wave10_step.py` on the public data. Independently check signed contributions by summing the four terms plus the residual in the interval CSV.

## Additional H500 audit specified before release of the reserved series

The [original protocol](WAVE10_INTERNAL_PREREGISTRATION.md) fixes the alarm union and all formal tests. A grid-norm growth witness was developed on earlier histories while those trials were running. This separate diagnostic can only flag more paths. It cannot erase an alarm, impute a gain, change any registered test or promote a method.

The assignment for [trace extraction](../scripts/audit_wave10_long_traces.py) is every 500-period evaluation, feedback panel and withdrawal run in that protocol. It comprises 14,709 jobs and 4,102,144 path records inclusive of repeated treatments, untreated trajectories, truncations and devices. This is a reconciliation of **2,051,072,000 control periods**. Replicate counts and statistical units remain exactly as registered. The extraction gate checks completion of all 25,707 assigned jobs before inspecting measurements. The publication receipt identifies the Git tree and protocol by digest, without an external signature service.

1. Verify exogenous caches, zero paths, cadence, action identity, withdrawal support, field and effort charges, the stepwise sum, alarm chronology and all five horizon ledgers. Compare the charge from actions on the host to the original backend within absolute tolerance 1e−8 and relative tolerance 2e−6. Require accumulated costs and the published component sums to match the original arithmetic exactly. Verify the public action hash wherever present in the frozen protocol and the source hash for full withdrawal replay.
2. Check adjacent finite RMS increments for the switched planar flows against the same maximum-input bound and 1% buffer as in the development diagnostic. Count the first witness, repeated excesses, finite adjacencies and alarms in addition to the registered union. KS lacks this vorticity bound. Do not substitute a test from another PDE.
3. Keep all 53 registered decisions. Separately ask how many of the planar wins remain when a path with a finite excess is ineligible. Include the active controller only through the cutoff for a withdrawal comparison and its executed open-loop replay through H500. An increased win count is an implementation error. These counts are a robustness diagnostic with no additional rejection claims.

The public file stores one witness per arm and job including trace digests. Full tensors remain on the simulation host. The published summary can be rebuilt from those witness records and the ordinary archive. The independent physical consistency check requires either access to the raw traces or simulation replay. The test may miss local errors, excess dissipation, long-time phase error, or small systematic integration bias.

## Closing the loop over 500 periods

![Numerical validity and physical alarms under changes in arithmetic and step size](../results/wave10_figures/substep_arithmetic.png)

**Question.** Do the Jets overflow and the negative Turb return respond to changing plant arithmetic, to resolving the integration more finely, or to the controller's information? This CPU intervention reuses the reconstructed E4 checkpoints, initial fields, noise, external phases, policies and 500 physical decision times. Each method closes its own feedback loop. The [216 run records](../results/wave10_archive/substeps/by_run.csv) contain the original 36 and 180 new runs. Each of the four task-schedule combinations uses 32 common starts and three pH and GRU training labels (42–44). Linear and untreated controls occur only once per start. A privileged observer uses the true state projection for the label-42 pH policy only. There are 6,912 path-arm records counting all repetitions. This is a time-grid sensitivity study on the reconstructed dataset 42. The original binary Wave 9 training data and checkpoints were unavailable.

**Intervention.** The six-way factorial crosses fixed, adaptive and stricter substeps with float32 or float64 for the plant advance. In every case the controller and the field at decision boundaries remain float32. The float64 condition promotes the simulator's existing buffers and converts the new state back at each decision. Every solver has its own untreated trajectory and denominator. Any invalid gain withholds the ordinary mean. We never select a replacement for a diverged trajectory.

At the start of each period, the adaptive rule uses the pre-action maximum speed and the frozen-advection calculation above. For nominal micro-step $\delta$, cutoff 21 and Reynolds number $\mathrm{Re}$ let $d=\delta\,21^2/\mathrm{Re}$ and $b=\delta\sqrt{2}\,21\,\max |u|$. Divide $\delta$ by the next power of two at least as large as

$$
\max\left(1,\frac{1}{\eta}\left[\frac{d^2b^2+b^4/4}{4d}\right]^{1/3}\right)
$$

and multiply the number of substeps by the same amount. Use $\eta=1$ or $1/2$ for the stricter rule and a cap of 64 on the factor. Evaluate the selection arithmetic in float64 for both arms. This is a local, fixed-cost ceiling for one period. It is no guarantee of global accuracy. Each cap exceedance stays in the diagnostics, even for a finite path. For the native fixed grid the earlier E4 arithmetic and batching are retained. The adaptive implementation groups paths by the required number of substeps.

### Which failure persists?

Cells give counts over 96 path-label pairs for pH. Physical alarms use the original large-field threshold and include nonfinite events. The [diagnostic table](../results/wave10_archive/substeps/diagnostics.csv) records the cap and finite-growth witnesses separately. The paired intervals use 20,000 crossed bootstrap resamples of the three labels and 32 starts on this one dataset. They are descriptive, with few independent labels.

| Jets | Plant bits | Jumps invalid | Drift invalid | Jumps physical | Drift physical | Jumps gain (%) | Drift gain (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 32 | 96 | 96 | 96 | 96 | unavailable | unavailable |
| Fixed | 64 | 95 | 94 | 95 | 94 | unavailable | unavailable |
| Adaptive | 32 | 0 | 0 | 47 | 36 | −1,404.77 | −1,513.90 |
| Adaptive | 64 | 0 | 0 | 48 | 43 | −1,245.50 | −1,363.76 |
| Stricter | 32 | 0 | 0 | 43 | 34 | −1,147.55 | −1,320.82 |
| Stricter | 64 | 0 | 0 | 50 | 34 | −1,289.47 | −1,236.69 |

Changing the arithmetic on the original grid leaves **189 of 192** Jets outcomes invalid when adding the two schedule counts. All four adaptive arithmetic combinations have **zero** invalid gains and zero finite-growth witnesses in the original pH cells. The four adaptive variants still register between 34 and 50 physical alarms per 96. The regular float64 run never hits the ceiling in Jets. It uses mean step multipliers 8.23 and 7.88 for jumps and drift. Its jump gain is −1,245.50% [−1,561.50, −947.64] with every return negative. Of the drift returns 94 of 96 are negative. Its physical alarm rates are 50.0% [31.3, 68.8] and 44.8% [25.0, 66.7]. Neither cell trips the latent alarm. Finite bad outcomes remain in all costs and tails.

At stricter float64, 7 jump and 3 drift trials request above the 64-fold cap. The paired change from regular to stricter float64 is −43.97 [−423.78, 338.75] percentage points on jumps and +127.07 [−182.78, 519.04] on drift. The large intervals preclude a claim of quantitative convergence. The worst-decile empirical CVaR at regular float64 is −3,621.80% and −4,916.27% respectively.

In Turb the pH means on the four adaptive variants range from −49.94% to −43.43% on jumps and from −53.94% to −51.12% on drift. All these returns are negative without physical or latent alarms. Regular float64 gives −48.79% [−53.90, −43.73] and −52.45% [−57.47, −47.49]. Fixed float64 gives −47.67% and −53.45%. The fixed float32 drift cell has missing gains, so its unconditional mean is withheld. Alarm-free operation can have systematically higher cost than zero.

### Matched controllers on regular float64

| Task | Schedule | Mean $J_0$ | Mean $J_\mathrm{pH}$ | Linear gain | GRU gain | pH gain | Privileged projection gain | Paired projection minus pH-42 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Jets | Jumps | 1,604.34 | 21,229.64 | −91.71% | −82.25% | −1,245.50% | +60.28% | +1,392.45 [1,085.29, 1,763.56] |
| Jets | Drift | 1,680.71 | 20,101.05 | −55.36% | −41.26% | −1,363.76% | +83.58% | +1,887.58 [1,330.95, 2,566.21] |
| Turb | Jumps | 5,175.00 | 7,658.00 | −40.98% | −76.78% | −48.79% | +10.91% | +60.96 [57.12, 64.97] |
| Turb | Drift | 5,556.37 | 8,413.19 | −42.08% | −74.52% | −52.45% | +8.42% | +60.42 [55.14, 65.93] |

The pH column averages three labels. The rightmost contrast compares the projection with **only the matching pH checkpoint at label 42**, holding the planner fixed. The projection wins on each of the 32 starts of each comparison. It has access to the current field. The intervention identifies sensitivity to the information and state supplied to planning and also changes the subsequent visited states. It does not give the performance of a feasible observer. On Turb, pH exceeds GRU by 27.99 [21.74, 35.56] and 22.06 [15.88, 28.24] points, yet loses to Linear by 7.81 [3.13, 12.34] and 10.37 [5.96, 14.76] points. All three lose to zero. These distinctions matter when evaluating a gain over a weak comparator.

### Reproduction

The [machine-readable archive](../results/wave10_archive/substeps) includes the five new time variants and references the original E4 records. The summary has 600 performance cells, 480 paired effects, 120 alarm summaries and 140 solver contrasts, with 20,000 resamples per statistical calculation. The [individual runs](../results/wave10_archive/substeps/by_run.csv), [path table](../results/wave10_archive/substeps/paths.csv), [paired changes](../results/wave10_archive/substeps/sensitivity.csv) and [model contrasts](../results/wave10_archive/substeps/effects.csv) distinguish absent gains from zeros. Use the release verifier with the substeps suite or run the two scripts below.

~~~bash
python scripts/summarize_wave10_substeps.py --workers 1
python scripts/plot_wave10_substeps.py
~~~
