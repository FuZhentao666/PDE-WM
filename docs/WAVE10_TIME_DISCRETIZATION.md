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
