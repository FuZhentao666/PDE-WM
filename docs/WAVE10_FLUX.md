# Why a beneficial-looking action adds enstrophy

The [time-step study](WAVE10_TIME_DISCRETIZATION.md) identified a numerical failure in the historical two-dimensional simulator. A separate question remains after that failure is controlled. Does the executed command remove or supply squared vorticity? This is a **development diagnostic** on the original E4 starts and checkpoints. The clock, state access and doses below are interventions. These gains must be kept separate from the original simulator results.

![Actuator contribution and sign changes](../results/wave10_figures/flux_signs.png)

## What was measured

We used the same 32 starts of dataset 42, the two planar tasks, both multiple jumps and drift, and the same 20-step optimizer. In each of four cells there are three pH fits, three GRU fits and one fixed linear fit. Six conditions per fit use adaptive estimation at four action scales from 0.25 to 1, fixed gain at full scale, or privileged state projection at full scale. Include one untreated path group per cell. This gives $4(7\times6+1)=172$ assignments. Costs retain the action fee and every finite adverse event.

The double-precision adaptive integrator retains the earlier strict speed-based rule, raising the maximum subdivision factor to 1024. The policy cannot see this choice. Control period, external drive and elapsed physical time stay fixed. The ledger includes 2,752,000 finite periods, no exhausted ceiling and 36 bridges to earlier runs. The largest normalized residual reported by the export is $4.86\times10^{-5}$ or less. This checks accounting for the discrete update. It gives no bound on chaotic trajectory error or continuum stability. See the [ceiling comparison](../results/wave10_archive/flux/ceiling.csv).

For a step from field $w$ to $w'$ write $m=(w+w')/2$. The objective uses $E(w)=\langle w,w\rangle/2$ with the spatial mean. Consequently $E(w')-E(w)=\langle m,w'-w\rangle$. Splitting the actual two-stage update gives command, external forcing, viscosity and nonlinear contributions. A separately recorded residual includes representation changes and rounding. Over $H$ periods the field part of the score obeys

$$
\sum_{t=1}^H E(w_t)=H E(w_0)+\sum_{t=1}^H(H-t+1)\Delta E_t .
$$

The physical command on period $t$ is $b_t$ and its duration is $\Delta$. The table reports command work **savings**, in percentage points of total untreated cost $J_0$. Define $q_t=-100(H-t+1)/J_0$. Using the identical executed action within a row, compute

$$
A=\sum_t q_t\Delta\langle\widehat w_{t-1},b_t\rangle,\qquad
B=\sum_t q_t\Delta\langle w_{t-1},b_t\rangle,\qquad
C=\sum_t q_t\sum_r h_{tr}\langle m_{tr},b_t\rangle .
$$

Here the decoded posterior and the physical field refer to the same pre-action instant. $B-A$ is the work error from using the posterior. $C-B$ measures the effect of motion during the period. $A$ evaluates a work proxy on the posterior. It is distinct from the finite-horizon objective optimized by MPC. The integrated work is one term in the gain. External drive and dissipation change along the controlled path and can offset a large command term. Values outside ±100 points are therefore possible. These algebraic terms cannot be independently changed while holding the future state fixed.

## H500 under the original controller and refined clock

| Flow | Schedule | Actor | Decoded A | Start B | Integrated C | Gain (%) | A positive, C negative | B positive, C negative |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Jets | Multiple jumps | pH | 4991.41 | −2840.64 | −3137.25 | −1289.47 | 96/96 | 0/96 |
| Jets | Multiple jumps | Linear | 287.86 | −308.91 | −376.78 | −70.79 | 31/32 | 1/32 |
| Jets | Multiple jumps | GRU | 415.42 | −183.14 | −345.20 | −69.92 | 92/96 | 23/96 |
| Turb | Multiple jumps | pH | 290.97 | 14.69 | −191.51 | −46.67 | 96/96 | 71/96 |
| Turb | Multiple jumps | Linear | 123.22 | −18.73 | −120.57 | −36.03 | 32/32 | 7/32 |
| Turb | Multiple jumps | GRU | 745.09 | 388.71 | −402.39 | −73.87 | 96/96 | 96/96 |
| Jets | Drift | pH | 4829.42 | −2704.42 | −3005.57 | −1235.87 | 96/96 | 1/96 |
| Jets | Drift | Linear | 262.39 | −190.98 | −250.61 | −43.43 | 22/32 | 2/32 |
| Jets | Drift | GRU | 439.60 | −93.34 | −277.65 | −57.06 | 73/96 | 26/96 |
| Turb | Drift | pH | 305.98 | 8.52 | −205.03 | −51.12 | 96/96 | 58/96 |
| Turb | Drift | Linear | 133.79 | −16.97 | −127.61 | −43.19 | 32/32 | 9/32 |
| Turb | Drift | GRU | 727.96 | 362.45 | −408.63 | −79.59 | 96/96 | 96/96 |

These are dependent counts across starts and fits, with no sign test on the 96 rows. A true-start work check would diagnose most of this Jets failure. Even an exact start-of-period check would miss the adverse integrated contribution of all 96 GRU paths in Turb. The statement concerns cumulative weighted work. It does not imply a sign error at every decision or a particular sign for the full cost difference.

## Matched pH interventions under multiple jumps

| Flow | Intervention | Mean gain (%) | Paired change vs base, pp [95%] | Physical alarms |
|---|---|---:|---:|---:|
| Jets | Adaptive, full | −1289.47 | Reference | 50/96 |
| Jets | Adaptive, quarter | −148.23 | +1141.25 [820.44, 1488.71] | 0/96 |
| Jets | Fixed, full | −1925.89 | −636.42 [−1237.51, −99.49] | 57/96 |
| Jets | Oracle projection | +60.25 | +1349.72 [1004.35, 1730.98] | 0/96 |
| Turb | Adaptive, full | −46.67 | Reference | 0/96 |
| Turb | Adaptive, quarter | −25.07 | +21.61 [17.25, 26.17] | 0/96 |
| Turb | Fixed, full | −43.50 | +3.17 [−1.68, 7.93] | 0/96 |
| Turb | Oracle projection | +13.11 | +59.79 [55.49, 63.90] | 0/96 |

At 20, 50, 100, 200 and 500 periods the Jets base means are +20.75, +23.75, +0.68, −146.38 and −1289.47%. Of 96 paths, 89 go from positive at 50 to adverse at 500. The 50 physical alarms are distributed as 20, 11 and 19 across fits. The oracle projects the true pre-action field and changes later commands. Its gains measure the value of privileged information for this pipeline. They cannot uniquely attribute the failure to a filter update. Linear and GRU oracle gains in the same Jets cell are also positive (+59.16% and +59.57%). The comparison offers little evidence of a unique pH advantage in Jets.

All intervals are pointwise paired crossed bootstrap intervals with 20,000 draws over fits and shared starts. Only one development dataset is present. Refer to the [paths](../results/wave10_archive/flux/path_contributions.csv), [sign counts](../results/wave10_archive/flux/work_signs.csv), [seed data](../results/wave10_archive/flux/by_seed.csv), [contrasts](../results/wave10_archive/flux/effects.csv) and [accounting terms](../results/wave10_archive/flux/terms.csv). The analysis checks the complete design and both accounting identities before rendering results.
