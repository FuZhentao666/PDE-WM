# Development trees and first-pulse checks

Run [the reducer](../scripts/reduce_wave10_risk_tree.py) from the project root with a new output directory.

~~~bash
python -m scripts.reduce_wave10_risk_tree --out results/wave10_risk_tree
python -m pytest -q tests/test_wave10_risk_reduce.py tests/test_wave10_risk_impulse.py
~~~

The inputs are the two closed development rosters in `outputs/wave10_risk/v1/{exact,smoke}` and the CPU checks in `outputs/wave10_risk/checks/imp125`. The command verifies both complete rosters and attempt receipts before reading outcomes. The exact revision is `cb2d199201c73b746f7089419114105e074a834d`. Smoke uses its own recorded revision. Job configurations must match the original assignments. The reducer loads no fitted controller or training data. Its output excludes raw fields, solver inputs, weights, host paths and error messages.

## Time and cost conventions

The [NumPy reduction](../paper/wave10/review/risk_check.py) uses one-based decision and successor dates. For each reached state at decision $t$, compare taking the **executed** command once with taking zero. Both then use zero to deadline $e$. Rejected commands contribute the zero pulse. The tree cannot recover what a rejected proposal would have cost. Starting the tree at the untreated branch, intermediate branches correspond to increasingly long prefixes of actual feedback.

For field charges $P_{jt},B_{jt}$ scored after period $j$, write $d_{jt}=P_{jt}-B_{jt}$ and $f_t=0.01\,\mathrm{mean}(u_t^2)$. Let $b=\min(e,t+m-1)$. We recompute

$$ S_t=-f_t-\sum_{j=t}^b d_{jt}, \quad T_t=\sum_{j=b+1}^{e}d_{jt}, \quad D_t=T_t-S_t, \qquad \sum_{t=1}^eD_t=J-J_0. $$

Compute the two sums independently, check both against signed alignment plus perturbation square, and verify the summed difference against the realized trajectory. At $m=e$ the entire tail is exactly zero. The absolute and relative tolerances for cost identities are $2\times10^{-8}$ and $2\times10^{-10}$. Check every stored price against the executed command, both sides of each adjacent history, the common zero path, the realized successor, the selector and the alarm clock. Equality of adjacent scalar charges alone cannot prove equality of the underlying states.

Only the square triangle up through $e$ enters that deadline's statistics. A nonfinite continuation invalidates its entire tree at the affected deadlines. Keep its assigned rows and separate flags for validity of the ordinary paired gain. Finite alarms stay in the assigned sample. A malformed finite record, mismatched receipt or inconsistent CPU check fails the reduction.

## Compact tables

The first nine columns of `starts.csv` and `intervals.csv` are `group,job,env,variant,proposal,policy,start,horizon,window`. Starts count from zero within each job. Use complete job and assignment identifiers for joins. Within each group the same initial draws recur across interventions. None of these rows is a new independent fit.

* **starts.csv** has one row per start, deadline and window. `J,J0,signed,gain` give realized and untreated costs, signed excess and $100(J_0-J)/J_0$. `take` counts selector acceptances and `nonzero` counts nonzero executed commands. Norms use the Euclidean command vector. `effort` sums paid fees. `S,T,D` and both frequency decompositions sum over origins. `identity_error` is summed D minus signed excess. Among nonzero commands, `saved`, `losses` and `saved_losses` count positive S, positive D and their intersection. `strict_reversal` is defined only at window one and requires weak local savings everywhere, positive total local savings and a positive realized excess. `untruncated` counts nonzero commands whose requested window fits.
* **intervals.csv** calls [tree_diagnostics](../paper/wave10/review/risk_bounds.py) for each truncated tree. `norm` uses retrospective displacements and zero-branch charges. `low` also knows low-frequency alignment and displacement. Eligible commands are nonzero and have at least one charge after the window. Coverage, decision rate and wrong rate use the eligible count. Error rate uses only decisions with a resolved sign. Empty denominators and mean widths on empty sets are blank. At $m=e$ there are no eligible decisions. These intervals use future information and cannot screen actions online.
* **derivatives.csv** and **work.csv** preserve the [independent CPU replay](WAVE10_RISK_IMPULSE.md) window and period columns with job identifiers. The first actual pulse has only 16 CPU successors. `supplied_tail` and `supplied_net` end at 16. `tree_excess` is the main solver's cost through the same window, and `tree_minus_cpu` is its difference from the CPU excess. `tree_cpu_sign_change` compares the positive-excess indicators on that same window. `tree_tail_H,tree_net_H` use the complete main tree. `tree_pair_error` gives the maximum absolute discrepancy over seven fields at a single successor. Input, source and output digests are checked. The reducer also rechecks the input pulse, reference clock, forcing interventions, work weights, tangent, adjoint, finite differences and summary residuals. A zero pulse uses the first actuator for its derivative probe.
* **ledger.json** records the complete CSV column order, row counts, NPZ schemas, artifact hashes, sanitized attempt chain, maximum identity errors and CPU checks. `gain_sign_changes` counts sign discrepancies between the NumPy and original Torch gain sums. Preserve the absolute discrepancy and scale when discussing a sign near zero.

## Pulse arrays

Read `exact.npz` and `smoke.npz` with `allow_pickle=False`. Rows follow the immutable job roster then the within-job start. `job,start` identify each row. The remaining coordinate arrays are `horizons`, endpoint-specific `windows` and one-based `t`. Exact has 22 rows, five endpoints (20, 50, 100, 200, 500) and 500 decision slots. Smoke has 112 rows, one endpoint (20) and 20 slots. Each endpoint has windows 1, 2, 4, 8, 16 and the endpoint itself.

| Axes | Named arrays |
| --- | --- |
| Row, endpoint | J, J0, signed, gain, tree_valid, gain_valid |
| Row, decision | command_norm, first_displacement, fee, energy, zero, bad, alarm, take |
| Row, endpoint, window, decision | S, T, D, amplification, peak_amplification and the win_ and tail_ parts |

Each part has suffixes `align,square,slow_align,slow_square,fast_align,fast_square,load_projection`. Low modes have squared wavenumber at most 16. The load projection is instantaneous at each successor. Integrated RK4 work is available only in the independent replay. Pulse entries beyond the endpoint or on an invalid tree are NaN. Amplification is the window's final displacement divided by the first displacement, $\sqrt{Q_{bt}/Q_{tt}}$. Peak amplification uses the largest displacement inside that same window. Both are undefined at zero initial displacement. `amp_n` counts defined nonzero actions, including truncated windows. `amplified` counts final ratios above one. CSV blanks preserve undefined values.
