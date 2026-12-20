# Coverage after feedback selection

[Coverage engine](../pde_wm/wave10_risk_coverage.py) · [Synthetic checks](../tests/test_wave10_risk_coverage.py) · [Frozen control rules](WAVE10_RISK_CONTROL.md)

## Development assignments

The launcher dispatches stage `coverage` to `execute(c, device="cuda")` and asks `config(group)` for assignments. Use a fresh version directory. No coverage result refits the predictor, the residual scale or the quantile.

| Group | Fitted observers | Starts per job | Horizon | Jobs | Field periods per job |
| --- | --- | --- | --- | --- | --- |
| covtrial | 0 | 2 | 20 | 6 | 5,080 |
| coverage | 0, 1, 2 | 1 | 500 | 18 | 1,503,500 |

Cross C and D with Turb base, Jets base and Turb with the initial forcing held fixed. Pair C and D within task, scenario and fit. The Turb hold intervention keeps its base initial field and noise. The short engineering panel uses separate draws and its own clock. Each job jointly runs `raw`, `bare` and `gate` in that order. Each has its own observer and executed history on common disturbances. Bare minimizes predicted excess with zero margin. Gate minimizes its size-calibrated upper bound. The zero-first menu uses 0, 1/4, 1/2, 3/4 and 1 times the proposal. Strict improvement is necessary to displace zero. Keep every start, including wholly inactive ones.

Use the frozen ridge head and rank 174 from 192 calibration starts at 13 dates. The scale is (0.002 + command RMS) times the square root of remaining periods. The module checks the saved model and calibration receipts and start hashes. These jobs use the same three development fits. They measure empirical coverage under changed feedback and a held drive. They cannot establish coverage on unseen fits or supply a distribution-free trajectory guarantee.

## Zero continuations

At decision $t$ the simulator has one untreated reference and four new continuation slots per history for every preceding decision. All existing slots advance with zero control. Each history's most recently selected slot is its reached state. Its next zero step is the exact comparator for that origin. Copy that inlet four times and apply the four scaled proposals once. A decision to do nothing keeps the same slot. Each new slot keeps its original comparator for all future successor charges. Advance chunks in ascending order so each comparator and child are both at the same successor before computing their signed difference.

An exact job holds at most 6,001 live spectral fields (about 193.4 MiB in complex128) plus integrator workspace. The solver handles at most 2,048 fields per chunk. Work grows quadratically with horizon while resident states and returned labels grow linearly. One decision uses the current sensors, previous commands, inferred physical direction and remaining clock. Future comparisons enter only after the score and action have been fixed.

Let $B$ be the comparator field, $d$ the child minus comparator and $a$ the pulse. Score $\langle B,d\rangle+\langle d,d\rangle/2$ at every successor. Check against the direct energy subtraction with absolute tolerance $10^{-9}$ and relative tolerance $2\times10^{-10}$. Add $0.01\,\mathrm{mean}(a^2)$ once. $S$ is the negative first excess including that fee, $T$ is all later field excess and $D=T-S$. At the final decision $T=0$. These labels use the actual remaining forcing and are unavailable to the selector.

For actually selected indices $k_t$, verify the policy difference to absolute tolerance $2\times10^{-8}$ plus relative tolerance $2\times10^{-10}$. With applied score $U_t$ and $v_t=\max(D_{t,k_t}-U_t,0)$, verify

$$J-J_0=\sum_t D_{t,k_t}\ \le\ \sum_t U_t+\sum_t v_t.$$

On bare and gate, selected scores are nonpositive and a positive total violation gives a quantitative relaxation. Bare uses the uncalibrated prediction in this check. Raw has no score constraint and its recorded upper score is diagnostic. Full rejection can satisfy the selected inequality trivially. Always report acceptance, actual nonzero commands, effort and gain alongside coverage.

## Returned record

`execute` returns a CPU tensor dictionary and JSON-compatible metadata. The second object contains source hashes, solver and model receipts, candidate workload, dates, policy means under `results` and raw-versus-feedback means under `comparison`. The replay time includes offline integrations. It is not deployment latency.

* Time-major `D,S,T,pred,upper,local,price,first_delta,defect,covered` have shape (H, 3, N, 5). The last index is the menu slot. `local` is field energy before fees. `defect` is the largest normalized identity discrepancy over that continuation. `upper` always uses the calibrated margin, including on raw and bare histories.
* `code,gate_code,bare_code` have shape (H, 3, N). The first is the actual decision and the others are screens evaluated on each history. The record also contains causal features, proposals, actions, paid prices, costs, alarm flags and shared `zero` of shape (H, N). `applied_D,applied_upper,violation` retain the selected terms. `positions` holds zero-based indices into the full array for the designated dates. `snapshots` copies the scores, labels and choices at these indices.
* `coverage` contains `single` (date 20), `dates` (1, 20, 50, 100, 150, 200, 250, 300, 350, 400, 450, 490, 500 within the job horizon) and `full` (every decision). Every diagnostic has shape (3, N). `simultaneous` requires every candidate at every inspected time. `pointwise` averages the five candidates including zero, `nonzero_slots` averages the four positive scale slots, `menu_rate` averages whole-menu successes over dates and `full_action` requires the full proposal at all dates. `selected` uses calibrated scores at actual actions, `offline_gate` at gate choices on those histories, and `applied` uses the policy-specific score. `first_miss` is one-based with H+1 denoting no miss.
* `stats` retains (3, N) path totals, validity, gain in percent, nonzero and acceptance counts, effort, errors, bound and slack. `pairs` uses (2, N) in bare, gate order. `offline_D` sums screened pulse labels on raw states. `offline_gain_proxy` rescales that sum by the original untreated denominator. `closed_D,closed_gain` result from re-running the corresponding feedback history. Only the latter are closed-loop policy outcomes. Use identical fit and start keys for the paired plot.

A missing menu comparison or invalid prefix counts as a coverage miss and precludes a complete bound summary. The ordinary path gain and the selected-label identity have separate validity flags. Finite alarms remain in the assigned set. An infinite calibrated margin enforces abstention and yields vacuous upper coverage, marked by `finite_margin=false`. Undefined JSON means are null.

Run `python -m pytest -q tests/test_wave10_risk_coverage.py`. The tests compare every pulse to a separate scalar replay, the real control loop to the streaming implementation, and the first pulse to an explicit spectral solver replay. They also exercise chunk boundaries, a hidden miss between sampled dates, changed future drive, unbounded calibration, failed labels and corrupted clocks.
