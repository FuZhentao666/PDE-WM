# Wave 10 ControlGym development protocol

This panel asks how much feedback and learned dynamics add over a fitted linear model on three external PDEs. The split is for **development**. The results condition on one identification dataset per environment. No trajectory here belongs to the independent confirmation bank.

## Reproduction

Install [ControlGym 1.0.0](https://pypi.org/project/controlgym/1.0.0/) and its Gymnasium dependencies in the project's PyTorch environment. The [official implementation](https://github.com/xiangyuan-zhang/controlgym) and [benchmark paper](https://arxiv.org/abs/2311.18736) describe the environments. The evaluator checks the installed release and native parameters. It stops on a mismatch.

Run from the repository root with one numerical thread per CPU worker. Use a distinct output directory for a new campaign. The orchestrator takes its data path from `WAVE10_DATA` and output path from `WAVE10_OUTPUT`. The following commands run the full matrix on a single host. With multiple hosts, add `--shard INDEX COUNT` to each invocation and wait for all shards to complete a phase before starting its dependents.

```bash
python -m unittest discover -s tests -p test_wave10_external.py
python scripts/run_wave10_orchestrator.py --phase external_prepare --slots 3
python scripts/run_wave10_orchestrator.py --phase external_train --slots 8
python scripts/run_wave10_orchestrator.py --phase external_pilot --slots 8
python scripts/summarize_wave10_external.py --pilot-only
python scripts/run_wave10_orchestrator.py --phase external_eval external_layout --slots 8
python scripts/summarize_wave10_external.py
```

The five phases contain 3 preparation, 39 training, 15 pilot, 201 development and 63 alternate-layout jobs. Each external recipe already includes all three tasks, seeds, noise and lengths. The runner's internal-environment selectors do not change the external matrix. The two development phases share frozen inputs and may run concurrently after the pilot.

The default archive directory is `results/wave10_archive/external`. To independently recompute all intervals from the compact, per-trajectory archive without running the PDEs, use

```bash
python scripts/summarize_wave10_external.py \
  --archive results/wave10_archive/external/records.jsonl.gz \
  --out outputs/wave10/controlgym_recomputed
```

## Native dynamics and observation timing

Every episode uses a distinct instance created by `controlgym.make`. All transitions, including data generation and zero control, call the unmodified official `step` with eight float64 actions. A seeded native `reset` supplies the initial field of 256 points. There are no extra shifts, sign flips, synthetic solvers or retries with a new state. Burgers randomizes amplitude and spread, Allen–Cahn varies the offset and KS varies the amplitude. The last two reset families each have a centered initial-state matrix of rank one, since the random component multiplies a single fixed direction. Unique initial hashes therefore establish distinct samples within a narrow family. They provide limited evidence about transfer to other initial shapes.

| Environment | Package ID | Sample time | Integrator step | Actual inner steps | Native episode |
|---|---|---:|---:|---:|---:|
| Burgers | `burgers` | 0.05 | 0.001 | 50 | 100 |
| Allen–Cahn | `allen_cahn` | 0.01 | 0.001 | 10 | 100 |
| KS | `kuramoto_sivashinsky` | 0.5 | 0.005 | 99 | 500 |

The official implementation computes the inner count by floating-point floor division. KS therefore takes 99 inner steps per decision. H100 is the first 100 steps of its 500-step episode. An episode ending normally at its native limit is recorded as terminated. An early truncation or nonfinite solver result is a failure. The official process covariance is exactly zero.

The package returns an observation of the field **before** the action together with the **next** field in `info["state"]`. Passing that observation to the next decision would introduce a one-step lag. Instead, the controller receives only the official linear sensor rows applied to the current field plus a common cached Gaussian stream with standard deviation 0.5. The duplicate package observation is discarded. Full fields are used in training, sensor construction and post hoc scoring. No full field is passed to a decision rule. Tests compare the wrapper and the official next field and reward, and check the observation timestamp with a noiseless probe.

| Layout | Active grid indices or rule |
|---|---|
| all | 0, 25, 50, 75, 100, 125, 150, 175, 200, 225 |
| partial4 | 0, 75, 150, 225 |
| offset4 | 25, 75, 125, 175 |
| blackout | All ten points except for zero-based action indices 10–19, 40–49 and 70–79, inclusive |
| unobserved | No observation at any step, including the first |

A permanent subset changes both C and the corresponding principal submatrix of R. R includes unresolved POD error fitted on training fields and the known sensor noise variance. The fixed Kalman gain is recomputed with this C and R, using the same 200 covariance iterations. During a blackout the observation update is skipped algebraically by zeroing the measurement mask. The covariance and dynamics continue to propagate in history-based filters. The history-free ablation initializes from the training prior each step. The unobserved strategy starts at this prior and propagates its own actions without a measurement. It helps detect benefits available from predictable reset families alone.

## Locked data and comparisons

The dataset seed is 361027. For each environment in the displayed order, the reset origin is 10000 times the dataset seed plus 3000 times the zero-based environment index. Training, validation and development start at offsets 0, 1000 and 2000. Contiguous episode IDs seed NumPy's native reset. Separate PyTorch generators at split start plus 101 and 211 supply actions and observations, respectively.

| Split | Resets | Steps | Role |
|---|---:|---:|---|
| Train | 160 | 20 | Uniform independent actions in [−1.1, 1.1] and train-only identification |
| Validation | 32 | 20 | Same action distribution, checkpoint scoring and a 16-reset pilot |
| Development | 64 | 100 | Common zero reference and paired closed-loop comparisons |

The pilot uses one checkpoint per family and the first 16 validation resets. It supplies no independent efficacy evidence. Preparation checks for duplicate initial fields across all splits. The archive audit checks uniqueness in float64 and float32, ordered reset IDs, model and data hashes, measurement parameters, observation masks, noise streams and zero-control costs. Methods in a contrast share trajectories and exogenous random draws. A sensing contrast deliberately varies the selected rows or mask while retaining the underlying ten-channel noise bank.

All learned families are **fully retrained** on each external task with training labels 101, 102 and 103. They share a rank-32 POD basis, affine DMDc fit, noise statistics, normalization, training prior and matched batch and window streams. Each uses the repository's 60-epoch schedule with clean validation loss measured every five epochs including epoch zero. The best validation score selects a checkpoint. The latent model's conventional 0.2 time unit parameterizes one fitted discrete transition. The PDE always advances by the native integration rule above.

| Arm | Identification and intervention |
|---|---|
| Zero | All actions exactly zero, one reference vector per task |
| dmdc16 | Rank-16 system identification refit with the first 16 POD modes, adaptive KF and clipped affine LQR |
| linear | Rank-32 system identification refit, exact linear transition, adaptive KF and projected Adam MPC |
| lqr32 | Same rank-32 linear checkpoint and filter with clipped affine LQR |
| free | Matched free residual with exponential saturation |
| lowrank | Historical free low-rank residual |
| gru | GRU-RSSM residual |
| ph | Original pH-Cayley residual with adaptive filtering |
| ph.fixed | Frozen pH dynamics with the steady-state gain |
| ph.no_history | Frozen pH dynamics and a reset prior for every decision |
| prior_only | Frozen linear or pH model with no measurements |

Sensor changes are frozen-model deployment interventions using a known observation model. They involve no training or parameter fitting on the evaluation bank. The fixed, history-free and prior-only interventions reuse the corresponding fitted checkpoints. Classical and matched linear controllers each enter the statistical panel once. No oracle arm appears here.

All projected Adam planners use a six-action horizon, 20 iterations, the same cost, an initially zero plan, a shifted warm start and a ±1.2 bound. The affine LQR recursion minimizes the corresponding unconstrained six-step post-transition objective including the fitted constant drift. It clips the first action and replans. An independent dense least-squares test checks that recursion. The native package has no finite action bound. The project bound is applied uniformly before calling it.

## Endpoints and interpretation

H20 is the prefix of H100 on exactly the same decisions. Write x(k) for the pre-action field and a(k) for the action. The two cumulative costs are

- Project primary cost, the sum of mean(x(k+1)²) + 0.01 mean(a(k)²).
- Native secondary cost, the sum of ||x(k)||² + ||a(k)||², which equals negative cumulative reward. The code verifies the equality on every finite transition.

Both scores use the same actual controls. The second score measures sensitivity to the native objective. It does not estimate what a planner tuned for the native reward could achieve. Relative gain is computed separately on each trajectory as 100 (J₀ − J) / J₀. A positive paired saving means the first method has lower cost. Gain differences are in percentage points.

Physical flags cover solver failure, nonfinite cost or a post-transition mean-square field greater than 100 times the larger of one and the initial mean square. A nonfinite posterior or any absolute posterior component above 100 raises a latent flag. These thresholds are diagnostics. Finite trajectories crossing them remain in all cost summaries. The first invalid module and step, physical and latent events, and terminal and truncation flags remain attached to each trajectory. Failed trajectories retain null costs and stay in the denominator. An invalid gain makes the unconditional mean and tails undefined. The separate negative-or-invalid rate counts every such trajectory.

The summary uses 20,000 crossed paired bootstrap draws with seed 20261217. Each draw resamples model labels and trajectory indices independently and shares the latter across methods and labels. The 192 cells for a learned family represent three fits evaluated on 64 resets. Intervals are pointwise, conditional on the single dataset, and sensitive to the small number of training labels. They do not provide simultaneous significance across all comparisons. Worst10 averages the lowest seven of 64 gains per label. CVaR10 averages the lowest 6.4 observations using a fractional boundary weight. The reported upper bound for zero observed failures concerns the probability of any fitted model failing on a new independent trajectory, conditional on the trained models.

The compressed records preserve individual initial hashes, ordered reset seeds, raw costs under both definitions, zero costs, sensor and model identities, termination flags and first failure events. The per-seed CSV includes saturation and aligned pre-action reconstruction errors. The statistical JSON contains within-layout baseline comparisons, sensing interventions and feedback versus the unobserved strategy. Training data, weights and full simulation states are outside the lightweight archive.

## Separate offline observer study

The observer experiment adds 27 training jobs and 114 ControlGym evaluations. It reuses the original development bank and checkpoint identities. Its records and statistics are confined to the `candidate` subdirectory and include the reference archive's manifest ID. Run after the original control panel. Each training worker uses one allocated accelerator. The example uses visible device zero on a single host. Choose only assigned, available device indices.

```bash
python scripts/run_wave10_orchestrator.py --phase external_candidate_train --cards 0
python scripts/run_wave10_orchestrator.py --phase external_candidate_eval --slots 8
python scripts/summarize_wave10_external.py --candidate
```

For an independent recomputation from the two archived record files, use

```bash
python scripts/summarize_wave10_external.py --candidate \
  --archive results/wave10_archive/external/candidate/records.jsonl.gz \
  --reference-archive results/wave10_archive/external/records.jsonl.gz \
  --out outputs/wave10/controlgym_recomputed
```

### Fitted decision target

The internal tasks have a known actuator map. In ControlGym the proxy uses only the rank-32 **training-fitted** DMDc input matrix B. For row-vector latent state z, define

```text
H = BᵀB + (0.01/8) I
W = B H⁻¹
p = z W
```

The unconstrained action −p minimizes the proxy ||z + a Bᵀ||² + 0.01 mean(a²). The proxy omits the fitted A and constant drift and approximates the input effect locally. Its regret equals (p̂ − p) H (p̂ − p)ᵀ for the unconstrained proposal −p̂. The actual half-action controller clips p̂ to ±1.2, then multiplies it by −0.5. This has maximum magnitude 0.6. The proxy error is a diagnostic. All closed-loop scores use the official PDE and the two costs defined above.

The offline training labels use only the 160 training trajectories, including each initial state and all 20 successor fields. A causal GRU receives measured levels, masked differences, masks and previous actions. The three learned objectives use 800 update steps, the same sampled trajectories, Gaussian perturbations and missing-value streams for each training label. The original AdamW and cosine schedule are shared with the internal observer. The state objective predicts z by normalized squared error. Contrast predicts z under normalized proxy regret plus 0.1 times the state term. Direct predicts p under normalized proxy regret without reconstructing the field. The direct head has eight outputs. The other two heads have 32.

The evaluation covers the ten original sensors and the recurring blackout schedule. All three observers use the same half-action rule. Two more half-action controls use adaptive Kalman estimates from the original linear and pH models. On the ten-sensor task, the learned state and contrast observers also initialize each original frozen Linear or pH MPC. The learned observer replaces the filter and receives the executed action at the next time step. Training seed i for the observer pairs with pH seed i, while the same fixed linear model is shared across all three observer labels.

Only the measured channels, mask and preceding control enter the deployed policy. Current true field projection and proxy errors are computed after the action is executed, for diagnostics on each method's own trajectory. Differences in those diagnostics across closed loops can reflect different visited states. The direct arm has no latent reconstruction or latent-field failure probability. Its raw output flags refer to p, and the per-seed table labels them separately. The archive audits exact matches to the original test trajectories, noise, masks, zero costs, training anchor and any reused dynamics checkpoints.

## Development findings

The [original controller archive](../results/wave10_archive/external/summary.md) contains the 321 completed preparation, training, pilot and evaluation jobs. The [observer archive](../results/wave10_archive/external/candidate/summary.md) adds 141 completed jobs. The three tasks each have 256 distinct initial fields across the splits at both checked precisions, including 64 distinct development resets.

### Original controller panel

With all ten sensors, adaptive pH improved the project objective at H20 in every task. The direction reversed by H100 in Burgers and KS. Allen–Cahn retained a large gain over zero for all three controllers below. Its pH-minus-linear difference was approximately 0.003 percentage points, with a pointwise interval spanning zero.

| Task | pH H20 gain % | pH H100 gain % [95% CI] | Linear H100 gain % | DMDc16 H100 gain % | pH minus Linear H100, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| Burgers | 63.867 | −55.238 [−63.535, −47.011] | −52.909 | −49.405 | −2.329 [−3.406, −0.664] |
| Allen–Cahn | 17.274 | 31.361 [30.163, 32.509] | 31.358 | 31.407 | 0.0032 [−0.00007, 0.00640] |
| KS | 14.265 | −52.273 [−65.272, −43.303] | −23.501 | −5.669 | −28.772 [−42.392, −18.063] |

An [exploratory analysis of the time interaction](../results/wave10_archive/external/horizon_diagnostics.json) was added after observing these reversals. Each bootstrap replicate uses the same model labels and resets for H20 and H100. The change in pH's gain advantage over Linear from H20 to H100 was −2.483 pp [−3.649, −0.790] on Burgers and −32.983 pp [−46.498, −22.150] on KS. In steps 21–100, the mean pH excess cost over zero was 2.818 on Burgers, consisting of 2.684 excess field cost and 0.135 effort cost. For KS, the corresponding values were 80.533, 80.274 and 0.259. The later deficit is predominantly in field energy. These suffixes inherit their respective closed-loop histories.

Across 16,896 H100 method-by-layout-by-seed-by-reset cells, 13 had invalid costs, all in KS with four sensors. The first invalid operation was a planner prediction in 12 and a planner gradient in one, all with the two free residuals. Physical and latent flags occurred in 2 and 1,668 cells respectively. Counts can overlap. In particular, every one of the 192 fixed-gain pH cells in each four-sensor Allen–Cahn layout crossed the latent threshold despite a finite physical cost. The pooled cells reuse the same test trajectories and do not constitute an independent sample for a risk interval.

### Offline observers

The table compares identical half-action rules on the ten-sensor task. Each difference compares paired training labels and initial states. The contrast and state heads have the same dimensionality. Direct prediction changes both the training objective and the output dimension.

| Task | State H100 % | Contrast H100 % | Direct H100 % [95% CI] | Adaptive Linear H100 % | Contrast minus State, pp [95% CI] | Direct minus Adaptive Linear, pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Burgers | 15.884 | 49.975 | 57.082 [51.246, 66.544] | 42.114 | 34.091 [29.022, 38.797] | 14.968 [8.951, 24.143] |
| Allen–Cahn | 6.148 | 5.880 | 6.021 [5.628, 6.391] | 8.414 | −0.269 [−0.445, −0.113] | −2.394 [−2.599, −2.241] |
| KS | −20.415 | −1.000 | −0.705 [−12.366, 7.841] | −33.352 | 19.416 [1.293, 41.181] | 32.647 [21.617, 41.616] |

Burgers provides the clearest evidence for the combined observer and controller. The direct policy's three H100 seed means were 66.76%, 53.31% and 51.17%. Its mean gain under the native reward was 55.214%. With recurring blackouts the project gain was 55.080% [48.533, 66.904], 14.060 pp [7.080, 25.587] above adaptive Linear using the same half-action law. The intervention matters. Feeding the contrast observer into the original Linear and pH MPCs led to H100 gains of −173.408% and −173.580% respectively, compared with 49.975% for the half-action policy.

On KS, the estimated blackout gain for the contrast observer was 1.910% [−5.190, 9.380]. With all sensors and frozen pH MPC, the corresponding contrast result was −0.166% [−1.175, 0.717]. These intervals leave the sign of the effect against zero unresolved. Allen–Cahn favors the original adaptive linear controller over all three half-action observers. The 7,296 candidate evaluation cells contained no nonfinite costs, physical events or observer-output threshold crossings. All results are conditional on the development dataset. A new dataset and training labels are needed to test reproducibility independently.
