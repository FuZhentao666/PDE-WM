# Independent ControlGym confirmation protocol

**Protocol** `cg_independent_confirm_v1`. Prepared 2026-12-18 for a separate freeze before any confirmation data are generated. This document specifies the analysis in advance. It contains no observations from the new panel.

## Questions and scope

On each of the three external PDEs, test whether the direct observer improves over a linear adaptive filter with the same control law, whether contrast training improves over state training at fixed architecture, and whether direct control improves over zero. The primary endpoint is H100. H20 uses the same trajectory prefixes. Every task and every arm below remains in the report, including null, negative and nonfinite outcomes.

This is an **independent retraining study**. System identification, model training and evaluation start from new data. Development checkpoints, prior pilot episodes and old observer weights are excluded. Original comparator definitions, costs, hyperparameters and the native reset distribution stay fixed. Generalization pertains to the native reset families in [the development protocol](WAVE10_EXTERNAL.md). The Allen–Cahn and KS initial families each vary along a single direction. No arbitrary-field or zero-shot claim follows from this design.

## Locked panel

| Factor | Fixed values |
|---|---|
| Environments | ControlGym 1.0.0 Burgers, Allen–Cahn, Kuramoto–Sivashinsky, in this order |
| Dedicated dataset seeds | 412213, 412229, 412241 |
| Training labels | 211, 223, 227, 229, 233, crossed across datasets, methods and tasks |
| Fixed model label | 42, one fixed row per independently fitted dataset |
| Splits per dataset | 160 training resets and 32 validation resets, each 20 steps, plus 256 previously unseen test resets |
| Sensors | All ten official sensor rows at indices 0, 25, …, 225 on a 256-point field, independent Gaussian standard deviation 0.5 |
| Process disturbance | Native zero covariance |
| Evaluation | One H100 rollout per reset and arm, with H20 as its prefix |
| Statistical draws | 20,000 crossed paired bootstrap replicates, seed 20261217 |

The three tasks each receive 768 distinct evaluation resets. A learned arm yields 3 × 5 × 256 cells per task. A fixed arm yields 3 × 1 × 256. Repeated training labels share the very same trajectories. They supply no extra independent reset samples.

The integer origin for dataset d and zero-based environment index e is 10000 d + 3000 e. Training, validation and test reset IDs are consecutive integers starting at offsets 0, 1000 and 2000. These blocks are disjoint from each other and from the development dataset 361027. Episode reset draws use NumPy's native ControlGym generator. Independent PyTorch generators use the split origin plus 101 for actions and plus 211 for observation perturbations. Each split draws its complete arrays once in the original order. Training and validation use independent uniform actions in [−1.1, 1.1]. The test bank contains the matched zero trajectory for every reset. Distinct field hashes, exact alignment of reset IDs, complete test inputs, zero references, masks, sensor operators and noise streams are checked before reporting. A reset collision or mismatch triggers a protocol error. The failed records are retained and no replacement seed is drawn.

All actions use the official simulator step. Burgers and Allen–Cahn terminate at H100. KS runs to H100 of the native 500 steps and retains the implementation's 99 integration substeps per decision. The observation at decision k is C x(k) plus paired noise. The native step's duplicate pre-transition observation is discarded. Full states are restricted to offline identification and labels, sensor construction and post-action diagnostics. Control sees measurements, their masks, past actions and its own internal variables.

## Frozen methods

The training-only rank-32 POD and affine DMDc model supply the common coordinates, normalization, initial prior, A, B, f, C, Q and R. Use the deterministic 256-dimensional covariance eigensolver and POD seed 20301. The rank-16 classical comparator refits the linear map in the first 16 modes. The development code retains its single discrete transition per decision and conventional 0.2 latent time unit.

| Arm | Fits per dataset | Decision rule |
|---|---:|---|
| Zero | 0 | Exactly zero, shared reference |
| DMDc16 | 1 | Rank-16 adaptive KF and clipped finite-horizon affine LQR |
| Linear | 1 | Rank-32 fitted linear MPC with adaptive KF |
| pH | 5 | Original pH-Cayley MPC with adaptive filtering |
| pH fixed | 0 additional | The same pH weights and fixed gain from 200 covariance iterations |
| GRU | 5 | Original GRU-RSSM residual and adaptive MPC |
| Free | 5 | Matched exponential-saturation free residual and adaptive MPC |
| Low-rank Free | 5 | Historical low-rank residual and adaptive MPC |
| Half adaptive Linear | 0 additional | Original rank-32 linear adaptive estimator and the half-action law |
| Half State | 5 | State-trained causal observer and the half-action law |
| Half Contrast | 5 | Contrast-trained causal observer and the half-action law |
| Half Direct | 5 | Causal estimate of eight task coordinates and the half-action law |

The four learned dynamics families train for 60 epochs with matched minibatch and window streams. Select the lowest clean validation loss at epochs 0, 5, …, 60 with the earliest checkpoint on ties. Fixed Linear uses epoch zero. The projected Adam planners share six control steps, 20 iterations, a zero initial plan, a shifted warm start and action limits ±1.2. DMDc16 uses the original unconstrained affine quadratic recursion with the first action clipped before execution.

For the observers use 800 optimizer updates, the last checkpoint, offline coverage, ten sensors, hidden dimension 128 and the matched stochastic streams in `observer.py`. On update t, the PyTorch generator seed is 8,000,000 + 10,000 times the training label + t. The batch contains 160 trajectory indices drawn with replacement and all 21 time points, with causal previous actions. Training adds Gaussian noise at standard deviation 0.5. Each sequence has probability 0.25 of independent 35% missing sensor values. Deployment uses all ten points. The original AdamW step schedule, normalizers and clipping are frozen. No simulator continuation, validation-based observer selection or extra pilot is allowed.

The half-action law uses the fitted DMDc B from that dataset, with H = BᵀB + (0.01/8)I, W = B H⁻¹ and target p = zW. This proxy approximates the input effect in a one-step quadratic objective and omits autonomous drift. It differs from the known physical actuator map on internal tasks. The deployed action is −0.5 clip(p̂, −1.2, 1.2), bounded by ±0.6. State and Contrast have the same 32-output architecture. State minimizes normalized squared latent error. Contrast uses normalized proxy regret plus 0.1 times the state term. Direct uses normalized proxy regret with an eight-output head. The adaptive Linear control uses the identical law applied to its own posterior. A Direct-versus-State difference can reflect both loss and output dimension. A Contrast-versus-State comparison isolates the objective under the matched observer.

## Estimands and inference

For each trajectory, let J be the sum of mean(x(k+1)²) + 0.01 mean(a(k)²) over the specified prefix and J₀ the corresponding no-action cost. The primary outcome is 100 (J₀ − J) / J₀ in percent, averaged over the crossed panel. Report the native cost separately as the sum of ||x(k)||² + ||a(k)||², verified against each negative official reward. Native scoring evaluates the executed actions under a second cost definition.

The primary family consists of the following three H100 differences on each of the three tasks, nine in total.

1. Half Direct minus Half adaptive Linear.
2. Half Contrast minus Half State.
3. Half Direct minus Zero.

Positive differences in percentage points favor the first method. Absolute cost savings are reference cost minus method cost. A strict win requires positive gain difference. Ties are counted separately. The same nine H20 differences form a prespecified secondary family. H20 cannot replace a negative or inconclusive primary endpoint. Original full-strength MPC, alternate dynamics, native-cost effects, risks, tails and additional matched contrasts are secondary diagnostics.

Resample three dataset indices and five training labels independently with replacement per draw. Share the training-label draw across sampled datasets and methods. Within each sampled dataset occurrence draw 256 trajectory indices with replacement. Share them across all paired methods and labels. Compare fixed methods by broadcasting a single reference row, with no extra trained samples. Report pointwise percentile 95% intervals. For each of the two separate nine-comparison families also report two-sided Bonferroni percentile intervals at quantiles 0.05/(2×9) and 1 − 0.05/(2×9). A primary positive finding requires the adjusted interval's lower endpoint to exceed zero. An interval crossing zero is inconclusive. Negative findings, failed cells and unavailable intervals remain in the family. This adjustment is approximate with bootstrapping and only three dataset draws. No combined guarantee is claimed across the two horizon families or secondary diagnostics.

Report both costs, mean gain, paired gain and cost differences, win and tie fractions, negative and negative-or-invalid fractions, worst 10%, lower-tail CVaR10, physical and latent failure rates and invalid costs. Worst 10% averages the 26 lowest gains per 256-trajectory row. CVaR10 weights the 26th observation by 0.6. Use the same definitions as development for any nonfinite cost, solver interruption, truncation, physical threshold 100 max(1, initial mean-square field), and absolute posterior threshold 100. A finite threshold crossing remains in all estimates. Undefined gains invalidate unconditional means and tails and enter adverse-event denominators. The direct arm has no latent field. Report its task-output flags separately. Never exclude a failed sample to form a headline average.

## Prospective sensitivity

The following approximate minimum detectable effects are in H100 percentage points at 80% power under a two-sided normal approximation using 0.05/9 per comparison. They use only the archived development records. With one prior dataset, between-dataset variance is unidentified. Columns assume a dataset standard deviation of 0, 5 or 10 pp. The last column asks whether doubling the number of test resets would help at 5 pp.

| Task | Paired effect | SD 0, n=256 | SD 5, n=256 | SD 10, n=256 | SD 5, n=512 |
|---|---|---:|---:|---:|---:|
| Burgers | Direct − adaptive Linear | 13.665 | 17.193 | 24.944 | 17.185 |
| Burgers | Contrast − State | 8.023 | 13.162 | 22.358 | 13.142 |
| Burgers | Direct − Zero | 13.645 | 17.177 | 24.934 | 17.177 |
| Allen–Cahn | Direct − adaptive Linear | 0.059 | 10.434 | 20.869 | 10.434 |
| Allen–Cahn | Contrast − State | 0.195 | 10.436 | 20.869 | 10.436 |
| Allen–Cahn | Direct − Zero | 0.189 | 10.436 | 20.869 | 10.435 |
| KS | Direct − adaptive Linear | 17.273 | 20.180 | 27.090 | 20.148 |
| KS | Contrast − State | 33.237 | 34.836 | 39.245 | 34.835 |
| KS | Direct − Zero | 17.200 | 20.118 | 27.043 | 20.117 |

For each 3 × 64 development difference matrix, estimate residual variance from the doubly centered sum of squares divided by (3−1)(64−1). Subtract residual variance divided by 64 from the variance of training-row means and residual variance divided by 3 from the variance of trajectory-column means. Clamp these two component estimates at zero. The planning standard error is the square root of dataset variance / 3 + training variance / 5 + trajectory variance / (3n) + residual variance / (15n). Multiply by 3.61454253. Separate dataset-by-training interactions cannot be estimated and this approximation can be optimistic. The small change at n=512 supports retaining n=256. Small effects may remain unresolved. No sample-size change will use confirmation outcomes.

## Execution and integrity

After the common code and analysis freeze, run the following phases with the orchestrator. The middle two phases can overlap. Each host must finish its assigned tasks before a dependent phase begins.

| Phase | Jobs | Resource |
|---|---:|---|
| `external_confirm_prepare` | 9 | CPU |
| `external_confirm_train` | 189 | CPU |
| `external_confirm_observer` | 135 | One dedicated accelerator per job |
| `external_confirm_eval` | 387 | CPU, 256 resets per job |

The 387 evaluation jobs cover 99,072 controlled H100 trajectories. The nine banks hold 2,304 zero trajectories. A task retry uses exactly the same configuration and states. Prior attempts and failure causes remain on disk. No tuning, arm deletion, outcome-based rerun, extra observation layout or interim method selection is permitted. A protocol violation requires disclosure and investigation before interpretation.

The job ledger records completion and identities. The aggregator requires the full matrix before scoring, verifies source and input identities, and archives per-trajectory records, raw seed summaries, paired estimates, a protocol report and SHA-256 checksums. Text uses UTF-8 and LF. Run `python scripts/summarize_wave10_external_confirm.py` only after all stages complete. Use `--archive PATH --out DIRECTORY` for an independent replay of the archived records. This protocol and the exact source revision must accompany the report.
