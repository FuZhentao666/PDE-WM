# ControlGym replication with independent training and reset batches

Registered on 18 December 2026 before drawing this series. The [previous confirmation](WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md) and its [results](../results/wave10_archive/external_confirm/REVIEW.md) are public. They prompted this follow-up. Three independent datasets per task give imprecise information about between-dataset variation. All three original tasks, all eleven active arms, the uncontrolled reference and all original primary comparisons are retained. We add one deterministic offline linear reference that was already used in the internal study. The earlier and new results remain separate. Nothing here changes any earlier endpoint or submission decision rule.

## Question and population

How often does a gain difference have a given direction in a fresh batch of 256 partially observed control episodes with complete scores for every assigned trajectory? The event also requires the absence of common plant alarms. We test the generality of the choice of estimator objective, the strength of a finite linear history, and the pH comparison against simpler dynamics at a shared planning budget. A population mean gain, the probability of an improvement on a single start and this batch event are different estimands.

One block per task is one fresh training dataset, one fit label and one fresh 256-reset evaluation bank shared by every method. For i from 0 through 31 use dataset d = 416701 + 257 i and stochastic initialization t = 1201 + 2 i. The label 42 identifies deterministic fits and has no replicated weight. Reuse the same label scheme across tasks. Do not pool tasks as independent experiments. Each PDE contributes 32 independent blocks and 8,192 evaluation starts. Inference assumes exchangeable independent draws from the specified generator within a PDE. The implementation uses predetermined pseudorandom streams.

Run the official ControlGym 1.0.0 Burgers, Allen–Cahn and Kuramoto–Sivashinsky (KS) tasks, in that order. Use the fresh split function and episode semantics of the earlier confirmation. Training has 160 independent 20-step trajectories, validation has 32, and test has 256 uncontrolled 100-step paths. With zero-based environment number e, use consecutive native reset seeds from 10000 d + 3000 e + offset, with offsets 0, 1000 and 2000. Split origin +101 seeds PyTorch training or validation controls. Origin +211 seeds PyTorch observation noise. Test controls for the reference are zero. Train and validation actions are uniform in [−1.1, 1.1]. Check the native defaults, exact sensor operator, zero covariance of process noise and reward timing.

Before fitting, check all assigned reset IDs, initial-field hashes at both stored and single precision, split sizes, train and evaluation identities. Compare against the prior development and confirmation reset families (361027, 412213, 412229, 412241) within each PDE. No exact initial-field collisions, noise stream reuse or replacement draws are allowed. Preserve and disclose any invalidating collision. The native initial families for Allen–Cahn and KS vary along only one direction each. The conclusions do not extend to arbitrary initial fields.

## Training and evaluation

The training split supplies rank-32 POD, affine DMDc, priors, covariance estimates, normalization, labels and the shared nominal input map. DMDc16 refits inside the first 16 modes. Use the earlier methods unchanged, including 60 training epochs with validation every five epochs including epoch zero for pH, Free, Low-rank Free and GRU. Linear uses epoch zero. Standard MPC uses 20 projected gradient iterations and planning horizon six. The fixed-gain pH uses the same pH checkpoint as adaptive pH. Every learned observer gets exactly 800 updates on the offline split. No full-state teacher rollouts or identification on the evaluation bank are used. The budget matches the previous external protocol.

Ten paired noisy sensors at indices 0, 25, …, 225 have SD 0.5. Each arm sees its own current noisy measurement, mask and executed action history. Test on identical reset IDs and pre-drawn observation-noise arrays. No current full-state data, true future fields or reference costs enter any controller. Native pre-transition rewards and post-transition project costs are both recorded at H20 and H100. The official termination time for KS is 500. Its first 100 native decisions enter this study. H20 is a prefix.

| Arm | Source and action |
|---|---|
| Zero | Shared untreated trajectory |
| DMDc16 | Adaptive rank-16 KF and clipped affine LQR |
| Linear, pH, GRU, Free, Low-rank Free | Original matched adaptive MPC variants |
| pH fixed | Same dynamics and MPC, constant gain |
| Half Linear | Adaptive linear KF followed by the shared half-action law |
| State, Contrast | GRU with state or decision-contrast loss and common latent output map |
| Direct | GRU trained directly in the task coordinates |
| FIR | Fixed eight-frame ridge readout of the same task coordinates on the same offline data |

Half Linear, State, Contrast, Direct and FIR all use −0.5 clip(p, −1.2, 1.2). The target is the current POD coordinate mapped by the earlier regularized training-only DMDc input inverse. FIR uses the exact internal implementation, a ridge coefficient of 0.001, input features including masks and previous actions, zero padding, and the same analytic augmentation moments for dropout and additive noise. It has no recurrent learned state or tuned task-specific scale. Output magnitudes and reconstruction errors from different coordinate spaces cannot be compared indiscriminately.

The 96 preparation tasks, 480 dynamics tasks, 288 accelerated observer fits, 96 FIR fits and 1,152 closed-loop tasks give **2,112 jobs**. Shared untreated paths are generated during preparation. All causal arms run on CPU in the official simulator. Every split, checkpoint, model mapping, task, source and run attempt receives provenance. No test score is examined until the entire series closes. Only scheduling, input checks, resources and technical errors may be inspected. A technical retry must use the same configuration, data and source and preserve previous attempts. A scientific failure never triggers a redraw. Any need to change the locked calculation must be reported and the affected claim withheld.

## Primary event family

Project cost is the sum over decisions of mean squared field after the transition plus 0.01 times mean squared action. Compute gain per reset as 100 times (uncontrolled cost − controlled cost) / uncontrolled cost. Each pair uses the same positive untreated denominator. Evaluate all nine ordered comparisons **and their reversals** at H100 on each PDE.

| First arm | Second arm | Motivation |
|---|---|---|
| Direct | Half Linear | Prior adaptive comparison |
| Contrast | State | Prior same-architecture loss comparison |
| Direct | Zero | Prior benefit comparison |
| Direct | Contrast | Task output versus latent output |
| Direct | FIR | Nonlinear recurrence versus linear history |
| Contrast | FIR | Latent surrogate versus linear history |
| pH | Linear | Structural residual over a matched linear predictor |
| pH | Free | Exponential-saturation residual control |
| pH | pH fixed | Filtering at fixed pH weights |

For either ordering a block is a win only if **every** score is valid, neither active arm nor its untreated reference has any common alarm, and the mean of the 256 paired gain differences is strictly positive. Use the same per-reset gain array for both directions. A tie counts for neither. A common alarm is a nonfinite score, nonpositive denominator, numerical module failure, physical threshold violation or unexpected truncation. Physical alarms use the original threshold of 100 times the larger of 1 and the initial mean squared field. Correct termination at the designated episode length is normal. Internal threshold crossings at absolute value 100 refer to different coordinates (latent field versus task output). Report them separately and add a sensitivity count requiring them to be absent in both arms. This sensitivity does not define a second significant result.

Use the exact upper binomial tail at probability one half for the one-sided null that this event occurs with probability at most one half. Each direction must succeed on its own merits. In particular, failure of one direction does not imply success of the reverse. Bonferroni over 3 × 9 × 2 = 54 hypotheses at family level 0.05 requires 26 of 32 wins. Also give the one-sided simultaneous lower probability limits by exact inversion. For context show the same raw p values adjusted across 155 prespecified batch events, counting the internal 53, sensor 32, return 16 and external 54. This sensitivity has no effect on the earlier families and it cannot retroactively turn the whole adaptive research program into one prospective study.

## Secondary evidence

Publish all block-level quantities. Use unweighted block means, paired differences in percentage points and raw cost, path wins and ties, raw controlled and zero costs, lower-decile means and CVaR of gain, negative and negative-or-invalid rates, numerical, physical, latent or output alarm fractions. Retain all trajectory slots. If a required operand is invalid, withhold the corresponding unconditional estimate and interval. Use descriptive paired percentile intervals based on 20,000 outer block resamples, seed 20261217. Reuse the same resampled block positions for both arms. A block comprises its assigned starts and fit. Report H20 and native reward-cost results as descriptive sensitivities only. The official reward uses state and action squared sums at the pre-transition state. Report project and native scales separately. A small or negative finding never changes the population, direction, horizon or choice of endpoints.
