# Feedback direction, time stepping and matched refits

18 December 2026. This auxiliary mechanism study is registered while the [original internal](WAVE10_INTERNAL_PREREGISTRATION.md) and [sensor translation](WAVE10_PHASE_PREREGISTRATION.md) outcomes remain sealed. It addresses a hypothesis discovered during additional development. None of its tests can replace an earlier comparison. Source, assignment and protocol hashes are published before generating the new evaluation banks. Operators have access to the machines. No third party holds the test data.

## Motivation and limits

A previous-action correction makes the [command history](WAVE10_FEEDBACK_LIMIT.md) a feedback loop. Development on the fixed dataset-42 coefficients suggested that, at high output gain, attenuating the leading direction of the correction can remove a failure which remains after an equal contraction orthogonal to it. A large command persisted before finite, excessive vorticity growth. First-unit-root algebra at a steady state does not prove any of these observations on the driven PDE. We will test the direction, the independent effect of output and return strength, and how the measured failure changes with the solver. Separately we test whether a scale set to 0.9 of the nominal unit-root gain improves control relative to several conventional rules. The gain and all stress levels have been informed by development runs. The pilots at e981508 informed this protocol. A current-field FIR at the same sensors did much better in Jets than the forcing predictor. In Turb the forcing FIR at 1.5 and W at its default gain both did better than W at the proposed scale. We retain these comparisons and every fixed scale.

## Eligible population

Use 32 independent assigned blocks per flow. The two flows share geometry and pseudorandom labels. Within a flow the unit is one new training draw paired with 256 new starts. The 32 training populations are shared with the **training side only** of the internal replication, so there is dependence across studies. The earlier studies' evaluation records and scores are never training or design inputs.

For $i=0,\ldots,31$, use the training split of dataset $511013+137i$ and stochastic fit label $601+2i$ in Jets and Turb. Each method uses the eight common, training-only teacher streams at the original cosine grid. The internal study generates them at BW1000 precision with its full-state simulator teacher. Reuse the deterministic supervised load filter once per population. Recompute training-only nominal moments and fit the two eight-frame ridge references. Train two GRU observers from the original observer code and dataset-specific seed with 800 updates, changing only the output directory. Two environments times 32 blocks times three fit jobs and three evaluation jobs is **384 jobs**. A separate pilot uses 16 starts on dataset 42, pre-existing coefficients and neural label 101. The pilot contributes no confirmatory evidence.

Test field seed $83102801+211i$, observation noise seed $93112901+211i$, forcing seed 17 above noise. Use the original CPU sampler and multi-jump law over 500 control periods. The complete, noisy sparse measurements use 36 sites at SD 0.02 for Jets and 16 at SD 0.03 for Turb. No measurements outside the cosine grid. Compare ordered start hashes within each flow against both previous series and the original development splits via the published sensor-study eligibility certificate. Reject any overlap or mismatch. Use identical ordered initial fields, disturbance trajectories and measurement noise in every arm and both refinements, with each arm observing its own state. Keep an untreated reference in every panel. All costs and paired gains must use the actual panel-specific untreated trajectory. Across panels or refinements never subtract gains under a presumed common denominator.

The published runner must verify its own source, the recipe digest, the eligible bank and each actual input hash. Fit identities must agree across panels and observed training labels. Only status, input integrity, resources and technical failures may be examined during the independent run. Retain every attempt and every assigned start. Do not open outcomes until all assigned jobs close. An engineering exception may be retried under the same configuration with full provenance. If a technical issue affects the locked calculation, disclose the issue and withhold any unverified claim. No endpoint changes, exclusions, stopping or new training selections using these outcomes.

## The paired interventions

Denote the nominal sensor-moment Wiener readout by W and the separately supervised incremental load readout by E, as defined in [the earlier study](WAVE10_PHASE_PREREGISTRATION.md). Each is fitted again for every independent block. Same six increments, startup zero padding, full measurements, fixed filtering weights at deployment. Let $R$ be the nominal command-to-sensor response at the fixed sites, and $P$ the actuator projection. For each matrix sequence, set

$$
M=R\sum_{j=0}^{5}W_jP,\qquad g_*=\frac{1}{\lambda_1(M)}
$$

where $\lambda_1$ is the simple largest positive real eigenvalue. The study needs a real leading direction and a rank-two actuator plane. A calibration violating the explicit numerical checks in source is a failed design condition. Do not redraw a training population. A reference gain $g$ multiplies the readout before the standard box, projection and radial normalization. The sign of the executed command is negative. The substep size is the original divided by 2 or 4. Increase substeps by the same factor, hold forcing and command fixed over the period and evaluate the original 64 by 64 float32 solver. The periods are 0.05 in Jets and 0.1 in Turb.

In each stress panel simulate one untreated policy and eight arms for each of W and E, giving **17 arms**. Denote the uniform transformation by $(o,r)$. Use readout gain $og_*$ with the previous-action subtraction matrix $(r/o)R$. Cross $o,r\in\{0.8,1.2\}$, giving four policies. The high output with low return and the low output with high return separate attenuation of the correction from a change in proposed output. Add $(1.01,1.01)$ and $(1.05,1.05)$. For the last two arms fix $o=1.2$. Replace $R$ by $(I-uu^\top/3)R$ where $u$ is the unit, column-form left eigenvector of $M$ associated with $\lambda_1$, or use the unit direction $v$ orthogonal to $u$ within the forcing plane. Call the former leading and the latter perpendicular. Both alter the command transformation by $1/3$ in Frobenius norm. The effective response, physical effort and instantaneous proposal changes may differ. The stress panels run at both refinements.

The **27-arm** utility panel uses half the original step. At each of W and E evaluate fixed gains 1, 1.4 and 1.5, the two training-coefficient rules $0.8g_*$ and $0.9g_*$, and the high-output low-return intervention. Add the untreated policy, eight field-reference policies and six forced-load references. Field policies C (recurrent Contrast) and F (current-field FIR) each use 0.25 or 0.5 post-constraint scaling with the ordinary box or with projection to the forcing span, as in the main study. Forcing policies G (recurrent direct load readout) and L (eight-frame FIR trained against the load) each use gains 0.5, 1 or 1.5 before clipping and projection. All observe the same causal information. Both FIR heads use the ordinary mask-augmented regression protocol with the same ridge setting. The FIR window, GRU memory, startup procedure and training objectives remain different. Matching the training population and measurement design does not equalize inductive bias.

## Metrics and analysis

Preserve all 500 steps. Each stage charges half the mean squared vorticity plus 0.01 times the mean squared command. Evaluate at H20, 50, 100, 200 and 500. Recompute per-start gain as $100(J_0-J)/J_0$ in float64 from the actual accumulated costs. Any invalid or nonpositive untreated denominator or nonfinite cost makes the corresponding gain unavailable. Keep finite alarms in means. No conditional finite mean can replace a missing unconditional mean. Report field, effort, raw cost, gain, adverse rate (negative or invalid gain), rounded lower 10% mean, fractional CVaR10 and paired changes, including unavailable effects. An ordinary failure is the union of an invalid gain, nonfinite field or effort, detected nonfinite module, physical alarm, readout alarm, available internal alarm, invalid H500 action norm or an invalid applicable leading-command diagnostic. Physical alarms include a field cost above 100 times the greater of one and the initial energy. Absolute readout or monitored internal magnitude above 100 is an alarm.

A separate diagnostic Eₓ is the existence of a **finite** one-period increase in vorticity RMS exceeding 1.01 times

$$
\Delta\left(1.5\cdot 1.5\,k_f+\max_{v\in\{-1.5,1.5\}^8}
\left\|\sum_i v_i U_i\right\|_{\rm RMS}\right)
$$

where $U_i$ are the eight actuator shapes and $\Delta$ the physical control period. The input bound covers all allowed actions, all phases and amplitudes up to 1.5. This witnesses incompatibility with nonpositive unforced enstrophy production at the grid norm under the same input. A nonfinite endpoint supplies no such finite witness. Define a held command at the first time the absolute signed mean of the last four projections of executed commands on $u$ exceeds 2. Time indices start at 1. A missing event is censored at H500. No re-integration or removal of difficult trajectories.

Report whole-block averages, contrasts and pointwise 95% percentile intervals from 20,000 draws resampling the 32 paired blocks with seed 20261217. Each block already samples training, continuation and test sets. All refinements, methods, gains, starts and times within it are dependent. Do not bootstrap arms or label a coefficient sweep as independent trials.

### Confirmatory family

Use eight one-sided events per task at H500. All conjunctions must hold. A **clean positive** policy has no ordinary failure or finite growth excess in any of the 256 starts, is compared with an equally clean untreated reference and has strictly positive mean pathwise gain. For each event the untreated reference in each involved panel must be clean. A **utility win** requires a clean positive candidate, no failure or excess in any included comparator and strictly positive mean paired gain difference over every comparator. Ties or incomplete evidence lose. For events 1 through 3 require every inequality for **both W and E and both solver refinements**. A specified frequency of Eₓ in a stressed arm is measured over all assigned starts, treating a failure without a finite witness as zero for that frequency. Stressed arms can fail by design.

1. Cross output and feedback. At each of the two output gains, the low-return arm is clean positive and the high-return arm has Eₓ on strictly more than half of starts.
2. Direction-specific intervention. Leading is clean positive, perpendicular has Eₓ on strictly more than half.
3. Separation from the immediate boundary. At $(1.01,1.01)$ fewer than 5% of starts have an ordinary failure or Eₓ. At $(1.2,1.2)$ strictly more than half of all starts have a held command strictly before Eₓ.
4. W at $0.9g_*$ is clean positive in the utility panel.
5. The same W wins against its three fixed gains.
6. It wins against the three fixed E gains and E at its own $0.9g_*$.
7. It wins against all six G and L references.
8. It wins against all eight C and F references.

Test each event probability against at most one half using a binomial upper tail at 0.5 over the 32 blocks. Multiply by 16 and cap at one. At level 0.05 this needs at least 25 wins. Report simultaneous one-sided Clopper–Pearson lower bounds at $0.05/16$ and a sensitivity multiplying raw probabilities by 101 for the three internal families combined, which requires 26 wins. This sensitivity does not revise earlier declarations. The tests address recurring **batch events**, with no continuous stability certificate or universal method ranking. All additional analyses are descriptive.
