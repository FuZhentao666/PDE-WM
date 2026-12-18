# Independent review of ControlGym confirmation

**Burgers is the only task where Direct beat both comparison arms under the prespecified H100 rule.** On Allen–Cahn, Direct improved on zero control and lost to the adaptive linear observer. All three Kuramoto–Sivashinsky (KS) comparisons remain unresolved. Across the nine primary comparisons, four adjusted intervals lie above zero, one lies below zero and four include zero.

## How to interpret the intervals

Each task has **three independent dataset clusters** and five crossed training labels. Resampling three clusters yields just ten possible unordered cluster counts. The 20,000 draws improve numerical precision conditional on these data. They provide little information about the tails of variation across new datasets. Treat the Bonferroni percentile intervals as **descriptive**. The quantiles follow the [preregistration](preregistration.md), but this design cannot establish strict 5% family-wise error control or guaranteed simultaneous coverage. An unresolved comparison leaves the direction uncertain.

H20 reuses the first 20 steps of each H100 rollout. Its separate secondary family has three positive, two negative and four unresolved intervals. In particular, the KS Direct gain over zero at H20 (+14.193 pp) does not resolve its H100 effect. The results apply to the native reset distributions, including the one-direction reset families of Allen–Cahn and KS.

## H100 differences by dataset

Entries are mean differences in project gain, in percentage points (pp). Positive values favor the first arm. Direct, adaptive Linear, Contrast and State all use the same half-action law. Only Contrast versus State isolates the objective at fixed architecture. Each dataset column averages five matched training labels and 256 resets. Fixed references enter once per dataset and are shared across labels.

| Task | First arm − reference | 412213 | 412229 | 412241 | Overall | Adjusted interval | Strict wins / 3,840 |
|---|---|---:|---:|---:|---:|---:|---:|
| Burgers | Direct − adaptive Linear | 22.963 | 13.742 | 15.165 | 17.290 | [7.785, 26.378] | 3,612 |
| Burgers | Contrast − State | 14.589 | 13.270 | 23.286 | 17.048 | [2.101, 38.459] | 3,062 |
| Burgers | Direct − Zero | 63.077 | 55.179 | 63.418 | 60.558 | [49.234, 67.272] | 3,840 |
| Allen–Cahn | Direct − adaptive Linear | −2.379 | −2.396 | −2.895 | −2.557 | [−3.002, −2.197] | 77 |
| Allen–Cahn | Contrast − State | −0.231 | −0.065 | −0.352 | −0.216 | [−0.502, 0.016] | 1,357 |
| Allen–Cahn | Direct − Zero | 6.105 | 5.937 | 5.501 | 5.848 | [5.418, 6.272] | 3,840 |
| KS | Direct − adaptive Linear | 4.135 | 4.673 | 6.111 | 4.973 | [−1.502, 10.780] | 2,753 |
| KS | Contrast − State | 15.931 | 3.521 | 7.512 | 8.988 | [−4.837, 22.959] | 2,744 |
| KS | Direct − Zero | 2.274 | 2.441 | −0.531 | 1.395 | [−4.469, 7.555] | 2,403 |

## Paired risk and failed cells

The panel contains 99,072 controlled H100 rollouts and 2,304 zero references. Each comparison uses 768 distinct test resets per task. Reusing each reset across training labels gives 3,840 paired observations. Treating these observations as independent would overstate precision. All primary pairs were finite with no ties. A loss against another controller can still represent a gain against zero control. The secondary adverse-rate comparisons below count negative or invalid gains relative to zero control.

- On Burgers, Contrast and State fell below zero control on 4 and 183 observations respectively. The paired adverse-rate difference was −4.66 pp. On Allen–Cahn, all four half-action arms improved over zero in every observed cell.
- On KS, Direct fell below zero in 1,437 of 3,840 observations (37.42%). Its mean gain was negative in 5 of 15 dataset-by-training rows. Its mean lower-tail CVaR10 was −2.922%. Direct and adaptive Linear both lost to zero in 1,000 paired observations. Only Direct lost in 437 and only Linear lost in 1,635, giving a paired adverse-rate difference of −31.20 pp.
- On KS, Contrast and State lost to zero in 2,908 and 3,106 observations respectively. The paired adverse-rate difference was −5.16 pp with a pointwise 95% interval of [−35.21, 29.90] pp. Both controllers had negative mean gains against zero.
- On KS, Free and Low-rank Free had 10 and 12 nonfinite predictions at H100. All occurred among the 1,342 and 1,381 latent-threshold flags respectively. Free also had five finite physical-threshold crossings, all flagged in latent space. These overlapping counts must not be added. Both arms retain all 3,840 observations in adverse rates. Their unconditional gains, costs and gain tails remain unavailable. Direct has no latent field and recorded zero task-output flags. Zero observed events cannot establish zero population risk.

## Reproduction checks

All 720 archived records matched their job ledgers, normalized source records and canonical digests. The 12 execution source hashes matched commit `1892ad511298608b8e77d25543420577556f91c0`. Running the original CLI from that revision on the same jobs reproduced all eight generated files byte for byte, including [the manifest](manifest.json). This review is a separate note outside that manifest.

All 4,032 reset IDs and initial-field hashes across train, validation and test splits were distinct. The nine evaluation banks had different noise streams. Within each bank, every arm matched the ordered resets, sensor operators, masks, noise and zero references. Direct Windows CPU regeneration differed by at most 1.20 × 10⁻⁷ in the random arrays. Reproducing fused multiply-add rounding with the same seeds matched all 27 split noise hashes, nine decision-noise hashes and 18 training and validation action hashes. The archive supports checking the recorded inputs and outcomes. It does not contain every simulator state or trained weight.

An independent calculation from [the archived records](records.jsonl.gz) checked 4,080 estimates and availability indicators across both costs. It resampled explicit dataset, training and trajectory indices with seed 20261217, using fresh trajectory draws for each dataset occurrence and sharing them across methods and labels. All 18 adjusted intervals and 90 pointwise intervals for gain, savings, wins, ties and adverse-rate differences matched [the full statistics](statistics.json) to within 3 × 10⁻¹³ at either endpoint.
