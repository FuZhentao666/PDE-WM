# Check the six families of block decisions

Run `python -I -S multiplicity.py --out recounted` in the extracted directory with Python 3.11 or later. This uses only the standard library. It needs a new output directory. The calculation starts with 32 observed blocks for each comparison. It recovers 6,112 binary decisions, 191 counts, upper tails under probability one half, adjusted probabilities and simultaneous one-sided lower limits. The reference table is read only after regrouping the supplied margins and computing the decisions. The separate empirical packets provide additional checks using start-level data.

## Rules

* Each file below contains the quantities for one family. A win requires every applicable strict condition and absence of the required failure indicators. Ties lose. Extra failures on stressed arms are allowed only where the event definition explicitly uses their frequency.
* `replication` contains 53 internal tests. For ordinary comparisons the first margin must be positive. For a reversal majority it is a fraction that must exceed one half. Withdrawal requires a positive immediate difference and a negative long-run response.
* `phase` contains 32 comparisons. Every margin in the list must be positive. A group with several required orderings contributes just one binary outcome.
* `return` contains the H500 arm and paired block means used in the 16 previous-command tests. Crossed feedback, direction and separation from the immediate boundary require the two filters and both integration refinements. Utility requires positive improvement and clean comparators. The separate feedback packet spells out the conditions and includes per-start data.
* `cg_blocks` contains 54 external comparisons in both directions. These use the original alarm set and a positive gain difference. A second alarm definition is checked in the full study.
* `ks_blocks` contains 32 history comparisons. The number of margins depends on the comparison type. All must be finite and positive.
* `signed_replay` has four tests. A block requires at least 13 of 256 starts satisfying the two-sign and two-clock criterion with no required alarm.

A smaller family was registered with each individual study. To assess sensitivity to multiplicity we also charge all 191 directional tests. This does not correct for choosing to run later studies in light of earlier observations. It does not change the original verdicts. The lower limit is computed by inverting the binomial upper tail on a dyadic grid with spacing 2^-60. The integer upper-tail test determines the decision.

## Post hoc sensitivity to block labels

The new columns in `decisions.csv` give the smallest number of binary label flips that could change each decision. Starting from a passing count w with threshold t this is w - t + 1. Starting below the threshold it is t - w. These are deterministic distances conditional on the archived outcomes. They do not quantify the probability that any record is wrong.

`sensitivity.csv` considers one-sided damage to the list of passing results, retaining 32 in the denominator. A changed label makes its block lose at every endpoint using it. Up to four labels are allowed in total across the five seed grids. The internal and previous-command studies share training labels and are grouped together. Other grids are separate. Shared indices affect all eligible environments and comparisons on a grid. Each grid enumerates all subsets of the prescribed size. Combining these maxima across grids gives the smallest number of surviving tests under a common selection of labels, with one achieving selection listed. The separate-test lower bound instead lets every endpoint choose its own worst labels.

This sensitivity treats the fixed calibration of the phase and signed experiments as given. It does not perturb training data, solvers, test distributions or eligibility criteria. A defect in a shared solver or in a common fixed calibration could alter many labels at once. Nothing here excludes that possibility.
