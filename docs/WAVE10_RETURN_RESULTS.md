# What the previous-command correction changes

[Registered design](WAVE10_RETURN_PREREGISTRATION.md) · [All 16 block events](../results/wave10_archive/return/tests.csv) · [Pairwise gains](../results/wave10_archive/return/effects.csv) · [Event records](../results/wave10_archive/return/events.csv)

The study completed eight pilots and all 384 independent-stage assignments without retries. Each task uses 32 blocks of 256 new starts. The fits share training inputs with earlier studies. Neither task borrows starts from the other as extra observations. The two stress panels change only the integration step. They use the same physical clock and measurements at the same decision times. The utility comparison uses the half step.

## Locating the failure

W uses model-based second moments to estimate the hidden forcing and E fits the forcing by supervision. Both read six sensor increments and subtract the nominal response to the preceding command. Increasing this subtraction can amplify a command through the next observation update. The reference value g⋆ places a unit root in a linearized recursion with the state held fixed.

At high output gain and low feedback gain we found zero finite growth excesses on either task, at either solver refinement, for both readouts. At low output gain with high feedback the rate ranged from 98.5% to 100.0% (rounded). Reducing feedback along its leading direction also removed all observed finite excesses. A perpendicular change of the same matrix norm left between 77.4% and 100.0%. All three registered mechanism events held in every block of both tasks. The last of them compares a small overshoot with a larger one. Crossing the linearized unit root does not imply failure over a specified finite horizon.

The event is a finite one-step departure from the input envelope. The numerator does not include a nonfinite failure lacking such a witness. The denominator still includes the failed start. See [validation by assignment](../results/wave10_archive/return/validation.csv) for the independent arithmetic checks.

## Utility at 500 decisions

The prespecified candidate is W with both gains at 0.9g⋆. It had no alarms or invalid results in the utility panels. Effects below are candidate minus comparator in percentage points. Brackets are descriptive paired 95% intervals over the 32 blocks. The eight-frame linear load predictor is L. C predicts the current field's actuation coordinates.

| Comparator | Jets | Turb |
| --- | ---: | ---: |
| Zero | +32.01 [31.83, 32.18] | +14.03 [13.83, 14.24] |
| W at 1.4 | −0.01 [−0.05, 0.02] | +0.30 [0.12, 0.48] |
| W with high output and low feedback | +0.48 [0.41, 0.54] | −0.48 [−0.65, −0.32] |
| L at 1.5 | −1.85 [−2.01, −1.69] | −0.87 [−1.07, −0.67] |
| C at 0.25, full action span | −26.77 [−27.01, −26.54] | +18.05 [17.53, 18.56] |

The candidate's adverse rates were 0.024% in Jets and 8.47% in Turb. The average lower-tenth gains were +18.05% and −4.61%, using fractional mass within each block. W at a fixed 1.5 had six invalid gains and seven physical alarms in Turb. Its unconditional mean and every contrast requiring it remain unavailable. The same comparison can have block wins when a block has no invalid or flagged paths.

The candidate passed the clean positive event in both tasks. It beat all four specified supervised E alternatives and all eight current-field references often enough to pass in Turb alone. It failed to establish superiority to the three fixed W rules, or to all six learned load references, in either environment. The evidence supports separating the feedback channel from output scaling, with limited evidence of a utility benefit from the proposed calibration.

## Checks and multiplicity

All 512 votes reproduced from 999,424 assigned path and arm records. The separate reader checked 2,816 linearizations and 2,578 statistics. Ten of 16 tests passed at 25/32 and all ten also passed at 27/32 when pooling 191 tests. Pooling is a sensitivity analysis. Across all six original families, 83 tests passed their own correction and 79 passed the pooled one. At least five block-decision changes are required to alter any one of the twelve primary study decisions at the pooled threshold. See the [ballot analysis](../results/wave10_archive/all_families/vote_changes.csv).

Linux and Windows regenerated identical CSV data for blocks, votes, contrasts, coefficients and validation. In the tests table one simultaneous lower bound differed by 5.56 × 10⁻¹⁷ due to rounding, with unchanged counts and decisions. Reproduce using `python scripts/reproduce_wave10.py --statistics --only return families joint_family all_families` with the complete release or add `--partial` while the release is interim.
