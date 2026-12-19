# Orientation and the ordering of seven feedback rules

Use Python 3.11 or 3.12 and NumPy 1.26.4. From this extracted folder, run

~~~bash
python -I rotation.py --out orientation.csv
~~~

This packet audits a post hoc comparison of the prespecified pairs. It contains only numeric arrays and standalone analysis code. The code needs no network, training files or GPU. It recomputes all 1,080 interactions and prints nine rows. Each printed change is the difference in gain between reset and the nominal three-step planner on a transverse background minus their difference on a parallel background of equal amplitude. Positive favors reset upon rotation. Percentage-point differences are calculated separately for each phase of the drive. Phase-specific untreated costs differ.

The array is little-endian float64. The five axes are the 24 contexts in SETTINGS, five horizons, three cyclic phases, 246 branches in LABELS and eight quantities in FIELDS. Each context includes the untreated path, seven rules at three deterministic information levels and the same seven rules for each of 32 complete histories of measurement noise. The settings include three additional contexts with advection suppressed. The first three quantities are total cost, state cost and effort. The remaining five sum to the untreated cost minus the branch cost. See the paper for the algebra. No alarm occurred in this panel. The larger simulation networks and turbulent test cases are outside this check.

The prespecified 20,000 percentile resamples use one common draw of 32 history IDs across all matched columns and phases. Intervals describe noise on these particular constructed settings only. There is no sampling distribution over background amplitudes, solvers or phases. Deterministic cells receive no interval. No directional hypothesis test or selection rule is added.
