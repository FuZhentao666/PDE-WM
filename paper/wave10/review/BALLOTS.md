# From ordered starts to block decisions

Run `python -I audit.py --only ballots --out recount`. The check uses the two packaged files for primary and path observations plus `ballot-inputs.npz`. It calculates 175 rows of 32 binary decisions. The audit driver compares all 191 rows with the independent reconstruction from block summaries when you select ballots, feedback and multiplicity together in the complete archive.

## Data layout

Every additional array has 32 ordered training blocks, 256 ordered starts per block, and a varying number of measurements. The first two entries are the raw horizon-500 cost and a supplied binary failure indicator for that policy on that start. Remaining entries depend on the name. Column i in the output refers to block i using the zero-based arithmetic progressions in `SEEDS`. The same column number does not imply a common dataset across studies.

* `rep_` adds 16 arms per flow to the five core policies. The random comparator averages five gains on each start. Its flag is the union of their flags. Withdrawal uses costs and accumulated immediate differences from the paths packet.
* `phase_` covers the two actuator locations and a separate calibration panel. The first seven tests require every specified directional contrast at both locations. All use strict inequalities.
* `control_` gives the external tasks. A third entry records latent alarms, which enter a separate sensitivity check. Directions are tested separately. Counting an additional alarm can invalidate a win.
* `history_` covers the history experiment. The first three tuple entries identify model, observer loss and initialization or update rule. The last two denote planning and observation settings. Where needed, entries three and four give initial and path relative L2 errors. Whole-history linear fits append the squared Euclidean error of the physical gradient estimate for each start. A planning comparison uses the sign of the mean squared-error difference with common normalization.
* Signed replay uses both signs and both resolutions from the paths packet. The reader compares the stored binary costs with the conservative 1% threshold by exact integer products. The block needs at least 13 qualifying starts.

For each contrast the denominator is the untreated cost of the same start. A required alarm or undefined gain prevents the entire block from winning. A gain tie does not win. The reader checks the dataset, decision and count of affected starts against `assigned.csv` only after calculating the decisions. The sums printed for failures count start entries across comparisons. Multiple comparisons may involve the same failed trajectory.

These arrays preserve the inputs to the decisions, including the supplied failure flags. They cannot establish whether an alarm was correctly triggered on the original trajectory, whether a fit used the intended data or how an unobserved continuation would have evolved. Reconstructing the same decision by two routes checks aggregation and alignment. It supplies no additional independent observations.
