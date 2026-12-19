# Does a correction of the previous command create its own feedback?

Unzip the packet and run `python -I feedback.py --out recomputed`. Use Python 3.11 or 3.12 and NumPy 1.26 or later. No model library, network connection or simulator is needed. The directory must be new. The program checks hashes, reconstructs the fixed-observation linearization from the spatial response and fitted tap matrices, recalculates terminal performance and counts the eight registered events per task. Recomputed tables are checked against supplied references.

## Policy definitions

W uses training second moments and a nominal model for increments of the load. E learns the load increment by supervised regression. Each uses the most recent six sensor increments, with the predicted response to the previous command removed. The two filters use the same sparse sensor geometry. Commands are clipped at 1.2, projected onto the forcing plane, then scaled radially to respect that cap. Measured histories depend on the policy.

Write R for the row-command to sensor response, P for the actuator projection and W_j for the six tap matrices. Under prescribed sensor histories, before clipping, the command return from lag j is g R W_j P. The scale g* is the reciprocal of the largest real eigenvalue of R times the sum of taps times P. It locates a root at one. A radius below one in this calculation concerns command perturbations with observations fixed. It does not establish stability of an evolving field.

* The two stress panels use half and quarter integration steps at fixed physical times. Gains g80, g101, g105 and g120 are multiples of g* expressed as percentages. Two crossed arms scale R to set the effective return to 120% with 80% output, or conversely. At 120% output two more arms attenuate either the leading left eigendirection or the perpendicular direction within the forcing plane by one third. Every stress panel has its own untreated control.
* The utility panel uses the half step. It includes W and E with fixed gains 1, 1.4, 1.5, the 80% and 90% rules and the high-output low-return intervention. The comparisons also include field readouts C and F at two output scales with or without projection, and learned load readouts G and L at three gains. C and G use recurrent estimators. F and L use linear histories. The supervision, timing and model classes differ.

## Format

`inventory.json` lists the block labels in the order training data, training seed, test starts, observation noise. The 32 blocks in each flow have 256 assigned starts each. The two flows use common labels. Each solver, policy and horizon is paired within a block. Use `feedback.npz` with pickle disabled.

* The charge and event arrays use block, arm, start and field axes. Charges are the terminal cumulative total, field cost and effort on each 500-period path. They were accumulated separately at single precision. Recompute each gain using its own panel's untreated total. Finite alarms stay in estimated costs and gains. Any missing gain makes the mean and both lower-tail summaries unavailable.
* The event arrays record the first physical, internal, readout and numerical alarms. The next two fields are the first finite excess in the vorticity increment and the first sustained command, all one-based. A missing event is -1. An excess requires a finite increment in the root mean squared vorticity exceeding 1.01 times the bound from the external and maximum actuator input. A sustained command requires the absolute signed average projection on the leading direction over four actions to exceed two. The last field marks a missing H500 norm or applicable leading diagnostic.
* The response and projection arrays are fixed per flow. Coefficients use block, filter, six consecutive oldest-first taps per sensor, and output channel. The reader constructs a 48 by 48 history matrix using row vectors with the oldest action first. It also checks its determinant at unity against the eight-dimensional steady return. These are linearizations of the controller with observations held fixed.

## Interpretation

Each binary event requires a clean untreated trajectory on every start in every involved panel. A clean positive arm must additionally be free of alarms, invalid diagnostics and growth excess on all 256 starts with positive mean pathwise gain. The three stress hypotheses require a conjunction across both filters and refinements. They test the crossed output and return, the two directions, and the separation between a root near one and a sustained action before excess at 120%. In the utility study W at 90% must be clean positive, then must beat every clean comparator within each specified group. Ties lose. The one-sided binomial tail at one half is multiplied by 16. At 5% this needs 25 successes in 32 blocks. Estimates use 20,000 paired resamples of those 32 blocks.

These checks condition on the supplied field costs, alarms, fitted readouts and alignment. They cannot re-establish eligibility of test starts, re-integrate the PDE, date events independently from a time history or establish causal attribution from timing alone. The pilot contributes no test votes.
