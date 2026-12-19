# Audit the intervention results on CPU

Unzip this folder and run `python -I paths.py --out recomputed` with Python 3.11 or 3.12 and NumPy 1.26 or later. The code has no other dependencies or network access. It checks the payload hashes, recalculates the registered block decisions, regenerates descriptive intervals and writes `recomputed/paths.csv`. Each mean uses all assigned starts or is left blank. An adverse event means a negative gain or invalid gain. Frequencies of positive decisions and mean gains have different sampling interpretations.

## What can be checked?

- Nine withdrawal tests and the immediate, downstream and total savings for intervals [0,500] and [50,250] on three tasks.
- Five controllers in the Jets phase and amplitude experiment, including both refined clocks and the original one, with no invalid start removed.
- Two flow tasks with two command sources in signed replay. Each input sequence and its negative must both clear 1% saving on both clocks, including the prescribed summation margin.

`published.csv` retains summary estimates, descriptive intervals, numbers of incomplete blocks, votes and adjusted probabilities. Extra counts of invalid starts per estimate are calculated on extraction. The 554 rows include alternative horizons and repeated outcomes on shared starts. They are not 554 independent tests. Every interval resamples the same 32 block positions with replacement 20,000 times at seed 20261217. Only the nine withdrawal votes (family size 53, including other comparisons) and four signed replay votes (family size 4) have formal one-sided tests. The events use exact fair-coin upper tails with Bonferroni correction.

## Reading paths.npz

All arrays have 32 rows of blocks and 256 ordered starts per block. Start order is matched within task and experiment. Missing numbers use NaN. There are no serialized Python objects. The compressed payload contains costs and alarm times. It omits weights, per-period fields, action sequences and machine identifiers.

1. `cut_TASK_K` gives the result when the original feedback runs through decision K and all subsequent actions are zero. Tasks are ks, jets, turb. K is 0, 10, 20, 50, 100, 200, 250 or 500. Columns give cost to 50 and 500, first relevant alarm (501 if absent) and the sum of immediate savings in the interval ending at K, starting just after the prior cut. The full controller alarm is also checked over each used prefix. Immediate savings use a counterfactual zero action from the current controlled state. An invalid reference counts against a win. At cut 500 the full feedback path includes its internal monitor.
2. `phase_CLOCK_CELL_RULE` uses refinement factors 1, 2 and 4. Stationary keeps the first load, amplitude varies amplitude only, phase varies phase only, and joint varies both. Rules are zero, contrast, state, direct, fir and load_filter. The first five columns give cumulative costs at 20, 50, 100, 200 and 500. The final three give first physical, numerical and internal alarms. A value of −1 means none observed or no such monitor.
3. `sign_TASK_CLOCK_RULE` has the same columns. Tasks are jets and turb, clocks are 2 and 4, rules are zero, own_plus, own_minus, swap_plus and swap_minus. Swap transfers each entire command sequence one position forward within its block, wrapping at the end. A block needs 13 qualifying starts and no alarm. The single-precision accumulation margin covers summation error only.

This permits an audit from trajectory endpoints. It cannot verify upstream fitting, independence of random streams, PDE fidelity or the calculation of each instantaneous counterfactual. The hashes check file integrity only.
