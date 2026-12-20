# Manuscript source

The master is `paper.tex`. All referenced table bodies, vector exhibits and the bibliography are included. This archive rebuilds the document from those inputs. It does not regenerate the empirical estimates from simulation.

1. Obtain the [official 2027 style archive](https://icml.cc/media/icml-2027/styles/icml2027.zip). The version used has SHA-256 `c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31`.
2. Install Tectonic (tested with 0.17) and Python 3.10 or newer. Tectonic may fetch missing TeX packages on first use.
3. From the extracted directory run `python -I -S rebuild.py /path/to/icml2027.zip`. This verifies the input hashes and creates `recompiled.pdf`. Output names can be changed with `--out`. To edit the source directly, copy the five style files listed in `rebuild.py` alongside `paper.tex` and use `tectonic paper.tex`.

The supplied SHA-256 list checks file integrity. It does not authenticate the sender. The conference style is supplied separately by the conference. PDF metadata and file hashes can differ between TeX installations.

For an independent arithmetic check of the shear examples, run `python -I -S check_shear.py`. It requires no additional software, data or network access. It uses rational and integer operations, solves the policy cost equation directly, and checks an entire continuum of fixed feedback gains and action caps. It covers the stated examples and assumptions only.

For a separate sensitivity check, supply the primary comparison packet and run `python -I bounds.py primary-audit.zip` with NumPy installed. Use `--out completion.csv` to write all 24 comparisons. The integer calculations bound what missing endpoints could change under the nonnegative-cost assumption. The registered score remains unavailable whenever any required gain is missing.

Add `--prefixes prefixes.csv --paired-out completion_pairs.csv` to condition on the two recorded H200 costs. The program uses their zero-based indices to check the corresponding failed endpoints in the primary packet. This file supplies two additional observations from the simulator. The primary H500 packet alone cannot verify their values.

The post hoc majority calculation requires the second offline packet. Run `python -I majority.py paths-audit.zip` with NumPy installed. Optionally use `--out sensitivity` with a new folder for exact counts and all joint margin cells. The calculation selects subsets of the original starts without replacement. It generates no independent evidence.

For the finite-horizon comparison run `python -I -S horizons.py`. It uses standard Python, reconstructs each quadratic form from individual costs and checks the independent coefficient representation using fractions. The finite tests include an exactly singular two-mode case.

Run `python -I -S earlier.py` to enclose the worst expected cost ratios for a signal arriving one decision earlier. This also verifies every prefix in a two-mode example and the first reversal at 48.

Run `python -I -S ratio.py` to check the bracket for the uniform excess-cost constant, the finite 500-decision two-mode example, and a sequence of lower bounds using rational arithmetic. The large-index entries are inequalities. No extremely long rollout is required.

Run `python -I -S transport.py` to verify rational finite-horizon weight inequalities and the nearly extremal normal cyclic shifts. The limit calculation uses the first free successor as input. Every positive-parameter instance is invertible. These calculations complement the proof and are separate from the spatial Fourier comparison.

Run `python -I -S margins.py` for the intermediate-margin cases, nonlinear evolution and a fixed-price greedy example. It verifies the small rational quadratic forms, evaluates both trajectories of each nonlinear example and reports absolute costs as well as the ratio in the fixed-price case.

For the steady forced shear run `python -I -S preview.py`. It uses rational greedy trajectories, exact integer elimination of each planning problem and intervals with outward rounding. It checks all 500 prediction horizons, their commands, the sign change of the cumulative comparison and the bounded-error statements. These finite calculations do not prove an asymptotic law.

Run `python -I -S driven.py` to verify the twelve finite worst-case ratio brackets under common forcing. The code uses floating point to propose a pair of rational thresholds and checks the signs and optimal directions by integer arithmetic. This routine needs no external packages.

Run `python -I -S rollout.py` to check both steady equilibria under trial commands followed by zeros. It checks signs and derivatives for 250,500 pairs of decision times and lengths, as well as bounds on the cost ratios. This policy optimizes one trial command subject to the full immediate margin. Multi-command plans are treated separately by `preview.py`.

Run `python -I -S windows.py` for the sharp finite pulse-window constants. The reader uses integer principal minors for 643 combinations of horizon, window and squared Lipschitz factor. It also checks a six-period failure if only the longest available comparison is required.

Run `python -I -S flips.py` for the population of 32,768 random sign histories and its finite probability bound. The final line evaluates separate asymptotic formulas. For the empirical sensitivity to weighting, use `python -I weights.py primary-audit.zip --out weighting` with NumPy installed. The `primary-audit.zip` file is part of the offline supplement.

For the full collection of offline checks, extract the supplement separately and use its `audit.py` driver. A separate example archive provides a fresh CPU simulation and training exercise. Its unassigned inputs do not enter the reported studies.

To verify the seed assignments separately, extract the input archive and use the instructions alongside `regenerate.py`. This step uses PyTorch and NumPy. The bitwise reference was produced on Linux. The archive also includes a cross-platform precision check.

Run `python -I -S critical.py` for 48 rational enclosures of the limiting cost coefficient for cumulative inspections. In each line the first two integers give the numerator and denominator of the efficiency constant, the next two the normalized length, and the final two the bounds in units of one billionth. Before printing, the program also checks two strict inequalities for the rule with an extra comparison on the last charge. It integrates polynomials on 256 rational subintervals to give one-sided bounds. It also verifies six pairs of strict bounds for checking every charge separately. The tuples in `SEPARATE` use the same first four fields and endpoints in units of one hundred-thousandth. Each lower endpoint uses an explicit feasible curve with a 2,048-panel upper bound on the comparison time. Each upper endpoint uses three inequalities and a 1,024-panel lower bound on the time. The same program calls `affine_gap()` to expand a 24-cell certificate using fractions. At unit margin parameter and local multiplier one half it checks an upper bound below 3.10 for affine separate checks and a feasible example above 3.12 for general nonexpansive maps. These two numbers bound local objectives. The passage to the limiting cost ratios requires a separate proof.

Run `python -I -S ordering.py` for the comparison between affine cumulative tests and unrestricted separate tests. It verifies all the coefficients of five translated signals with rational arithmetic, 17 intervals with 88 rotations in total, and a final single rotation. The proof in the critical-window appendix gives the conversion from these checks to inequalities for all comparison lengths. The arrays in this reader are mathematical witnesses, independent of the simulator data.

Run `python -I -S joint.py` for rational checks of the full-margin comparison at all lengths 2 through 500. It reconstructs the time-dependent greedy schedule and the single-pulse example, tests two sufficient conditions for sharpness, verifies the two minimal lengths that guarantee at most twice the reference cost, and checks the positive root for a single uninspected charge.

Run `python -I -S contraction.py` for fixed steady shears. The two simultaneous trajectories use integer coordinates with a common denominator at each period. The reader checks the exact recovery of equilibrium, pulse signs and the eventual persistence of the losses. These checks apply to a particular family of contracting systems.

Run `python -I -S expansion.py` to verify a two-field distance lower bound for one period under a common sinusoidal load. The reader forms real Fourier coefficients of a degree-four polynomial in time and bounds its residual through degree eight using rational arithmetic. This is separate from the timing of any measured loss in feedback.

Run `python -I -S two_step.py` for the two-period comparison with a lower bound on effort cost. It reads three short tables of rational data included beside the program, verifies positive pivots for both upper bounds, evaluates the attaining examples and checks the strict margins of the guarded proposal.
