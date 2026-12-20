# Verify the control results offline

Extract this archive into an empty directory. From that directory, using Python 3.11 or 3.12 with NumPy 1.26 or later, run

~~~bash
python -I audit.py --out recomputed
~~~

Choose a new output directory. The command verifies the manifest, opens the component archives in temporary folders and runs each reader in a fresh isolated Python process. It writes tables and plain-text logs under the specified output directory. It creates `verified.json` only after the selected checks succeed. A complete run has `complete_run` set to true. You need no network, GPU, PyTorch, fitted weights or access to the authors' development environment.

Open `FINDINGS.md` in the new output directory for an overview linked to the tables from this run. It is produced when the primary comparison is selected. It includes results from other readers only if they also ran. Check `verified.json` for full coverage.

The quickest empirical check is `python -I audit.py --only primary --out first-check`. The primary directory contains the twelve original comparisons in `primary.csv` and their path risk summaries in `risk.csv`. A held-out test concerns how often an entire batch improves under refitting. It does not certify the sign of a mean. A blank mean is deliberate when a required cost is invalid.

When both primary and paths are selected, the driver also checks 49,152 shared endpoints. The H500 cost, missing-value location and earliest alarm must agree for every ordered start in the two copies. The overlap is reported in `verified.json`.

## Which calculation supports each claim?

Use one or more names with `--only` to restrict the calculation. Each component archive has a README with the fields, ordering and assumptions. Individual logs are in `logs/`. Every new invocation needs a new output directory.

| Name | Evidence checked |
| --- | --- |
| primary | Horizon 500 costs and alarms, paired crossed estimates, independent block frequency, observed risk and upper limits allowing arbitrary dependence within blocks |
| weights | Reweighting by the untreated cost and replacing a positive average by a majority, keeping eligibility fixed |
| completion | Optimistic bounds for missing costs, including pairwise bounds using the two additional valid prefixes in `prefixes.csv` |
| seeds | Sensitivity to shared training seeds. Check both corrections on the development pilot, all 1,320 external summaries and both sets of 1,728 decisions. paired_stream_votes counts the original votes also matched to ballots. |
| replay | Five prefix costs and alarms with original, fixed and live CPU commands, including 99,840 matched endpoints, 1,500 paired differences and 1,560 post hoc alarm strata |
| devices | Closed-loop CPU replication with the same fits and starts. All 480 original votes must also match the independent ballot reader when both run. The count is in paired_device_votes. |
| paths | Costs at shorter horizons, stopping the controller, drive changes, signed actions and transfers |
| ballots | 5,600 binary decisions and affected-start counts from ordered observations in five studies, detailed in BALLOTS.md |
| majority | Dependence of the observed reversal count on the number of starts and loss margins |
| rotation | Raw control charges for a rotating flow and the paired changes of policy differences |
| distances | Link 24,576 path records to interventions. Check free and paid distances, event ordering, block intervals and 48 complete examples. |
| refits | Verify the five-policy failure union, the confidence bound and all 1,000 descriptive summaries on 320 fresh Jets blocks. Separately check regrouping on the same fits, all 16 pairs and both zero references. |
| native | Compare reward timing and same-state checks across three external tasks. Separate the effect of changing a score from the effect of changing the executed path. Reconstruct two exact single-precision historical links from all assigned field digests. |
| field | Check 65,000 four-period decisions and 650 endpoints in the selected full-field replay. The optional integrator runs without learned weights. |
| charges | Rebuild 192 matched panels for two and four charge comparisons. Count common reversals across three schemes on fresh starts. |
| interventions | True successor comparisons, withdrawals, first cost-order reversal, fractions of the command and joint two-period checks |
| feedback | Feedback through the previous command, poles, effect sizes and independent block counts |
| multiplicity | Recount of 6,112 block decisions across six families and sensitivity to common failed blocks |

When ballots, feedback and multiplicity run together, the driver aligns the decisions computed from ordered starts with those reconstructed from the signed block summaries. The complete archive requires an exact match for all 6,112 votes and records that number as `linked_votes`.

## Finite theory checks

These seventeen readers use only the Python standard library. They verify concrete witnesses, bounds or matrix calculations. They do not prove the analytical theorems. Use `python -I -S windows.py` for a single standalone example.

| Name | Calculation |
| --- | --- |
| check_shear | One-step optimization and explicit viscous flows |
| horizons | The signature of finite-horizon quadratic forms |
| ratio | Sharp constant for self-adjoint dynamics |
| transport | General linear contractions and transport |
| earlier | One-period advance in information, spectral bounds in three classes and a certified reversal in a viscous shear |
| margins | Nonlinear dynamics and the strength of immediate improvement |
| driven | Sharp finite ratios under a common drive and an effort floor |
| rollout | Pulse comparisons at 250,500 decision and length pairs on two equilibria |
| windows | Exact tridiagonal sign checks for 643 finite window bounds |
| contraction | Five fixed, forced systems, their uniform factors, pulse lengths and reversals from two different starts |
| two_step | 3,992 exact positivity checks plus examples for two inspections. Keep two_step.csv, two_optima.csv and two_turns.csv beside the program. |
| expansion | A smooth pair violating global nonexpansiveness in both driven flow equations |
| ordering | Verify the strict order of the limiting coefficients for the two comparisons in the general and affine classes. Uses rational checks on translated signals and rotations, including between nodes. |
| critical | Integral bounds for 48 limiting constants when the number of verified periods grows as the square root of the horizon, two improvements with the final charge checked separately, six pairs of bounds with every charge inspected, and a rational separation certificate for affine dynamics |
| joint | Integer enclosures for 499 scheduled systems, exact results near the last decision and two factor-of-two thresholds |
| flips | Exact sign counts and cost bounds on all 32,768 load histories, with a separate numerical evaluation of limiting formulas |
| preview | Replanning all future commands on a steady shear, including the 500 finite plan lengths |

## Limits

The readers reconstruct calculations from the observations supplied in each packet. They cannot recover the entire simulated history from endpoint records, certify a data split, establish the accuracy of a numerical PDE solution or verify that no experiment was omitted. For example, the two prefix observations provide extra information about failed trajectories that the endpoint packet alone cannot identify. Several diagnostics reuse fits, starts or both. Solver labels, candidate actions, prefixes and subsets do not add independent training replications. An observed alarm on a finite path is distinct from a missing cost.

The outer manifest and the component digests detect accidental changes relative to those manifests. They establish neither provenance nor authenticity. The checks of the additional sensitivity and rotation tables keep integer fields and labels exact, with absolute tolerance 1e-10 or relative tolerance 2e-8 for floating-point results. Each component also applies its own internal checks. A discrepancy stops the run and leaves the corresponding log for diagnosis.

The smooth expanding pairs cannot determine how often a controller reaches such states.
