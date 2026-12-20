# Check the control study offline

Extract this archive into a new folder. Open a terminal there with Python 3.11 and NumPy 1.26.4 available. Use a fresh output path on every run.

~~~bash
python -I verify.py --out checked --workers 4
~~~

No network, accelerator, fitted model or deep learning library is needed for this command. Use one worker on a small machine. To begin with just the primary comparison and links between input and outcome records and the intervention schedules, run `python -I verify.py --quick --out first`. A short run records `complete=false`.

## What to look at first

Open `checked/tables/FINDINGS.md` for a summary made from the recomputed tables. With `--quick`, read `first/tables/FINDINGS.md` for the original comparisons only.

* `checked/tables/primary/primary.csv` gives the original comparisons, including comparisons that went against the learning objective. Risk and interval outputs appear in the same directory. A missing relative gain prevents an ordinary mean. The paired direction test counts a whole refit and its assigned test batch once.
* `checked/tables/native/links.csv` lists the two KS historical field matches found at single precision. Use `native/checks.csv` for the two marginal rates per proposal and `native/matching.csv` for loss magnitudes, the same-start intersection and fixed-path changes in scoring.
* `checked/tables/field/recomputed.csv` gives all 650 rows at five horizons for the selected full-field case and its block. The same start appears in ten settings. No new independent trials are claimed.
* `checked/tables/verified.json` records the readers that ran. A full audit runs 35. Inspect `checked/tables/logs` for the exact numerical comparisons. The three vote checks use overlapping evidence. Do not add them to obtain a sample size.
* `checked/tables/refits/risk.json` reports failures through each horizon, their first times and the upper confidence limit across 320 new Jets blocks. The original test family stays fixed.
* `checked/tables/replay/transitions.csv` splits changes in gain by alarms on both runs. Pair outcomes by training label and start before pooling. This is a post hoc breakdown of the original crossed data.
* `checked/tables/field/recomputed.csv` checks the selected full-field replay, including all 16 starts across eight grids and a CPU comparison at the selected slot. To run the dynamics separately, see README.md inside field-audit.zip in supplement.zip.
* `checked/tables/charges/recomputed.csv` contains all estimates for the two selectors on fresh starts. In the agreement table each row intersects the ordered solver masks before counting events.
* `checked/physics.json` reports 15,552 prespecified and 3,384 additional descriptive checks and lists errors for the independently integrated examples. These examples check a single physical interval at the supplied state.
* The `inputs` entry in `checked/result.json` covers 431 evaluation banks, 3,448 teacher streams and 2,118 split records. Both runs check the 111 primary receipts against their bank identities and the 320 additional receipts against their assigned blocks. For each of the latter, they recompute the ordered digest of the initial fields in each split. These are consistency checks on supplied fingerprints. They do not run PyTorch.
* `checked/result.json` appears only after the selected checks pass. It records agreement on 24,576 policy and start combinations across three solvers. On each combination the verifier matches eligibility, timing and strict loss membership from the history file to the intervention schedule. At the first higher stage it compares the incoming energy difference, both free charges and the chosen charge, including effort. The fixed-time comparison checks scheduling only.

Each of the four inner archives contains its own instructions. Extract them into separate folders to inspect the inputs, restrict the audit to selected tables or use the optional CPU exercises.

| Archive | Purpose |
| --- | --- |
| supplement.zip | Ordered outcomes, uncertainty, failure accounting, validation of reused inputs and finite mathematical examples |
| crossing.zip | Paired physical interventions at the first higher paid stage and at a fixed time |
| inputs.zip | Identities for all 431 assignments and optional regeneration with PyTorch |
| example.zip | Optional fitting, command replay and closed-loop interventions with PyTorch |

## Limits

The main command checks the supplied records. It cannot recreate the full simulation history or prove which results were available when a design choice was made. The intervention times are cross-checked between the two exports. Recovering them from all 500 original field states would require the underlying trajectories. More than one solver, timing or test on the same draws still represents one set of draws.

The two optional PyTorch exercises are separate. The first compares input digests and can vary across operating systems and numerical libraries. The second performs new training and simulations. Use `pulses.py` inside `example.zip` to follow how a privileged choice between commands affects the next observation and later decisions. Neither retrains all published policies. SHA256SUMS checks for accidental changes to the files in this distribution. It does not authenticate their origin.
