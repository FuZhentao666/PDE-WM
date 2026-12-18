# Command substitution in the full flow

[Design and interpretation](../../../docs/WAVE10_CROSSFLOW.md) · [Development sweep](../../wave10_figures/command_development.png) · [Original phase study](../phase) · [Linear replay](../phase_replay)

- [Manifest](manifest.json) and [records](records.jsonl.gz) contain the jobs, paired commands' identifiers, comparisons and errors. Use scripts/export_wave10_crossflow.py in verification mode to unpack the compressed arrays.
- [Policy](policy.csv) and [individual blocks](policy_blocks.csv) give raw and zero costs, gains, tails and alarms. The recorded rule reuses the original run. The pure rule replays the estimator on privileged input.
- [Differences](paired.csv) and [paired blocks](paired_blocks.csv) use recorded minus pure for gains. Savings have the opposite sign of costs. The four corners use absolute savings per control period only at H500.
- [Validation](validation.json) counts checked periods, prior attempts and mismatches. The final flag distinguishes a development archive from a complete archive. None of these interventions supply extra independent draws.

To rebuild a development release, run the commands below. For a full release omit the development switch from both commands. The matching phase study and its Stokes replay must already be available.

~~~sh
python scripts/export_wave10_crossflow.py --verify --development-only
python scripts/summarize_wave10_crossflow.py --development-only
python scripts/plot_wave10_crossflow.py
~~~
