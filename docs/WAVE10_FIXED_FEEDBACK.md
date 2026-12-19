# Does re-enabling feedback change the host replay failures?

## Known when choosing this diagnostic

The [fixed-command audit](WAVE10_ACTUATION_AUDIT.md) ran the first six panels on the host. They cover dataset 310017, the fixed FIR panel and neural label 211 in all three tasks. The two panels per task share 256 starts. In Turb the union of physical alarm differences covered 117 starts, with first difference at decision 286 and median first difference 436 among affected starts. All 117 were new on the host. A nonfinite cumulative charge appeared on the host on 113 starts. By arm the new alarm counts were C 28, S 55, D 22 and FIR 33, with 28, 53, 22 and 31 new nonfinite cumulative charges. No untreated or auxiliary arm in these panels changed its alarm. KS and Jets had no alarm differences. The 1% scaled field-cost discrepancy threshold was crossed on 256 KS, three Jets and 256 Turb starts.

Those observations come from the original data of the crossed study. They motivated this diagnostic. The [separate block replay](WAVE10_HOST_FEEDBACK.md) has different data and training seeds, and is still running with only technical status available. It cannot answer what feedback would do on the particular initial states affected in the six panels.

## Design fixed before extending replay

Use all 135 original internal_gpu_main panels from the stored 327-panel roster. The ordered list of configurations sorted by data, training label and task has canonical SHA-256 `79c5e90c43bd3f327ffb9d6da78f48fdb843179a0e21ea668c18763b72328479`. For each panel run both calculations below on the same host with the same one-thread execution settings. Reuse all the original inputs, clock, batch shape, weights and random draws. Store attempt logs, elapsed times, identifiers, commands or their reference hashes, failure times and every cumulative charge at the five original horizons. No selection by error or validity.

1. Fix all recorded accelerator actions. Repeat the host integration and collect the per-start charges that the six technical pilots did not retain in their public summary. For those pilots require exact agreement with the stored field masks. Use original logged nonfinite actions if present. Do not call this a deployable policy.
2. Recompute all actions at every observation on the host with the original controllers. Run the original panel function, changing only the device argument. The controlled history now determines future actions. Each zero path must match the host replay from (1). The physical failure flag is checked on the same raw variables in both calculations.

Use the first six of each calculation for technical checks. Continue through all remaining assignments after validating the receipt format. Read effects only after complete coverage. Keep the original accelerator results and both host results side by side. Confirm the original action digest of every fixed history, and check the input and model identity for both variants. Preserve extra arms for numerical execution. Report the untreated, C, S, D and FIR arms. Count one untreated and one FIR record per dataset. The three neural arms retain all eight training labels. The original nominal comparison has 1,280 distinct starts per task.

## Quantities

At each original prefix report cumulative cost, gain relative to the untreated path of the same platform, adverse rate (negative or undefined), physical alarm incidence and nonfinite cumulative cost incidence. Missing or nonpositive denominators invalidate the paired gain. The unconditional mean requires every assigned value. A physical alarm refers to the original flag on the executed plant, including nonfinite charges or states and a field charge above 100 times the larger of one and the initial field charge. No latent trajectory exists for fixed replay. Separately retain the original online controller's monitored times in its own panel records.

Compare both host histories on each assigned start. Count an alarm on both, only fixed, only online or neither. Keep nonfinite-cost comparisons separate. For C, S and D resample training labels across the five datasets and starts within each drawn dataset using 20,000 crossed paired replicates and seed 20261217. For FIR and zero resample datasets and their starts without adding a training axis. Show descriptive intervals for the online minus fixed differences and the online minus original comparisons. Report the original six-panel subset separately so readers can check the cases that motivated this follow-up. No directional test, new fit, new seed or independent replication. The comparison changes the whole sequence after feedback begins to diverge. It does not isolate a single operation, diagnose a hardware fault, or identify which numerical trajectory is closer to an exact solution.

The two replay passes are secondary audits of the 135 assignments and do not change the experiment manifest totals.

## Recomputing the comparison

Run `python scripts/summarize_wave10_feedback_pair.py` on the populated archive. It requires all receipts from both passes and the first six bit masks. Reconstruct the original charge and event arrays from the parent shards. Treat the parent module time as distinct from the cumulative cost mask. Only the observed five prefixes enter the comparison. Each neural objective contributes 10,240 costs per task at each prefix across all trainings and starts. The fixed estimators have 1,280. Each pilot arm has 256.

- `by_seed.csv` retains separate labels and `endpoints.csv` pools balanced observations by task, arm, platform and horizon. Training label 0 denotes no controller and label 42 the single FIR fit per dataset.
- `differences.csv` gives online minus reference. The gain difference uses percentage points. Adverse, physical and invalid-cost differences are proportions. Use the pair of reference and event columns in `discordance.csv` to recover the corresponding paired event counts.
- `any_control` counts unique starts with at least one event across the selected control histories on each platform. The particular policy and training label can differ between platforms. Never use it to infer the number of matched policies recovering.
- `actions.csv` checks hashes of entire 256 by 500 by 8 arrays. One altered coordinate suffices to change a hash. Hash counts are unsuitable for measuring action distances.
- The receipt file `pairs.json.gz` excludes host paths and PIDs. It retains the code identity and links to the input, controller and action hashes in the archived design. Elapsed time refers to solver runs and excludes initial identity checks.

### Independent numerical reader

Once the paired summaries exist, build the primary archive with `python scripts/build_wave10_review_packet.py` and then run `python scripts/build_wave10_replay_packet.py`. The same calculation runs in the complete offline supplement. Its [NumPy reader](../paper/wave10/review/replay.py) matches 99,840 H500 records to the original primary packet, using the cost and first physical alarm on each ordered start. It independently recalculates 450 pooled rows, 720 paired event counts and 1,500 differences. For each draw it builds the full vector of start multiplicities across dataset occurrences before averaging the sampled training labels. See [the field guide](../paper/wave10/review/REPLAY.md). The offline package omits the action hashes and timing, which remain in the public archive.
