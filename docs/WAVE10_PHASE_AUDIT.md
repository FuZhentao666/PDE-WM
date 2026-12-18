# Independent check of the 32 phase tests

Run the public audit **after the full panel has closed and the archive has been exported**. From the repository root, use Python with NumPy installed.

```sh
python scripts/check_wave10_phase_signs.py --results results
```

The command reads the [phase protocol](WAVE10_PHASE_PREREGISTRATION.md), the publication receipt in `wave10_archive/planning/phase_lock.json` and the public files under `wave10_archive/phase/`. It leaves the archive unchanged. Only independent JSONL shards are scored. The sole shared experiment utility is the lossless array decoder. The check does not import PyTorch, the simulation runner or the report writer.

## What the check establishes

1. The protocol digest and the independently constructed set of 192 assignments match the receipt. Every assignment has a completed record with the registered configuration and source identity. Declared earlier attempts must preserve both. Uncompressed shard hashes and record counts must match the manifest.
2. Within each flow, the preflight lists contain 32 disjoint blocks of 256 starts. None repeats an earlier listed field. The three jobs for each block share the exact ordered starts, seed and input hashes. Each flow contributes **8,192 starts**. The sensor coordinates, integration settings, calibration IDs and control assignments must match the planned comparisons.
3. The audit recomputes H500 percentage gains in float64 from per-start costs. It checks the actual untreated arm, including its zero action and effort hashes. The two parity positions must agree on the untreated vectors and trajectory hash. The moments panel uses its own untreated arm.
4. Replay requires the registered source-negation hash, identical per-step effort hashes and equal cumulative effort at every reported horizon. The coupled comparison requires 128,000 pairs per job, per-start excesses within the registered tolerance and consistent counts of unevaluable steps. The checker also compares the reported cumulative effort with the per-step error bound, allowing float32 reduction error.
5. For each event the checker unions failures by start index across the required arms, the untreated reference and both parity positions where applicable. It includes physical, readout and numerical alarms, invalid gains, missing cost components and missing monitored summaries. Any unevaluable coupled pair also fails that start for event 16. A failed start loses the block. A tie loses the block even with zero failed starts.
6. All 1,024 block decisions and failure counts must agree with `batch_events.csv`. The 32 rows of `sign_tests.csv` must agree with integer binomial tail counts, Bonferroni factors 32 and 85, and a one-sided Clopper–Pearson lower bound obtained by inverting the binomial tail at `0.05 / 32`. The registered decision requires at least 25 wins in 32 blocks. The 85-test calculation is a sensitivity only.

On success the command prints JSON. Its `passes` field counts hypotheses meeting the registered threshold. An unfavorable scientific outcome can pass the audit. Missing evidence, an impossible receipt or disagreement with a published table exits with an error.

## Evidence boundary

The check verifies the public identities, diagnostics and per-start numerical receipts recorded by the study. It cannot derive a negated action hash from a source hash, reconstruct physical or readout alarms from summary costs, or independently regenerate the private full-resolution fields and commands. Those checks require the actual traces. The records alone cannot establish that all attempts were disclosed, that pseudorandom blocks are statistically independent, or that no one inspected outcomes early.

To exercise the checker without opening study data, run the synthetic tests with pytest.

```sh
python -m pytest -q tests/test_wave10_phase_signs.py
```
