# ControlGym input audit before the one-command study

The [original description](WAVE10_CG_VETO_PROTOCOL.md) says that a duplicate invalidates the disjointness claim. We found two such duplicates. **The ControlGym KS test fields are not disjoint from all historical fields at single precision.** This check uses no controller outcomes on the assigned inputs. It does not alter any assignment, policy, command check, response, interval or comparison. The entire study is descriptive.

## What stopped

The source at b0d0573, pinned in [63e684a](../results/wave10_archive/planning/cg_veto_lock.json), finished the checks on separate engineering inputs. At 10:29:53 on December 20, 2026 (UTC+8) its strict preflight stopped in block 5 (zero based), before a pilot or any assigned feedback rollout. It detected an earlier initial state when converting native KS fields to single precision. No eligibility receipt was issued.

We therefore inventoried all 24,576 assigned starts and the 47,808 historical starts by task, including development and the earlier confirmation. We reproduced the colliding pairs with the native reset function. Each pair uses different seeds. The native solver keeps double-precision states. The observer and the privileged projection receive fields converted to single precision.

| Task | New block | Fit dataset | Reset seed | Match | Earlier dataset | Earlier reset seed | Largest absolute double-precision field difference |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| KS | 5 | 417986 | 4258148171 | Training | 416701 | 4167016022 | 1.685 × 10⁻⁹ |
| KS | 15 | 420556 | 4268248023 | Test | 421584 | 4215848053 | 9.423 × 10⁻¹⁰ |

There were 24,128 distinct double-precision fields per task across old and new starts. At single precision the counts were 24,128 for Burgers and Allen–Cahn and 24,126 for KS. The two links connect different fitting blocks. Neither uses a matched fit's own training or validation field. All 8,192 new fields within each task are distinct from one another in both precisions. This comparison does not establish statistical independence. The KS reset family changes only a scalar amplitude.

## Handling

Retain both entries for all arms in every denominator. Do not substitute other seeds, omit a block or issue a second confirmatory test. Do not use these observations for model selection. Report the KS overlap along with the results. The earlier 54 external tests use none of these new episodes and keep their original assignments.

The [diagnostic runner](../scripts/run_wave10_cg_overlap.py) preserves the strict runner and uses the very same configuration list and rollout functions. It verifies the original source, checks all reset seeds, noise streams, fitted parameters and both precisions within the new assignments, and enumerates every match against the historical archive. Its receipt must reproduce exactly the two links and their full single-precision digests. Any additional overlap, duplicate within the new assignments, mismatch with the original list, changed weight, repeated stream or common reset seed stops execution. The receipt records the loss of historical disjointness.
