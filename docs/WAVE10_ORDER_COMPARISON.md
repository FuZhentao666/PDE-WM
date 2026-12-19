# Timing across three discretizations on the same initial field

This additional descriptive comparison was specified on 20 December 2026 China Standard Time while the [paired replay](WAVE10_SEPARATION_PROTOCOL.md) was running. The parent control outcomes and one-period intervention results were known. The replay outcomes had not been inspected. No additional simulations, selection, or directional tests are involved.

## Question

When a trajectory ends with a higher cost than inaction, is the first excess charge already observable before a measured increase in distance under the free step? Does the answer persist through changes of grid and time step on the **same start**? Look also for guarded growth with no excess. None of these questions asks whether editing a distance term would have changed the outcome.

## Counting rule

Use all eight controllers, both tasks, all 32 blocks and the assigned 16 starts per block. Use the same original start index in all three linked parent panels. For a given arm and start let G be the first increase in half squared distance exceeding the recorded energy defect in absolute value plus tolerance, S the first excess period charge, L the first positive cumulative excess and F the event of positive final excess at 500. Use the exact events from the paired replay, with no change in thresholds.

Report counts for each scheme. For each X in S and L, partition starts into X earlier than G, both simultaneous, X later than G, X only, G only, neither, and unavailable. Use all 512 starts in the denominator. Count these same categories requiring agreement across schemes. Make disagreement among available orders a separate category. No event through 500 is right censoring. Do not assign a numerical date to it. Keep missing separate from disagreement.

Count the following intersections by start, requiring the condition on **each** scheme. Also keep the strictly earlier and the absent cases separately in the order tables.

- F, G, G without F, and F with G absent.
- For each X, F with X before G or G absent. Count F with X simultaneous with G and F with G before X as well. Report mixed orders on the remaining jointly losing starts.
- G with X absent. Look for F without even one unguarded increase.
- Aggregate squared distance decreases, and for the two full-margin branches per proposal the retrospective inequality is available or has a factor no greater than two.

Retain all assignments. Unavailable histories contribute only to unavailability. Use one common set of 20,000 resamples of the 32 whole blocks with seed 20261217 and pointwise 95% intervals. Three discretizations are repeated measurements. Earlier measured excess can rule out a later event as a necessary preceding observation on this discrete clock. It does not rule out unmeasured growth at finer scales, and counting a growth event first does not establish causality.
