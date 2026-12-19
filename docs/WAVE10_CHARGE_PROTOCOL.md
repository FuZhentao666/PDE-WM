# Does enforcing savings separately at every inspected time prevent a loss?

## Reason for this follow-up

The [two-period diagnostic](WAVE10_WINDOW_DIAGNOSTIC.md) checked the second charge after the policy acted. Among the 512 Turb starts with the sparse C proposal, 270 gave a long loss despite passing every cumulative check on all three discretizations. None of those 270 passed every second-charge check separately on all three schemes. The observed subset cannot tell us what would happen under a policy that actually enforces the extra condition. This follow-up changes the decision at the time it is made.

These observations motivated the present study. It uses new starts and frozen models. Its scope is descriptive, with no new directional test or changes to previous protocols. Both selectors require the actual forcing within the preview and access to the simulator. This design tests an implication for privileged decisions, with no proposal for deployment. We will disclose a failure to reproduce the earlier behavior.

## Assigned comparisons

Use Jets and Turb, the 32 fixed fit blocks in their [original order](../pde_wm/wave10/replication.py), 16 new starts per block, H = 500 and the three [veto discretizations](WAVE10_VETO_PROTOCOL.md). For block index i from 0 to 31 use initial seed 211615303 + 509i and evaluation seed 221619811 + 509i in the veto generator with batch size 16. Check the actual start hashes against the earlier and new banks in the veto and previous-command certificates. Check the projected hashes against the veto panel. The two tasks have distinct initial laws but use corresponding seed labels. Retain all 192 task by block by scheme assignments. Check the first block of each task and scheme for engineering errors before dispatching the remainder.

Use the C and field proposals, the sensor geometry and the five command fractions from [the margin protocol](WAVE10_MARGIN_PROTOCOL.md). Each controller uses only its own history. There is a common untreated branch. Independently run both policies below for m = 2 and m = 4. This gives eight controlled arms per assignment. Within a given m both policies receive exactly the same simulation budget, information and objective at a common state. Longer previews use more computation. All new randomness is assigned before calculating any outcome. Do not tune anything on these results.

### What is checked

Score the command once and follow with zero inputs on every continuation. In period t there are k = min(m,501−t) charges for each candidate. The current charge includes effort, all later charges are field costs. For candidate i and offset j, let D(i,j) denote the zero candidate's charge minus i's charge at that offset. Each alternative uses the same state at the start of the trial and the same drive sequence. For charges a and b use tolerance τ(a,b) = 10⁻⁹ max(1,a,b).

* Zero is always eligible. For a nonzero fraction require D(i,0) to exceed half the mean squared successor displacement relative to zero plus the effort and the tolerance for the immediate charges.
* For the cumulative policy, also require every prefix of length 2 through k to give strictly lower total charge than zero by more than the tolerance on the two totals.
* For the separate policy, require the same prefix conditions and, at each offset from 1 through k−1, strictly lower individual charge than zero by more than its own tolerance.

Both choose the eligible fraction of lowest total k-period charge, breaking exact ties toward the smaller fraction. Feed back only its first action. Each period starts a fresh comparison. Log the two selectors' choices on both histories for each m. Recompute all choices from the full candidate arrays on the CPU, retaining the original command and checking the effort, eligibility and selected minimum. Discarding the future criterion at the terminal period is part of the design.

## Outcomes and safeguards

Use the original field, latent and invalidity conventions. A nonfinite readout or required candidate invalidates the branch from that period. Use zero on that branch to keep the batch running. An invalid untreated denominator invalidates the corresponding relative gain. Retain finite alarms, report failures separately, and count unavailable starts as adverse and as non-events for reversals. Suppress unconditional means and tail scores requiring unavailable values. Never exclude a failed block. Preserve all attempts. Allow identical technical retries only. Inspect only completion and integrity until the 192 assignments and audits pass.

At 20, 50, 100, 200 and 500 decisions, truncate every comparison at the scored endpoint even if the policy saw further. Report cost, mean gain, lower tenth with fractional mass within block, adverse and failure rates, frequency of nonzero decisions, local savings, summed preview savings and the remaining gain, all relative to untreated cost where applicable. Retain minima and counts of violations for individual charges and for prefixes. Count how often the two policies choose differently at a common reached state. Check that the separate choice never has a lower trial objective than the cumulative minimum there, under a common ordering of the alternatives.

At H500 count a reversal when all applicable cumulative comparisons pass, the summed immediate and full preview savings are both positive and the policy costs more than untreated. Also count reversals requiring every inspected charge to pass separately. Compute the intersection for each event on identical starts across all three schemes. Report how many complete blocks have a strict majority of the 16 starts in each intersection. Report all proposals and schemes, including Jets. For each task, scheme and proposal pair the separate minus cumulative results at each length and the four minus two comparisons under each criterion. Descriptive 95% intervals use 20,000 common whole-block resamples with seed 20261217. Do not treat the schemes, selectors, lengths or proposals as independent samples.

The retained trajectory after a choice usually differs between policies. Differences in trial scores observed on the same state need not sum to a difference in closed-loop performance. The nonexpansion assumption of the theoretical bounds is not imposed on either flow. These calculations do not certify continuum solutions.
