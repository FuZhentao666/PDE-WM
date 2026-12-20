# Can one full-field reversal be recomputed with a different solver?

## Origin of this check

This technical audit was chosen after the [charge study](WAVE10_CHARGE_RESULTS.md) at 6731396. In that study we found one Turb origin with reversals on all three schemes under every combination of the two proposals, two decision rules and two window lengths. Its zero-based block and slot are 12 and 15. The start seed is 211621411 and the evaluation seed is 221625919. The 16-start input identity is `d215914f3ec0d35125c547483328252484fbd4637a64b88f57c593a7e67b1413`. The projected field identity at that slot is `5e90a71dc85e067df02ab238f09e2e7c57afb1d51defb1b5de0ac095a778742b`.

Select one policy before the new computation. Use the true field, four charges and mandatory individual improvements. This is the longest and most restrictive comparison in the study. At the selected origin its gain was approximately −7.16%, −4.73% and −2.49% at cutoff 21, cutoff 42 and cutoff 42 at half step. Its full-field proposal requires no learned weights. The question is whether the loss persists with different numerics, especially spatial refinement. No frequencies, confidence intervals, formal tests or model selection will use the new runs. The selection was outcome dependent.

## Fixed choices for the replay

Use the same projected inputs, control fields, matrix for the readout on the 64 by 64 sample lattice and forcing schedule. Run the full 500 decisions at period 0.1 and Reynolds number 1,000. Each new proposal is minus one quarter of the eight readout coefficients clipped to [−1.2,1.2]. Retain the original single-precision coefficients but evaluate the readout in double precision. Keep the physical sampling locations even when higher modes are present. Sampling a field above the lattice bandwidth can alias its high modes. Use the same five fractions, strict tolerance, effort fee, successor cost, full first margin and zero continuation as in the [original protocol](WAVE10_CHARGE_PROTOCOL.md). Shorten the preview at the end. Compute all five candidates on the actual controlled history and a separate untreated path. Never copy later states or choices from the parent trajectory.

* On each of eight accelerator settings run all 16 starts from the selected block in their original order. Integrate the divergence of the vorticity flux with dealiased Fourier products and classical RK4. Use the grid, cutoff and number of substeps below.
* For an independent CPU implementation use the selected origin only. Integrate the velocity times vorticity gradient with NumPy and a CPU FFT library at (64,21,40) and (128,42,80). This supplies a small fully specified replication with different transform and field arithmetic. It does not furnish a new independent draw.
* The original solver used velocity times gradient and a single-precision readout. The changes in implementation, readout, batch layout and precision can all change a trajectory. No attempt will be made to fit the new code to the earlier signs.

| Grid width | Cutoff | Substeps for each assigned run |
| ---: | ---: | --- |
| 64 | 21 | 40 |
| 128 | 42 | 40, 80, 160 |
| 192 | 63 | 80, 160 |
| 256 | 84 | 80, 160 |

## Validation and stopping

Use synthetic algebra checks and short integrations for engineering before reading outcomes. Keep assigned resolutions and initial conditions fixed. Do not inspect outcomes until all ten assignments are complete and checked. Record every attempt. An engineering retry keeps the assignment unchanged. Do not stop or replace a case based on its sign.

Retain the trial charges, action costs, immediate displacement penalty, executed fraction and proposal, untreated charges and alarm information. Recompute the decisions from those records with a separate reader. At H20, H50, H100, H200 and H500 report the paired costs, relative gain, adverse and physical flags, actual action frequency, individual and cumulative comparisons and sums of local and full trial savings. Truncate these sums to the reported prefix. Preserve failed rows. Treat any nonfinite required calculation as invalid for that start from then on. A missing or nonpositive baseline prevents a gain calculation. Record the physical threshold of 100 times the larger of the initial charge and one and the readout threshold of 100 in absolute value. At H500 count a reversal only for a valid long loss with positive summed immediate and trial savings and no individual or cumulative violation. Show the selected slot in every setting even when it stops reversing. Report all 16 starts of each accelerator run separately. Avoid treating a stable sign on several finite schemes as a statement about the continuum.
