# From a checked command to its downstream cost

## First engineering panel

This is a development study. Its frozen parent is 57f75602c52426dce23cfdbe62c2a7e61a498d8d. Reuse only the first historical fits and launch the commands in [the new driver](../scripts/run_wave10_risk.py). Nothing here joins the 41,928 earlier assignments or their technical checks. Keep the earlier archives and the simulation checkout unchanged. The first seven assignments have 16 starts and 20 decisions. They exercise zero, untreated feedback, same-state rejection, the full-field intervention and the Jets control. They use first-period observations and the same actuator cap as the earlier veto study. The solver is double-precision Fourier Galerkin on the 64 by 64 grid with cutoff 21.

After the smoke check, use the long jobs to measure throughput on two development starts each. They share an initial seed and noise schedule within task. Keep the same proposal and rejection test for one-factor perturbations. The layout intervention is frozen transfer. Double viscosity while keeping the timestep fixed and check for numerical failures. None of these two-start examples supports a population frequency.

## Exact accounting

At decision t, simultaneously integrate each history that took the first j actual commands and then zero, for j from 0 through t, scoring the successor field. The final branch takes the current command, if the selector permits it. Compare every pair of consecutive history lengths on the same clock. Record their field charges, the signed inner product between the shorter-history state and the displacement, half mean squared displacement, both terms restricted to squared wavenumber at most 16, and displacement projected onto the current forcing. The projection is instantaneous. It is not an integrated work measurement. Each effort charge occurs only at the first offset.

Summing the paired differences first through each terminal date and then over starts must recover the excess total cost from the independent zero path. A separate reduction sums by origin and accounts for truncation at m=1,2,4,8,16,H. A missing continuation invalidates the complete tree for that start. Report invalid trees and invalid primary gains separately. Retain all records and all attempts. All labels that use future fields are offline only.

### Reproduction

From the project root on a dedicated accelerator host with the previously identified controllers, point RISK_COMMIT to the recorded source revision. Run `python scripts/run_wave10_risk.py --version v1 --group smoke --cards 0 1 2 3 4 5 6`. After validation run the same entry with `--group exact` and all available dedicated cards. The driver uses isolated subdirectories and records input/weight hashes, configuration, revision, times, peak device allocation and output digests. A resumed launch verifies the immutable roster and only retries incomplete work when requested.
