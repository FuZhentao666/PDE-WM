# Replaying one selected full-field example

We chose this block after examining the parent comparison. In Turb one start lost on all three discretizations for both proposals, both window lengths and both selectors, with positive immediate and trial savings and no failed prefix. The full-field proposal removes the need for a trained network. We froze it with four individual comparisons. This is a test of numerical persistence. Neither the selected start nor its neighbours supply a new sample for estimating frequency.

## Check the accounting first

Extract field-audit.zip. Keep the sibling charges-audit.zip available. Python 3.11 and NumPy suffice for this step. Use an unused output directory.

~~~bash
python -I -B field_check.py --charges ../charges-audit.zip --out checked
~~~

The reader checks all 16 projected inputs against the parent, recovers the selected start from the full intersection, checks the initial energies, reconstructs the five-way choice from each logged comparison, and recomputes 650 endpoint rows. A command must pass an immediate margin on field displacement and effort. At every later inspected time it must strictly improve both that charge and the cumulative prefix after numerical tolerance. Candidate zero always qualifies. One nonfinite required candidate invalidates that decision. A missing gain counts as adverse and cannot certify a reversal. Repeated settings use the same starts.

The trial file stores the eight flux runs in ascending grid ID, with 16 ordered starts each, then CPU runs 0 and 2 with the selected start only. The start index is 15, block 12, both zero based. The file has 130 rows of 500 decisions. The last two field dimensions index five fractions and four trial charges. Effort is added only to the first charge. A nonzero immediate saving must exceed the sum of half the squared RMS successor displacement and the effort, plus tolerance. Sum of preview savings uses overlapping windows capped at the reported horizon.

## Reintegrate the dynamics

The optional CPU simulation also uses SciPy 1.15.3. No model weights or network connection are needed. Use one thread for numerical libraries. The first command is a short engineering check with its own terminal window. The next two reproduce the CPU assignments at the full horizon. Use a different output filename on every run.

~~~bash
python -I field_trial.py --grid 0 --periods 6 --out short.npz
python -I field_trial.py --grid 0 --out small.npz
python -I field_trial.py --grid 2 --out fine.npz
~~~

To evaluate a new full-length single-start trace, launch Python in this extracted directory and run

~~~python
from field_check import load, rows
print(list(rows(load("small.npz"), "gradient", 0, 1))[-1])
~~~

The grid IDs give (width, Fourier cutoff, RK4 steps per period) in order. They are (64, 21, 40), (128, 42, 40), (128, 42, 80), (128, 42, 160), (192, 63, 80), (192, 63, 160), (256, 84, 80), (256, 84, 160). With a compatible PyTorch accelerator build, use `--cuda --all-starts` at each of these IDs for the flux form and all 16 starts. Use the equivalent row call with method "flux", the matching ID and 16. Only the first charge of the chosen trial is executed. Control uses the same 64-square readout lattice at all cutoffs. Higher modes can alias on this lattice. This is a numerical example with a prescribed exogenous input.

The parent implementation integrated the velocity times vorticity gradient on an accelerator and used single-precision readout arithmetic. The new CPU implementation uses that equation in gradient form with different transforms. The new accelerator implementation differentiates the vorticity flux. Both new implementations evaluate the original readout coefficients in double precision. The two forms agree in exact arithmetic under the stated Fourier projection. The original trajectory is never supplied to the new simulator. Long paths can differ across numerical libraries. The default accounting check does not rerun the integrations.
