# Paired free advances

Extract this packet in a new directory alongside `interventions-audit.zip`. From inside that directory, use Python 3.11 or 3.12 and NumPy 1.26 or later.

~~~bash
python -I distances.py --interventions ../interventions-audit.zip --out checked
~~~

## Reading the arrays

The 192 assignments run in scheme order (cutoffs 21, 42, 42 with half steps), then the 32 blocks in their original order. Within each block Jets precedes Turb. The next axes are the eight policies from the smaller intervention study and the first 16 starts of that block. This gives 24,576 comparisons of a policy with inaction. They share starts. Policies use the learned readout first, then the field readout, each with the local, half, full and continuation rules in that order.

All non-example columns are summaries or times for one start. The program links cost, effort, immediate savings, pulse energy, reference and three alarms to the corresponding margins in the intervention file. Negative one denotes a first event absent through 500. Negative two denotes unavailable. Missing paths remain in the denominators of all event frequencies and prevent an unconditional cost mean. Physical and latent alarms can occur even on complete paths.

## How much of the cost came from the previous history?

Let E be half the mean square. At each decision call the paid successor x, the zero-command successor from the same incoming state y, and the field with no control at any time z. The effort charge is e. The savings are E(y) minus E(x) minus e. The excess over the untreated charge equals the sum of E(y−z) and the mean inner product of z with y−z, minus the savings. The reader checks this identity and the geometric constraints on the three paired distances. It also checks a second decomposition of accumulated E(y−z) into transport, viscosity, numerical defect and the contribution of earlier commands.

The recorded changes in E(y−z) relative to the preceding E(x−z) can be positive even without a loss. A guarded increase must exceed the absolute quadrature defect plus the fixed numerical floor. First occurrences are compared with the first excess charge and first cumulative loss, preserving ties and censored outcomes. For full-margin rules the reader uses aggregate distances, pulse energies and prices to check a retrospective upper bound. It counts a bound as useful when at most two. This uses the full path and cannot predict safety in advance.

The 48 examples, selected as the first start of the first block for each scheme, task and rule, retain all 500 periods. The reader independently sums running prefixes to check the time weights and recalculates first events. For the other starts the file contains path totals and event times. Verifying these totals and checking the linked observations cannot certify the underlying PDE solution. The intervals resample all 32 blocks jointly 20,000 times. They are descriptive. These histories add no new experimental units.

## Order on identical starts

In the paired table, scheme `all` requires a joint observation at the same start across the three schemes. The initial field and fit block fix the pairing. In the supplementary order analysis, `stage` denotes first excess charge, `loss` first cumulative loss, and `final` restricts the count to starts with higher final cost on all schemes. Earlier, same and later are relative to first guarded growth. Alone means that only the indicated excess was observed. Mixed means that the orders differ. In the final-loss breakdown we merge earlier and alone before comparing across schemes. Thus an excess preceding growth twice and observed without growth once gives a mixed raw order but a unanimous excess before any observed growth. Intervals and means always keep all assigned starts. The three schemes supply no additional independent observations.
