# Eight paired tests

Unpack this directory into a clean folder. Use Python 3.11 or newer and NumPy.
There is no network step. Each output directory must be new. On machines with
many CPU cores, limiting BLAS to a single thread can reduce overhead.

```sh
python -B -I read.py --out checked
```

The reader checks the file list, reconstructs costs and forecast scores from
paired arrays and reports all eight tests in decisions.csv. Each line in
margins.csv is one part of a conjunction in a particular fitted block. A block
passes only if every margin is finite and strictly positive. The null is that a
fresh fitted block passes with probability at most one half. The family
threshold is 24 of 32 with an exact one-sided binomial tail and a Bonferroni
factor of eight. The two-sided confidence intervals are marginal and simultaneous
equal-tailed binomial intervals. The 20,000 paired bootstrap draws for each
task describe mean effects. They do not determine rejection.

## What is in the packet

* costs are sums of 500 post-action charges. The primary gain is the mean of
  100 times (zero minus cost) divided by zero, computed separately for each
  starting state. The worst tenth averages the lower 10% of the empirical
  distribution, including a fractional boundary point. A bad controller path
  or an invalid reference invalidates the corresponding block mean. A failed
  block stays in the denominator. The file gains.csv gives all included arms.
* The first three tests concern a change of forcing amplitude, a change of
  forcing phase and the joint planning comparison. The next four concern
  predictions of final losses after 50 observations and actions. The last
  test predicts the additional cost of the period-50 proposal followed by
  zero actions, conditional on its reached history before applying that
  proposal. This charge includes the command cost once.
* A checked path uses a simulator to decide whether to act. A raw path acts
  on the proposal. For a checked path the event requires both local success
  and total loss. For a raw path it requires total loss only. The former
  forecast has sensor features from a path with privileged action decisions.
  It cannot be interpreted as results for a sensor-only controller.
* On every block, baseline losses are averaged over conditions before selecting
  the smallest of the four averages. Both groups of conditions must pass,
  with a strict Brier improvement over 0.002 or a relative decrease in mean
  absolute error over 2%. Probabilities and cost predictions are separate.
  The unprojected increment and true cost comparators are retained for context.
* tests.json contains each vote, all components and the exact tests. An
  independent calculation verifies the votes, counts, confidence intervals,
  family correction and bootstrap summaries. No expected vote is needed
  as input.

## Axes of values.npz

The observation arrays cost, zero and bad use the axes (task, fitted block,
condition, history, start). There are two tasks (Turb, Jets), 32 refits per
task, seven conditions, two histories (checked, raw) and 256 paired starts.
The bad array marks invalid controller paths. The zero denominator is checked
independently. Conditions are base, weaker, phase_hold, amp_hold, phase_slow,
mix_shift and mix_hidden, in that order. The last two combine a new sensor
layout and forcing changes. The same block index on different tasks has
no pairing interpretation. favorable is the checked-path local acceptance
label, so it omits the history axis. probability inserts the predictor axis
before the start axis in the order PREFIX in read.py.

The three plan arrays are for Turb on the original condition. Their axes
are (block, arm, start) with four arms in the order ARMS in read.py using
the first 64 starts. The other arrays use (block, condition, start) for Turb
on the checked prefix. spent is the remaining cost contrast, saved the
single-step saving, and outcome the full additional charge. priced denotes
a valid history and branch. value inserts an axis for the five predictions
in SCALAR just before the start axis.

This packet starts from endpoint bills, flags and predictions. It excludes
training data, solver states, seeds, machine details and the other planned
diagnostics. It does not independently establish the simulated trajectories,
the absence of information leakage or independence across training blocks.
Checksums detect differences relative to the included inventory.
