# From simulated fields to closed-loop costs

This is a CPU exercise on one fresh draw. No published test case, model file or input dataset is required. It is separate from the numerical audit of the archived outcomes.

Use Python 3.11 or 3.12 with CPU PyTorch and NumPy. One tested setup uses torch 2.7.1 and numpy 1.26.4. Extract the two files in this archive and run

~~~bash
python -I example.py --plant ks --out ks-example --replay
~~~

Choose a new output directory on each invocation. You can substitute `jets` or `turb` to run a planar flow. The latter takes longer. No network access or GPU is used. The default is one CPU thread.

## What to inspect

1. **Follow the data.** In section 2 of the source, short training episodes determine the spatial basis. The held-out episodes and exogenous inputs are created only after fitting. Section 3 rolls a privileged training policy from the training starts. Invalid training suffixes remain in the data with a false validity flag.
2. **Change just the loss.** Section 4 uses the same initial weights and minibatches for the state and contrast readers. The direct reader changes the output dimension. The linear eight-frame baseline integrates the noise and mask distribution into its normal equations. All four receive the same training population.
3. **Inspect what the policy sees.** In section 5, each policy advances its own field. The starts, load schedule and sensor noise are shared. Policies use their current readings and previous commands. The full-state analysis occurs after the actions have been selected.
4. **Check the cost.** The zero policy runs from the original start. The local comparison instead steps once with zero from the state reached by each active policy. These states usually differ. Section 6 checks every cumulative charge and the five-term local identity before writing the files.

## Output

* `run.json` gives dimensions, seeds, input and model digests, training diagnostics, failure times and costs. First event times use one-based indexing and -1 for no observed event through the full run. A missing latent monitor is null.
* `endpoints.csv` has one row per policy, start and inspection horizon. Costs are accumulated in execution order. Blank gains indicate unavailable comparisons. The physical, latent and nonfinite columns give the first event time on the entire path, including a later event if it occurred after the given horizon. The reversal column checks only the signs of the gain and summed local savings. It does not apply a block-level alarm rule.
* `traces.npz` holds stepwise costs, actions, errors and indicators. Load with `numpy.load(path, allow_pickle=False)`. The first axis combines policy and start, in policy order zero, contrast, state, direct, fir. Starts vary fastest. Local terms use the same order without zero. The second axis indexes the executed periods. For instance, in the small run, row 8 of `cumulative` and row 0 of `local_saving` refer to the first contrast trajectory. The five local terms are magnitude, clipping, estimation, drift and response.

## Replaying the decisions

The optional `--replay` switch holds the executed commands fixed. From the original starts, the program advances the plant again, samples the incoming fields at the prescribed sensor locations and checks every stored state charge, effort, total, cumulative charge and physical alarm. It then gives the sampled values and commands delayed by one step to two implementations of each decision rule. Neither implementation gets the field or the current command. The availability mask is constant in this exercise.

The native computation uses the PyTorch GRU primitive or a stacked FIR history. The second calculation uses explicit gates or a sum over the eight taps, in double precision. In `run.json`, look under `replay` for per-policy equality counts, nonfinite positions, and numerical changes. A command is counted as different when any coordinate differs. Each `over_1eN` counts commands with a finite coordinate error greater than ten to the power minus N. Equality counts pair NaNs and require matching signs for infinities. The program exits with a failure after writing the diagnostics if plant or native values disagree. The wide calculation measures sensitivity without changing the decision or pass criterion.

An exact reconstruction shows what information suffices along these histories. It cannot exclude other forms of leakage or validate the differential equation. A different command sequence would also change the next state. This exercise does not evaluate that new feedback loop.

## Two sizes and their interpretation

| Quantity | Default | With `--study-size` |
| --- | ---: | ---: |
| Short training episodes | 32 | 400 in KS and Turb, 256 in Jets |
| Teacher batches × starts × periods | 1 × 8 × 32 | 8 × 256 × 192 |
| Optimizer updates per neural reader | 6 | 800 |
| Evaluation starts × periods | 8 × 50 | 256 × 500 |

The optional larger mode can take hours on CPU and uses substantially more memory. The smaller exercise intentionally undertrains the neural readers. Neither mode estimates the publication's multi-dataset statistics. The example uses the same spatial grids, dynamics, observation laws and charge as the main internal experiment. It runs all four readers in one CPU panel, includes local checks for the linear baseline and does not include auxiliary sensor layouts, alternative integrators, history interventions or external tasks. The reported experiments used accelerators and multiple batched panels. Random number implementations and floating-point operations vary across devices. Do not expect identical trained parameters or trajectories across platforms.

The archived analysis recalculates gains from the recorded endpoint costs in double precision and uses its specified fractional tail rule. The native telemetry shown in this demonstration retains its execution-precision gains and the auxiliary worst-ceiling-decile calculation. It is intended to trace the mechanism and accounting. Use the separate audit for inference and tail summaries.
