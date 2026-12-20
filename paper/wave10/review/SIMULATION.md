# From simulated fields to closed-loop costs

These CPU exercises use fresh draws by default. No published test case, model file or input dataset is required. It is separate from the numerical audit of the archived outcomes.

Use Python 3.11 or 3.12 with CPU PyTorch and NumPy. One tested setup uses torch 2.7.1 and numpy 1.26.4. Extract all files in this archive and run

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

## Two sizes for the primary example

| Quantity | Default | With `--study-size` |
| --- | ---: | ---: |
| Short training episodes | 32 | 400 in KS and Turb, 256 in Jets |
| Teacher batches × starts × periods | 1 × 8 × 32 | 8 × 256 × 192 |
| Optimizer updates per neural reader | 6 | 800 |
| Evaluation starts × periods | 8 × 50 | 256 × 500 |

The optional larger mode can take hours on CPU and uses substantially more memory. The smaller exercise intentionally undertrains the neural readers. Neither mode estimates the publication's multi-dataset statistics. The example uses the same spatial grids, dynamics, observation laws and charge as the main internal experiment. It runs all four readers in one CPU panel, includes local checks for the linear baseline and does not include auxiliary sensor layouts, alternative integrators, history interventions or external tasks. The reported experiments used accelerators and multiple batched panels. Random number implementations and floating-point operations vary across devices. Do not expect identical trained parameters or trajectories across platforms.

The archived analysis recalculates gains from the recorded endpoint costs in double precision and uses its specified fractional tail rule. The native telemetry shown in this demonstration retains its execution-precision gains and the auxiliary worst-ceiling-decile calculation. It is intended to trace the mechanism and accounting. Use the separate audit for inference and tail summaries.

## Exercise the privileged decisions in feedback

In the same folder, run the following short planar example.

~~~bash
python -I pulses.py --plant jets --panels veto margin charge --out trials
~~~

Choose `jets` or `turb`. The command trains once, then uses two new starts for eight decisions on the lower grid. The veto and margin comparisons share their input bank. The charge comparison uses a separate bank. The choice on each branch changes its next field, observation and command. At each decision a privileged computation can evaluate alternatives on the current field. A continuation can also use the scheduled future drive. None of these filters is available from the sparse observation alone.

* `veto` compares acting on a single proposal to requiring an immediate saving over zero at that same state. Two additional branches for each of the contrast and full-field proposals stop acting after decision 2 or 4.
* `margin` tries fractions 0, 1/4, 1/2, 3/4 and 1. The filters require an immediate saving above zero, half the margin or the full margin. A fourth branch also scores a second charge after a zero command. The margin is the energy of the change in the successor plus the effort fee.
* `charge` keeps the full margin test and compares two rules over two or four periods. Both require all cumulative savings. One also requires each later charge to improve separately. Only the first command executes. Windows shrink near the end.

See `training.json` for the training and parameter digests. Each panel and scheme has a folder with `traces.npz` (arrays loaded with `allow_pickle=False`), `checked.json` (input digests, counts and checks) and `endpoints.csv` (costs by start). Event dates refer to the full run even in rows for an earlier horizon. The short run reports decisions 2, 4 and 8. Cost includes effort once. A zero command from a reached state generally differs from following zero throughout.

Use `--schemes low wide fine` for the three Fourier solvers. The two larger grids are slower. The optional `--study-size` uses full training, 500 decisions, veto cuts at 50 and 250, 64 starts for veto, the first 16 of those for margin and 16 separate starts for charge. To follow the seed assignments of one fitted block, add `--block 0` through `--block 31` to this larger mode. The cost can be hours or longer on CPU. A CPU refit uses different arithmetic from the original accelerator run. The resulting trajectories do not enter the published comparisons. Use the archived audit to check those comparisons.

## From the exact inputs of one published Jets block

The complete archive also supports a full-size CPU reconstruction on the assigned data. This is optional. It uses substantial memory and may take hours. Use one Linux CPU thread with Python 3.11, NumPy 1.26.4 and PyTorch 2.7.1. Different normal draws on another build can prevent the strict input check from passing. The input diagnostics explain how to compare installations.

Extract `example.zip` into a directory next to `inputs.zip`. From that directory, run the following to check only the inputs. The zero-based block index ranges from 0 through 319. Block 0 was fixed for the software check.

~~~bash
python -I from_seed.py train --block 0 --inputs ../inputs.zip --out inputs-only --inputs-only
~~~

This checks the short training data, the ordered initial conditions of the training and test sets, the exogenous inputs of all eight teacher batches and the evaluation bank. The separate input reader also verifies the unused splits. A mismatch leaves `identity.json` and stops the fit. Use another new destination for the complete run.

~~~bash
python -I from_seed.py train --block 0 --inputs ../inputs.zip --out reconstruction
~~~

The fit uses only the training episodes and teacher simulation. The program recreates the inputs at the point of use and checks the hashes a second time. It cannot read archived costs through the training command. `training` contains the CPU traces and charge diagnostics. The compact `endpoints.npz` has the five policies and five horizons in the same order as the numerical reader. The receipts identify the code, platform, learned parameters and initial data by digest. To compare, take `refits-audit.zip` out of `supplement.zip` and place it next to `inputs.zip`. No archived model is required.

~~~bash
python -I from_seed.py compare --run reconstruction --refits ../refits-audit.zip --out differences.csv
~~~

Each of the 30 rows gives the number of failed starts in the two runs, then failures added and lost by the CPU reconstruction. Policy rows also include mismatched values, invalid values and means of the actual recorded costs and gains. Differences are CPU minus published. All 256 paired starts remain in each row. A missing value prevents a mean over its column. The stored single-precision gains are promoted to double for this numerical comparison. The main inference instead recalculates gains from paired costs after promotion. Differences here can arise from both training and evaluation. In particular, the CPU and accelerator generators for optimizer minibatches, dropout masks on observations and noise need not produce the same values from the same seed. Those draws are separate from the checked teacher inputs. A single selected block does not estimate an incidence or change the published confidence bound.
