# How to reproduce the control comparisons

Use a full Git clone at the release revision. The default working directory for every command here is the repository root. No simulator weights, machine paths or network sign-in are needed to check the offline tables.

## Additional eight-test family

This release is separate from the earlier 41,928-entry manifest and the 2,075 technical checks. The [locked design](WAVE10_RISK_PREREGISTRATION.md), [results and provenance](WAVE10_RISK_CONFIRMATION.md), [numerical checks](WAVE10_RISK_CONFIRMATION_RK.md) and [independent reading guide](WAVE10_RISK_START_AUDIT.md) give the units and evidence limits. From a full clone run

~~~bash
python -B -m scripts.verify_wave10_registration_source
python -B -m scripts.verify_wave10_confirmation_training
python -B -m scripts.verify_wave10_confirmation --out output/verify-blocks
python -B -m scripts.verify_wave10_confirmation_rk
python -B -m pytest -q -p no:cacheprovider tests/test_wave10_public_release.py tests/test_wave10_registration_source.py tests/test_wave10_confirmation_rk.py
~~~

The first command reconstructs the 435 registered source files and protocol from commit `bcb37baffedb8db71c4e7aefaf38d1229231ac53`. The original registration used a Windows Git archive with CRLF line endings. The command specifies that setting only for a local archive, leaves the working tree untouched and checks every registered file digest. The next three commands check the fitting receipts, reproduce the eight decisions, then match 2,048 numerical comparisons with the original scoring jobs. They need no model weights, GPU or network access. Use a new output directory each time.

For the local release with the 499,857,645-byte archive available, run

~~~bash
python -B -m scripts.verify_wave10_confirmation --starts output/review/risk-starts.zip --workers 4 --out output/verify-starts
python -B -m scripts.verify_wave10_confirmation_rk --starts output/review/risk-starts.zip
python -B -m scripts.build_wave10_confirmation_packet --out output/audit/paired-tests.zip
python -B -m scripts.build_wave10_paired_diagnostics --out output/audit/paired-diagnostics.zip
~~~

The first command regenerates 20 tables and compares 43,808 rows with the release. The second links the retained one-period contrasts and the later payments on the same starts. The last two commands export anonymous arrays, run the isolated readers and compare their numbers with the published tables. They refuse to replace an existing archive. Extract the two ZIPs in separate empty directories. In each, use `python -B -I read.py --out checked`. One reader reproduces the eight decisions, the other the matched planning and grid comparisons. Neither reader regenerates training inputs or certifies the original integrator. The 476 MiB numeric archive, source draft, large arrays and weights are held separately from this Git release.

The independent CPU work check used the original generation code and the numerical reader at `10c8fba`. On the original host the [reader](../paper/wave10/review/risk_rkverify.py) verifies the entire closed roster and hashes, prepares the first 16 assigned inputs for each of 128 jobs and splits each into four immutable chunks. The [report](../paper/wave10/review/risk_rkreport.py) requires 512 chunks and verifies the collected records before summarization. The [scale test](../paper/wave10/review/risk_rkscale.py) uses those same records. The compact public check verifies the recorded signs at every substep and the selected endpoint intervals. It does not propagate fresh fields.

The separately archived [transfer refits](WAVE10_RISK_EXCHANGE_TRAINING.md) have no test scores. Their compact receipts can be verified with `python -B -m pytest -q tests/test_wave10_exchange_receipts.py`.

## Environment

The [Linux package list](../requirements-wave10.txt) pins the top-level dependencies we used with Python 3.11.9. The accelerator host had PyTorch 2.7.1 with its vendor ROCm build. Install a compatible build first. A CPU build works for the numerical review. The GPU simulation stage requires the device stack. In an isolated environment run

~~~bash
python -m pip install -r requirements-wave10.txt
python -m pip check
python -m pytest -q tests
~~~

The package list excludes the optional TeX and figure tools for typesetting. CPU numerical checks also ran on Windows with Python 3.12.7, PyTorch 2.7.1 CPU, NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.9.2. Do not use the pinned versions as evidence that all other hardware and library combinations will agree. Each offline reader has narrower requirements.

## Which question do you want to check?

| Question | Starting point | Scope |
|---|---|---|
| Do the 12 primary effects and risks follow from the endpoints? | [Small reader](../paper/wave10/review/README.md) | NumPy only once the packet has been built |
| Do withdrawal, phase changes and signed replay have the stated effects? | [Intervention reader](../paper/wave10/review/PATHS.md) | NumPy only, with all assigned starts |
| Do the feedback signs and fixed-observation roots agree? | [Feedback reader](../paper/wave10/review/FEEDBACK.md) | H500, both stress panels, utility, 16 tests |
| How do seven fixed rules respond to a change in orientation? | [Orientation reader](../paper/wave10/review/ROTATION.md) | NumPy, all 24 shear assignments |
| Does an enforced immediate improvement prevent an adverse outcome? | [Same-state comparisons](../paper/wave10/review/INTERVENTIONS.md) | Both privileged panels after their ledgers close |
| What does a clean batch tell us after refitting? | [Fresh Jets study](../paper/wave10/review/REFITS.md) | Paired union across five policies, exact decision threshold, 320 blocks |
| Do the external reversals survive a change in objective? | [Two clocks](../paper/wave10/review/NATIVE.md) · [Results](WAVE10_CG_VETO_RESULTS.md) | Same 96 fitting blocks. Reconstruct 18 cross-tabs with price, timing, magnitude and feedback changes on the same starts |
| What changes if each future charge must improve? | [Fresh tests](../paper/wave10/review/CHARGES.md) | Paired selectors, new starts, solver intersections, all five horizons |
| Do the additional Jets outcomes match the input assignments? | [Refits](../paper/wave10/review/REFITS.md) · [Offline checks](../paper/wave10/review/GUIDE.md) | The outer verifier links all 431 bank identities and checks the ordered split fingerprints for every new refit |
| What risk can zero failures exclude after retraining? | [Block risk](WAVE10_BLOCK_RISK.md) | The five primary rules in each task with one-sided limits from the 32 independent blocks |
| Do outcomes change under alternate training draws? | [ControlGym analysis](WAVE10_CG_EPOCHS.md) and [development schedule](WAVE10_STREAM_REPAIR.md) | Original and revised training share the designated inputs |
| Can the history cost be checked from paired free advances? | [Distance reader](../paper/wave10/review/DISTANCES.md) | All full-path aggregates, plus the 48 prespecified example histories |
| Are the same control comparisons reproduced on the host? | [Block replay](../paper/wave10/review/DEVICES.md) and [fixed and live actions](../paper/wave10/review/REPLAY.md) | Original fits on the same ordered starts |
| Do the cross-family calculations agree? | [Vote checks](../paper/wave10/review/MULTIPLICITY.md) | Exact counts, adjusted limits and sensitivity to errors shared by a training label |
| Did the jobs, parents, fit identities and votes survive publication? | `python scripts/reproduce_wave10.py` | Assignment hashes, inputs, signed comparisons, alarms and release ledgers |
| Can I regenerate the statistics? | `python scripts/reproduce_wave10.py --statistics --workers 8` | Checks the ledgers first, then rebuilds the supported tables and figures in a temporary directory |
| Can I reconstruct the simulation plan? | `python scripts/replay_wave10_supplements.py --with-core --with-veto --with-shear --with-margin --with-charge --with-precision --with-native` | Full Git history, no dispatch |
| Can I regenerate training and simulation traces? | [Simulation replay](WAVE10_SIMULATION_REPLAY.md) | Dedicated Linux storage, CPU, ROCm and a compatible accelerator set |

For an intermediate checkout with open experiments, add `--partial` to the release or statistics checks. That switch provides no final certification. For an individual statistics group append, for example, `--only internal replication`, `--only cg_blocks` or `--only theory` to the statistics command. The statistical audit removes the output copies for each named product before rebuilding them. A failure aborts the check. Source ledgers stay in place. Comparisons require identical keys, recorded decisions, status counts and ordered rows. Float tolerances are 1e−10 absolute or 2e−8 relative. PNG and SVG outputs are regenerated and checked for valid file structure. Appearance is checked separately. [Platform notes](../results/wave10_archive/runtime/README.md) document three synthetic CPU tests, and how independently generated actuator fields are checked for identical flags.

## Trace a fresh block from scratch on CPU

The [standalone exercise](../paper/wave10/review/SIMULATION.md) complements the archived endpoints. Build the standalone archive and run both examples with

~~~bash
python scripts/build_wave10_example.py --check
python -m zipfile -e output/review/example.zip example
python -I example/example.py --plant ks --out ks-practice --replay
python -I example/pulses.py --plant jets --panels veto margin charge --out jets-trials
~~~

The builder checks LF-normalized digests of 13 source files at 075900e8ea3c4344addde153d12f7dbb782c9d19. It extracts the original simulator, teacher, training computations, FIR normal equations, paired panel loop, telemetry and local cost identities. The CPU driver supplies the data in memory and removes unused projection and sensor branches. The example uses unassigned dataset 17000021 and fit label 2813. A separate test compares the basis, teacher inputs, four sets of trained parameters and complete per-step traces against the project functions. No demonstration draw enters a result table or is used to choose a controller.

The optional `--replay` check reconstructs the actions in two precisions. Its additional controller and replay equations come from the current [implementation audit](WAVE10_ACTUATION_AUDIT.md), which is separate from the pinned simulator. The short example exposes the same logic without requiring the original trained weights.

The default uses eight test starts, six updates and 50 decisions. Add `--study-size` for the training and evaluation sizes of a single internal block. The latter can take hours. In either case the four readers run in one CPU batch. Reproduction of the actual assigned experiments on their original execution backends is described under Full simulations below.

The separate `pulses.py` example embeds four additional pinned modules for the Fourier solver and three privileged comparisons. It updates each trajectory from its own executed command. The small version uses two starts, eight decisions and intervention cuts at 2 and 4. The short [trace test](../tests/test_wave10_pulse_example.py) compares every stored array against the original research functions using one start and five decisions. The [instructions](../paper/wave10/review/SIMULATION.md) describe the three schemes and how to choose a study block for a full-size CPU rerun. Reusing an assigned seed does not imply identical arithmetic on a different device.

## One offline package

The full release builds one submission archive directly from the tables and compact ledgers. Use a checkout with all follow-ups closed. No raw trajectories, private weights, identification files or manuscript drafts are copied.

~~~bash
python scripts/build_wave10_review_bundle.py --workers 4
python -m zipfile -e output/review/review-materials.zip output/review/review-materials
python -I output/review/review-materials/verify.py --out output/review/checks --workers 4
~~~

The first command builds four deterministic archives in a temporary directory, checks their membership and attribution, unpacks the assembled ZIP and reruns the review command in isolation before publishing the bundle. The last two commands show how to repeat the check elsewhere. With separately generated `supplement.zip`, `crossing.zip`, `inputs.zip` and `example.zip` available, `--existing output/review` on the builder packs these exact copies and repeats verification. The [review guide](../paper/wave10/review/GUIDE.md) explains the quick mode, full calculation and two optional PyTorch exercises.

Open `output/review/checks/tables/FINDINGS.md` for the primary estimates and whole-block frequencies, bounds for missing outcomes, local comparisons, the longer selectors and the new refits. This guide is generated from checked tables. The quick run limits the guide to the twelve primary comparisons.

The full command uses Python and NumPy for 35 readers, 15,552 prespecified and 3,384 post hoc counts with intervals and a separate replay on alternative convolution grids. It matches the schedule of 24,576 solver, policy and start combinations against the parent interventions. At the first higher paid stage it independently compares the incoming energy difference and three charges. This links exports. It cannot recover the original field history from the anonymous inputs.

### Build the statistical and theory archive alone

Use

~~~bash
python scripts/build_wave10_supplement.py
~~~

The builder reads the published records, creates all 14 component packets, includes ordered block decisions, weighting, missing-data and majority checks and collects 17 self-contained finite theory readers. It verifies the actual ZIP in an isolated process before publishing it. To repeat that verification on another CPU, extract the ZIP and run the driver.

~~~bash
python -m zipfile -e output/review/supplement.zip output/review/offline
python -I output/review/offline/audit.py --out output/review/recomputed
~~~

The paired-charge packet can also be built separately with `python scripts/build_wave10_charge_packet.py` once its export is complete. It contains 17,800 expected estimates. It checks summary arithmetic without access to candidate trajectories. The public records store start and fit identities for all 192 assignments. The check of the 12,288,000 selected commands requires the original candidate arrays and runs on export.

The outer verifier checks the 111 primary evaluation-bank identities against the primary outcome packet and all 320 additional Jets input receipts against their panel records. For Jets it rehashes each list of ordered starting-field digests in each additional block. Both full and quick runs check 431 banks, 3,448 distinct teacher streams and 2,118 splits. The 457,504 starting-field records across all splits include training and evaluation. They do not count independent statistical units. These checks cannot reconstruct the actual inputs or their provenance from the digests alone.

The [offline guide](../paper/wave10/review/AUDIT.md) describes the evidence for each question. The inputs include explicit supplementary observations for two H200 costs. The driver checks the identity of 49,152 shared costs and first alarms between the primary and withdrawal packets. There is no new independent replication in these overlapping records.

At an interim checkout the separate command `python scripts/build_wave10_supplement.py --partial` checks primary, paths and rotation with the theory and sensitivity readers. Its output `supplement-partial.zip` is labelled incomplete and cannot be mistaken for the full run in `verified.json`. The [block reader](../paper/wave10/review/BALLOTS.md) uses ordered costs, supplied alarms, errors and paths to check 5,600 decisions across five studies and the extra ControlGym alarm sensitivity. In the complete archive the driver adds the 512 previous-command decisions and compares all 6,112 bits in their original order with a separate reader of signed summaries. For rapid review after packet construction, `--existing output/review` can reuse the separate files. The default build regenerates them from the archive. Floating-point tables are compared using the tolerances above. Compressed byte sizes may vary across platforms.

## Build the primary and path packets

The build step reads the approved public records in the full checkout. Use the project Python environment, with PyTorch, NumPy, SciPy and Matplotlib available. On Windows CPU the original environment used Python 3.12.7, PyTorch 2.7.1+cpu, NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.9.2. The offline readers need only Python and NumPy. Each zip is self-contained.

```bash
python scripts/build_wave10_review_packet.py
python scripts/build_wave10_path_packet.py
python -m zipfile -e output/review/primary-audit.zip output/review/primary
python -m zipfile -e output/review/paths-audit.zip output/review/paths
python -I output/review/primary/recompute.py --out output/review/checked
python -I output/review/paths/paths.py --out output/review/checked
```

The first packet includes all H500 costs for the registered primary comparison, first alarm times, and a reader implementing paired resampling and exact sign counts. The second includes shorter prefixes, withdrawal effects, matched loading schedules, native and transferred command pairs, and 554 published summary rows including 13 directional votes. A block is the independently sampled unit for the block studies. Multiple observations, fits and time horizons are not independent replications. The readers use no serialized Python objects. Both check hashes after extraction. File ordering, permissions, operating system flags and timestamps are normalized. Compression libraries can still change container bytes.

The packets are an audit of endpoint-level arithmetic. They omit simulator outputs between endpoints, model weights and the histories used to fit the controllers. They cannot prove freedom from leakage or validate simulated physics. Those questions require the split, implementation and provenance checks in the full checkout.

### Previous-action feedback

At a checkout with the full feedback release, the following checks require the independent assignments. The CPU reader constructs a separate row-history matrix in chronological order and computes its eigenvalues. It verifies terminal costs, entry times, the 512 assigned block decisions and all 16 exact test counts. It uses the supplied times to check precedence. It cannot infer them from endpoint costs. At a pilot-only checkout the builder accepts `--pilot` to check the earlier summaries and coefficients without publishing a packet.

~~~bash
python scripts/build_wave10_feedback_packet.py
python -m zipfile -e output/review/feedback-audit.zip output/review/feedback
python -I output/review/feedback/feedback.py --out output/review/check-feedback
~~~

### Orientation and privileged choices

The orientation archive retains raw charges for the entire rotation study. The last three commands need both completed intervention ledgers and their published block tables. An intermediate checkout with open trials cannot generate that packet.

~~~bash
python scripts/check_wave10_rotation.py --packet output/review/rotation-audit.zip
python -m zipfile -e output/review/rotation-audit.zip output/review/rotation
python -I output/review/rotation/rotation.py --out output/review/orientation.csv
python scripts/build_wave10_intervention_packet.py
python -m zipfile -e output/review/interventions-audit.zip output/review/interventions
python -I output/review/interventions/interventions.py --out output/review/check-interventions
~~~

The last reader preserves the 32 training blocks, the three solver labels and all ordered starts. It checks the control and withdrawal prefixes, balance of external and actuator work with viscosity, location and energy ordering of the first higher paid stage, cumulative margin and fraction counts. It recomputes strict reversals on the same starts across solvers, including failed starts in the denominator. For the [two-period comparisons](WAVE10_WINDOW_DIAGNOSTIC.md), `python scripts/summarize_wave10_windows.py` generates three sets of tables from the closed margin ledger. The reader uses the separate signed totals, minima, violation counts and measured free-step discrepancies to check events, intersections, paired changes and uncertainty. It does not read candidate fields. The full export scripts separately check every stored action against all its alternatives before reducing the data.

### Binary decisions and block sensitivity

After generating the six study tables and the joint 191-test comparison, the [standard-library reader](../paper/wave10/review/MULTIPLICITY.md) reconstructs all 6,112 block decisions from the published margins, failure indicators, intervention frequencies and counts. It checks the corrected upper tails and inverts the binomial tail on a dyadic grid. The last two columns give the smallest number of binary changes that could switch each decision. A separate calculation exhausts up to four common failed labels across the seed grids, counting a failed label in every applicable denominator.

~~~bash
python scripts/check_wave10_joint_family.py --with-signed
python scripts/check_wave10_multiplicity.py --packet output/review/multiplicity-audit.zip
python -m zipfile -e output/review/multiplicity-audit.zip output/review/multiplicity
python -I -S output/review/multiplicity/multiplicity.py --out output/review/check-multiplicity
~~~

## Missing ratios

The [post hoc sensitivity analysis](WAVE10_COMPLETION.md) reruns with `python scripts/check_wave10_completion.py`. It reads the two H200 prefixes from the raw records. The following additional calculation uses just these two observations and the offline H500 panel.

~~~bash
python -I paper/wave10/review/bounds.py output/review/primary-audit.zip --prefixes results/wave10_archive/evidence/prefixes.csv
~~~

## Comparing the aggregation rules

[Strict savings and conflicting summaries](WAVE10_PHASE_FLIPS.md) gives an exact finite example, the proof of its large-horizon limit and a post hoc sensitivity on all twelve original directions. To regenerate the tables run

~~~bash
python scripts/check_wave10_flips.py
python -I -S paper/wave10/review/flips.py
python scripts/check_wave10_weights.py
~~~

The offline archive supports `--only flips weights`. The first check exhausts all possible sign histories in one synthetic law. The second retains the original starts, denominators and eligibility conditions when changing how the improvements are averaged. It does not replace any registered decision.

## Analytic examples

A second, independent [integer and fraction reader](../paper/wave10/review/check_shear.py) runs with only the standard library. It advances the controlled state directly, solves the infinite cost equation by rational elimination, and checks all fixed proportional controllers using directed bounds that include a lower bound on effort. It reads no stored gains. Run `python -I -S paper/wave10/review/check_shear.py`. The commands below also check physical fields.

```bash
python scripts/check_wave10_forced.py
python scripts/check_wave10_greedy.py
python scripts/check_wave10_stage_bound.py
python scripts/verify_wave10_threshold.py --output .tmp/threshold.json
python -m pytest -q tests/test_wave10_forced.py tests/test_wave10_greedy.py tests/test_wave10_stage_bound.py
```

The first three commands regenerate their public JSON and figures. To leave the checkout untouched, supply `--results` and a scratch directory to each. [Forcing and action bounds](WAVE10_FORCED.md), [one-step minimization](WAVE10_GREEDY.md), [arbitrary local improvement](WAVE10_STAGE_BOUND.md) and the [latent two-mode transition](WAVE10_THRESHOLD.md) answer different questions. No synthetic example contributes extra statistical power.

Four independent, standard-library checks cover [the shear examples](WAVE10_GREEDY.md), [each fixed horizon](WAVE10_HORIZONS.md), [the sharp excess-cost bound](WAVE10_RATIO.md) and [the earlier-observation example](WAVE10_EARLIER.md).

~~~bash
python -I -S paper/wave10/review/check_shear.py
python -I -S paper/wave10/review/horizons.py
python -I -S paper/wave10/review/ratio.py
python -I -S paper/wave10/review/earlier.py
python scripts/check_wave10_earlier.py
~~~

For [transport](WAVE10_TRANSPORT_BOUND.md), [local margins](WAVE10_LOCAL_MARGIN.md), [arbitrary common forcing](WAVE10_DRIVEN_BOUND.md), [truncated comparisons](WAVE10_ROLLOUT.md), [finite window bounds](WAVE10_WINDOW_BOUND.md) and [steady preview](WAVE10_PREVIEW.md) run the following independent checks. The last calculation covers all 500 integer plan lengths. Neither these examples nor their schedules are random draws from a fitted population.

~~~bash
python -I -S paper/wave10/review/transport.py
python -I -S paper/wave10/review/margins.py
python -I -S paper/wave10/review/driven.py
python -I -S paper/wave10/review/rollout.py
python -I -S paper/wave10/review/windows.py
python -I -S paper/wave10/review/joint.py
python -I -S paper/wave10/review/critical.py
python -I -S paper/wave10/review/ordering.py
python -I -S paper/wave10/review/two_step.py
python -I -S paper/wave10/review/contraction.py
python -I -S paper/wave10/review/expansion.py
python -I -S paper/wave10/review/preview.py
~~~

## Reconstruct the primary input arrays

Use [the seed replay](WAVE10_INPUT_REPLAY.md) to separate the test of the assigned inputs from retraining. The following commands check all archived receipts, create an anonymous program and run one assignment. Use a fresh extraction and output folder.

~~~bash
python scripts/build_wave10_input_packet.py --verify results/wave10_archive/evidence/input_replay.json --packet output/review/inputs.zip
python -m zipfile -e output/review/inputs.zip regeneration
python -I regeneration/regenerate.py --out replay-ks
~~~

For a new check of all 111 assignments, run `python -I regeneration/regenerate.py --all --workers 4 --out replay-all` and then `python scripts/build_wave10_input_packet.py --verify replay-all/summary.json`. The numerical reference is bitwise. The first KS assignment shows a documented difference between the Linux and Windows builds. A Windows replay can therefore return a nonzero status even when the offline statistics agree. See the [precision diagnostic](../paper/wave10/review/INPUTS.md) to localize such differences.

## Full simulations

```bash
python scripts/reproduce_wave10.py --simulate --run-root /scratch/pde-run --cards 0 1 2 3 4 5 6 7 --workers 24
```

Use only allocated cards and a fresh directory. Repeat with `--resume` for an identical interrupted assignment. Install a compatible ROCm build of PyTorch and the [official ControlGym dependencies](WAVE10_EXTERNAL.md) before starting. The historical and supplemental programs use pinned Git trees. A new run can differ numerically with hardware, package versions or random libraries. Regenerating the plan or replaying the statistical calculations does not demonstrate bitwise reproducibility of retraining. A fresh simulation writes separate raw records, never substitutes new results into the published estimates and never adds sample size to earlier tests.

### Matched Jets refits

The full simulation plan includes 41,928 jobs. The historical 40,112, the 600 later intervention or rotation jobs, the 640 fresh Jets jobs and the 576 external controller checks retain separate ledgers. The switch `--with-precision` on the planning program adds 320 preparations and 320 training and evaluation assignments. It uses the new [Jets protocol](WAVE10_JETS_PRECISION.md). The earlier `precision` branch of the integration-step study is unchanged. The simulator starts with two preparations, runs the remaining 318, checks all input fingerprints, then runs two matched evaluations followed by the remaining 318. The full set of earlier input certificates must be available in the public archive for this isolated replay. A separate evaluation groups the deterministic linear fit and three trained observers on the exact same inputs as the untreated run.

To use the released records alone, run the following commands from a complete checkout. The first verifies the compressed ledgers, the second recomputes the eight statistics products and one figure, and the third prepares the [standalone NumPy audit](../paper/wave10/review/REFITS.md).

~~~bash
python scripts/export_wave10_precision.py --verify
python scripts/reproduce_wave10.py --statistics --only jets_precision
python scripts/build_wave10_precision_packet.py --with-width
~~~

For a new simulation, set `WAVE10_PRECISION` to its absolute `outputs/wave10_precision` directory before invoking the exporter. Give the exporter a fresh `--out` directory and pass `--history results/wave10_archive` to it and to `summarize_wave10_precision.py`. The input history flag takes a directory of earlier certificates. The exporter additionally requires the full per-period records and fit metadata. The archive includes each ordered start's costs, gains and first alarms in ten shards, along with the corresponding assignment and training receipts. Public readers check these endpoints. They cannot reconstruct an observer's internal states between observations.

### Sensitivity to grouping the same five policies

The public statistics command for Jets above also reconstructs the [panel width comparison](WAVE10_PANEL_WIDTH.md). This separate computation uses the original fits and contributes no new samples. The [NumPy reader](../paper/wave10/review/REFITS.md) verifies both sets of results from the anonymous packet. A standalone packet of just the original 320 blocks can be built by omitting `--with-width`.

For a fresh technical replay, complete all 640 Jets assignments first. Keep the data, fits and job directories in the same place. Use the same accelerator environment. Execute these commands from the original simulation working directory with the registered sources and published locks. The first two invocations use the driver and locks at 08678ec with the driver revision set to c943d74. The export and analysis require the current scripts. Set the two absolute paths to the **same** parent directory used by the new precision run and a **different** fresh width directory, respectively. Keep the earlier certificates in the analysis archive. Use only assigned cards.

~~~bash
export WAVE10_PRECISION="$PWD/outputs/wave10_precision"
export WAVE10_WIDTH="$PWD/outputs/wave10_width"
export WAVE10_COMMIT=c943d7433baf6e400a1e0f9a1783b9e0750b64c8
python "$PINNED/scripts/replay_wave10_width.py" --pilot --cards 0 1
python "$PINNED/scripts/replay_wave10_width.py" --cards 0 1 2 3 4 5 6 7
python "$CURRENT/scripts/export_wave10_width.py" --workers 12 --out "$NEW/panel_width"
python "$CURRENT/scripts/summarize_wave10_width.py" --out "$NEW/panel_width" --history "$HISTORY"
~~~

Here `PINNED` and `CURRENT` are paths to the two source trees, `NEW` contains the new parent export in `jets_precision` and `HISTORY` points to the three archived input certificates. The reader checks the full parent schedule before release. Each slot in `panel_width` stores a reversible difference from its parent for the same policy. If a regenerated run has different underlying data, it must use its own corresponding parent and certificates. Recover the first times, 400 endpoint comparisons and failure changes from `timing.csv`, `prefix.csv` and `risk_blocks.csv`. No bound from these repeated controls replaces the registered estimate.

### Reconstructing a specific published fit on CPU

[This check](WAVE10_REFIT_REHEARSAL.md) fixes block zero independently of the measured results. To run the example without a checkout use the [anonymous instructions](../paper/wave10/review/SIMULATION.md). With a checkout the following command launches an isolated process that sees only the example sources and an input ledger. It needs a fresh destination, the two archives from the full bundle, PyTorch and NumPy. Run the second command to verify the stored CPU comparison against all parent identity links. It uses the archived numerical evidence and leaves the newly generated traces separate.

~~~bash
python scripts/check_wave10_rehearsal.py --launch /scratch/assigned-block --example output/review/example.zip --inputs output/review/inputs.zip
python scripts/check_wave10_rehearsal.py --archive results/wave10_archive
~~~

A fresh run can only be compared on the same data if its input check passes. In a review archive, extract `refits-audit.zip` from `supplement.zip` and the example sources from `example.zip`. To compare the new output, pass the `attempt_001/cpu` subdirectory to the example's `from_seed.py compare --run` option. Matching the seeds does not synchronize random minibatches from different device generators. These are software checks on one assigned block, separate from estimation across new data.

### One-period mechanism checks after the veto export

The [fixed intervention](WAVE10_CROSSING_PROTOCOL.md) adds calculations on the existing 192 flow, block and solver assignments. They share 4,096 starts. Their outputs are separate from the registered comparisons. The first command below uses only new synthetic fields of the same dimensions. It compares the gradient and flux implementations and checks the four affine laws with a third method based on the stability polynomial.

~~~bash
python scripts/check_wave10_crossing_solvers.py
python -m pytest -q tests/test_wave10_crossing.py
~~~

For the original state replay use the Linux simulation tree and its verified parent export. Change the private directories to the locations of the corresponding files. Use only a dedicated accelerator. Run the first command once per allocated card with different zero-based shard indices and the same scratch directory. After all shards, export once. The two summary inputs may instead be the distributed result folders. The original simulations and the new replay must have identical trace digests. A fresh simulation would use its own parent export.

~~~bash
python scripts/replay_wave10_crossing.py --study outputs/wave10_veto --work /scratch/incoming --shard 0 1
python scripts/replay_wave10_crossing.py --work /scratch/incoming --export /scratch/crossing
python scripts/summarize_wave10_crossing.py --input /scratch/crossing --parents results/wave10_archive/veto --out /scratch/crossing
python scripts/summarize_wave10_switches.py --input /scratch/crossing --parents results/wave10_archive/veto
~~~

With the complete public crossing and veto folders use the following commands.

~~~bash
python scripts/summarize_wave10_crossing.py --out /scratch/comparison
python scripts/build_wave10_crossing_packet.py --workers 8
~~~

The last command adds [joint comparisons and amplitude thresholds](WAVE10_DRIVE_SWITCHES.md) after the prespecified endpoints. The independent reader builds all 256 sign patterns from the paired trials and inverts the minimum of affine gaps by bisection. Rebuild both plots with `python scripts/plot_wave10_crossing.py` and `python scripts/plot_wave10_switches.py`.

In the standalone crossing archive run the [NumPy reader](../paper/wave10/review/CROSSING.md). It recomputes the estimates, checks counts and all intervals, and reintegrates each first eligible example with an independent flux implementation on larger dealiased grids. The equations use the same retained modes. The original incoming histories still come from the recorded actions. A one-period replay at a different convolution size is not an independent history or evidence of convergence to the continuum.

### Checking a fixed plant across horizons

~~~bash
python -I -S paper/wave10/review/contraction.py
python scripts/check_wave10_contraction.py
python -m pytest -q tests/test_wave10_contraction.py
~~~

The [integer reader](../paper/wave10/review/contraction.py) follows both trajectories without floating point and checks the infinite tail for the controlled starts. The second program reconstructs two starts, the held input and the point sensor. It also compares 180 finite examples against the finite and uniform bounds. Read the [argument](WAVE10_FIXED_DRIVE.md) for the distinction between the last successful lookahead and the first cumulative loss. This check is included in the theory group of the reproduction script.

### Testing a contraction premise in the switching-flow equation

~~~bash
python -I -S paper/wave10/review/expansion.py
python scripts/check_wave10_expansion.py
python -m pytest -q tests/test_wave10_expansion.py tests/test_wave10_separation.py
~~~

The first reader checks the finite rational bounds in the [two-field proof](WAVE10_EXPANSION.md). The second forms a full complex Fourier series for the velocity flux and checks the polynomial residual after translation. The tests compare the simulated charge against the original velocity-gradient implementation. These examples use explicit sine and cosine states, independently of all randomized inputs.

## External one-command comparison

The [ControlGym protocol](WAVE10_CG_VETO_PROTOCOL.md) and [input audit](WAVE10_CG_VETO_INPUT_AUDIT.md) document the two historical KS field matches. Use `python scripts/export_wave10_cg_veto.py --inputs-only` with the public records to verify the ordered assignments. It checks the earlier 2,112-job ledger, both historical links, reset lists, fitting and sensor identities. The statistical stage requires all 576 assignments.

~~~bash
python scripts/export_wave10_cg_veto.py --check
python scripts/summarize_wave10_cg_veto.py
python scripts/plot_wave10_native.py
python scripts/build_wave10_native_packet.py
~~~

One branch reconstruction in NumPy checks the private trajectories before exporting. An additional [anonymous reader](../paper/wave10/review/NATIVE.md) checks the paired cost identities, individual starts, reversal counts and field digests using the compact public endpoints. These stages have different input requirements. The reader cannot reintegrate the private histories.

The complete simulation command now includes `--with-native` on the underlying planner. ControlGym 1.0.0 must be installed in the selected Python environment. It recreates the parent export from the new run, preserving the same protocol and matching the new cohort to its own fits. Regenerated parameter digests may differ from those published. Input generation must reproduce both documented native collisions. The publication checks bind the original certificates. They do not accept a newly trained result as a substitute for those records.

## Replaying the selected full-field example

The [technical protocol](WAVE10_FIELD_CASE_PROTOCOL.md) fixes the block and the origin selected after looking at the parent study. The CPU code uses NumPy and SciPy. The multi-start flux version uses PyTorch. No fitted neural model is required. This check uses the original 16 initial fields, external drive schedules and fixed analytic readout. It adds no independent starts to the 41,928 study jobs.

To recompute all charges, selectors and intersections from the ten saved runs, use the public archive and a full checkout. The packet builder checks the assignment and trial hashes, then verifies all 65,000 choices with an independent reader. Its parent packet binds the inputs to the selected trajectories.

~~~bash
python scripts/export_wave10_field_case.py --check
python scripts/summarize_wave10_field_case.py
python scripts/build_wave10_charge_packet.py
python scripts/build_wave10_field_packet.py
~~~

For a fresh physical integration on a single CPU, extract `field-audit.zip` inside `supplement.zip`. See [the offline instructions](../paper/wave10/review/FIELD.md). The default grid uses 40 steps per period and runs the chosen origin for all 500 periods. Only a small example of the original synthetic input bank is included. The two full-length CPU calculations can differ numerically across platforms.

The following Linux commands run the 10 assigned technical jobs on your own resources. Run them from the repository root with a new scratch directory. Set `CARDS` to the visible IDs allocated to this job. Multiple settings run serially on the same card when fewer than eight are assigned. Repeat the two execution commands with the same directory to resume completed or failed assignments. The CPU jobs require no accelerator. The compact public replay carries its own copies of the inputs and traces, with private logs and machine identifiers omitted.

~~~bash
set -eu
DIR=$(mktemp -d)
REV=acdacbaa5b54e8544bae524221197bc015056d95
mkdir "$DIR/src"
git archive "$REV" pde_wm scripts docs/WAVE10_FIELD_CASE_PROTOCOL.md paper/wave10/review/field_trial.py | tar -x -C "$DIR/src"
export WAVE10_COMMIT="$REV" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CARDS="0 1 2 3 4 5 6 7"
python "$DIR/src/scripts/run_wave10_field_case.py" --root "$DIR/run" --prepare --smoke --cards $CARDS
python "$DIR/src/scripts/run_wave10_field_case.py" --root "$DIR/run" --cards $CARDS
python scripts/export_wave10_field_case.py --root "$DIR/run" --out "$DIR/export"
python scripts/summarize_wave10_field_case.py --out "$DIR/export"
~~~

The full technical runner checks the Linux numerical fingerprints before dispatching jobs. The standalone case uses the stored inputs. A newly integrated result must keep its own directory and receipts. Never replace the published figures with an implementation that happened to produce a desired sign.
