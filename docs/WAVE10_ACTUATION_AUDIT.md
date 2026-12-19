# From sparse measurements to the actions that were actually scored

## Scope fixed before replay

This is a retrospective implementation audit. The scientific results are already known. No policy will be trained or selected here. The target is every primary C, S, D and FIR history arm of the nominal 500-decision panels used for the twelve registered internal comparisons. There are 216 fits of each neural reader and 111 fitted linear readers. They run on 256 starts per fit. This gives 759 × 256 × 500 = 97,152,000 vector decisions, each with eight coordinates. Retain all assigned positions including invalid suffixes. The 327 panel records include a zero arm and sometimes additional methods. Preserve the entire original batch for numerical replay. Only the four primary rules receive an independent reconstruction of the controller.

A natural challenge is whether training-time access to the whole field could also have provided additional information at decision time. It suffices to exhibit a way to produce the same recorded commands along the visited paths using only the stated measurements, preceding actions and fitted weights. Success on a finite set of paths cannot establish the absence of all leakage, verify how the weights were chosen, or exclude another implementation that behaves differently elsewhere.

## Checks in order

1. Tie every panel to the public split, input, coordinate, controller, action and untreated energy digests. Check the five reporting horizons against recorded path costs. Never replace a missing or mismatched artifact with a rerun. Use the exact stored panel controls as inputs to the simulator, regardless of what either reconstruction recommends.
2. Initialize the plant with the assigned fields. Reproduce each held step in the original floating point format, solver, batch and hardware family. Compare state charge, effort, cumulative charge and the physical alarm indicator on every step. Store sparse samples of the incoming fields, adding only the assigned sensor noise. The nominal array has all sensors active.
3. Rebuild the controller from raw parameter tensors. The reconstruction receives the sampled readings, previous executed controls, parameters and a fixed scale. At time zero the previous command and memory are zero and no increment is available. It receives neither the field nor the current command nor any future inputs. In the native calculation use the PyTorch GRU primitive with the stored tensors. Also implement the three GRU gates and eight FIR taps explicitly in binary64. The two computations use the same rounded sensor readings and logged past commands. They propagate their own hidden states. They do not steer new trajectories.
4. Report exact stored-value matches with equal signed infinities and paired NaNs counted separately from jointly finite agreement. Retain nonfinite-class discrepancies, maximum absolute errors over finite pairs and counts of decisions exceeding 1e-6, 1e-5, 1e-4 and 1e-3 in at least one finite coordinate. These thresholds describe the difference distribution. No tolerance substitutes for equality. Technical retries, any failed checks and any unverified coverage will be disclosed.

## Limits

The plant kernel and native GRU primitive share code with the study. The independent element is the assembly from sparse data and the second, explicit implementation of the policy equations. Equal state charges do not imply equal fields. A difference in a reconstructed command need not imply a material difference in closed-loop gain, and this check does not measure the latter. The input replay, the original endpoint audit and this reconstruction each test different links in the chain. Reusing the same paths gives no new statistical samples.

The roster derived from the ordered public records has canonical SHA-256 `6243da95e61f64eb21b268632f91b681a8470519a26f48c9abbbd5b03afa9955`. The full batches contain 1,244 arms including 327 zero arms and 158 additional controls. The latter remain in the plant replay only. The total is 159,232,000 charges for each field of the plant check. The [driver](../scripts/replay_wave10_actuation.py) uses [independent controller equations](../pde_wm/wave10_policy_audit.py). Its [tests](../tests/test_wave10_actuation.py) change commands at a cutoff and sensor values after that cutoff, check both reconstructions against the actual observer on synthetic data, and exercise nonfinite suffixes and time alignment.

### Technical history

The first file inspection on six panels (dataset 310017, labels 42 and 211 on each task) stopped before replay. It required 500 noise frames but the stored bank includes the terminal sensor frame, giving 501. All input digests agreed. The corrected reader verifies the entire array and passes only times 0 through 499 to the decision check. The study code already indexed those same 500 frames. This was an error in the new audit, with no change to the experiment, assigned jobs or expected digests.

### Host arithmetic check

After verifying the raw files for all 327 panels, we additionally ran the first six entries of the ordered list on the host CPU with accelerators hidden. They use the same first dataset and the same two fit labels that exposed the noise-frame error. Host integration with the logged controls can produce different sensor readings, as seen on KS. The native accelerator check and the explicit binary64 gate comparison remain unchanged. To separate pure arithmetic differences from changed measurements we added a third calculation before starting the accelerator reconstruction. Apply the host's single-precision GRU or FIR to a copy of the **accelerator** readings and the exact same delayed action tensor. Compare all three recommendations to the logged action. The CPU-only integration check is a separate engineering probe on the six panels. It does not contribute any additional primary decisions. All checks reuse the same underlying training and controller experiments.

## Running the check

The public tree reconstructs the assignment from 327 compressed panel records. The file inspection and numerical replay require the original untracked weights, action traces and input files. Use a new workspace. The next lines illustrate a single worker. On several cards, expose only the allocated card to each replay worker and add distinct zero-based `--shard i --shards N`. A restart skips completed receipts for the same assignment on the same platform. Keep host and accelerator output directories separate.

~~~bash
python scripts/replay_wave10_actuation.py prepare --work /scratch/policy
python scripts/replay_wave10_actuation.py inspect --work /scratch/policy --private /path/to/study
python scripts/replay_wave10_actuation.py replay --work /scratch/policy --private /path/to/study --device cuda
python scripts/replay_wave10_actuation.py prepare --work /scratch/cpu
python scripts/replay_wave10_actuation.py inspect --work /scratch/cpu --private /path/to/study
python scripts/replay_wave10_actuation.py replay --work /scratch/cpu --private /path/to/study --device cpu --tasks 0 1 2 3 4 5
python scripts/summarize_wave10_actuation.py --host /scratch/cpu --accelerator /scratch/policy --out /scratch/comparison
~~~

Our two runs reused one copy of the verified inspection records. The [summary program](../scripts/summarize_wave10_actuation.py) checks the assignment, every decision denominator, nonfinite counts, threshold ordering, model identity and raw action digests. It retains counts of all differences, even when the affected command is one coordinate on one path. The standalone [CPU example](../paper/wave10/review/SIMULATION.md) embeds the policy equations and the plant replay for exercise on a fresh draw.

### Follow-up on platform differences

The CPU pilot on the Turb panel containing FIR and two filter comparisons flagged 2,211 different alarm positions out of 512,000. Knowing that total is insufficient to tell a late failure on one path from discrepancies distributed over many histories. We therefore repeat the same six host runs with additional masks. This is a retrospective check prompted by the differences, including in KS. The comparison of primary actions on the original accelerator still uses the unchanged implementation.

The [additional pass](../scripts/diagnose_wave10_platform.py) requires the same original records and repeats the host replay with its original batch. Before saving additional masks it must reproduce the host observations and inferred actions by digest and match the earlier counts of deviations, signed infinities and NaNs. We record the first discrepant alarm, new or disappearing alarms, nonfinite cumulative costs, any charge difference and finite field discrepancies above 0.000001, 0.001 and 0.01 times the larger of one and the magnitude of the original field cost. For a recalculated command the last unit is instead absolute action magnitude. Use all arms of the original batch for the physical fields, but only C, S, D and FIR for command reconstruction. The extra comparisons cannot be counted as new runs of the feedback policies, since every recorded action remains fixed.

~~~bash
python scripts/diagnose_wave10_platform.py --host /scratch/cpu --private /path/to/study --out /scratch/masks --index 0
~~~

Repeat for indices 1 through 5. The masks contain 500 decisions per path, with booleans packed from the least significant bit of each byte. The last four bits are padding.

Place the six binary records in the actuation archive under the masks directory when the parent receipts have been collected. Use `python scripts/summarize_wave10_platform.py` to verify these bindings and locate discrepancies. The panel table counts elapsed positions and counts distinct starts in separate columns. The pooled start table shares the same 256 starts across both pilots of a given environment and removes the repeated untreated arm. Rows in the differences table remain labeled by panel, arm and zero-based start. All first occurrence times are one-based. An alarm disagreement at one period need not imply that the two runs differ in whether an alarm ever occurs. “Only host” and “only original” compare the entire path on each arm. A union of those events can still overlap across different arms.
