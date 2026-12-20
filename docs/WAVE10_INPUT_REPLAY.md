# From assigned seeds to the primary input arrays

This is a retrospective implementation check for the twelve primary comparisons. It uses inputs and provenance records only. No fit is repeated, no candidate is selected and no evaluation outcome is rescored.

## What each count represents

| Task | Datasets | Split payloads | Starts across splits | Initial fields for the main H500 panel | Teacher input batches | Controller panels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KS | 37 | 148 | 34,928 | 9,472 | 296 | 109 |
| Jets | 37 | 185 | 39,072 | 9,472 | 296 | 109 |
| Turb | 37 | 185 | 45,584 | 9,472 | 296 | 109 |
| Total | 111 | 518 | 119,584 | 28,416 | 888 | 327 |

The first five datasets per task supply one crossed estimate. Their eight fit labels each share 256 evaluation starts. The remaining 32 each supply one new training and test block. Each dataset has one fixed FIR fit. Thus there are $5(8+1)+32(1+1)=109$ primary panel executions per task, although there are only 37 different sets of inputs. Counts include shared untreated baselines. A panel can contain several methods.

For every dataset, the [builder](../scripts/build_wave10_input_packet.py) verifies the following links before constructing the numerical reference.

1. Ordered starts have no exact duplicates within the same PDE across the covered splits and datasets. Random labels can be shared across different PDEs.
2. Preparation references the training split. Every simulated teaching batch references the same prepared basis, the training split and its assigned seed. The observer metadata used during evaluation reference the ordered digest of all eight teaching batches.
3. The nominal 500-decision panel uses the exact initial fields from the in-distribution test split. The component hashes for initial fields, forcing, masks and noise yield the input identifier used by every assigned fit. All primary fits within the same dataset have the same untreated trajectory digest.
4. The [ordered reference table](../results/wave10_archive/evidence/input_digests.csv) records one row per task and dataset. The final digest includes the complete set of split fingerprints and eight separate teaching input fingerprints.

These are necessary checks. The same code implements important parts of both the producer and the replay. A shared bug can pass both. In particular, a checksum cannot establish that no external evaluation influenced a design choice. The chronology is investigator-controlled. The replay does not include preliminary development splits, earlier historical checkpoints or later follow-ups. The original [input certificate chain](../results/wave10_archive/planning/cfs_checks.csv) and the [holdout procedure](../pde_wm/wave10/holdout.py) address different parts of the provenance question.

## What is regenerated

The anonymous driver constructs the PDE, generates the full short-episode training split, consumes the auxiliary perturbation draws, generates validation and held-out episodes, and compares both complete split fingerprints and ordered starting fields. The two flows have an extra drift split. It then rebuilds the main 500-step drive and observation noise, and the teacher selection, excitation and forcing for each continuation batch. It does not require the authors' saved data or weights. It does not simulate the feedback teacher's entire future or regenerate the trained parameters.

## Full reconstruction on the reference system

All [111 reconstructions](../results/wave10_archive/evidence/input_replay.json) matched every ordered digest on Linux using 16 CPU workers. The driver separately checked for repeated initial fields during regeneration. The receipt comparison includes all 518 short split payloads, 111 evaluation input bundles and 888 teacher input streams. Exact agreement verifies that the stated generator can reproduce the listed inputs in this environment. It makes no prediction about the trajectories of a retrained controller.

## A recorded platform mismatch

The default single-assignment reconstruction of KS, dataset 310017, matches the source Linux host with its CPU vector dispatch set to either AVX512 or [AVX2](../results/wave10_archive/evidence/input_avx2.json). The [Windows attempt](../results/wave10_archive/evidence/input_windows.json) returns a nonzero exit. All 944 initial states across four splits agree. The split content, evaluation noise and eight teacher input fingerprints do not all agree. We do not replace those digests with local values or impose a numerical tolerance on this test.

The [paired diagnostic](../results/wave10_archive/evidence/input_precision.json) uses Python 3.11.9 and PyTorch 2.7.1 on Linux, and Python 3.12.7 and PyTorch 2.7.1+cpu on Windows. Both use NumPy 1.26.4 and one numerical thread. It checks 34 arrays using the identical regeneration code. The table combines the eight teacher shards by field.

| Input | Entries | Unequal | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| Uniform draws with the evaluation seed | 1,026,048 | 0 | 0 |
| Normal draws with the same seed and shape | 1,026,048 | 10,082 | 2.3842e−7 |
| Evaluation noise | 1,026,048 | 9,122 | 7.4506e−9 |
| Training start indices for the teacher | 2,048 | 0 | 0 |
| Feedback coefficients | 2,048 | 0 | 0 |
| Teacher excitation | 3,145,728 | 24,300 | 1.1921e−7 |
| Initial training fields | 51,200 | 0 | 0 |
| Short training commands | 64,000 | 318 | 1.1921e−7 |
| Short training fields | 1,075,200 | 263,915 | 1.1385e−5 |

The post-draw integer states match exactly after the uniform draw, normal draw and short training generation. The differences occur even on drawing normal variates without stepping the PDE. These observations support a floating-point implementation difference. They do not identify the particular library function responsible or imply that the error remains small following training and 500 closed-loop decisions. The offline aggregation archive compares calculations from fixed outcomes. Reconstructing solver inputs is a stricter and separate question.

## Reproduction

~~~bash
python scripts/build_wave10_input_packet.py --packet output/review/inputs.zip
python -m zipfile -e output/review/inputs.zip regeneration
python -I regeneration/regenerate.py --out replay-ks
python -I regeneration/regenerate.py --all --workers 16 --out replay-all
python scripts/build_wave10_input_packet.py --verify replay-all/summary.json
~~~

The replay destination must be new. Use fewer workers when appropriate. See the [driver instructions](../paper/wave10/review/INPUTS.md) for a cross-platform difference check. The temporary arrays used for that comparison stay outside the public record.

## Additional Jets refits

These runs check the input generation underlying [one prospective risk target](WAVE10_JETS_PRECISION.md). A [separate driver](../scripts/replay_wave10_refit_inputs.py) extracts the synthetic generator and runs it on CPU in a fresh working directory. It receives neither the datasets and fits from the study nor a set of reference digests. The outputs contain checksums and timing only. The check covers the 320 assignments, five splits and eight teacher input batches per assignment. It does not run a training loop. An input check is a separate data reconstruction outside the [technical trajectory index](WAVE10_TECHNICAL_INDEX.md).

After export the [comparison](../scripts/check_wave10_refit_inputs.py) binds all of the digests to the two original jobs for each block. A numerical training abort remains a failure under the statistical protocol. If any assigned teacher inputs are missing, this check cannot certify full input reproduction.

~~~bash
python scripts/replay_wave10_refit_inputs.py --out /scratch/jet-inputs --workers 14
python scripts/check_wave10_refit_inputs.py --receipt /scratch/jet-inputs/generated.json
~~~

The comparison without `--receipt` checks the published reconstruction receipt. For use outside the repository, `--with-refits` on the input packet builder includes these additional references. The archive instructions cover one plant, all primary experiments or the separate Jets series.

### Where the Jets input differences enter

The [paired diagnostic](../results/wave10_archive/evidence/refit_precision.json) reruns the first two of the 320 additional assignments. Each split's start order agrees with its separate generation on the same system. Three additional draws per assignment of 256 fields each construct decorrelated goals. They advance the generator but are excluded from the 1,056 actual starts. Both CPU installations use one numerical thread. The systems have the same PyTorch and NumPy versions as in the KS check.

| Quantity across two blocks | Entries | Unequal on Windows vs Linux | Largest absolute difference |
| --- | ---: | ---: | ---: |
| Generator bytes before draws | 333,696 | 0 | 0 |
| Gaussian inputs to smoothing | 8,650,752 | 84,791 | 4.77e−7 |
| Filter coefficients | 4,224 | 0 | 0 |
| Starting vorticity | 8,650,752 | 5,922,329 | 1.91e−6 |
| Starting vorticity with the Linux Gaussian arrays supplied to Windows | 8,650,752 | 0 | 0 |
| External drive entries | 768,000 | 0 | 0 |
| Sensor noise | 9,234,432 | 81,416 | 7.46e−9 |

Restoring just the Gaussian arrays in the local calculation eliminated every numerical difference at the initial fields. Replacing the filter as well gave the same result. The relative norm of the original initial-field differences was below 1.34e−7 in each assignment. On the same Linux host forcing PyTorch to select AVX2 in place of AVX512 left all nine checks and both complete input digests unchanged. This rules out that one change as sufficient here. We have no experiment separating every library, compiler or hardware difference. Small initial discrepancies need not remain small in feedback.
