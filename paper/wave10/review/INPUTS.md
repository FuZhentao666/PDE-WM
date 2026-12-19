# Recreate the synthetic inputs of the primary experiment

Extract the archive into an empty directory. It contains only Python source, this file and numerical digests. No trained model, stored trajectory or network is required. Use Python with PyTorch and NumPy. Begin with one KS dataset on CPU.

~~~bash
python -I regenerate.py --out ks-check
~~~

To change the assignment, add `--plant jets --dataset 511013`. To regenerate the entire set in a new directory, use

~~~bash
python -I regenerate.py --all --workers 4 --out all-assignments
~~~

The full check can take hours, especially on the higher Reynolds number flow. Each worker has one numerical thread and keeps its simulated fields in memory. Choose the worker count to fit the available RAM and CPU allocation. Output is limited to digests and verification status.

## What the comparison checks

The fixed schedule includes five crossed datasets and 32 separate training assignments per task across three tasks. It covers the initial training, validation and test episodes. The two flows have one additional test split with drift. Regenerating the short episodes includes the perturbation draw that advances the original random stream. For each split, compare the digest of the complete content, the ordered start hashes and the hash of the concatenated initial fields.

On the 500-period panel, regenerate the noise, masks, held forcing and initial fields for 256 starts. For each of eight training extensions regenerate indices into the training starts, the load schedule, feedback coefficient and exploratory actions before any simulator feedback. The code checks for identical starts within a task. Cross-task random labels are shared by design. The procedure does not run any control policy or recreate the learned parameters.

The summary is written after the selected runs finish. A mismatch reports the affected fields and causes a nonzero exit. The `complete` field concerns coverage. The `matched` field concerns equality. Use a fresh output directory for another check.

## Limits

The comparison is bitwise. FFT, random number and vector math implementations can vary with operating system, CPU architecture and PyTorch build. A mismatch needs investigation and is not by itself evidence of a data leak. Conversely, matching digests establish consistency with the supplied reference. They do not authenticate it, demonstrate that no other data were considered or prove independence of pseudorandom streams. Reconstruction covers the primary experiment. Additional interventions use separate protocols and are not part of this archive.

## Measuring platform differences

The reference execution uses Python 3.11.9, PyTorch 2.7.1 and NumPy 1.26.4 on Linux. On a Windows CPU build of PyTorch 2.7.1 the first KS assignment reproduced all initial fields, but the normal variates and simulated training fields differed in some low bits. This strict reader deliberately reports a mismatch on such builds.

To investigate one KS dataset with two installations, run `python -I precision.py --save sample.npz` on the reference installation and `python -I precision.py --compare sample.npz --out precision.json` on the other. The temporary NPZ contains synthetic training values and noise. It is separate from the anonymous archive. The JSON contains discrepancy statistics only. This diagnostic checks equal random states, uniform draws, normally distributed draws and selected fields. No tolerance is substituted into the primary bitwise comparison.
