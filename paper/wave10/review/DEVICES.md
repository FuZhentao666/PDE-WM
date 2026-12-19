# Paired sensitivity to the execution platform

Run this reader with the primary and withdrawal archives from the same supplement. From the main folder, after extracting this packet into a directory called devices, use

~~~bash
python -I devices/devices.py --primary primary-audit.zip --paths paths-audit.zip --out comparison
~~~

The default audit driver does this automatically. The reader needs only Python and NumPy. It compares already collected endpoints and does not train a policy or integrate the equations.

## What is shared

The original accelerator runs and the CPU runs have the same 32 data and training blocks per task. Each has 256 starts. Both use the original dynamics, time step, numeric precision, weights, disturbances, sensor noise and batch structure. Each controller receives the measurements produced by its own actions and solver on its own platform. This retrospective check was motivated by fixed-command replay differences.

The arrays in cpu.npz use the task and method order in inventory.json.

* The charges for the host have dimensions 32 by 5 by 256 by 4. The last axis is total cost followed by the first physical, numerical and latent alarm times. Missing costs use NaN and absent alarms use −1. Times begin at 1. The original charges and times are loaded directly from the primary packet.
* The saving arrays give the mean local benefit over 500 decisions of the contrast reader. The axes are platform (accelerator, host), block and start. For all original starts the reader compares the sum with the independently stored intervals in the withdrawal packet. The numerical values must agree within tolerance and the indicators of a positive sum must match exactly.
* The actions arrays have axes platform, block, method and 32 bytes. Each entry is the digest of the entire corresponding batch of actions. This tests equality of action records, not the origin of those actions. Individual commands and fitted weights are not in this packet.

## Decisions and scope

For the four ordered comparisons in each task a block passes when the mean paired advantage is strictly positive and the required histories have no alarms or invalid gains. The additional event requires a strict majority of starts with positive local benefit and negative total gain in a valid block. A vote has no tolerance. The cutoff of 26 of 32 is the original family threshold. This paired calculation contributes no additional independent tests.

The code reconstructs all reference columns in blocks.csv, arm_blocks.csv, paired.csv and alarms.csv, including changes of sign, gained and lost votes, changed first warning times and the 20,000 common block resamples. Integer and label comparisons are exact. Real-valued reference summaries use absolute tolerance 1e-10 and relative tolerance 2e-8. An undefined unconditional mean remains blank. The original vote vectors are also written to original.csv for comparison against the independent event reader.
