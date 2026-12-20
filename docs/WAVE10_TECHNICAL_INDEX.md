# What the recorded process times cover

The [study inventory](../scripts/index_wave10_release.py) describes the assigned experiments, development runs and physical follow-ups. It retains 40,112 original jobs, 192 privileged comparisons, 192 comparisons of acceptance margins, 24 rotating-flow panels, 192 separate versus cumulative charge comparisons, 640 new Jets preparation and evaluation jobs and 576 external same-state comparisons. These add to 41,928. Some jobs use the same fitted policies or starts. A job is a dispatch unit. Counts of independent data draws and inferential units come from the protocol of each study.

The [technical index](../scripts/index_wave10_technical.py) separately accumulates the following thirteen sets of checks. Each group has its own expected membership. Do not pool these technical runs into the study denominators. For example, a development repair fits one model and evaluates one panel in one job. A ControlGym repair schedules fits and evaluations separately.

| Purpose | Device | Number | What is repeated |
| --- | --- | ---: | --- |
| Inspect retained files | CPU | 327 | Original input, action, parameter and cost digests |
| Pilot replay | CPU | 6 | Ordered commands on a different platform |
| Locate pilot differences | CPU | 6 | Repeat the preceding traces to save time-resolved masks |
| Actuation check | Accelerator | 327 | Original input and action histories |
| Recompute independent blocks | CPU | 192 | Close the loop on the host with the original fits |
| Replay crossed commands | CPU | 135 | Hold accelerator commands fixed |
| Regenerate crossed commands | CPU | 135 | Close the loop with the same fit |
| ControlGym training sensitivity | CPU | 216 | 96 fits and 120 evaluations |
| Turb development sensitivity | Accelerator | 16 | Two separate changes to eight fits and their evaluations |
| Cost crossing | Accelerator | 192 | One-period equation changes on the veto panels |
| Separation | Accelerator | 192 | Controlled, free and untreated histories on the margin panels |
| [Jets regrouping](WAVE10_PANEL_WIDTH.md) | Accelerator | 320 | Same fits and starts, with one repeated parent call and two groups of four arms |
| [Assigned software rehearsal](WAVE10_REFIT_REHEARSAL.md) | CPU | 1 | Reconstruct, refit and score the first published Jets block in isolation |
| [True-field four-charge sensitivity](WAVE10_FIELD_CASE_PROTOCOL.md) | Accelerator | 8 | One selected block of 16 starts at different grids or steps, vorticity flux form |
| True-field CPU integration | CPU | 2 | The selected start in velocity-gradient form at two resolutions |

There are 2,075 technical assignments, comprising 1,020 CPU and 1,055 accelerator tasks. A pilot reused in a longer sweep of the *same* roster contributes once. A distinct repeated computation contributes again to elapsed process time. The multiple copies of the inspection files on the worker match byte for byte. They count once.

## How to read the clock

Each duration uses the timer recorded by its worker on the successful execution. For inspection this wraps the file and input checks. For masks it includes packing the arrays. For the two training corrections it covers the complete execution inside the worker. For the anonymous block reconstruction it starts with input verification and ends when saving the endpoint receipt. It omits dispatch latency, queueing, most Python startup time, previous unsuccessful processes, initial development outside the retained schedules, postprocessing, packet generation, tests and document preparation. A resumed process might have reused intermediate work. These times are an account of recorded workloads, with different timing boundaries between studies. Summing processes that overlap on the same card can overstate the time the card was in use. This measure cannot support a cost, energy or speed comparison.

[Inspection and mask receipts](../results/wave10_archive/checks/inspections.json) were extracted retrospectively. They include the six initial input mismatches at 61c1024. That code expected 500 noise frames on disk. Revision 72cebc6 checks all 501 and passes only the 500 available on entry to the controller. It inspected every file and ran the CPU pilots. These revisions and the mask program revisions were reconstructed from launch times and the working copy history on the worker. The two mask revisions have the same diagnostic routine. The mask timers are printed to two decimals in seconds. Their SHA-256 fields bind the packed mask files. The compact ledger records earlier failures where present in its inputs. An absent failure count is not evidence that a process never stopped. Retries of a numerical batch inside a worker are counted by the specialist checks.

## Regenerating and validating

Before all groups close, use `python scripts/index_wave10_technical.py --partial`. This prints the groups available, without creating any result file. After the main index and all technical archives are available, the release producer runs the following commands in order.

~~~bash
python scripts/index_wave10_release.py --attach
python scripts/index_wave10_technical.py --attach
python scripts/index_wave10_technical.py
~~~

The last command recomputes the linked entries and compares them with the technical section of the main manifest and the summary and CSV in its checks directory. The job identifier includes its group, so the same parent is allowed to appear under different interventions. Input validation, rejection of unknown or duplicate rows, and reconstruction of cost contrasts remain the responsibility of the corresponding study readers. See [the reproduction guide](WAVE10_REPRODUCTION.md) for the complete verification commands.
