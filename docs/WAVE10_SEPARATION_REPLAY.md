# Checking the paired distances and their timing

The [protocol](WAVE10_SEPARATION_PROTOCOL.md) specifies the questions and the [analytical example](WAVE10_EXPANSION.md) shows why a direct check is necessary. For each period use the following states.

| Field in the archive | Definition |
| --- | --- |
| zero | Energy from no control at any preceding step |
| free | Energy after applying zero from the incoming feedback state |
| paid_field | Energy after the actual command, before adding its price |
| pulse | Half the squared distance between the last two successors |
| before | Half the squared distance from the free alternative to the untreated field at the end of the current period |
| after | Half the squared distance from the paid successor to the untreated field at the same time |
| alignment | Mean inner product between the untreated field and the free alternative minus the untreated field |
| transport, viscous | Runge–Kutta quadratures along both free advances |
| effort | Charge in the original candidate computation |

The previous period's value of “after” is the incoming distance for this period. Use zero at the first decision. An alarm time is one-based, −1 denotes no event by 500 and −2 an unavailable comparison. First growth checks the strict sign. First guard also requires the increase to exceed the entire magnitude of the stage defect and the protocol's scale-dependent floor. A new cost excess can precede a growth event, coincide with it, follow it or occur without it. The first three comparisons require both events. A loss at decision 500 can follow a previous temporary gain or loss.

## Replaying the private histories

Use accelerator source 18a96e5, the two complete published parent folders, the original simulation inputs and the private margin traces. The code binds the exact study digests. Use one visible accelerator for each process. The first six checks exercise a block in every solver and task. For the other processes vary the first shard argument through seven. Each original task is assigned to only one worker. The receipt for a completed task is checked before skipping.

~~~bash
python scripts/replay_wave10_separation.py --tasks 0 1 64 65 128 129
python scripts/replay_wave10_separation.py --shard 0 8
~~~

The [solver](../pde_wm/wave10_separation.py) reconstructs the five held commands with the original matrix shape. It uses the logged index to evaluate the zero and chosen successors while always carrying forward only the latter. Every period it checks 25 recorded energies per start. If any differ, the first failed attempt remains on disk. The recovery reuses the full batch shape. The parent controls, energy series and failures never change. The additional measurements cover 12,288,000 controlled periods and 38,400,000 checks. They are not additional feedback replications.

After all assignments run the [exporter](../scripts/export_wave10_separation.py) on the host using a current checkout. For the public check use the exported arrays, the original margin and veto folders and a current checkout. The default locations are results/wave10_archive and its subdirectories.

~~~bash
python scripts/export_wave10_separation.py --out outputs/wave10_separation/publicFinal
python scripts/summarize_wave10_separation.py
python -m pytest -q tests/test_wave10_separation.py tests/test_wave10_separation_ledger.py
~~~

The public ledger has 192 by 8 by 16 entries per statistic. It includes the full 500-period energy, distance and work sequences for the first start in the first block of every task and scheme, covering all eight controlled arms. The program rechecks the telescoping identities, alarm records and published parent charges. The timing table retains censored counts. The counts table gives conditional medians only among the entries with a first time or a defined factor. The paired table includes pointwise descriptive intervals. Rate denominators always include all assigned starts. An aggregate bound relies on retrospective distances, displacements and prices. The “useful” column counts bounds of at most two on full-margin branches, including the direct case where each free alternative coincides with the untreated field.

## Independent arithmetic check

After both intervention releases and the paired-distance release, run the following two commands. The second procedure is also part of the full offline review bundle.

~~~bash
python scripts/build_wave10_intervention_packet.py
python scripts/build_wave10_distance_packet.py
~~~

The [NumPy reader](../paper/wave10/review/distances.py) receives no solver code or weights. It joins the two releases in protocol order, checks 24,576 assigned paths including alarms against the independent copy of the intervention results, and reconstructs all paired estimates and their descriptive intervals. The 48 first histories also permit recomputing the event ordering and the time weights by summing prefixes. For every available path the reader checks the Cauchy bound for aggregate alignment and the triangle inequality on concatenated fields. These checks cannot recover unrecorded states. See the [packet instructions](../paper/wave10/review/DISTANCES.md) for conventions.
