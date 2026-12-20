# Replaying the Wave 10 simulations

For the complete plan, run `python scripts/replay_wave10_supplements.py --with-core --with-veto --with-shear --with-margin --with-charge --with-precision --with-native`. Add `--execute` and the separate run directory, worker count and allocated cards for execution, or use [the one-command wrapper](WAVE10_REPRODUCTION.md). The original 32,642 + 7,470 assignment sets below remain unchanged. The 192 [privileged branch diagnostics](WAVE10_VETO_PROTOCOL.md) reuse the original fit identities and verify new starts. The 24 [rotation diagnostics](WAVE10_SHEAR_PROTOCOL.md) use constructed fields and paired noise paths. The 192 [measured margin diagnostics](WAVE10_MARGIN_PROTOCOL.md) reuse positions 0 through 15 of every 64-start veto block. The flag `--with-margin` also includes its veto parents. The 192 [charge comparisons](WAVE10_CHARGE_PROTOCOL.md) require fresh starts and the original fits. The six first-block pilots run before the remainder and the driver skips verified work on resume. These four follow-ups bring the count to 40,712 assignments and reuse the original fits where relevant.

The [new Jets precision study](WAVE10_JETS_PRECISION.md) adds 320 preparations and 320 joint refit and evaluation jobs. The additional [external pulse audit](WAVE10_CG_VETO_INPUT_AUDIT.md) uses 576 assignments, bringing the full plan to **41,928**. For the Jets stage the runner reads only the input certificates of the earlier return, veto and charge studies from the public archive. It checks the starts of all 320 preparations against those certificates before fitting. Two preassigned pilot blocks count once in each stage. Keep the 320 new refits separate from the 32 original blocks. The [technical checks](WAVE10_TECHNICAL_INDEX.md) have a different ledger and do not add independent observations.

[The replay command](../scripts/replay_wave10_simulations.py) rebuilds data, checkpoints and trajectories on one host. It takes the original configurations from the published manifest and record shards. It uses no archived weights, scores or trajectory values to select jobs. Computing statistics from the public records alone does not require this run.

## Plan and launch

Use a full Git clone and Python 3.11 or newer. The default plan checks the selected configuration lists, the uncompressed shard hashes, the Git ancestry and the source contents. It launches no workers and creates no replay directory. The source checks require the original commit objects even on machines with no PyTorch installation.

```bash
python scripts/replay_wave10_simulations.py --results results
python scripts/replay_wave10_simulations.py --batch external-confirm
```

For execution use a dedicated environment with NumPy, SciPy and PyTorch. The accelerator jobs use the original ROCm device selection on BW1000. Install a compatible ROCm build of PyTorch first. Both external series use [ControlGym 1.0.0](WAVE10_EXTERNAL.md), including its Gymnasium dependencies. Use a writable filesystem with space for all datasets, checkpoints and per-attempt traces, support for hard links, and stable modification times.

```bash
python -m pip install "controlgym==1.0.0"
python -m pip check
python scripts/replay_wave10_simulations.py --execute --run-root /scratch/w10-first \
  --cards 0 1 2 3 --slots 8
```

Replace the directory and indices with a new path outside the checkout and the dedicated local cards. The path must not yet exist. The slot count limits concurrent workers. Each accelerator worker receives one card, so only four can run at once in the example. CPU workers use one numerical thread each. The runner executes the following batches in dependency order. Counts are jobs, including shared inputs and prerequisites.

| Batch | Jobs | Contents |
|---|---:|---|
| `generation` | 7 | Historical development datasets only |
| `legacy` | 76 | The seven datasets, 21 legacy fits and 48 original E4 runs at `27ae684` |
| `development` | 5,753 | The preceding 76 jobs and 5,677 internal development jobs |
| `external` | 462 | ControlGym development, including the pilot and candidate study |
| `external-confirm` | 720 | Four [ControlGym confirmation](WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md) phases at `1892ad5` |
| `internal` | 22,193 | Six development datasets and the 22,187 [crossed study](WAVE10_INTERNAL_PREREGISTRATION.md) jobs at `075900e` |
| `replica` | 3,541 | The same six datasets, 15 crossed generation jobs and 3,520 independent jobs at `075900e` |
| `all` | 32,642 | The union with common inputs generated once, including 24,737 CPU and 7,905 accelerator jobs |

Choose one batch with `--batch`. Only `generation` and `legacy` run entirely on the CPU. A standalone replication must regenerate the crossed inputs because the original split audit compares their initial fields to those of the replication. All reserved generators also check both development seeds, 42 and 202709, within each PDE. The ControlGym confirmation uses separate datasets and fits.

## Provenance and order

The manifest is an input file, so the runner checks it against independent pins in the script. A series fingerprint is SHA-256 over a sequence of JSON arrays sorted by experiment ID. Each array contains the recorded Git commit, recorded source SHA-256 or null, experiment ID and complete configuration, in that order. Each uses sorted keys, compact separators, ASCII escapes and one LF. This commits to every argument, including paths and training labels, independent of runtime or outcome. The three early command types also have explicit argument builders. The original command text must match exactly. A shell never interprets the text.

The runner extracts regular source files and registration documents from pinned Git ancestors. It checks each original orchestrator digest after normalizing CRLF to LF. Both the recorded commit and the commit used to replay appear in `replay.jsonl`. A source label alone would misidentify 438 development jobs. The early deployments updated source files while some Git labels still identified an earlier revision. The archive captures the orchestrator's source digest at dispatch. It cannot prove what every process loaded later during a live update.

| Recorded commit | Matching source | Job kind | Count |
|---|---|---|---:|
| `77d1f93` | `f622e14` | bank | 2 |
| `77d1f93` | `cf912a6` | bank | 2 |
| `77d1f93` | `37e34d6` | bank | 2 |
| `f622e14` | `992c900` | eval | 36 |
| `f622e14` | `cf912a6` | eval | 18 |
| `992c900` | `cf912a6` | decision | 16 |
| `992c900` | `37e34d6` | decision | 4 |
| `992c900` | `31e0ac6` | decision | 4 |
| `cf912a6` | `37e34d6` | external training | 39 |
| `dc8f3b5` | `5e93b21` | eval | 96 |
| `6055bfd` | `68f2835` | external evaluation | 63 |
| `838fd80` | `68f2835` | replay | 36 |
| `838fd80` | `37a72ee` | observer | 120 |

The recorded revision wins whenever its content matches. For example, 23 additional jobs keep `77d1f93`, whose simulation code is identical to `7776880`. Where several later commits share a digest, the earliest matching version is pinned. This chooses `5e93b21` over `d35fd44` and `68f2835` over `a2ffa78`. The 76 historical command lines predate the orchestrator digest and use their explicitly pinned base commit. Neither independent study uses a remapped revision.

Development jobs run through the matching orchestrator's dispatcher with the exact saved configurations. Preparation precedes fitting. Teacher trajectories precede new measurement layouts, which precede observer fitting. Panel trajectories precede switches and refined withdrawals. Every referenced trajectory must belong to an earlier completed group. For the independent studies, the runner regenerates and compares each entire frozen phase, then calls the original entry point. This preserves the registration, dataset and preflight checks.

## Restart and inspect

The private run directory contains `sources/<commit>`, `data/wave10`, `outputs/wave10`, the complete `replay.jsonl` and the append-only `groups.jsonl` progress log. Original CLI attempts live in `outputs/wave10/initial/attempts`. Other jobs keep each `attempt_*` directory, configuration and `status.json` under `outputs/wave10/jobs`.

After a failed run, inspect its log and resolve the infrastructure problem. Once the previous controller and its workers have stopped, repeat the original command with `--resume`. The plan must match the same private directory. Existing historical artifacts are checked by SHA-256. The orchestrators reuse completed jobs and retain earlier attempts. On POSIX the controller holds a run lock and reclaims an `active` reservation only after matching the local worker identity and verifying the process is gone. It preserves the interrupted attempt. If the identity or process state is uncertain, inspect the worker and reservation before retrying. Preserve evidence and investigate any changed source, certificate or failed scientific integrity check.

On a CFS deployment that changes timestamps after private memory mappings, the separate [CFS checker](../scripts/verify_wave10_cfs.py) can recertify timestamps after generation and preparation. It checks every payload hash and preserves the previous certificate. Use the extracted `075900e` source directory with `--source-dir`, the published source lock with `--pins` and the affected registered phase with `--phase` and `--check-only`. Run `python -B` from the private run directory, with `WAVE10_COMMIT` set to the full extracted commit name and `GIT_CEILING_DIRECTORIES` set to the run directory. Ordinary local filesystems need no such step.

## Export a new run

The simulator leaves raw results in the private directory. After a successful `all` run, the following commands create a separate public-style archive and recompute selected analyses from it. Run these from the project root with the same Python environment. Keep the two roots distinct. The original source lock remains the external point of comparison for the registered jobs.

```bash
repo="$(pwd)"
run=/scratch/w10-first
pins="$repo/results/wave10_archive/planning/source_lock.json"
cd "$run"
export WAVE10_OUTPUT=outputs/wave10 WAVE10_DATA=data/wave10
python "$repo/scripts/export_wave10.py" --final --out "$run/recomputed"
archive="$run/recomputed/wave10_archive"
python "$repo/scripts/summarize_wave10_internal.py" --results "$run/recomputed" --pins "$pins"
python "$repo/scripts/summarize_wave10_replication.py" --results "$run/recomputed" --pins "$pins"
python "$repo/scripts/summarize_wave10_external.py" --jobs outputs/wave10/jobs --out "$archive/external"
python "$repo/scripts/summarize_wave10_external.py" --jobs outputs/wave10/jobs --out "$archive/external" --candidate
python "$repo/scripts/summarize_wave10_external_confirm.py" --jobs outputs/wave10/jobs --out "$archive/external_confirmation"
python "$repo/scripts/summarize_wave10_decision.py" --input outputs/wave10/jobs --out "$archive/decision"
```

The archive from a new campaign records its own hosts, timing, source revisions, attempts and hashes. It will differ from the publication. Keep the original archive for verifying the historical replay plan. Numerical agreement across native libraries, hardware and PyTorch releases requires a separate comparison.

## Including every supplemental experiment

The [auxiliary runner](../scripts/replay_wave10_supplements.py) uses 21 additional pinned source trees. Its default plan imports each original recipe in an isolated process, checks the production source hash, verifies seven supplementary protocol receipts and checks the consolidated assignment hash. This takes PyTorch and the scientific Python dependencies but no GPU or published outcomes. The [serialized assignments](../results/wave10_archive/planning/supplements.jsonl.gz) contain 44 ordered groups. The runner regenerates all arguments from source for execution.

```bash
python scripts/replay_wave10_supplements.py
python scripts/replay_wave10_supplements.py --with-core
python scripts/replay_wave10_supplements.py --with-core --execute --run-root /scratch/w10-complete --slots 64 --cards 0 1 2 3 4 5 6 7
```

Use a new directory and only allocated devices. The second and third commands need the complete published core ledger. The third command replays the principal series, then the following 7,470 jobs on the same machine, for a total of 40,112. It will take substantial time and disk space. It preserves the time grids, development cohorts, separate test banks, preflight checks and supervised training dependencies. It does not depend on downloading trained models. Byte-identical frozen coefficient checks may fail on different training stacks. A fresh numerical run on other hardware needs its own comparison and must retain any such errors.

| Extra ledger | Jobs | Where to look |
|---|---:|---|
| Translation, frozen readouts, equal-effort and calibration probes | 236 | wave10_phase |
| Development feedback directions | 16 | wave10_poles |
| Matched refits and previous-command interventions | 392 | wave10_return |
| Fixed-state one-period integrations | 152 | wave10_step |
| Integration arithmetic and adaptive substeps | 180 | wave10_substeps |
| Higher-ceiling controller work | 172 | wave10_flux |
| Independent ControlGym batches | 2,112 | wave10_cg_blocks |
| Pure-input commands crossed with full dynamics | 136 | wave10_crossflow |
| KS complementary state interventions and solver response | 194 | wave10_kernel |
| Identification grid with frozen and refitted filters | 198 | wave10_ridge |
| Fresh paired KS observer, planning and refit study | 3,296 | wave10_ks_blocks |
| [KS controls with no training](WAVE10_KS_ANALYTIC.md) on existing inputs | 34 | wave10_ks_analytic |
| [Same and transferred opposite command sequences](WAVE10_SIGNED_REPLAY_PREREGISTRATION.md) on fresh starts at two integration steps | 64 | wave10_signed_replay |
| [Phase and amplitude persistence in the original Jets plant](WAVE10_PERSISTENCE_PROTOCOL.md) with frozen switching observers | 96 | wave10_persistence |
| [Dealiased Fourier replays of fixed signed sequences](WAVE10_RESOLUTION_PROTOCOL.md) at two spatial cutoffs | 192 | wave10_resolution |

The command runs the phase and feedback-direction eligibility checks before dispatch. The later signed replay verifies both earlier input rosters and adds its own disjoint starts. After this check and replay, the persistence study checks another 8,192 new starts against all earlier Jets input rosters and uses the original five default-array fits per block. The separate spatial resolution comparison uses the original signed-replay traces, retaining the full-batch donor assignment and the same path indices at every grid. The runner checks the independent ControlGym resets after preparation and before any fits. Those jobs use a separate data tree. They never enter the original external study or replace its results. The [independent KS intervention study](WAVE10_KS_BLOCKS_PREREGISTRATION.md) checks its four new splits against all earlier KS splits after generation and before training. The paired counterfactual uses the original phase paths and triggers only after the corresponding phase jobs close. The additional audit of all H500 records consumes existing simulations and contributes no further jobs. Timing, batch reuse and repeated interventions never change the independent sample size.

To add the supplements to a finished core replay, omit `--with-core` and use the completed run directory. To resume, repeat the same command with `--resume`. After an interruption the dispatcher leaves any active marker for inspection. The supplementary command refuses to certify an active or unfinished job. It cannot certify causality from a hash or eliminate sensitivity of a chaotic trajectory to numerical libraries.

For the publication, `python scripts/index_wave10_release.py` verifies the integrated index and all uncompressed simulation shards. `--partial` inventories currently released shards without writing. The publication-only `--attach` option binds the 7,470-job supplement and six later studies to the core manifest. Those studies cover 192 veto, 24 shear, 192 margin, 192 charge, 640 Jets preparation and evaluation assignments and 576 checks in ControlGym. The full ledger contains 41,928 jobs. The separate instrumentation ledger adds no independent draws. Both indices preserve the core readers and the original statistical populations.

## External matched proposals

The `--with-native` diagnostic follows the earlier ControlGym study. Its [pinned runner](../results/wave10_archive/planning/cg_veto_overlap_lock.json) checks the source digest of the first protocol and calls the same rollout functions. The first strict input inspection stopped before any assigned rollout, so no jobs from that inspection enter the count. The 576 scheduled assignments include the first three pilot assignments.

The replay verifies the new parent export, runs an engineering check outside the assigned seed list, regenerates every field and sensor digest, identifies both single-precision KS matches, and verifies the model identities. It then calls the three pilot assignments followed by the full roster, skipping existing completions after configuration, source and private trace checks. The historical overlap is retained and this follow-up has no new directional test. Missing or changed records prevent certification. Runtime input and policy fingerprints remain attached to the replica.
