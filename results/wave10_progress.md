# Wave 10 laboratory log

## 2026-12-17 · Initial inventory

- Local clean main fast-forwarded from 73d47fa to 27ae684. No AGENTS.md in the work tree. Wave 9 contains 420 JSON summaries and 12 Markdown files. No original binary training data or checkpoints were found in the project or the assigned shared workspace.
- Three BW1000 nodes each expose 384 logical CPUs (quota 360), about 2.2 TiB physical RAM and eight accelerators. At entry the cards used 82%, 88% and 89% memory per host. Shared filesystem free capacity about 6.8 TiB. Only low-priority CPU work is admitted while cards carry other jobs. Python 3.11.9, PyTorch 2.7.1 ROCm, NumPy 1.26.4 and SciPy 1.15.3. Local tests use Python 3.12.7 and PyTorch 2.7.1 CPU.
- Recreated data for three internal systems at the documented settings. Started independent reruns of the original E4 control code and new matched training. CPU dataset identities differ from the historical archive. The generator writes an intermediate file hash inside its payload, so both final file SHA-256 and split tensor identities are recorded independently.
- Independent archive counts confirm the high Jets failure rate and the Turb reconstruction/control reversal. The original E9 comparison used separate training runs and different evaluation paths for estimation versus control. A frozen crossover is needed.

## 2026-12-17 20:48 China Standard Time · Pause requested

New submissions stopped. The finite batch submitted before the pause includes seven data-generation jobs, 21 original training/evaluation jobs, 48 E4 evaluations, seven matched preparations, 98 matched model jobs (including cached epoch-0 controls) and 46 exogenous/zero-control banks. These 227 logical entries include dependencies and reuses. They are not 227 independent trials.

- Last full remote read at 20:43:15 showed seven matched preparations complete, 58 training entries complete, 32 running, 17 banks complete, 23 running and no recorded failures among the jobs inspected. Twelve original checkpoints and 16 E4 output files had appeared. These are time-stamped observations. Final status must come from the remote exit records and artifacts.
- Original E4 on regenerated KS data gave pH gains −215.09%, −147.94%, −112.61% for training seeds 42–44, against GRU +65.48%, +28.71%, +28.85%, and fixed Linear −20.11%. The three pH runs triggered neither physical nor posterior threshold alarms. The CPU rerun replicates the direction of the reversal; its magnitude differs sharply from the archive. Do not pool the two sets.
- Local, reduced smoke checks on CPU compared old and instrumented MPC using the same weights and noise. At four trajectories × five steps the per-trajectory gains agreed exactly on KS and Jets. This comparison does not establish that long-horizon trajectories remain bit-identical. Instrumented H500 comparisons, closed-loop ablations, common-state decision diagnostics and confirmation have not been dispatched.
- The [Wave 9 audit](wave9_corrected_analysis_report.md) and [protocol notes](wave9_protocol_audit.md) are saved, with 9 statistical tests passing. The [theory note](../docs/WAVE10_THEORY.md) and [numerical checks](wave10_archive/theory/verification.json) are saved, with 13 tests passing. The counterexamples are synthetic. The three ControlGym environments loaded successfully; external evaluations were not launched.
- No new blind test samples were generated or used. No accelerator sharing, privilege escalation, remote history rewrite or automatic restart was requested. Existing schedulers perform only their already specified finite work and limited engineering retries.
- The BW1000 SSH gateway began timing out after 20:43. Upon reconnecting, first reconcile the existing job records under the assigned shared project `PDE-WM-wave10/outputs/wave10`. Check `initial/*.exit`, `logs/*.exit`, `jobs/*/status.json`, `legacy/*/checkpoint.pt`, `matched`, `e4` and `banks`. Do not launch the next experiment phase until the researcher resumes work.

## 2026-12-18 13:07 China Standard Time · Reconnected and resumed

The researcher restored the connections and requested full execution. The new hosts mount the original shared volume. Obsolete active reservations and incomplete attempts were preserved, including an empty interrupted resume file. All 98 matched training records and 21 independent historical-protocol checkpoints are now complete. The inventory snapshot has 2,561 logical jobs with 44 IDs having previous attempts. Counts mix setup, evaluation, training and repeated checks. The [manifest](wave10_manifest.json) indexes compressed per-job JSON with source revisions, inputs, attempts and raw metrics. All hashes and unique experiment identifiers were checked. The joint statistical, theory, decision and external test suite passed 47 tests.

After the researcher identified worker1 as available, new compute was concentrated on that node. Eight isolated BW1000 cards passed spectral forward and reverse-mode smoke tests. On 64 matched initial states the largest one-step state difference from CPU was 4.96e-5. Each accelerated comparison includes a device-local zero run. Results from different backends remain separate.

- In regenerated KS, seed 42, scaling pH actions to 25% changed the H500 mean from −215.09% to +23.61%. Quarter-step numerical integration at the same physical period yielded −202.03%. Saturation and feedback policy need to be separated from integration error.
- In regenerated Jets both original pH schedules have 96/96 nonfinite outcomes. Inspect action-prefix replay before attributing a numerical event to a particular module. Separately, zero control itself fails in some development drift cases. Report those invalid denominators and the controlled failure rates independently.
- The common-state candidate diagnostic now has 312 shards. Its comparisons use the same sensor masks and physical forcing. The early finding of planner overoptimization in Jets concerns open-loop costs and needs a separate closed-loop comparison.
- A simulator-assisted training arm extends **only training initial states** to 192 steps under mixed perturbations and privileged feedback. The original short offline training arm remains separate. A causal recurrent observer receives only masked sensors and prior actions at deployment. On one 16-trajectory development pilot with 25% execution amplitude, extended state vs decision supervision gave +55.58% vs +59.11% in Jets multi-jump, and −23.54% vs −6.70% in Turb multi-jump. The Turb pilot still fails to beat zero. These are development findings.
- Independent confirmation datasets remain sealed. No blind scores are available. Gains on official ControlGym tasks must be interpreted with their narrow native reset distributions.

## 2026-12-18 13:29 China Standard Time · External protocol freeze

The 312 common-state decision shards and 462 native ControlGym development jobs have been audited and archived. All 528 controlled mechanism jobs on worker1 have completed. The completed two-dataset observer development panel shows substantial effects of coverage and action amplitude, including negative Turb outcomes. A matched causal FIR baseline is being added before the internal freeze. The exact KS quarter-amplitude result in the earlier progress entry is +23.6046% (+23.60% to two decimals).

The [external confirmation protocol](../docs/WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md) locks nine H100 comparisons, 3 independent datasets, 5 training labels and 256 resets per task and data seed. The 720-job design passed synthetic data tests. No confirmation bank was generated before this freeze. All four external stages will use the same immutable source revision. Internal confirmation remains separate and sealed.

## 2026-12-18 13:32 China Standard Time · E4 instrumentation and replay

All 3,360 CPU paired observations at the three legacy horizons agree in value or nonfinite status. [Failure diagnosis](../docs/WAVE10_FAILURE_DIAGNOSIS.md) now includes aligned telemetry, the 90 fixed-action replays, survival curves and the reference interventions. In Jets all 192 pH paths passed the physical warning threshold before their first nonfinite event. No latent threshold warning preceded that event. Fine integration rescued the finite prefixes but left 56/64 online failures for the quarter-step seed-42 reruns. The 182,798 action-conditioned open-loop steps did not violate the finite-time energy bound.

Worker1 began the nine external banks from the published revision 1892ad5. The 90 additional jobs removing past action inputs and auditing one-step physical effects completed. Original Jets observer evaluation continues. Development records are snapshots until the final ledger closes.

## 2026-12-18 13:43 China Standard Time · Mechanism expansion

Nine new native ControlGym banks and 189 model fits under the pre-registered revision have passed their preparation checks. The observer fits are still in flight. Official scores will be computed after all 720 records pass integrity checks. Worker1 completed the 85 frozen cross-dataset control runs, the 250 conventional observation stress tests and the 99 shifted-layout training and stress jobs. The 24 extra KS runs compare a state-trained with a contrast-trained observer under the exact same subspace correction.

The [one-step analysis](wave10_archive/work/README.md) covers 5,760 controller, training and initial-state combinations. At 25% amplitude on Turb, all 384 extended Contrast paths have positive average same-state immediate savings. Of these, 344 have a negative cumulative H500 gain. The crossed 95% interval for this reversal rate is [82.0%, 95.6%]. This relies on 128 distinct starts and three crossed training labels. A new controlled-prefix withdrawal experiment will test whether early control changes subsequent costs. An eight-tap ridge estimator, trained on the same streams and integrated noise law, and three constant-budget layouts give simple competing explanations to test.

## 2026-12-18 14:00 China Standard Time · Matched controls and sample size

The [planner archive](wave10_archive/planners/README.md) now covers 1,337 distinct fits or trials. All 240 comparisons of conventional estimators under the same feedback rule have completed. Extending training coverage and changing feedback amplitude produce large changes in performance. A direct prediction head is a serious competitor. In the two-dataset development panel, all three unadjusted crossed intervals for Contrast minus Direct at the candidate amplitudes include zero. These results do not establish a unique contribution of the contrast loss.

The [development variance estimates](wave10_archive/planning/observer_mde.csv) motivate expanding the independent experiment. Under the working normal approximation with 12 comparisons, Jets Contrast vs State has an 80% minimum detectable difference of 1.67 points with 3 datasets, 5 training labels and 256 starts each. Doubling the starts reduces it to 1.65. Using 5 datasets, 8 training labels and 256 starts reduces it to 1.31. The estimate is uncertain with just 2 development datasets. The KS difference is below the projected resolution even in the expanded design.

All further runs use worker1. Eight accelerators are running matched sensor-layout ablations. Fixed-geometry projections and a linear, action-corrected incremental load estimator will test alternative explanations for delayed losses. Independent internal banks are still unopened. External testing is in progress under its existing frozen protocol.

## 2026-12-18 14:05 China Standard Time · Spatial intervention specified before running it

Under translation by (16, −16) on the 64 × 64 grid the jets advance by **two** positions. Even and odd orbits are each preserved. The phase load is invariant. For these actuators the direct load response has only two substantial singular directions. We therefore compare two arrays that are rigid translations of each other. Both have four-point orbits and the historical sensor budget. One sees the cosine quadratures directly, the other the sine quadratures. A third design retains all three ideal directly relevant quadratures. These are model-specific interventions on measurement geometry. They do not guarantee inference from noisy vorticity. We test the same causal linear and recurrent estimators and calibrate all competing filters separately for their coordinates. Both load predictors will use identical clipping, projection and scaling.

## 2026-12-18 14:15 China Standard Time · Independent-study checks before sealing

All 32 harmonic replays verified the original continuations before saving any extra sensor readings. The 24 associated ridge fits completed on worker1. The uniform development fingerprint audit checked 1,120 KS, 960 Jets and 1,312 Turb starts across the two datasets, without a within-PDE collision. A first internal planning test detected four missing nominal drift cases when adding the two extra datasets. The corrected matrix and its full chains of bank and observer dependencies pass the synthetic checks. No reserved internal inputs have been opened or generated.

A fairer linear comparison is now included. We fit an affine state model, input map, observation map, process and measurement covariances, and finite-horizon Kalman gains using either the original training trajectories or the exact continuation corpus. The state is either standardized POD or POD augmented with actuator coordinates. All fitted objects retain one deterministic label. The original historical DMDc baseline remains separate. The large independent archive will use reversible storage for per-path floating-point vectors. The encoder rejects any change of value or missingness.

## 2026-12-18 14:24 China Standard Time · Directional mechanism and independent units

The 44 expanded actuator intervention jobs have completed. With 2 development datasets, 3 labels and 64 starts, the .25 projected Contrast controller gains +3.73% and +2.82% on Turb multi-jump. Norm matching gives −14.75% and −16.85%, and all five fixed random projections have negative means. In Jets the same projector reduces the overall +52.07% to +21.76%. [Geometry](../docs/WAVE10_GEOMETRY.md) explains the two direct components and why no long-horizon ordering follows. [Prior art](../docs/WAVE10_MECHANISM_PRIOR_ART.md) rules out a first-use claim for force cancellation, restricted actions or detrimental opposition control.

Before sealing, the statistical audit found that a nominal adjusted percentile interval with five independent data draws can be anti-conservative. Retain paired resampling for effect size, and distinguish this from a new inferential target. Use 32 **additional** non-overlapping dataset and training pairs for single-sided tests of reliable improvement in a whole new batch. This tests a probability, not a mean. The 37,768 checked seed entries cover the main derived streams for standard development, the proposed crossed study and those replications. Numeric events with a finite recorded cost now count in the failure union as well. All 201 Wave-10 tests selected so far passed locally. The unsealed registry has no access to any internal validation outcomes.

## 2026-12-18 14:43 China Standard Time · Internal registration published and launched

The [registration](../docs/WAVE10_INTERNAL_PREREGISTRATION.md) reached origin/main at [075900e](https://github.com/FuZhentao666/PDE-WM/commit/075900e8ea3c4344addde153d12f7dbb782c9d19) before launching any internal reserved generator. Worker1 reproduced [all three digests](wave10_archive/planning/source_lock.json). All 232 local Wave-10 tests then present had passed. Worker1 began generating the crossed inputs at 14:42:42 and the disjoint paired inputs at 14:42:43. Only the two development datasets are admitted for interim internal analyses. The 25,707 planned jobs include preprocessing and fitting, with 12 primary crossed estimates and 53 predeclared directional batch tests. The two independent series have distinct estimands. Resource supervision uses separate launcher logs.

The [ControlGym review](wave10_archive/external_confirm/REVIEW.md) verified all 720 tasks, matched the eight outputs byte for byte from the frozen checkout, and independently reproduced the 18 adjusted and 90 pointwise intervals. At H100 Direct minus adaptive Linear has a positive adjusted interval on Burgers, a negative one on Allen–Cahn and an unresolved one on KS. Only three dataset clusters are available per task. The reset, noise and action audit found a platform-specific rounding difference of up to 1.20e-7. Fused multiply-add emulation recovered all audited digests. The external results do not justify promoting a different internal endpoint.

On the two development datasets, [withdrawal](wave10_archive/withdrawal/README.md) after step 50 leaves Turb with −2.367% at step 500 despite a +3.85% gain through step 50. One trajectory failed after withdrawal at step 100. The affected averages remain unavailable. Matched CPU and finer-step replays are being audited separately.

## 2026-12-18 15:04 China Standard Time · Development ledger closed

All 6,215 development and historical rerun jobs completed. There are 52 jobs with earlier attempts. Their status and artifact paths remain in the ledger. The complete [development analysis](wave10_archive/development/README.md) uses 2,587 distinct jobs for 5,058 group summaries and 8,362 paired estimates. It retains all adverse conditions and invalid denominators. The [refinement audit](wave10_archive/withdrawal_refine/README.md) covers 13,824 Turb paths on two backends with three integration steps. Nineteen paths become nonfinite at the original step. The effect of continuing from 50 through 250 remains negative in every condition. With the finest integration step, even the sign at withdrawal time 100 differs on 35.7% of individual CPU and accelerator replays.

In development the linear increment filter has Turb H500 gains of +10.384% with cosine coordinates versus +0.362% on a four-cell translation. The paired difference is +10.022 [7.790, 12.618] points. For Jets it is +27.844 [26.545, 29.122]. Both array pairs have identical sensor counts. The nominal drift comparisons are unavailable because the untreated cost fails on at least one trajectory. A separate physical intervention will vary actuator position independently of these sensor arrays. The internal protocol remains unchanged.

The 111 independent data banks have 119,584 distinct split starts summed across tasks, checked for exact duplication within task. All 510 primary world-model fits and the first 120 extended training shards completed. The accelerator launcher at 14:54:16 failed before dispatch because file modification times on the shared storage differed from the preparation certificate. On the first complete recheck, 12 of 15 timestamps differed, with **all 15 file digests identical**. A separate wrapper now rehashes every input against the generated and recorded file digest, preserves the previous certificate and permits only the file timestamp to change. It invokes the original frozen orchestrator and workers. No payload, label, parameter, registered treatment or outcome was changed. Each recheck is separately attested. The [checker](../scripts/check_wave10_certificates.py) verifies this chain. This is an infrastructure exception, not a model result.

Development CPU panels and historical simulations include the same untreated policy. The aggregation guard first refused a second row for that policy. The corrected development reader accepts the shared control only when its pairing ID and every horizon field match exactly, and enters it once. All registered observations and denominators remain unchanged. Independent endpoints are still withheld.

## 2026-12-18 15:27 China Standard Time · Sensor location and action feedback

The frozen internal study has finished all 5,160 CPU short evaluations, 82 crossed scenario caches, 96 replication caches, 176 deterministic filter fits across the three array families and 248 crossed training or remeasurement shards. The 5,100 CPU long baseline jobs are running in six queues. Accelerators 0–4 continue training observers while 5–7 generate the independent teacher streams. A second process on 0–3 used spare accelerator capacity for independent **development** diagnostics. The crossed and replication outcomes remain blinded. [Replay instructions](../docs/WAVE10_SIMULATION_REPLAY.md) distinguish historical checkouts from the current analysis code.

For the supplementary intervention, the development filter trained only at dataset 42 and the original cosine sites retains its weights when either array moves. The nominal response of each action at the actual sensor sites is recomputed. Across the four dataset by jet-position cells of 64 starts at half the original solver step, aligned gains range from +27.91% to +28.64% in Jets and +8.36% to +10.10% in Turb. A quarter-wave offset gives negative means in all eight cells. At the original integration step one offset Turb cell contains a nonfinite path and its mean is unavailable. These are validation-design diagnostics on reused development starts. [Prior work](../docs/WAVE10_ALIGNMENT_PRIOR_ART.md) already tests displacement in periodic flows, limiting the novelty claim.

A two-frame harmonic inverse works well in Jets but loses 246 of 256 Turb paths across the four aligned nominal cells, with repeated starts across actuator positions. Half stepping leaves 94 nonfinite. The unsaturated action recurrence on a fixed observation sequence has spectral radius 1.09551 in Turb and 0.88437 in Jets. Limiting its nominal norm to 0.8 avoids nonfinite returns in the two half-step Turb development cells at the original actuator position, yet gains are −2.22% and −3.12%. The internal recurrence alone cannot explain the control gap. The six-increment Wiener estimate based on nominal correlations and empirical sensor moments achieves +13.04% and +11.35% there with larger actions than the supervised filter. Action scale, numerical sensitivity, half-period sign correction and matched-effort sign inversion require separate tests. None of these screens changes the primary or secondary registry of the ongoing internal study.

## 2026-12-18 15:47 China Standard Time · Follow-up locked and development traces audited

The [separately registered study](../docs/WAVE10_PHASE_PREREGISTRATION.md) runs at source 1ed890d on worker1. It has 192 jobs spanning 32 new blocks of 256 starts in each flow. Eligibility checks found no start overlap within a flow against the two earlier development draws and the reserved main studies. There are 16,384 new starts. The 25,707 main jobs and 192 auxiliary jobs remain outcome-blind. This additional study is conditional on a fixed trained filter, and cannot replace a failed primary endpoint.

[Development evidence](wave10_archive/phase) covers 44 jobs and 22,720,000 per-step cost checks. All 64 bridge comparisons reproduced exactly. The opposite command replay matches 256,000 actions up to sign and 128,000 paired instantaneous effort checks passed. At half stepping, a lagged privileged controller loses its benefit between two and three cells in all four Turb cells. The actual causal filter still benefits at three cells in three of four. The nominal sensor moment method's Turb edge over the supervised reference at default scale disappears when using 1.5 times the latter or tying instantaneous action norms. With doubled readout, three of four filter-by-task combinations develop nonfinite costs on both development draws. Their projected feedback matrices suggest a potential unit-eigenvalue mechanism. Further controller analysis uses development inputs only.

## 2026-12-18 16:20 China Standard Time · Development stress tests and independent refits

The [excess growth check](wave10_archive/failure/growth_bounds.json) retains all 4,864 records from 152 original and replay panels. A finite one-period rise incompatible with the bounded input and nonpositive unforced enstrophy production occurred in 192/192 original Jets pH paths before their first nonfinite result, including 166 before the finite physical alarm. A local reintegration audit is checking saved states with precisely the same action and forcing. A separate closed-loop intervention chooses dyadic substeps from the current flow while preserving physical control periods.

The [feedback direction study](wave10_archive/poles) accounts for 11,264,000 development steps across 16 jobs, including invalid steps. At twice the nominal substep count the low-output, high-return arm lost 512/512 records across both filters and flows, compared with 0/512 for high output with low return. Contracting the leading direction lost 0/512 versus 509/512 for an orthogonal contraction. Those records include repeated starts. The [matrix analysis](../docs/WAVE10_FEEDBACK_LIMIT.md) addresses a constant-input local recurrence. It gives no guarantee on the actual coupled system.

The 16-start per flow feasibility run at e981508 finished all eight jobs. At H500 the proposed nominal rule saved 34.31% in Jets versus 62.68% for field FIR at 0.25. In Turb it saved 15.89% versus 17.84% for the forcing FIR at 1.5. Both comparisons are retained. The [feedback protocol](../docs/WAVE10_RETURN_PREREGISTRATION.md) specifies 384 additional jobs and 16 binary tests. The new tests pair independent training products from the earlier replication with previously unused starts. No other registered outcome was accessed to design these tests. Training sets are reused across studies and this dependence is explicit.

All eight accelerators on worker1 remain allocated. As of 16:20 there were 1,315 long CPU reference jobs, 449 replication teacher streams and 32 independent translation jobs completed. Only operational status and input eligibility have been inspected in the sealed studies.

## 2026-12-18 16:25 China Standard Time · Refinement controls

The [new certificate](wave10_archive/planning/return_lock.json) was published with main at c22ff15 before any new test draws. Worker1 reproduced its three digests. The eligibility stage closed at 16:22:36 with digest 51c1ee8fd8d639811a785cd07732820a6ef0d2a87699f22d97af76c78496b0e0. There were no repeated start hashes among the new 8,192 episodes per flow or against the 55,088 earlier Turb and 48,224 earlier Jets starts.

All 152 local step replays closed. Adaptive double-precision diagnostic runs use c35b2e5. To separate precision and substeps, add fixed-step double and both adaptive clocks in single precision for the same 36 historical arms. Original fixed single-precision histories are reused. The action-to-force contraction uses the original full batch before individual trajectories are grouped by selected substep count. A unit test showed why this ordering matters. Contracting on smaller groups changed the single-precision forcing by up to 7.63e−6 and the one-period state by up to 1.21e−4 in a stress example. Preserving the full batch exactly reproduced the native step on the development workstation. No numerical tolerance was loosened.

## 2026-12-18 16:32 China Standard Time · Localized excess growth

[Measured one-period balances](../docs/WAVE10_TIME_DISCRETIZATION.md) and [the figure](wave10_figures/step_intervention.png) cover all 325 first breaches on the original controller panels. The native endpoint fields matched bitwise. On re-integrating from the identical state at half steps the actual force allowance was exceeded in 0/325. Across the larger ledger of repeated interventions and replays it was exceeded in 1/1,338 at half steps and 0/1,338 at quarter steps. The remaining half-step event belongs to fixed-gain pH. The median temporal contribution on the original panels was 116.72% of the increase. Viscosity contributed a median −18.50%. The frozen corner heuristic warned on 447 Turb histories without a breach.

In the first adaptive closed-loop replication on Jets jumps, label 42, pH remained finite in all 32 paths with zero finite growth breaches. Yet 21 had physical alarms and H500 gain was −1,332.16%. Linear under the same clock had no alarm but H500 gain of −91.71%. These are interim diagnostic observations with one training label and one schedule. The paired runs, arithmetic controls and stricter clock remain in progress. All sealed studies are still restricted to status and input checks.

## 2026-12-18 16:38 China Standard Time · Blinded feedback analysis ready

The [feasibility ledger](wave10_archive/return) contains eight pilot jobs. All 976,000 steps were checked. A CPU reconstruction of finite actions had maximum absolute error 3.45e−7 or less. The analysis reports 610 pilot summaries, 1,180 pilot contrasts and **zero** significance tests on the development sample. Tests for the independent study now cover ties, comparator failure, strict majority, the 5% boundary, incomplete means and family thresholds. The independent analysis is frozen in intent by the published registration.

For the historical Jets jumps pH label 42 controller the stricter integration clock also gave 32/32 finite returns, all negative, with 20 physical alarms and H500 gain −1,618.55%. The factor-64 ceiling was binding for 110 of 16,000 periods on 5 paths. This motivates a supplementary larger-ceiling sensitivity and a direct ledger of controller work. All original attempts and cap events are retained. The corresponding GRU and Linear labels are also unprofitable at H500 despite early improvements. At 16:38 the CPU long baseline queues completed 2,013/5,100 scheduled jobs and the replication streams 543/768. No outcomes in the independent series have been examined.

## 2026-12-18 16:59 China Standard Time · Additional integration checks

A [separate H500 diagnostic](../docs/WAVE10_TIME_DISCRETIZATION.md) enumerates 14,709 of the registered jobs, covering 2,051,072,000 scored periods including repeated controls. The extraction gate requires all 25,707 jobs to be closed. No protected trajectory was used for testing. The reconciler passed 12 synthetic and registry checks and a sample of 15 development jobs on three PDEs, both devices and action withdrawal. Two earlier development panels without action hashes correctly failed this stronger audit. All frozen panel recipes save those hashes. Registered alarms and tests stay unchanged.

On the original Jets jumps, pH with the same weights and fixed substep count but double-precision field integration still lost 95 of 96 records to nonfinite values. With the regular adaptive double-precision clock no records were nonfinite, yet all 96 returns were negative at H500 and there were 48 physical alarms. The crossed pilot estimate was −1,245.50% on the 32 shared starts and three training labels. The higher-ceiling work audit at 440db8a and additional arithmetic controls are ongoing.

All active simulation jobs are on worker1. At 16:58 the CPU nominal queues had 2,214 completions and replication teaching had 626. Idle accelerator time was assigned to the already frozen geometry panel after checking all 20 required fitted products. No endpoint in the three pending registered series was opened.

## 2026-12-18 17:07 China Standard Time · Attribution and development checks

The [methods document](../docs/WAVE10_METHOD_DESIGN.md) specifies the role of the shared anchor, online information, simulator teacher, linear controls, recurrent heads, policy constraints, feedback direction and integration. The [feedback figure](wave10_figures/feedback_development.png) and [cell counts](wave10_archive/poles/README.md) distinguish finite excess from a subsequent nonfinite value. A second implementation of the registered return-path decisions reads the byte planes directly with the Python standard library and passed five tests including all 1,952 H500 pilot records. No significance tests used the pilot.

The four numerical theory checks were rerun from the current tree. The latent, actuator, geometry and linear feedback results reproduced. The actuator receipt now reflects two updated source digests for the later geometry and teacher capabilities. No numerical value changed. Worker1 still runs the registered panels without inspecting outcomes. Additional integration diagnostics use development banks only.

## 2026-12-18 17:14 China Standard Time · Supplementary replay

A fresh import of all 12 auxiliary revisions regenerated 19 dispatch groups containing 1,148 jobs. [Replay instructions](../docs/WAVE10_SIMULATION_REPLAY.md) and [the configuration-only plan](wave10_archive/planning/supplements.jsonl.gz) link them to the core simulation runner. The new combined-index validator checked 6,215 core and 220 supplemental jobs in the current public archive, including 62 earlier attempts for 52 IDs. It refuses to attach a final index before the full release. Only source, input and configuration checks have been performed for unreleased studies.

In a higher-ceiling Jets multi-jump diagnostic on a single pH fit (42), scaling execution by 1, 0.75, 0.5 and 0.25 gave H500 gains −1,618.56%, −849.29%, −636.79% and −183.44%. Physical alarms numbered 20, 11, 5 and 0 of 32. The current-field projection reference at full scale gave +60.27% with no alarms. All five arms remained finite without hitting the larger ceiling. This preliminary result cannot establish general performance or a pure state-estimation effect. Each policy induces a different history.

## 2026-12-18 17:26 China Standard Time · Independent rebuild

The new [verification entry point](../scripts/reproduce_wave10.py) passes nine interface and corruption tests. From a clean scratch copy it reproduced the three Wave 9 audit outputs from 420 source files and 1,342 panels. Rebuilding the historical E4 statistics exposed 75 missing numerical event rate entries in the earlier export. The current scoring library had added these fields. The refreshed file changes no existing value and both figures matched byte for byte. Further public table checks are running.

Worker1 finished all 920 default observer fits, 270 measurement-design fits and 95 fixed-controller evaluations. The 540 CPU controller panels were released after checking 360 required fit identities. Worker1 continues to run the reserved groups under their original masks. In a separate development diagnostic on the original Jets jumps, fixed-gain pH at label 42 gave −2,103.14% at H500 and 21 physical alarms in 32 paths. All 32 were finite on the higher-ceiling clock. Additional seeds and baselines are pending.

## 2026-12-18 17:30 China Standard Time · Additional external registration

The original ControlGym study has only three independent datasets. We added a [replication protocol](../docs/WAVE10_CG_BLOCKS_PREREGISTRATION.md) with 32 fresh training and evaluation batches per task. The study retains every previous active policy and introduces the existing internal FIR baseline with the same offline labels and action law as Direct. There are 54 directional H100 tests and 2,112 additional assignments. The prior nine primary H100 results stand separately. There was no change to the held-out internal studies.

The [code and configuration receipt](wave10_archive/planning/cg_blocks_lock.json) binds 38026b5 before generating these new datasets. Five input-design tests passed, including a small official Allen–Cahn run using only old development seeds. It exercised FIR and the adaptive linear half-action comparison with identical initial states, noise, sensor and zero references. No sample from the replication was run before this publication.

## 2026-12-18 17:39 China Standard Time · Verification and full assignment

At 17:32 on worker1 the official ControlGym 1.0.0 process matched the published source, configuration and protocol fingerprints before beginning the 96 independent input banks. The export and analysis utilities now include a separate standard-library recomputation of all 1,728 events and 54 directional tests. They passed synthetic boundary, missingness and alarm tests. No new ControlGym outcome has been viewed.

The replay plan re-imported 13 historical auxiliary trees, regenerated the 24 launch groups and verified all 3,260 auxiliary assignments. Together with the 32,642 core jobs, the complete design has 35,902 jobs, including 8,763 on accelerators. The [public review command](../scripts/reproduce_wave10.py) currently requires the explicit partial flag. A second development calculation on a different CPU reproduced the 5,058 endpoints and 8,362 paired comparisons across 2,587 jobs, every exported seed row, and both variance and sample-size tables. The decision audit re-estimated 12 individual and three crossed panels at 20,000 replicates. The planner audit verified all seven tables before and after rebuilding the 1,337 jobs' statistics. Withdrawal and physical transfer analyses passed as well.

## 2026-12-18 17:44 China Standard Time · Independent table rebuild

On Windows a fresh run rebuilt 82 products covering the numerical proof checks, observer poles, decisions, planners, actuator work, two withdrawal experiments, transport, the external development and crossed comparison, phase development data and the two-block return pilot. It also rechecked 22,720,000 phase steps, 256,000 sign-reversed command pairs, 128,000 matched-effort pairs and the 976,000 return-pilot steps. All agreed within the documented serialization and floating tolerances. The new [ControlGym crossed plot](wave10_figures/external_confirm.png) shows the three dataset estimates beside each of the nine family intervals at both horizons. These checks do not open any pending independent results.

## 2026-12-18 17:52 China Standard Time · Phase prediction before independent inspection

The [phase law](../docs/WAVE10_PHASE_LAW.md) specializes a rotation argument to the actual six-lag estimator. A finite-horizon calculation gives a positive-to-negative proxy crossing at 2.396 cells for both privileged lag rules. With the two published frozen filters, exact startup and frame noise, the pure-input prediction moves to 2.945 for Jets and 3.163 for Turb. This explains a possible difference at the third cell and also raises a counterexample. Turb's development closed-loop gain and ideal prediction at three cells have the same sign at the original actuator position, yet the same proxy evaluated on executed actions has the opposite sign. The new replay decomposition is descriptive, specified here before independent results are available. The 32 existing tests are unchanged.

Both frozen state IDs and all four sets of precomputed matrices agree with their archived identities. Using the Linux matrices, direct integration of the 340 lag cases agrees to within 5 × 10⁻¹⁶. Nine tests cover chronology, impulse readout, noise, geometry, quadrature, bounds and corruption. At 17:45 worker1 finished all 768 fresh replica training streams for the default arrays and then began the next 1,440 assignments. The 62 remaining adaptive solver repeats are complete. Nine precision repeats are still pending. All protected studies are still in progress.

## 2026-12-18 17:58 China Standard Time · Development replay

[Full sweep](wave10_figures/phase_development.png) and [path audit](../docs/WAVE10_PHASE_LAW.md) are now available. All 13,312 development path-arm combinations matched the original input, action and trace digests. The frozen proxy prediction and the realized H500 mean have the same sign in 84 of 84 overlapping cells and 165 of 168 dataset summaries. All three exceptions are disclosed. The actual-action proxy disagrees with the realized sign in six Turb cells. Independent path accounting and the 32 earlier sign tests await the end of the full study. Twelve targeted tests passed.

## 2026-12-18 18:04 China Standard Time · Open-loop action replay in Stokes

The [no-advection analysis](../docs/WAVE10_STOKES.md) keeps all 500 periods, the original actuator profiles, the actual initial fields, the decision clock and the solver's micro-step diffusion. It shows a sign reversal on both aligned Turb layouts. At shift zero the same recorded commands change from −0.177 to +1.090 in absolute saving per step when going from the Stokes replay to the full system. Eight tests passed, including direct integration with nonzero initial conditions. All 13,312 development trajectories now have separate initial-field, forcing, induced-field and fee terms. The missing full-PDE pure-command cell motivates a secondary replay on the same paths, without any new training or hypothesis tests.

## 2026-12-18 18:10 China Standard Time · Counterfactual assignment and E4 close

The [fourth-corner design](../docs/WAVE10_CROSSFLOW.md) and implementation 6f71fa0 were published before running any substituted command on the nonlinear simulator. Worker1 began the eight development repeats at 18:07. The first ran with zero step mismatches across the 12 comparison histories. Its 128 independent replay assignments remain gated on closure of the original 192-job phase study. These 136 jobs reuse the phase paths. They do not introduce new test draws. The first developer proof uses two short synthetic paths and checks all fifty-plus action, physics, timing and reference equalities, including a deliberate field change and a later forcing change.

The full [auxiliary assignment](wave10_archive/planning/supplements.jsonl.gz) was regenerated from 14 distinct historical revisions in 26 launch groups. It adds 3,396 assignments to 32,642 core jobs for 36,038 scheduled jobs on all devices. There are 8,899 accelerator assignments and 27,139 CPU assignments. All 14 focused interface, integrity and command tests passed. The six-way integration diagnostic just closed its final assigned run. The task-grid CPU baselines are now running after their design and fit dependencies completed.

## 2026-12-18 18:15 China Standard Time · Solver precision and step size

The six-way [full-loop sensitivity study](../docs/WAVE10_TIME_DISCRETIZATION.md) and its [figure](wave10_figures/substep_arithmetic.png) are complete. All 180 new experiments passed trace, source, step-level cost, clock, controller and input checks. They join 36 E4 reference runs on the reconstructed dataset. The [archive](wave10_archive/substeps) holds 6,912 path rows across all conditions, 600 outcome summaries, 480 matched contrasts, 120 diagnostics and 140 solver sensitivities.

At fixed step, promoting the plant to float64 leaves 95/96 and 94/96 invalid pH gains on Jets jumps and drift respectively. Adapting the step in either precision makes all pH costs finite. Under regular adaptive float64, Jets jumps still has 48 physical alarms and a gain of −1,245.50% [−1,561.50, −947.64]. Drift has 43 alarms and −1,363.76%. Neither reaches the refinement cap. The label-42 state projection beats the matching pH policy on all starts in all four task/schedule cells. This is privileged information. Turb remains systematically adverse despite no physical or latent alarms on either adaptive clock. The extended phase review independently regenerated 16 public products including the Stokes checks and all development replay contributions.

## 2026-12-18 18:18 China Standard Time · Cross-study check

The [cross-study audit](../scripts/check_wave10_families.py) was specified while all four protected studies remain closed to inspection. It will recount 4,960 directional votes from the block data and compare the original family limits with a conservative 155-test adjustment. Three synthetic tests passed, including a missing block and a mispaired training label. The arithmetic intervention was independently regenerated from the archived ledger. All nine rebuilt products passed.
## 2026-12-18 18:30 China Standard Time · State complement intervention

Worker1 is running the [KS interventions](../docs/WAVE10_KS_COMPLEMENT.md) at a7719f8 after matching both endpoint checkpoints, all eight pairs of datasets and dynamics, and the actuator maps. These reuse 96 existing control runs. Six unit tests passed. Of 194 new jobs, the two derivative calculations are now complete. Under six-period planning at zero action, the sensitivity fraction outside the actuator readout is 0.9976 and 0.9956 under the linear anchors. The double-precision physical solver gives means 0.3122 and 0.3099 over the two panels of 64 initial states. The largest discrepancy from centered differences is below 3.2e−8. This diagnostic measures local sensitivity. The distribution of actual estimation errors still matters.

The expanded [replay](../docs/WAVE10_SIMULATION_REPLAY.md) reimported 15 historical revisions to reconstruct 28 supplementary launch groups, 3,590 jobs. The complete plan now contains 36,232 CPU and accelerator jobs, including two mixed-derivative jobs. The first command test detected a stale expected directory count, which omitted both the earlier command substitutions and the new KS analysis. The corrected check enumerates all nine auxiliary folders. All 16 focused tests passed. The currently public combined ledger verifies 6,615 jobs and 62 earlier attempts across 52 of them. Independent outcomes remain sealed.
## 2026-12-18 18:39 China Standard Time · Matched command and plant switches

The [crossed command replay](../docs/WAVE10_CROSSFLOW.md) is complete for development. The 3,072,000 reference periods agree exactly, with 8,448,000 periods audited overall. The sign of the actual cost saving at displacement three is reversed in Jets by replacing recorded actions with the idealized pure-input commands at both actuator origins and on both development draws. In Turb the two-dataset average reverses in the other direction at actuator shift four, but the second individual draw has positive savings for both commands. The [sweep](wave10_figures/command_development.png) includes every position. All six products were regenerated from the public arrays. The 13 focused replay and kernel tests passed. All 128 independent phase parity jobs finished. The 64 moments jobs belong to the same sealed phase study, so its outcomes remain unopened.
## 2026-12-18 18:47 China Standard Time · ControlGym eligibility and reidentification

All 96 independent ControlGym preparation jobs returned successfully. The eligibility check verified 43,008 new reset fields and 288 split noise banks against 4,800 historical fields before fitting. The 576 host fits and 288 accelerator observers began at 18:45. The internal study has completed all 920 default observers, 320 task-grid fits and 360 harmonic-array fits. Five cards started the remaining registered panel queue, covering 1,100 pending assignments. No held-out scores were inspected.

A training-only [KS regularization check](../docs/WAVE10_KS_REGULARIZATION.md) showed Gram condition numbers above 400 billion. The seven additional ridge levels use one calibration task per dataset and 196 closed-loop interventions. The new planner-only interface was tested to leave the prior propagation unchanged. The complete [replay plan](wave10_archive/planning/supplements.jsonl.gz) now covers 36,430 jobs from the principal series and 30 supplementary launch groups. The supplemental plans were regenerated from all 16 pinned revisions. All 13 focused command and identification tests passed.

## 2026-12-18 19:04 China Standard Time · Fresh KS intervention test

All 194 new KS development intervention and mixed derivative jobs have completed. Endpoint replay is running. Partial development results at ridge 0.001 showed smaller gaps between whole and carry than at the original 0.0001, motivating the [independent refits](../docs/WAVE10_KS_BLOCKS_PREREGISTRATION.md). Reviewed the related work on target estimation, control reduction and regularized identification. No novelty claim for these operations.

The new 32-block schedule was published at f5b8964 with [receipt](wave10_archive/planning/ks_blocks_lock.json) at 89c9985 before drawing new inputs. Generation began at 19:01 on worker1. Earlier KS banks contain 36,048 distinct training, validation and test fields. Ten engineering checks of the controller interface used repeated development inputs to exercise a batch of 256. Such repeats contribute no fresh observations. The separate 32-event family requires 25 wins. A sensitivity with all 187 tests requires 27 wins. The previous four protocols retain every original contrast and threshold.

The supplementary plan was reconstructed from 17 revisions in 39 launch groups. It now accounts for 7,084 additional jobs and 39,726 overall, with 30,475 CPU and 9,251 accelerator assignments. Twenty tests of the schedules, identification, intervention and integrity checks passed. The public partial index currently validates 6,623 jobs. No efficacy outcome from any protected series has been opened.

## 2026-12-18 19:11 China Standard Time · KS audit complete on development

The [complement results](wave10_archive/kernel/README.md) account for 192 interventions, 96 prior controllers and two solver derivative jobs. Replay checked all 9,216,000 periods and 92,160 optimizer calls. All six public summary and figure products rebuilt successfully. With pH and C, carrying the filtered complement buys 13.86 [6.06, 23.65] points over the whole learned state. Its advantage over Linear with the same observer and carry is only 0.37 [−0.10, 0.82]. On-policy relative errors move in the opposite direction to gain on all 384 paired path observations under pH and C. At the same first frame the complementary coordinate error actually decreases. A crossed replay of the two estimators on both behavior histories is testing the role of the denominator. No registered event has changed.

Independent generation finished with 32 successful assignments. The eligibility check is running before fitting. Eleven development-only replay checks compared the independent export implementation against the simulation on duplicated, short, 256-path inputs. All tested actions, estimates and costs matched. Twelve focused tests passed, including the linear adjoint, physical finite differences, published source identity, error decomposition and missing-path controls.

## 2026-12-18 19:15 China Standard Time · Error comparison on shared histories

The new [history replay](../docs/WAVE10_KS_HISTORY_ERROR.md) validated 3,072,000 periods and 6,144,000 causal estimates on the existing 96 whole or carry histories. All four derived products regenerated successfully. In the pH model with the contrast observer the first-frame relative change is −0.093 [−0.107, −0.079]. Swapping only the estimator on both histories over all periods raises relative error by 0.169 [0.076, 0.260] and absolute error by 0.073 [0.026, 0.116]. Comparing each policy on its own path lowers absolute error by 0.124, with a pointwise interval on the signed change of [−0.232, +0.004]. The common first frame gives a clear reason for caution about the lock's stricter reversal test. That rule is unchanged.

The new KS eligibility check passed for 66,256 distinct initial fields including all prior KS splits. The exact gate digest is 09f0838cb9dc221b4d850dc41be9cba292185c232eb5ef9d1d85e99a0ac55065. Independent training inputs are being prepared. The regularization development panel completed all 196 new policies and is undergoing trace verification.

## 2026-12-18 19:20 China Standard Time · Identification changes the preferred estimator

The [regularization release](wave10_archive/ridge/README.md) passed replay of 6,272,000 new periods and 62,720 plans. The 48-condition table and 95 contrasts cover all eight tested penalties, including the large negative results. Six public products regenerated successfully. A tenfold increase from the original penalty changes the average validation residual from 0.03384 to 0.03392 and the estimated advantage of carry with the contrast observer by −14.55 [−23.25, −6.62] percentage points. On ordinary recursive feedback, at 10 the jointly refitted model gains 25.38%, while replacing the planner alone gives −36.04%. The latter comparison changes state propagation and covariance together.

Independent KS preparation completed and separate training, teacher and derivative queues started. The [matched decision probes](../docs/WAVE10_KS_ACTION_BRANCHES.md) are exploratory follow-up diagnostics. The first extraction command at da26ffe had no entry point and produced no data. The second, at 5672d6a, stopped when the field error used float64 subtraction instead of casting the original float32 residual before computing its norm. The corrected extraction at fe26e2b uses the original operation order with unchanged tolerance and a fresh output directory. Earlier attempts remain on worker1. These steps concern development replay only.

## 2026-12-18 19:25 China Standard Time · Counterfactual KS plans

The corrected [action audit](../docs/WAVE10_KS_ACTION_BRANCHES.md) passed all 48 trace pairs and the four reproducibility checks. On the same measurements, previous controls, initial optimization point and physical field, swapping the estimator in pH with contrast training raises the average spatial RMS error by 0.0638 [0.0265, 0.0975] at 12 non-initial probes. Six-period cost per period falls by 0.0798 [0.0416, 0.1201]. A larger error and cheaper plan co-occur on 71.07% of probes [37.71%, 89.71%]. With GRU and state training, the intervention raises cost by 0.0305 [0.0015, 0.0749]. The positive decision result also occurs for Free and Linear. All comparisons reuse the same 128 development starts. The 159,744 open-loop plans are diagnostics and add no trials to the ledger.

ControlGym completed 576 dynamics and history fits. Neural observers remain in training. The original five formal families remain sealed.

## 2026-12-18 19:30 China Standard Time · KS inference before access

All 32 physical derivative jobs finished. Efficacy remains sealed. The KS analysis now checks all 103 assignments per block, five horizons, alarm times, untreated pairing, 372 descriptive comparisons and the 32 frozen conjunctions. A separate standard-library reader reconstructs float32 costs from byte planes and checks votes, margins and bounds. The 187-event sensitivity preserves the 155-event publication. The independent exporter also applies the physical and linear mixed derivatives to the actual initial estimation errors in the two orthogonal subspaces. A stale mock lacking the new directional evidence failed its check and was updated to test both presence and omission. All 34 focused tests then passed on synthetic and development inputs.

## 2026-12-18 19:36 China Standard Time · Testing the need for learned feedback

The [training-free KS comparison](../docs/WAVE10_KS_ANALYTIC.md) was fixed in 266821b before the first baseline simulations. It uses identical physical clocks, zero controls and noise, with a 0.6 component bound. Two development panels finished. Independent panels use the same fixed code and share inputs with the KS block study. Keep both independent outputs sealed until both sets of simulations finish. The additional panels do not change the 187-event sensitivity.

The replay command reconstructed 7,118 supplemental jobs from 18 pinned source entries in 41 launch groups and five focused tests passed. The complete simulation assignment now has 39,760 jobs, 30,509 on CPU and 9,251 on accelerators. Completed jobs will be counted from validated manifests only.

## 2026-12-18 19:40 China Standard Time · Stationary KS has an informative low-dimensional sensor map

The [development analytic comparison](../docs/WAVE10_KS_ANALYTIC.md) verified 448,000 periods and rebuilt all eleven public analysis products. On 128 paired starts, the seven-mode observation matrix has condition number 1.50. Interpolation earns 96.01%, instantaneous Fourier feedback 96.83%, Direct 97.25%, and forcing-aware tracking LQR 97.39%. The latter costs 4.870 more than Direct at H50 and 1.478 less at H500. The late-window diagnostic was added after examining the prefixes. Shuffling the Fourier commands across starts preserves effort and removes 65.42 gain points. These findings strengthen the need to distinguish information from feedback and gains from representation learning. The high-gain story alone is insufficient. Independent results remain unopened.

## 2026-12-18 19:44 China Standard Time · Phase panel complete, verification in progress

All five dispatchers closed the 192-job independent phase panel successfully. The additional 128 command interventions began only after this gate. Both KS analytic cohorts have completed their numerical runs. Hold the independent panels for their registered counterparts. The history replay implementation now spans 512 independent pairs across the two matched ridge fits, counts any missing probes and checks its links to the registered trace hashes. The accompanying tests include a deliberately corrupted first observation. All 15 focused replay and history tests passed.

## 2026-12-18 19:53 China Standard Time · Geometry and effort on independent paths

The [registered phase analysis](../docs/WAVE10_PHASE_RESULTS.md) is complete. Regenerating the public statistics from the compressed records reproduced 25 products. The independent sign checker recovered all 1,024 votes on 16,384 distinct task-specific starts, with 18/32 tests passing, all 18 at 32/32 blocks. There were no prior attempts or invalid matched actions. Alignment lifts both flows relative to crossing or negating the recorded actions. The predicted two-to-three-cell boundary fails for the causal Turb rule. A 2.863-point Wiener advantage in Turb becomes −0.665 under instantaneous effort matching. The latter comparison is privileged. The aligned Turb mean of 8.84% coexists with 19.95% adverse paths. All of this is conditional on calibration 42.

The [linear replay](../docs/WAVE10_STOKES.md) covers 186,880,000 arm decisions. Under the same aligned Turb commands Stokes loses 0.122 units per period and the full PDE saves 1.029 at the unshifted hardware position. These quantities compare each controller to its own untreated run. The full-system command substitutions remain sealed until all assigned runs finish.

All six CPU shards reported 850 completed main comparisons apiece with zero command failures. The remaining main, baseline, shift, refit and independent series are still closed to interpretation during execution. The current public inventory covers 7,209 jobs. Worker progress is not used for final sample counts.

## 2026-12-18 20:00 China Standard Time · A test of pathwise convexity

The [signed action audit](../docs/WAVE10_SIGNED_COSTS.md) decoded every aligned and opposite path on both actuator grids, with 16,384,000 stepwise reverse receipts. In Turb at the original hardware position, both signs beat zero on 24.60% of starts. Requiring gains over 1% after allowing for cumulative rounding leaves 22.46%. Jets has no such path at the 1% margin. The average of the two gains remains negative in both tasks. The derivation distinguishes a fixed path from an expected cost, two binary menus from unrestricted planning, and the reported sum from a continuum solution. The exploratory analysis creates no new confirmatory votes.

All 512 quadrature training products were generated and the separate 128 neural fits for the feedback study started on worker1. The first of six KS subspace shards closed. Forty-one focused tests passed. The phase release was verified at 83567bb on origin/main.

## 2026-12-18 20:04 China Standard Time · New signed replay protocol

The [new protocol](../docs/WAVE10_SIGNED_REPLAY_PREREGISTRATION.md) schedules 64 fresh blocks across both flows using half and quarter integration steps. Preserve the same command sequence at both time steps. Exchange commands by a cyclic permutation to distinguish the response to an independent history from the effect of the generator's own feedback. Four new, separate tests count paths where both signs save over 1% at both steps in that very same case. Neither the discovery sample nor this check changes a paper endpoint. All 11 signed-cost and replay tests passed on synthetic inputs before publication.

## 2026-12-18 20:08 China Standard Time · Signed replay sampler and assignment chain

The protocol in 239bac6 and receipt in 9e6a925 were pushed before the input sampler ran. Eligibility f7034a25… checked 8,192 new starts in each flow against 63,280 earlier Turb and 56,416 earlier Jets identities. Five workers began dispatch at 20:05 on the same node. Only input and technical status were inspected. A separate source reconstruction reproduced all 7,182 auxiliary configurations in 42 launch groups with SHA-256 63a802e81fa7b2b7632d79f82832a938bd44e86fcb39429e7b84f84b160b4978. The 7,118 earlier assignments retain the previous digest. Total planned jobs now number 39,824, comprising 30,509 CPU and 9,315 accelerator assignments. No inference count uses these execution numbers.

## 2026-12-18 20:14 China Standard Time · Paused at the investigator's request

No new experiment submissions after 20:10:57. The 23 existing worker1 dispatchers were left to continue their own queues in the background. The investigator requested that the interactive session stop without waiting for them. There is no follow-up monitor or scheduled restart. Do not resume work or launch a missing stage until asked.

The [status-only inventory](wave10_archive/planning/pause_20261218_2014.csv) was collected from 20:13:43 through 20:13:57. Among the 25,707 internal and 7,182 supplemental assignments, 19,354 had completion markers, 283 had active markers and 13,252 had not started. These are moving scheduling counts. They exclude the earlier 6,215-job development archive and 720-job crossed external study. Some unstarted assignments already belong to running dispatchers. Each row hashes the compact JSON list of sorted (experiment ID, observed status) pairs. This inventory does not evaluate outcomes or certify completed studies.

* Running batch names at the stop request were `cgLearners18`, `coreGpu18`, `cpuBridge18`, `fluxDose18`, `fluxMain18`, `fourFinal18`, `harmonic0H18`, `harmonic1H18`, `ksbTeach18`, `ksbTrain18`, `ksSpace1H18`, `ksSpace2H18`, `layoutCPU18`, `nextGpu18`, `repStreams18`, `returnLearn18`, `shift0H18`, `shift1H18`, `shift2H18`, `shift3H18`, `shift4H18`, `shift5H18`, `signedFresh18`. The production tree is `/home/user1/projects/PDE-WM-wave10` on worker1. Check `outputs/wave10/logs/<batch>_worker1.exit` and the corresponding argument and log files before considering a restart. Do not duplicate active jobs.
* When explicitly resumed, first verify full closure before exporting flux, crossflow and signed replay. The signed replay exporter and tally are staged for later verification on the actual data. The signed checks ran on artificial paths only. The earlier phase and development crossflow audit rebuilt 37 products. The phase archive is independent of the open signed replay.
* Still outside the submitted queues are KS subspace shards 3–5 of 6, harmonic CPU shard 2 of 3, replica FIR and evaluations, feedback-study fits and evaluations, independent ControlGym evaluations, and KS FIR, feedback and evaluation. Preserve the held-out result gates, input hashes, configurations and earlier attempts. The independent KS analytic results remain sealed with the paired KS study.
* The integrated manifest, final paper report, paper and independent final review are pending. No final scientific decision has been made from unfinished cohorts.

## 19 December 2026, 15:42–15:56 CST. Resumed on worker1

All 23 dispatchers left at the pause recorded exit code zero, with no failed assignment in those batch logs. The status-only inventory at 15:42:24–29 had 26,274 completion markers and 6,615 unstarted assignments in the protected and supplemental queues. Only worker1 was used after resumption. All eight devices were initially idle. The pinned CPU shards, independent ControlGym and KS evaluations, 352 replica fits and 32 KS fits were submitted. The 96 learned main panels and 96 fixed panels run on disjoint alternating recipe indices. The geometry studies and 64 feedback fits joined the queue, followed by the 192 feedback evaluations. No training policy or configuration changed.

Three closed supplements passed export and an independent rebuild of 31 distinct products including the new work audit and four plots. Local statistics use sequential MKL to avoid loading two Windows OpenMP runtimes. The first flux summary stopped at that conflict. A fresh run and a second reconstruction passed, with no skipped computations. The four relevant test modules passed 27 tests.

* [Refined-clock replay](../docs/WAVE10_FLUX.md) covers 172 assignments. Jets multiple-jump pH had 50/96 physical alarms and −1289.47% mean H500 gain at the higher ceiling. The quarter action removed alarms but left −148.23%. All 96 Turb GRU paths had favorable start-state and unfavorable integrated work under multiple jumps.
* [Four-corner replay](../docs/WAVE10_CROSSFLOW.md) closes all 136 assignments. At displacement three the Jets reversal recurs at both positions, while the developmental Turb reversal at actuator four disappears. These are dependent comparisons on earlier starts.
* [Two-clock signed replay](../docs/WAVE10_SIGNED_REPLAY_RESULTS.md) covers 64 fresh blocks. Both Turb events reach 31/32 wins. Neither Jets event qualifies in any block. The 591 own and 712 shifted Turb joint successes occur alongside negative mean returns for both shifts. The small marginal change in event frequency hides low agreement of individual hits across integration schemes.

The partial release census includes 7,573 unique jobs. This figure counts only exported records. The large internal, independent KS, feedback and ControlGym block series still have outstanding assignments. The final release census and family-wide sensitivity remain pending.

At 16:01 CST the [reporting plan](../docs/WAVE10_EXECUTION_PLAN.md#reporting-plan-while-the-protected-panels-are-running) fixed the display of all twelve primary contrasts and the three original external questions while those independent panels were still running. The signed replay extends the multiplicity sensitivity to 191 tests. No endpoint, analysis population, implementation or decision rule changed.

## 19 December, 16:17 CST. Original Jets transfer protocol

The [frozen transfer diagnostic](../docs/WAVE10_PERSISTENCE_PROTOCOL.md) addresses a gap in the single-dataset original Jets study, where the zero reference itself had invalid outcomes. The new design uses earlier switching-Jets observers with no changes in their weights or action law. New starts are shared across a phase-by-amplitude intervention at three physical resolutions, with fully online feedback. There are 96 additional assignments, separate from all earlier registrations. No new inferential family or replacement primary estimand is introduced. Three small native-solver and assignment tests passed. No protected outcome was used to select treatments.

The independent manuscript join also passed three artificial tests, including altered denominators and ties. The first Windows suite run had 571 passes and five process errors in historical shell tests. A Git Bash rerun is in progress. The ICML 2027 example compiled with the official template and Tectonic.

## 19 December, 16:26 CST. Persistence gate and reproducible assignments

The certificate `12a70f7c7be543f8c64dacbd8176f4cfd39592c5407b473e905a3c0968d06b95` separates 8,192 new original-Jets starts from 65,736 earlier starts. After the first exact assignment exited successfully, the remaining 95 were dispatched on worker1. A replay of all 20 supplemental revisions preserved the previous 42 ordered groups byte for byte and appended one. The [replay instructions](../docs/WAVE10_SIMULATION_REPLAY.md) now cover 32,642 + 7,278 = 39,920 unique jobs. The release checker also links the 160 transferred fit identities, including anchor and stream hashes, to their original training records. The integrated count is a target until final export.

The 15 replay and table tests passed. The partial release inventory validated all 7,573 published jobs at this checkpoint. Windows selects an unavailable WSL launcher for historical Bash tests. All 21 tests from the affected files passed on worker1 with Unix line endings, now explicit for shell scripts. All 192 main independent evaluation panels and 64 geometry jobs have completed. Other registered panels are pending and the protected outcomes remain unopened.

## 19 December, 16:30 CST. Frozen transfer analysis before inspection

The new extraction code requires all 96 assignments, checks the hash of every input and frozen source, and re-audits all periods against the saved metrics. Public recomputation uses the exact unrounded JSON cost vectors for each start. A missing denominator, a missing controlled score and an alarm are separate quantities. Paired intervention records track both newly failed and rescued starts. The interaction has no single origin or destination, so only its signed difference is reported. Eighteen transfer, replay and reporting tests passed, including missing-denominator and reversed-direction cases. End-to-end checks will follow production.

## 19 December, 16:36 CST. Historical and external contrasts prepared for reporting

Four [evidence tables](wave10_archive/evidence) bind 30 separate archive and CPU reproduction rows, six historical reconstruction rows, all 36 matched fixed-filter contrasts over three horizons, and all nine original ControlGym questions. The historical aggregate alarm rates retain their missing confidence limits. With the pH predictor fixed, Turb gained 4.64 points from the filter change at H20 in development. At H500 the difference was 1.52 points with an interval of −1.19 to 3.84, and both arms lost against zero. This leaves generalization to independent fits open.

Twelve targeted tests passed. The command `python scripts/reproduce_wave10.py --partial --statistics --only evidence` rebuilt four files and checked existing sign ledgers. The full isolated Linux suite is running. No new primary outcome was opened to choose these rows.

## 19 December, 16:46 CST. Independent solver protocol

The complete Linux checkout at `989760d` passed 586 tests and 147 subtests. A smaller staging archive had omitted four public input files, causing 16 missing-file errors and two skips. The full Git checkout fixed that testing setup. No tests were weakened or removed.

The [spatial resolution protocol](../docs/WAVE10_RESOLUTION_PROTOCOL.md) was written after seeing the signed interventions. It checks a specific residual concern, the common spatial approximation of the two original clocks. The new implementation uses independent complex128 Fourier dynamics and RK4. An artificial timing check ran on one accelerator. Seven numerical and assignment tests passed locally, including direct convolution, an analytic solution, convergence, effort timing, nonfinite outcomes and donor indexing. There are 192 new open-loop replays of a fixed subset, with no new confirmatory tests. No trajectories from the new solver have been used for scientific selection or evaluation.

## 19 December, 16:51 CST. Signed source trace checks and launch

The new input certificate `ac750979f14e2f3406a22eb1d19c22f6e6b1ba161ee76adad9b60cac6bb12a45` binds 64 earlier traces, the signed action vectors, initial fields, external input schedules and nested Fourier coefficients. After publication of source and settings, worker1 launched all three solver settings across the eight devices. The final export must verify those private trace identities against the original public signed ledger again. No new solver outcomes were used to write the summaries.

The [full assignment replay](../docs/WAVE10_SIMULATION_REPLAY.md) preserved the previous groups byte for byte and regenerated 7,470 supplemental jobs from 21 revisions. The complete plan contains 40,112 jobs including all inputs and fits. The partial index still refers to the public development phase. Fifteen replay checks and nineteen numerical and analysis checks passed, with overlapping test files. The three KS shards of 427, 426 and 426 jobs have now closed cleanly.

## 19 December, 16:58 CST. Independent primary table reader

A [separate NumPy-only reader](../paper/wave10/review) uses paired raw costs and first alarms to regenerate the twelve primary estimates, their two interval levels, tail summaries and exact independent votes. The independent implementation of the crossed resampling matches the production implementation on a synthetic balanced array to 1e−12. Two additional tests verify the treatment of ties, alarms and nonfinite values, preserve singleton fixed controls and reject duplicate or mispaired inputs. The [builder](../scripts/build_wave10_review_packet.py) will verify the full comparison and risk rows before packaging. No archive of held-out endpoints is claimed yet.

## 19 December, 17:04 CST. Prior art for the manuscript

Checked the plan selection bound in [You et al., Eq. 3](https://arxiv.org/pdf/2607.10362#page=3) and the scope of the two signed menu comparisons. Accuracy restricted to the plan chosen by the surrogate does not control regret. [Related work](../docs/WAVE10_RELATED_WORK.md) includes an explicit two-action example and bounds the proposed contribution relative to prior nonlinear control theory. The [working bibliography](../paper/wave10/references.bib) separates preprints from archival publications. The active eight worker1 batches have no reported process failures. No partial efficacy summaries were used.

## 19 December, 17:15 CST. Exact threshold for the forced two-mode construction

The [proof and checks](../docs/WAVE10_THRESHOLD.md) classify existence of unbounded forward trajectories, including the neutral boundary where every trajectory approaches a two-cycle or fixed point. At fixed skew coefficient 10.02, damping and vertical input 0.02, and the same initial pair (3,1), the FP64 recurrences have energies 0.50, 5.00 and 136.07 at 65,536 model steps for nominal h of 0.1, 0.2 and 0.4. The general energy bound is sharp at twice the critical forcing for a fixed step. We checked fitted anchors and production solves at selected states, exact fractional algebra for the drift and additional numerical initializations. Eighteen applicable tests passed. The [six-case record](wave10_archive/theory/threshold.json) is regenerated by the theory suite. This is a synthetic result about the predictor in the cell. It neither estimates a critical step for a learned PDE policy nor changes a physical clock.

The verification of the earlier 32,889 pending assignments found 31,764 completed with matching configurations, 141 active and 984 waiting at 17:14. The 408 harmonic-array CPU controls and 96 withdrawal jobs have all completed without reported process failures. The remaining layout jobs keep the internal outcomes sealed.

## 19 December, 17:23 CST. KS export repair after job closure

All 2,528 independent KS feedback and evaluation assignments closed with process success. The first KS archive writer stopped at serialization with an AttributeError. The key rows holds an integer sample count in all 96 stochastic observer fits and 32 FIR fits. In 32 feedback records it contains a mapping of trajectories. The unmodified evaluation records hold single trajectories by horizon. The exporter now passes only the two simulation phases through the shared trajectory codec, preserving fit metadata as JSON. Four synthetic round trips exercise both counts and both trajectory schemas. No treatment, scorer, training program, input, task or threshold changed. The first partial export and stderr remain on worker1. A separate validation of all traces is still required. The independent known-physics companion and the internal trace extraction closed successfully.

The Linux checkout at d029119 passed 604 tests and 147 subtests with one warning, before this serialization repair. The theory-only reproduction rebuilt all seven products.

## 19 December, 17:30 CST. Primary outcomes released

The [full primary table](../docs/WAVE10_INTERNAL_RESULTS.md) reports all twelve comparisons. At 500 decisions C saves 97.23% in KS and 52.16% in Jets in the crossed panel. Its four Turb differences are unavailable after one invalid controlled cell. A different failure in the independent zero branch prevents an unconditional relative mean there. With a halved integrator step, mean crossed Turb C gain is −19.28%. C beats zero on 32, 32 and 0 of the 32 independent blocks in KS, Jets and Turb. It beats D on 9, 20 and 11 respectively. The three prespecified Turb reversal events have 31, 31 and 30 valid wins. Each has zero wins in KS and Jets. These findings favor a mechanism and evaluation paper.

Verified all 225 core archive files and 32,642 jobs plus 162 protocol entries after transfer. A Linux implementation and a separate local recount verified 1,696 events and 53 internal tests. Additional numerical flags changed zero vote totals. The compact reader initially rejected a JSON null in an untreated list. Explicit conversion of both lists to floating arrays preserves the null location. A new regression checks this behavior and rejects mismatches. The extracted NumPy-only reader then matched all twelve primary and risk rows using 20,000 draws. The 952,174-byte local packet has SHA-256 dc5c32425b1fa2f49c560153c33a7a95fcc30b150ac75c6c42c25b718912d6a9. Regenerate it with [the builder](../scripts/build_wave10_review_packet.py). The combined manifest with all supplemental jobs will follow their separate releases.

## 19 December, 17:40 CST. A fixed follow-up on the one-period veto

The [new protocol](../docs/WAVE10_VETO_PROTOCOL.md) is motivated by the unsealed Turb reversal. It cannot change the original 40,112 assignments. It uses 192 additional numerical diagnostics and 4,096 new starts across the two flows. A privileged oracle can discard any proposal that would raise true one-period cost and carry the chosen successor directly into the next decision. Five proposal sources, three independently integrated solver settings, two withdrawal times and a stage work balance distinguish the roles of information, immediate cost and future paths. These will be descriptive sensitivity checks only. Nine local veto and spectral tests passed before drawing these inputs.

The KS exporter repair passed on all 3,296 source assignments. A diagnostic at matched states, downstream of this validated study, caught floating-point cancellation in the expanded sum of squared errors. Exact rational evaluation of the offending sample yielded zero residual. The affected diagnostic must be rechecked before use.

## 19 December, 17:48 CST. Forcing persistence and the revised KS audit

All 96 Jets transfers closed on the first attempt. The trace audit and local reduction include 294,912,000 periods. At fixed forcing, the nominal reference has 966 invalid trajectories and C has 1,144 out of 8,192. Refining the step removes all observed failures in these transfers. It leaves C at −15.09% for the original stationary load and +53.35% under phase-only jumps at quarter step. The same mean sign pattern occurs for all five intervention rules on both refined clocks. [Results and limits](../docs/WAVE10_PERSISTENCE_RESULTS.md).

The rerun of the matched KS branch audit reached 512 of 512 pairs after preserving the original floating comparison and verifying its exceptions against exact input fractions. No original action or metric was adjusted. The later veto preflight found 73,928 earlier Jets hashes and 71,472 Turb hashes, then checked 4,096 distinct new starts. All eight worker1 cards began processing the fixed 192 diagnostic assignments.

## 19 December, 17:52 CST. Independent KS blocks and analytic feedback

The [KS block report](../docs/WAVE10_KS_RESULTS.md) covers 3,296 registered assignments, 32 independent analytic panels and the 512 downstream matched probes. Five exact events pass within the family of 32. Four survive the broader correction. All four concern FIR under comparison with four MPC models at once. A pH/C zero-complement reversal passes at 26/32 within its family. No carry reversal or planner-only interaction passes. The separately designed analytic benchmark gives tracking LQR a +0.207 point late advantage over D after an early deficit. Its stronger physical prior is disclosed.

Of 3,407,872 branch probes, 514 are unavailable in one Free/S block. The figure shows that gap. No incomplete average is filled. A 159-site exact recheck passed and the direct squared errors were preserved. Extreme finite errors remain in the analysis.

## 19 December, 18:02 CST. What must happen if the stage veto loses?

A strict decrease in realized single-period cost relative to the local zero alternative need not beat the untreated path. A [first-loss condition](../docs/WAVE10_STAGE_ORDER.md) identifies a necessary reversal of two fields' energy order under a shared untreated step. We recorded this supplementary accounting while the 192 diagnostic assignments were still running. It does not add any event to the directional families. Tests on a contractive linear example, tampered stage ledgers and synthetic Fourier rollouts check the witness and the additional independent verification. All 15 selected tests passed. No efficacy outputs from the veto study were inspected.

The independent Linux copy of f77fda5 passed 615 tests and 147 subtests. The additional veto source and all 192 configurations also reconstructed from the pinned publication. Use the separate `--with-veto` option with the auxiliary simulation replay to retain the original plan digest.

## 19 December, 18:23 CST. A sharp result for locally improving impulses

The [actuator-image criterion](../docs/WAVE10_STAGE_BOUND.md) characterizes when every locally admissible sequence beats or ties zero under an affine finite-horizon model and unrestricted initial states, given reachability. For periodic viscous shear flows it reduces to a single absolute frequency. A bounded scalar pulse attains the sharp two-period loss bound. The exact first saving is 0.002384 and the two-period excess is 0.00764725. The same pulse loses at every horizon from two onward. The independent spatial validation used two grids and three time steps. Eighteen local tests passed. Rollout policy improvement, the quadratic cost difference identity and the S-lemma are cited as prior work.

Linux at f77fda5 rebuilt 72 products and the associated audits over nine suites. The dry run at 36f05b6 reconstructed the original 32,642 core and 7,470 auxiliary assignments plus the new 192 from the published revisions. This checks the execution plan without training models again.

## 19 December, 18:32 CST. Rebuilding across operating systems

Two clean Linux executions gave identical hashes for three synthetic tests that differ numerically from their Windows CPU versions. [Both fixtures and the observed differences](wave10_archive/runtime/README.md) are preserved. The CPU builds also differ at the seventh significant digit of an actuator Gram entry. Recomputing both sets of ceilings on all 1,810,499 finite E4 transitions changed no alert, time or count. CSV arrays now receive the same elementwise checks as JSON arrays. The numerical tolerance for empirical comparisons is unchanged. Seventeen regression tests passed. The first Windows check rebuilt 18 diagnostic products. Six more Linux suites through signed replay rebuilt 39 products.

## 19 December, 18:38 CST. Independent external replication

All 2,112 [ControlGym assignments](../docs/WAVE10_CG_RESULTS.md) completed without a retry. Ten tests passed. An independent standard-library implementation recovered all 1,728 block events. Seventeen of 54 directions cleared the original family threshold. On Burgers the direct observer D beat the half-gain linear comparator in 29/32 blocks. It lost all 32 on Allen–Cahn. On external KS it won 28/32 against that comparator while averaging −0.34% against zero, with a descriptive 95% interval [−3.11, 1.99]. The Free and low-rank Free KS gains remain unavailable, with 30 and 34 invalid trajectory costs. The expanded alarm definition changes two directional counts and no passing result.

A clean Linux copy also rebuilt 57 products across eight suites including the earlier ControlGym study, and 65 more across phase, the return pilot, substep, flux and development suites. These are comparisons of archived statistics. The full release and final return study still require separate checks.

## 19 December, 18:51 CST. Intervention audit and a corrected label

[The CPU packet](../scripts/build_wave10_path_packet.py) rebuilt 554 summary rows from 116 arrays, then repeated the checks from the extracted zip in isolated Python with NumPy only. The rows include nine withdrawal and four signed hypotheses. The remaining rows are descriptive. Endpoint sums, first alarm times and invalid paths are retained. This does not audit training or any unrecorded field. Five tests cover threshold ties, incomplete blocks, adverse prefix timing, strict majorities and intersections on the same starts.

A reporting error was found in [the internal note](../docs/WAVE10_INTERNAL_RESULTS.md). Extending Jets control from 50 to 250 saves **19.70** points in total. The previously quoted 19.42 points were the downstream component alone. The immediate contribution is 0.28. The underlying withdrawal file and all tests are unchanged.

A fresh Linux checkout rebuilt 27 diagnostics including all synthetic comparisons after the platform fixes, then all eight independent ControlGym products at d4f2efe. The English draft compiles at six main pages before including the outstanding interventions.

## 19 December, 18:59 CST. A single-probe greedy controller

[Analytic result, proof and examples](../docs/WAVE10_GREEDY.md). For an unforced positive self-adjoint strict contraction and one actuator with strictly positive effort weight, a sufficiently long finite evaluation guarantees the exact one-step minimizer is no worse than zero for all initial states exactly when at most two rates are active. Every fixed finite horizon of at least two admits some two-rate failure. The infinite cost is always weakly lower. One two-mode example loses from 245 through 1,030 (−3.795% at 500). Another with three modes loses from two onward and ties in the infinite sum. Both fit the box and use a single exact point observation on a shear subspace. This statement does not apply to general forced, noisy or saturated control.

Twenty-four tests passed. Separate, nonlinear RK4 calculations on two spatial grids agreed on all 1,200 and ten tested signs, respectively. The remaining tails are certified analytically. Earlier experiments, their denominators and their directional families are unchanged.

## 19 December, 19:04 CST. Offline reproduction

The Linux clone at 8826f2a rebuilt twelve theory products and passed all 29 new checks. The independently generated intervention packet had the same 116 raw NumPy arrays and identical reference CSV on Linux and Windows. Its old ZIP headers and sort order were platform-dependent. The [offline builders](../docs/WAVE10_REPRODUCTION.md) now normalize both. Six packet regression tests passed. Fresh local builds passed isolated reader runs for all twelve primary comparisons, all primary risk rows and the 554 intervention rows. The calculation requires only NumPy after extraction.

## 19 December, 19:15 CST. Independent integration and spatial resolution

A clean clone at cbe1f9c produced byte-identical primary and path review bundles under Linux and Windows. The SHA-256 digests begin with e1d733d4ae23 and 17932fc2dc17. Both readers passed.

All 192 [resolution assignments](../docs/WAVE10_RESOLUTION_RESULTS.md) closed before release. The preflight, parent links and command comparisons passed. There were no retries, missing scores or numerical or physical alarms. Changing RK4 cutoff from 21 to 42 at fixed step changes the Turb original H500 count from 444 to 445 of 2,048. This net change of one hides 328 lost and 329 new hits. Only 17 starts clear both sign thresholds across all five schemes. The same exercise with transferred commands yields 27. The earlier signed study keeps its full sample and original four tests. The new comparisons are descriptive and add no starts.

## 19 December, 19:21 CST. Exact forced-control result

The [bounded-input analysis](../docs/WAVE10_FORCED.md) gives necessary and sufficient conditions for true one-step minimization to dominate zero under every additive drive. On a forced single-mode viscous shear it strictly improves every local decision but gains +29.49% at H20, −17.12% at H500 and −20.50% in the long-run average. Exact costs reverse for good at decision 75. Two independent grid resolutions gave no prefix sign mismatches over 3,000 comparisons. With the forcing values hidden, a causal constraint retains the ability to return to the untreated trajectory and gives +16.118% at H500 under every allowed point-sensor error. An interval proof covers the full specified proportional family from the start and after the same three preliminary zeros. Both upper bounds are below 15%. The extra error penalty makes no difference to these trajectories. The causal implementation was corrected to use the previous occurrence of the same phase and checked against separate interval recurrences. All 56 tests across the three local-decision modules passed. No empirical study or registered endpoint is replaced.

## 19 December, 19:32 CST. Numerical transfer protocol

The clean Linux checkout at 840fafe passed all 56 local-decision tests and reconstructed all 27 products in the theory and resolution suites. The anonymous working draft compiles with the added proofs and matched resolution table. The [shear rotation protocol](../docs/WAVE10_SHEAR_PROTOCOL.md) is a separate numerical test of the forced theorem's assumptions. Its 24 assignments share the same deterministic drives and 32 measurement error histories. There are no training draws or new independent flows. A full three-step bounded planner and a constant-gain comparator are included. Eighteen development tests passed, including separate constrained optimization, an independent rational causal controller, no-advection checks and deliberate timestamp and command corruptions. No assigned interacting run was opened or used for design.

## 19 December, 19:38 CST. Transfer execution and reproducibility

The 24 assignments were pinned at 8cf2b3a against source b1ea544. Worker1 independently matched the source, noise, inputs, labels and assignments before starting. The 32 noise sequences are shared across all conditions. An independent reconstruction uses the full command convolution, checks three-step first-order conditions and re-accumulates actual field and effort charges. The release path now includes a separate rotation receipt and the replay command recovers all new configurations without changing the 40,112-job fingerprint. The 46 tests covering the new experiment, aggregation, registration, replay and related release checks passed locally. All three active GPU studies remain sealed.

## 19 December, 19:47 CST. Reconstructing the examples

A separate [standalone arithmetic checker](../paper/wave10/review/check_shear.py) reproduced both autonomous examples, the cyclic forced response and the exact noisy-observation comparison with no imports from this project or third-party packages. It advances the controlled state directly and retains a lower bound on action effort. It certified the 15% comparison with 2,209 and 1,324 rectangles respectively for immediate and delayed starts. The anonymous TeX archive rebuilt in a fresh directory with matching extracted text on every page of the interim draft. On Linux at 23ab93f, 46 rotation and release tests passed. The original 32,642 assignments, 7,470 supplements with the unchanged fingerprint, 192 veto diagnostics and 24 rotation diagnostics were recovered from their pinned revisions without dispatching any simulations.

## 19 December, 19:52 CST. Does the missing endpoint determine the direction?

A [post hoc bound](../docs/WAVE10_COMPLETION.md) leaves the primary Turb means unavailable. Even the most favorable completion of the single missing gain in each panel leaves C below −19.38% and −18.71%, respectively. Every method still has a negative mean in every dataset or independent block. An unrestricted change from the observed gains to perfect scores would have to touch at least 181/1,280 or 1,079/8,192 starts for C to achieve a positive mean. The calculation keeps fits sharing a start together. It cannot predict a rerun on another solver. The 39 raw shards and a separate NumPy-only read of the anonymous packet gave identical values for all 24 rows. All 26 targeted completion, primary packet and reproduction checks passed.

## 19 December, 19:57 CST. Shared denominator and paired bounds

Conditioning on the recorded H200 prefixes tightens inference about the two invalid ratios in [Turb](../docs/WAVE10_COMPLETION.md). Over all nonnegative suffix costs with finite totals, C minus D is at most −1.593 points in the crossed study and lies inside [−1.318, −1.308] in replication. In the independent study C minus S and C minus FIR remain positive. The crossed differences with S and FIR are unbounded below. No registered means were filled in. The two readers produced the same paired CSV, a separate 50-digit direct summation checked all eight ranges, and all 30 targeted checks passed.

## 19 December, 20:05 CST. Interim report and independent audit guide

The [interim report](wave10_analysis_report.md) was regenerated and checked against the published ledgers. It contains 29 tables, 11 figures and 39,728 assignments represented by released manifests. It does not infer the remaining study outcomes. The [claim map](../docs/WAVE10_CLAIM_MAP.md) separates registered contrasts, later interventions, mathematical limits and threats to validity. The [external review guide](../docs/EXTERNAL_REVIEW_BRIEF.md) preserves its earlier version below the current guidance. All 199 local references across five updated entry points resolve. The Linux audit at 5585fad rebuilt seven evidence products, including both sensitivity tables and the prefix records. The eight dependencies in the new [Linux requirements](../requirements-wave10.txt) match the numerical environment. The complete replay plan includes both follow-ups.

## 19 December, 20:10 CST. What changes with the size of a block?

For Turb the [strict majority calculation](../docs/WAVE10_MAJORITY.md) gives 7,428 observed reversals in 8,192 assigned starts. In every subset with 71 or more starts a majority is guaranteed, because no fitted block has more than 35 starts outside the observed reversal set. For those subset sizes only including the one invalid reference can prevent qualification. The probability over the existing blocks is exactly 1 − m/8,192. The [joint margin grid](wave10_figures/majority.png) also shows the limitation. No reversing start has local savings above half a percentage point. The check is post hoc. Both input routes gave identical CSVs, and 26 targeted tests passed, including exhaustive enumeration for small groups. On Linux at a9d2d75 the published report reproduced, all 736 tests and 147 subtests passed, and the statistical rebuild started.

## 19 December, 20:18 CST. Counting the supervised data

The [training audit](../docs/WAVE10_METHOD_DESIGN.md) verified all 888 training continuations and 759 primary fits at the nominal settings. The 111 dataset and task combinations yielded 43,874,304 candidate training labels, including terminal states. The original loss mask excluded 4,078 labels at or after an alarm, with the same count and stream for all four primary methods on the corresponding data. This excludes no test trajectory. The phase, coefficient, anchor and continuation identities were checked at fit and deployment. All 26 training, report and reproduction tests passed. The report now includes six rows separating tasks and panels.

## 19 December, 20:28 CST. A fixed plant and every finite horizon

The [coefficient proof](../docs/WAVE10_HORIZONS.md) strengthens the single-input result. With three or more active positive decay rates, every chosen finite horizon from two onward admits a losing initial state with the plant and penalty held fixed. With exactly three, the savings form has inertia (2, 1, 0) on the active space. The initial state can depend on the horizon. The earlier separate example still supplies one fixed losing state. The analysis cites the prior rank-one resolvent pairing and uses a real-root argument for the signs of the odd leading sections. A [standalone rational implementation](../paper/wave10/review/horizons.py) matched all entries of 57 cost matrices to independent trajectory calculations. All 58 related tests passed.

## 19 December, 20:37 CST. A sharp quantitative control comparison

For unforced self-adjoint nonexpansive systems with unrestricted true one-step minimization, the supremum of extra cost over zero treatment is [29.84256075%](../docs/WAVE10_RATIO.md), jointly over positive-reference systems and horizons. A sequence of unit effective actuators on two viscous shear modes approaches it at fixed positive effort weight. A separate H500 construction has 26.236914% excess. Integer intervals and Fourier integration at 256 and 512 transverse points agree. The 44 ratio, horizon, report and reproduction tests passed. An earlier Linux statistical rebuild at a9d2d75 reproduced 292 products in 1,326.9 seconds. At ca5a4f6 the expanded evidence and theory suites reproduced 30 products in 130.3 seconds.

## 2026-12-19 20:40 China Standard Time · Finite-horizon checks

Outward-rounded rational intervals now certify the sign at every prefix through 2,000 for the fixed two-mode illustration. The one-step improvement is always strict. Cumulative control loses at exactly 208 through 1,202 within the checked range. The initial condition is fixed throughout. The 256-point Fourier replay agrees at every prefix. All 20 ratio and report tests passed. Worker1 has completed 91 of 192 return jobs, 98 of 192 veto jobs and 18 of 24 shear jobs without a job failure. No interim treatment results were used.

## 2026-12-19 20:51 China Standard Time · Sharp finite-horizon bound with transport

For unforced nonexpansive linear maps, exact radial optimality and nonnegative quadratic effort imply a worst-case ratio of (H+1)²/(4H) to untreated cost. A dissipation decomposition covers all stages including clipped control. The classical single-projection Kantorovich factor also bounds the full sequence. An invertible cyclic example at positive price reaches 125.4942 at H500. A separate high-frequency advected shear gives 102.4758, compared with untreated cost 0.00005009. A full-field calculation and point measurements on two grids agree. The report now contains 30 tables and 14 figures. All 71 transport, ratio, reproduction and report tests passed. The distinct interacting shear study finished all 24 assignments without job failure and passed export. The other two experiments remain sealed.

## 2026-12-19 20:59 China Standard Time · Interacting shear closed

The 24 locked jobs completed without a retry and passed a full-trace export audit. At 500 decisions with noisy point readings the ordinary reset rule trails the nominal planner on parallel backgrounds and leads on transverse ones at all three nonzero amplitudes and three solver settings. The no-advection control restores the parallel order. A spatial refinement changes the sign of a small noiseless contrast. At the middle amplitude the post hoc matched change in the gap is 9.637 points [9.240, 10.047] on the fine solver. Uncertainty covers noise only. The archive includes all 13,920 policy summaries, 17,680 original paired rows and 1,080 post hoc interactions. An extracted NumPy-only packet reproduced every interaction byte for byte. The partial index now accounts for 39,728 core and supplementary records plus these 24, with the return study and veto still running. The report contains 31 tables and 15 figures. The 46 report, shear and reproduction tests and three additional interaction tests passed.

## 2026-12-19 21:11 China Standard Time · Margin extension and diagnostic design

The finite-horizon analysis now includes intermediate local margins, explicit deficit terms, nonlinear Lipschitz free maps and the weaker norm-only assumption. At unit margin the sharp factors for unforced linear contractions, origin-preserving nonexpansive maps and norm-only control are (H+1)²/(4H), H²/(2H−1) and H, respectively. A fixed-price, three-dimensional piecewise-linear example costs 245.3202 times untreated at 500 and is verified using exact fractions and a PyTorch implementation. All 44 related tests passed. The 34-page anonymous draft at the preceding stage reproduced from the source packet in a clean directory. The Linux rerun of the previous theory and rotation release verified 29 products and reproduced the noise audit packet byte for byte.

Before either protected return or veto outcome was examined, a separate [finite-action experiment](../docs/WAVE10_MARGIN_PROTOCOL.md) specified 192 assignments. It reuses the first 16 inputs of each complete veto bank, the same fitted models, two proposal sources, matched amplitude scales and three solvers. It adds no independent starts or tests. It will compare three local margins and a privileged next-period continuation. No outcome is used for scheduling or tuning.

## 2026-12-19 21:16 China Standard Time · Margin implementation

The finite-action implementation propagates all five proposal scales from each current state, stores the independent field charges and displacement energies, and compares the same-state immediate and next-period criteria on both eligible histories. Only continuation can use a future load for control. The immediate diagnostic's missing-value behavior and input precision are explicit before locking. On independent short examples, changing the second load left every first immediate command intact. A separate one-path CPU replay verified each of the five alternatives and all second advances on both proposal sources against the batched layout. All 11 implementation tests passed. No assigned margin output has been seen.

## 2026-12-19 21:27 China Standard Time · Locked analysis and lineage

The [separate registration](wave10_archive/planning/margin_lock.json) identifies source e137584. Each of the 64 full parent banks passed the preflight before dispatch. The eight-card run is in progress. The NumPy audit independently reconstructs the feasible set, both objective minima, assessed fees, first alarms and every prefix on synthetic data. The full synthetic inventory exercised 24 paired comparisons, three schemes, both proposal sources and the published figure layout. Tampered command, parent, subset, checkpoint and missing-value tests are included. All 56 tests in the related suites passed. The historical source command recovered 192 veto parents and 192 children with identical configurations on every shared input. The complete simulation plan now covers 40,520 jobs. The analysis report counts only released jobs. No protected outcome was used in this development.

## 2026-12-19 21:36 China Standard Time · General local margins in the analysis

The [analysis](wave10_analysis_report.md) now separates the three different sharp factors for the classes of unforced systems. An expanded anonymous appendix with both proofs and a fixed positive-price example was rebuilt from a fresh extraction. All 36 pages matched in text with eight main pages. The related 35 local tests passed. A clean Linux checkout at 1ed6628 recovered all 40,520 planned assignments, verified the current released subset of 39,752 jobs and rebuilt 24 theory products. Both full runs passed 831 tests and 147 subtests. The sole warning is a dependency importing a deprecated Python module in the ControlGym smoke test.

A related mathematical question suggested by the forced one-step setting is whether a fixed, longer receding horizon can suffer a large loss even with one smooth mode and an exactly known steady drive. This question is addressed separately from the locked numerical experiments.

## 2026-12-19 21:46 China Standard Time · How much preview does an exact planner need?

The [steady forced shear](../docs/WAVE10_PREVIEW.md) gives a counterexample with one spatial frequency, one constant force and a fixed actuator price. On its 500-period member the one-step optimizer saves strictly at every decision yet costs 182.766 times the equilibrium reference. The ratio remains above 180 under the stated small perturbations of the initial field and the probe. Exact integer elimination and outward interval arithmetic checked all prediction lengths from 1 through 500 and enclosed every future planned action below the unit cap. The shortest beneficial fixed preview is 43, the best is 50, and executing a single 500-step plan improves more than any of these repeated fixed-length plans. Two grids and four time steps reproduced the point-feedback case. A direct dense quadratic program cross-checked ten prediction lengths.

The family varies drift and viscosity with H. For fixed m the ratio grows linearly. At m proportional to sqrt(H) a hyperbolic cotangent gives the limiting cost ratio. This statement concerns that family only. The [prior work comparison](../docs/WAVE10_RELATED_WORK.md) distinguishes known economic MPC terminal corrections from the quantitative comparison here. All 15 dedicated tests and 10 report tests passed locally. These are analytical validation products with no extra fitted models, simulator jobs or hypothesis tests.

## 2026-12-19 21:50 China Standard Time · Long-horizon precision check

At 3a6ffa7 the Linux rebuild of the asymptotic illustration differed from Windows in an H=100,000,000 relative error by 1.17e-9. The finite H=500 exact arithmetic checks were unaffected. The long-horizon archive now uses 60-digit decimal arithmetic in rescaled variables alongside a double-precision check in the original coordinates. Independent 90-digit calculations agreed with the new values at the tested lengths. The release tolerances are unchanged. All 26 local preview and report tests passed.

## 2026-12-19 22:03 China Standard Time · How large can a reversal be under common forcing?

A [sharp comparison](../docs/WAVE10_DRIVEN_BOUND.md) handles an arbitrary common drive when the free map controls the distance between the two histories. The extremum at a prescribed local saving margin and displacement charge reduces to two coordinates and at most one quarter turn. With the full margin the extremal rule is an exact one-step minimizer. At the decay and price in the steady example the 500-period worst case is 478.729, compared with 182.766 for that particular steady load. With smaller margins the extremal response can exceed the greedy command. The bound does not assign a Lipschitz constant to the turbulent experiments.

Integer arithmetic bracketed twelve cases. All 12,192 short axis schedules were checked against the ordered reduction. Sampled shear fields recovered the extremal histories on two grids. Fourteen dedicated tests and ten report tests passed locally. The proof cites the known triangular cotangent identity and distinguishes this comparison from competitive control against an optimal policy.

## 2026-12-19 22:13 China Standard Time · Independent reader for privileged interventions

A clean Linux checkout at 03389ff passed 24 tests of the report and common-drive bound and reconstructed 31 theory products. A fresh manuscript source extraction yielded identical text on all 42 pages, including eight main pages. The drive table now comes directly from the twelve checked brackets.

The [NumPy reader](../paper/wave10/review/INTERVENTIONS.md) for the two privileged interventions uses a separate implementation of block statistics. It checks cumulative local margins, action counts, copied prefixes, first-loss energy order, work balance and event intersections on matched starts. The builder requires both complete ledgers. Forty-one local tests of the reader, veto export and margin checks passed, including an isolated extraction with synthetic data. Ten report tests passed. No experimental outcomes from the pending studies were used for these checks. The [reproduction guide](../docs/WAVE10_REPRODUCTION.md) gives separate commands for the primary, path, rotation and paired intervention archives.

## 2026-12-19 22:21 China Standard Time · Feedback review and incomplete tails

The intervention packet and related regression suite at 0d94869 passed 51 checks on Linux. A separate [feedback reader](../paper/wave10/review/FEEDBACK.md) uses a chronological row-vector history, recomputes steady and delay-line determinants, and counts the two-solver event conjunctions separately from the utility tests. The full synthetic panel covered 2,816 controller linearizations and 512 event decisions. No independent feedback outcome was opened.

The pilot check exposed a mistake in the new reader. Sorting gains before checking completeness could produce a finite rounded lower tenth for an incomplete arm. The published statistic already treated this as unavailable. The reader now also checks every gain before emitting either tail measure. A regression test separates invalid costs from finite alarms. All 2,578 descriptive quantities and 88 pole comparisons matched the published pilot. The 22 local reader tests and 10 report tests passed.

## 2026-12-19 22:27 China Standard Time · How sensitive are the frequency decisions to a changed block?

The independent [standard-library reader](../paper/wave10/review/MULTIPLICITY.md) reconstructed all 5,600 available votes in 175 directional tests from margins, counts and required failures. It uses integer binomial tails, inverts them on a dyadic grid and checks how many flipped votes it would take to change each decision. In the twelve primary comparisons the seven passing counts were 31 or 32. The others were at most 20. At the original cutoff of 26 the smallest distance to a changed decision is six votes. At the 191-test sensitivity cutoff of 27 it is five. These facts say nothing about robustness to a shared misspecification or the accuracy of a mean.

The additional calculation also marks a shared block as failed at every affected endpoint, holding denominators fixed. It enumerates subsets of up to four labels on each seed grid and combines the worst losses for a common budget. Five grids are used because the internal replication and feedback study share training labels. Synthetic data fill only the 16 still-unread feedback tests in the temporary end-to-end test. Twenty local tests of this reader and the report passed. The 32 feedback and report checks and all pilot quantities also matched on a Linux checkout at 3052f51.

## 2026-12-19 22:32 China Standard Time · Two-period accounting before inspection

The [additional diagnostic](../docs/WAVE10_WINDOW_DIAGNOSTIC.md) makes explicit what the previously specified continuation arm can certify at a decision. It separates a positive immediate saving, a positive two-period sum and a positive next-stage saving. It measures the part of the full cost difference left after replacing the last two commands by zero, with simultaneous solver checks and explicit floating point discrepancies. This uses existing arrays only, changes no simulation or registered decision and was designed before accessing any of the three pending studies. A single action followed by zeros has a different objective from an optimized plan of future commands.

A clean Linux checkout at a12907c passed 909 tests and 147 subtests. The sole warning comes from a deprecated import in the ControlGym dependency chain.

## 2026-12-19 22:41 China Standard Time · Strict benefits at every checked future period

An [analytic example](../docs/WAVE10_ROLLOUT.md) separates optimizing one pulse with a fixed zero continuation from optimizing an entire plan. For any sublinear window length the first strategy can cost an unbounded multiple of the untreated cost, even with every individual checked charge strictly lower on every decision. The full immediate margin makes the exact greedy action optimal for each of those comparisons. Plant parameters vary along this family.

On the 500-decision example each of the first 18 charges separately favors the pulse, and each summed comparison through length 28 favors the same command. The realized cost ratio is 76.35759. The slope and saving checks cover 250,500 possible time and length combinations for two equilibria. Independent spatial RK4 propagation at two resolutions agrees with all signs through length 32 at the smallest step. The 23 report and rollout tests passed locally. The three unrelated simulation batches stayed sealed.

## 2026-12-19 22:48 China Standard Time · Two-period checks on synthetic and unassigned inputs

Implemented the [recorded diagnostic](../docs/WAVE10_WINDOW_DIAGNOSTIC.md) as postprocessing of the four branches that retain zero continuations. The exporter rechecks the executed commands first. The compact NumPy packet independently reconstructs the two-period, pointwise and guarded reversal counts using minima, sums, counts of worse comparisons, path costs and free-step discrepancies. No simulation, control rule, eligibility criterion or registered decision changed. The three empirical releases remain unopened.

All 65 focused tests passed locally, including the end-to-end 192-assignment synthetic tables, a saved CPU field trajectory and tamper checks. On a rescaled analytic shear the exact greedy action meets the full margin at equality and is ineligible under the simulator's positive tolerance. Reducing its magnitude by 0.5% passes that strict test on all 500 decisions. Each immediate and following field comparison is favorable, yet the cost ratio remains 75.50. This is a constructed regression test with eight identical price coordinates, not a benchmark result. Linux reproduced all 35 theory products and their independent audits at 7d40533.

## 2026-12-19 22:59 China Standard Time · Sharp finite bound for repeated pulse checks

Derived the [exact worst ratio](../docs/WAVE10_WINDOW_BOUND.md) when every shorter comparison through length m is favorable or tied. The free dynamics can be nonlinear and driven under a known common Lipschitz bound. Weighted cuts account for a final incomplete block. The same proof gives a signed correction without any favorable decisions. At horizon 500 and Lipschitz factor one, the shortest check that guarantees cost at most twice zero is 445. A six-step example shows why checking only the longest available sum is insufficient. With the full immediate margin, the earlier steadily forced shear supplies the matching asymptotic order.

Integer elimination encloses 643 constants. A dense matrix agrees in all cases. Reflection and strict perturbation paths also agree in 637 cases, with six near-degenerate vector checks omitted and marked. All cut identities and the signed inequality were checked on 1,152 synthetic paths, arranged in 576 paired instances with and without selection. These paths use no study outcomes. The report and two theory suites passed 42 tests. At b04c6d9 a clean Linux checkout passed all 65 focused tests of the two-period diagnostic and anonymous intervention reader. The updated exporter is staged in an isolated source copy for later use.

## 2026-12-19 23:15 China Standard Time · Offline review in one command

The [offline driver](../paper/wave10/review/AUDIT.md) and [builder](../scripts/build_wave10_supplement.py) now combine the separate empirical readers, censored-cost sensitivity, finite-sample majority calculations and nine standard-library theory checks. The interim archive contains exactly three empirical packets. It cannot claim full coverage. The builder checks component names, reader versions and attribution strings, unpacks the assembled ZIP in a temporary folder and requires each isolated process to succeed before publishing.

The Windows build regenerated its inputs from the public ledgers and ran all 14 available readers. The primary and path packet hashes matched the earlier builds. All 49,152 reused endpoint costs and earliest alarms, including the one missing endpoint, matched across the two packets. The combined partial ZIP has SHA-256 f3b85606583367d5a6547be2485e3eddede44368b51dc3970b78a54ccd7e78b4. Thirteen additional tests passed. The 45-page working paper draft (eight pages of main text) also rebuilt with matching page text from the anonymous source archive. These checks do not substitute for independent scientific review.

## 2026-12-19 23:27 China Standard Time · Start-level reconstruction across five families

The [additional reader](../paper/wave10/review/BALLOTS.md) matched 5,600 binary outcomes and counts of affected starts for all 175 currently closed tests. It uses ordered costs, alarm indicators, selected errors and the existing primary and path inputs. The main ControlGym count is 842 winning blocks across 54 directions. Including latent alarms in this secondary check reduces it by 14. Directions share trajectories. These are counts of entries across tests, not additional samples. The complete driver will require all 6,112 votes, including the 16 previous-command tests, to agree with the separate reconstruction from signed summaries before it can certify the archive.

The earlier 14-reader archive regenerated byte-for-byte on Linux. With the new reader the Windows build passed 15 readers in isolated processes, with SHA-256 944b143b01d995d6bfc40c34b082f45d85bd739f063760b78676ea2ce5a16816 for the interim archive. All 21 focused tests passed, including a column swap that preserves the total number of wins. These checks do not validate the original simulation or the construction of its flags.

### Cross-platform follow-up

The initial Linux packet at 29b80e7 matched every block vote and alarm count. Its ZIP was 34 bytes smaller. Direct comparison identified exactly 27 different last-bit roundings among the 32,768 KS gradient errors (absolute change at most 1.735e-18). For serialization we now multiply each binary64 difference by itself before accurate summation, avoiding a platform-specific library power operation. The earlier result tables and historical replay source remain untouched. The new export still passes all 5,600 checks.

## 2026-12-19 23:34 China Standard Time · Fresh CPU example and cross-system packaging

After switching to explicit binary64 products in 2af24f2, the 15-reader interim package has the same SHA-256 on Windows and Linux, 21d1e715d4d771cf345c5e77d9d6ff2fdb1a1c0db017ac30d85fd9a0dcb2aeae. The Linux checkout regenerated all inputs. Both archives contain 33,517,581 bytes.

The [CPU exercise](../paper/wave10/review/SIMULATION.md) provides a route from a fresh data draw to training four observers, stepping five fields with shared inputs and checking the five-term decomposition. The builder verifies the source against the internal study pin. All three small CPU examples passed on Windows. Each has 1,600 finite local checks. The largest observed identity residual is below 1.8e-15. For KS an independent call to the project code recovered the identical basis, training array digests, parameter digests of all four fits and every stored entry of the panel and analysis traces. The three focused suites passed 26 tests. This engineering fixture does not supply additional research evidence.

## 2026-12-19 23:54 China Standard Time · Weighting and random drive signs

A [single viscous mode](../docs/WAVE10_PHASE_FLIPS.md) with a point sensor and bounded, exactly greedy input gives a finite separation of three performance summaries. Over 32,768 possible sign histories at H500 the costs drop in 19,334 cases. The reduction in expected cost is 22.9656%. The mean pathwise gain is −61.7386%. A rational exponential-moment bound puts the probability of nonnegative average gain over 256 draws below 0.0001. Exact integer forms agree with physical Fourier calculations on every sign. Independent moment propagation verifies the joint covariance. The limiting result uses a changing plant, nonresonance, inversion of the integrated Brownian cost and a lower-tail argument for uniform integrability.

For the archived twelve original comparisons, the post hoc check switches only one of the 384 block decisions when moving to mean cost and ten when moving to a majority. The same seven comparisons still clear 26/32. The original score and families stay fixed. All 42 focused tests passed. The interim report now has 36 tables and 19 figures. The Windows offline archive ran all 17 currently available readers and has SHA-256 dac4c65314be374a9232aad797418b03ed8dae829bcd16d64077e972ee39c0bd. The separate two-file CPU exercise at 5303e4d agrees byte-for-byte on both platforms. The Linux KS study-size example passed all 512,000 local accounting checks.

## 2026-12-20 00:12 China Standard Time · Reconstructing the assigned inputs

The [seed replay](../docs/WAVE10_INPUT_REPLAY.md) traced 327 primary panel executions to 111 distinct input sets. The standalone CPU reader regenerated 518 split payloads, 119,584 starts, 111 main evaluation streams and 888 teacher input batches on Linux with 16 workers. Every digest matched the archive. The 28,416 starts in the main panels are a subset. There were no identical initial fields within any one task. Replaying inputs cannot establish independence, rule out shared implementation errors or verify the chronology of research decisions.

For KS dataset 310017 the Windows build matched all 944 initial fields but failed the full equality test. Both its receipt and the paired Linux comparison stay in the archive. All uniform draws in that diagnostic agreed, but 10,082 of 1,026,048 normal draws and 9,122 noise values differed. The Linux AVX2 probe matched. We kept bitwise equality as the criterion. The Windows reader, report and reproduction suites passed 34 tests. The standalone input archive has SHA-256 1ff1fdfb17dda40aa92332f7b0bf6a31241910667115e14046d480c93ec5d33f. No fit or hypothesis changed.

## 2026-12-20 00:22 China Standard Time · Fixed scope of actuator reconstruction

The clean Linux checkout rebuilt the input archive with the same hash as Windows, passed 22 focused tests and reconstructed 16 evidence products. To check the information that the controllers used, the [next audit](../docs/WAVE10_ACTUATION_AUDIT.md) covers all 97,152,000 primary vector commands and the 159,232,000 charges from the original batched evaluations. The roster is derived entirely from the already published panel records. Local tests of separate GRU/FIR equations, cutoff perturbations, sensors, charges and nonfinite positions passed 22 cases. This check replays recorded actions with fixed models. It does not refit, select, add a comparison or increase a denominator.

## 2026-12-20 00:31 China Standard Time · Raw traces and standalone replay

After correcting the audit's terminal noise shape check, all 327 original panels passed inspection of the assigned inputs, model tensors, action and untreated energy digests, panel order and five cumulative cost horizons. A separate six-panel CPU probe is in progress. The accelerator replay will keep the controller's arithmetic and the integration platform distinct. Its scope remains the original 759 primary fits. The [example](../paper/wave10/review/SIMULATION.md) now offers the same open-loop replay on a fresh CPU draw. Windows matched the recorded native actions on all 4,800 decisions of the three small exercises. The largest binary64 difference was below 1.54e−6. All 41 focused tests passed. The new example archive has SHA-256 ad16d9ab913d269790d39f9088f40f449d2fa3ffb724f94d05306c036766c69e. The input archive code is unchanged.

## 2026-12-20 01:02 China Standard Time · Joint immediate and future comparisons

The [combined bound](../docs/WAVE10_JOINT_BOUND.md) gives sharp equivalents on both sides of the square root of the horizon. It also gives exact finite factors over parts of the horizon. With a full immediate margin, price 0.01, squared contraction 62499/62500 and 500 decisions, the first length guaranteeing at most twice the untreated cost is 444 for separate charges and 445 for cumulative tests. At length two a scheduled, genuinely greedy example passes each inspected charge strictly and still costs 452.82 times the reference. These results involve prescribed drive and transport. The measured turbulent flows have no such contraction certificate.

An independent integration checked 41,791,250 individual charges over 499 lengths. A preliminary comparison of the ideal rational contraction with a repeatedly applied rounded square root exceeded an absolute 2e−12 threshold by up to a few units of 1e−12 at short lengths. We now check the physical calculation at the squared value of its represented root with the original tolerance, separately retaining rigorous arithmetic for the ideal contraction. All 80 focused tests passed on Windows. The interim report includes 37 tables and 20 figures. No new policy was evaluated on reserved data.

## 2026-12-20 01:11 China Standard Time · Unmodified and altered free advances

At 8caf7f2 the isolated Linux checkout repeated the 80 focused tests, rebuilt 47 theoretical products and passed 18 readers. The Windows and Linux interim archives agree at 33,540,660 bytes, SHA-256 c8d132e0bac164b70a72a508db597792a43f99c468f095b394ad2562e9dbfd6e. All 52 pages of the current private manuscript yielded the same extracted text after compiling from its anonymous source archive.

The [next diagnostic](../docs/WAVE10_CROSSING_PROTOCOL.md) isolates what a balance along realized states leaves open. Would removing the drive, viscosity or nonlinear transport for one period eliminate an energy-order reversal, with both incoming fields fixed? Use every combination at the original first excess and at a common period 50, holding the proposal fixed and recomputing the veto. Retain signs, the changed action, doubled substep counts, exact linear checks and the first example by input order. This reuses 192 assignments and 4,096 starts, with no new fitted control law or test of policy superiority. At protocol freeze 155/192 veto, 132/192 margin and 142/192 independent feedback batches had completed. Only operational logs were inspected.

## 2026-12-20 01:19 China Standard Time · Isolating the physics at an order crossing

The [state replay](../scripts/replay_wave10_crossing.py) reconstructs the common reference and two executed trajectories from their initial conditions and recorded commands. It checks the earlier charge history and all three realized trial costs at each target time. The code tests all eight combinations at the parent step size and half that step, adding exact linear solutions where applicable. Any mismatch after an original-size batch retry remains a missing replay. The [summary](../scripts/summarize_wave10_crossing.py) retains the missing count, directions of sign changes, near ties, strict reversals and paired whole-block intervals.

The original-batch and reduced reconstructions recovered identical fields in a four-period development example. An intentional substitution of rejected commands failed agreement. All 26 focused Windows cases passed, including analytic mode tests and a synthetic intervention with missing and conflicting signs. These are program checks only. The parent evaluations remain sealed.

## 2026-12-20 01:25 China Standard Time · Independent time integration and event checks

Linux passed 33 tests for the implementation at 9029a63, including release checks. The [standalone reader](../paper/wave10/review/CROSSING.md) differentiates fluxes on grids of 72 and 135 points per side, independently of the solver's velocity-gradient product and FFT grid. Both use the specified retained modes. The [synthetic exercise](../scripts/check_wave10_crossing_solvers.py) on Windows compared 360 charges from the two implementations over both parameter sets and three schemes. Maximum absolute error was below 2.5e−16. These are one-period synthetic checks.

A temporary one-mode example exercised the anonymous export, frequency calculation and interval verification for the entire schedule shape, including absent times and repeated labels. The two calculations agreed on all 15,552 counts and intervals in that fixture. The reader rejected a modified CSV. This additional end-to-end test and the 49 checks of the numerics, parent study and reproduction tools passed. None of these exercises used a reserved trajectory.

## 2026-12-20 01:35 China Standard Time · Longer paths under identical commands

The new Linux overview at 45d29d2 passed 50 focused cases and independently matched the six sets of synthetic charges. The separate six-panel host implementation pilot revealed 2,211 discordant alarm positions on one Turb panel, with four arms including two auxiliary filters. This prompted a [location check](../docs/WAVE10_ACTUATION_AUDIT.md) using repeated CPU advances. Both KS batches matched the first host replay. For C in KS, all 256 starts reached a discrepancy in field cost exceeding 0.01 times the larger of one and the magnitude of the original field cost. Median onset was decision 290. Its untreated comparison never reached that threshold, and neither KS batch had an alarm. This is an open-loop sensitivity check. Recorded commands never adapt to the host readings.

The platform, actuation and reproduction suites passed 40 tests on Windows. The other host panels and the separate primary audit require their own checks.

## 2026-12-20 01:46 China Standard Time · One plant at every horizon

The [fixed-system comparison](../docs/WAVE10_FIXED_DRIVE.md) gives the sharp horizon-uniform factor at a fixed strict contraction and price. One constant forced shear achieves the limit. The integer reader and an independent numerical path agree on five examples from two starts. With squared contraction 62499/62500 and price 0.01, starting at the controlled equilibrium, the same exact greedy decision passes every separate charge through 267 periods, every cumulative pulse check through 483 and first loses in repeated feedback at 710. At H500 it still helps. The proof distinguishes the projection precedent, the additional effect of price and the large gap between a limiting factor and a short observed loss.

The 180 finite comparisons lie below the uniform factors. Windows passed 67 tests covering the theorem, driven result, report, supplement and replay. The interim report now has 38 tables and 21 figures. Technical counts for the closed feedback, veto and margin studies at 01:45 were 148, 161 and 136 of 192 respectively, with all eight accelerators occupied and no failed exits. The counts do not enter a policy comparison.

## 2026-12-20 01:58 China Standard Time · Restoring feedback in the host check

At e3e464c both Linux and Windows ran 19 independent readers and reproduced an identical 33,543,379-byte interim package (SHA-256 eba3fb87e78ce0dbaf3ad5372311d1e5346a4cc6d8fa2f90cd9d26d6a0db60a0). The Linux theoretical replay passed. This package contains 5,600 decisions, before the independent return diagnostic is added.

Recorded actions cannot show how the closed loop responds to differences on the host. The [new platform check](../docs/WAVE10_HOST_FEEDBACK.md) retains all 192 replica_main panels, their fits and the original event definition. It will compare all 12 primary block contrasts and the 3 majority reversal endpoints under feedback on the host, without changing any original outcome or counting another statistical replicate.

## 2026-12-20 02:05 China Standard Time · Independent observability and feedback checks

The runner at e1c32d2 passed 36 tests on Windows and Linux. The CPU pilot began at 02:01 on six idle threads. Both KS panels completed. The [new comparison reader](../scripts/summarize_wave10_host.py) independently recovered all 480 accelerator block results and failure counts from the panel shards. A temporary identity exercise with the same inputs on both sides recovered zero changes and preserved all 480 assignments across export and reloading. This validates the reader only. Windows passed all 60 focused tests.

The local manuscript now contains a two-page fixed-system argument with vector plots of both starts and the three distinct first failures. All 54 pages matched a rebuild from the isolated source bundle by extracted text. All five linked proceedings titles kept their destination URLs.

## 2026-12-20 02:07 China Standard Time · Testing the distance assumption directly

At 8cb6fc3 the Linux suite also passed all 60 platform checks. The [distance protocol](../docs/WAVE10_SEPARATION_PROTOCOL.md) specifies an additional test of the assumptions on which the sharp pulse bounds depend. The existing local displacement field compares two actions at one state. It cannot measure the distance to the separate untouched trajectory. Use the stored controls only after the complete margin release, check all parent energies and split the growth of the distance under a common drive into inviscid, viscous and numerical contributions. This check is descriptive and may rule out application of the bounds.

## 2026-12-20 02:12 China Standard Time · A direct sign check for the transport term

The separation replay and the original margin suite passed 30 Windows tests. A short synthetic trajectory reproduced all ten quantities with both FFT batch shapes. The trigonometric sign test uses a common field −sin(x) sin(2y), adding and subtracting half of cos(x)+cos(2y). The derivative of half the squared distance at the initial pair is 3/8 − 5/(2 Re). Direct Fourier differences and velocity against the reference gradient give the same positive transfer. In all four unforced numerical examples both energies decreased over one period while the separation increased. The planned replay of recorded decisions still depends on final parent publication.

## 2026-12-20 02:19 China Standard Time · A smooth pair over the full physical period

The [one-period separation proof](../docs/WAVE10_EXPANSION.md) now covers arbitrary fixed phases, viscosity from zero through 0.01 and two nested amplitude ranges. At amplitudes up to two, the initial unit distance exceeds 1.01625 after 0.05 and 1.0325 after 0.1. The rational reader checks the residual through degree eight. The independent full FFT solver computed 24 examples, with disagreement across the three numerical schemes below 2.1e−12. The exact result concerns the continuum and exact-time projections. The constructed states have no assumed prevalence under feedback.

The replay implementation at 7321af6 passed 49 tests on Linux. Windows passed 42 checks for the analytical example, paired histories, anonymous audit and reproduction, plus 10 report tests. Both KS and Jets host pilots finished, with the two Turb panels still running.

## 2026-12-20 02:25 China Standard Time · Paired separation ledger

The public export code is ready to reduce the paired free-state histories only after the [full parent audit](../docs/WAVE10_SEPARATION_REPLAY.md). The small trajectory test reproduced the cost and distance identities within 2.3e−15 and 1.4e−17 respectively. The synthetic all-assignment exercise checked 24,576 path records, all 48 groups, the censoring codes, timing ties, equality failures and 38,400,000 expected energy checks. Windows passed 24 export and reproduction tests. These are implementation checks.

Windows and Linux independently built the 20-reader packet for 18a96e5. Both archives contain 33,545,680 bytes, with SHA-256 dfc800a03108d54bc98e1d3fa479f15a0429d50ca49fc5467ce58aea8b8e2b51. Linux passed all 52 focused tests. At 02:24 the three remaining GPU panels had completed 156 feedback, 166 veto and 147 margin assignments, without failed exits.

## 2026-12-20 02:35 China Standard Time · Conditional report sections

The report reads each follow-up only after that cohort has its release receipt. Synthetic checks exercised all 192 veto panels, a matched set of margin and pulse ledgers, the full separation table, and 16 feedback events with constructed votes. All six checks passed, including deliberate damage to the event ledger. No unreleased result was inspected. The 16-event and 101-event corrections require at least 25 and 26 of 32 votes, respectively. The latter family includes the 16 events.

## 2026-12-20 02:39 China Standard Time · Device and physics comparisons

The report now separates command reconstruction, changed alarm positions with fixed actions, and block votes under a new closed loop. The physics tables separate the selected first excess and its strict-loss subset from fixed period 50. The latter includes excesses introduced as well as removed by each intervention. The 24 Windows checks for the report and host analysis passed using synthetic follow-up records or previously published groups. At 02:38 all 128 stress and refinement jobs of the independent feedback cohort had exited normally. Utility evaluations continued.

## 2026-12-20 02:45 China Standard Time · Device reader

The isolated [CPU comparison reader](../docs/WAVE10_HOST_FEEDBACK.md) passed its identity check, including linkage to 480 original block decisions. The 48 Windows tests include deliberately changed votes, alarms, invalid starts, ties, hashes and near-zero local savings. The 20-reader interim supplement still excludes this new reader until the CPU assignments are complete. Windows produced 33,545,998 bytes with SHA-256 9426812cc4434363a21f8283bc0b38adda03d2093dd4443e3b2dea7eff525703. Linux separately passed the 63 report checks for fc4e6ff. At 02:44 the three GPU cohorts had completed 160 feedback, 169 veto and 150 margin tasks without failed exits.

## 2026-12-20 02:50 China Standard Time · Fixed-command pilot and matched follow-up

Both Turb pilot masks matched the earlier host receipts. Fixed playback produced new alarms on 117 of 256 distinct starts across all arms and nonfinite cumulative charges on 113. No alarm changed on KS or Jets. These are fixed commands from another platform. The [matched follow-up](../docs/WAVE10_FIXED_FEEDBACK.md) will compare fixed and online controls on the same inputs as the pilot, including the other 129 crossed panels under the original settings. The 192 independent panels remain separate. Linux also reproduced the 20-reader interim packet for 65a73dc byte for byte.

## 2026-12-20 03:10 China Standard Time · Two-period bounds and the actual selectors

The [two-period calculation](../docs/WAVE10_TWO_STEP.md) encloses the worst charged ratios at 500 to within 3 × 10⁻⁷. Inspecting the cumulative saving through the next period leaves 478.729381. Inspecting each charge gives 476.523652. Even making the same command individually optimal on both dates admits a ratio of 448.674016. All 3,992 rational matrix pivots were positive. A guarded planar example with the five original candidate fractions retained the whole proposal on all 1,000 decisions across two rules for each representation. Rounding the proposals to single precision gave 448.649190. The optional Clarabel searches returned AlmostSolved. The rigorous bounds depend on exact arithmetic and explicit examples.

Windows passed 50 focused tests and built the 21-reader interim packet, SHA-256 15c8601247d45e98ba3c3de3791ea490dc426ddf8ad5a423e98e51fdc5ca35a2. A separate fresh Linux Turb exercise finished from data generation through 500 decisions with 256 starts. C, S, D and FIR returned −21.081%, −26.319%, −15.141% and −25.124%, all finite. Of 512,000 local comparisons the maximum balance error was 2.22 × 10⁻¹⁵. This exercise is outside all registered tables.

## 2026-12-20 03:18 China Standard Time · Matched CPU diagnostics

Linux rebuilt the two-period results and matched the Windows interim supplement SHA-256. The [crossed CPU comparison](../docs/WAVE10_FIXED_FEEDBACK.md) now has a gated export and an archive-only rebuild. A test using the original accelerator arrays for all three slots matched all assigned charges and flags. All defined point and interval differences were zero. The assigned invalid Turb cost stayed missing. Windows passed 88 related tests, including corrupted denominators, event histories and duplicated untreated paths. The replay passes are still in progress. No comparison from an incomplete run enters the report.

## 2026-12-20 03:22 China Standard Time · Independent crossed replay reader

Linux passed the 88 tests on the analysis commit. Windows passed 89 offline and related checks. The independent NumPy implementation agreed with the public estimator on a synthetic comparison using every original accelerator endpoint, artificial perturbations, failed suffixes and all 20,000 resamples. Tests reject permuted training labels, invalid alarm times and repeated rows. The complete supplement now requires this comparison as well as the independent block replay. It therefore requires 26 readers. This engineering check used temporary fixtures only.

## 2026-12-20 03:27 China Standard Time · Training stream overlap in a development pilot

The eight Turb feedback development fits share 32 training batches. In the archived implementation, the random generator for forcing in batches 0–14 reused the seeds for training index selection and noise in batches 17–31. The [correction plan](../docs/WAVE10_STREAM_REPAIR.md) preserves the original runs, separates the two streams in two different ways and fixes all 16 follow-up assignments before execution. It has no model-selection role. All 89 related tests and the interim 21-reader archive passed on Linux at 76b69f7.

## 2026-12-20 03:30 China Standard Time · Distribution of training epoch streams

Eight training labels in the external block experiment differ by 1,000 from earlier crossed labels. Within a task no two of the 32 new blocks have overlapping epoch seeds. Across studies, however, 472 epoch seeds are repeated. Five of the eight labels overlap the earlier ControlGym round as well as the internal round. This concerns stochastic dynamics fits. Neither the evaluation generator nor the supervised observer uses these seeds. The [sensitivity plan](../docs/WAVE10_CG_EPOCHS.md) commits all 216 technical jobs before any corrected fit. The original thresholds, holdout sets and decisions remain unchanged.

## 2026-12-20 03:33 China Standard Time · Sensitivity to the assignment overlap

[Seed inventory](wave10_archive/streams/streams.json) and [per-direction bounds](wave10_archive/streams/exposed_votes.csv) reconstructed from the recorded protocols. Of 1,044 checked stochastic dynamics fits, 96 later fits have epoch seeds matching the internal crossed study and 60 of those match the earlier external round as well. Recreating the sampler on 160 training examples yielded 295 identical paired epoch orders where both studies used ControlGym. Allowing all eight potentially affected blocks to flip their votes changes at most four of 54 decisions. Restricting the uncertainty to the five external overlaps gives two. No primary C versus S, D, FIR or zero decision uses an affected fit. Windows passed 28 focused tests.

## 2026-12-20 03:45 China Standard Time · Pilot checks for both stream interventions

The first Burgers block passed all four fits and five controller evaluations under the alternative epoch schedule. The full 216-job replay reuses those nine results at 58073c3. Substituting the original data into both sides of the analysis reproduced 1,728 votes, all 54 directions and zero changes across 1,320 paired rows. The development intervention at b98f51f separately matched all 32 historical input batches and verified that the two repairs change only the designated fields. A path check rejected an initial output location inside the old tree before model execution. All new development artifacts have their own directory outside that tree. No models have yet been evaluated for the development repair. The original decisions remain in force. Windows passed 24 focused tests.

## 2026-12-20 03:48 China Standard Time · Verification of paired development statistics

Linux reproduced the 24 stream and reconstruction checks. Applying the unmodified eight development parents to all three slots of the new analysis returned exact zero differences and unchanged intervals for the 3,840 contrast rows where defined, and no switches in 2,240 count rows. One deliberately invalid gain increased the failure union even without a numerical alert. The 20th-period alarm counted at 20, and the 21st-period one did not. The development intervals matched the common crossed sampler with a single dataset and fit. Windows passed 27 focused tests. The technical ControlGym replay completed 96 fits. Evaluations remain sealed.

## 2026-12-20 03:55 China Standard Time · Host preflight and reconstruction

All six CPU feedback pilots passed at 03:53:50. The remaining 186 assignments are running with 48 single-thread workers, retaining the six pilot records. The full set concerns the same 192 feedback panels and adds no new training draws. Linux passed the same 27 stream tests as Windows. The interim report now checks the original and separated seed inventories, including every directional decision that could change under arbitrary replacements on the affected blocks. Its 41 tables and 22 figures passed the reconstruction check. An extracted source package reproduced the 58 pages of the corresponding draft and ran the contraction, expansion and two-period arithmetic programs without external Python packages. Subsequent manuscript editing and final exhibit verification are ongoing.

## 2026-12-20 04:01 China Standard Time · Independent sensitivity reader

The Linux checkout at 7219119 reconstructed the interim report exactly and passed 1,225 tests and 147 subtests. Windows first loaded an earlier report builder while the report was regenerated, invalidating the equality check. A fresh invocation passed all 17 report and study tests. The [offline reader](../paper/wave10/review/seeds.py) now checks generator assignments, paired training and development data summaries and links the 1,728 original ControlGym decisions to the earlier ballot reader. It passed an unchanged-input check on 54 directions, 1,320 external estimates and 480 method, scale, rule and horizon cells. Windows passed 45 focused tests including intentionally altered seed and ballot records. The complete offline build requires the two additional ledgers. The estimates and technical decisions remain outside the preregistered families.

## 2026-12-20 04:03 China Standard Time · Windows shell selection

The earlier Windows Bash failures were reproducible with bare executable names even when Git Bash came first on PATH. An explicit lookup of the same executable worked. The historical resource dispatcher now resolves Bash before launch. The scheduler test passes the path for the temporary GPU assignment as a quoted argument and uses the same three jobs, scan sequence and assertions. Four syntax checks and the scheduler test all passed in Windows. No launch policy, GPU assignment criterion, training or plant code changed. Linux passed the same 45 sensitivity and archive tests as Windows at 30a717e.

## 2026-12-20 04:12 China Standard Time · Separate audit workload

Linux passed all 1,230 tests and 147 subtests at 5219900. Windows passed all 15 historical launcher tests in their own process. A fresh Windows archive of that revision lacks the Git history for the source export test, which passed separately in the full repository. The initial in-place run on an earlier revision had 1,219 passes, one report mismatch while updating the generated report and five historical Bash failures.

The [technical inventory](../docs/WAVE10_TECHNICAL_INDEX.md) separates 11 groups from the original study ledger. The first 327 file checks and six mask replays take 2.736 recorded CPU process-hours in total. The shared inspection receipts matched byte for byte on both replay paths. The inventory also retains the six pre-correction input mismatches. The first crossing of the 75-minute logging warning on two fixed-command CPU jobs was checked against actual process time. One subsequently closed cleanly. A lack of intermediate output in the fixed replay is not by itself a reason to rerun the pilot. The new report and inventory checks passed 38 focused Windows tests.

## 2026-12-20 04:22 China Standard Time · Cross-platform checks and paired histories

The immutable Windows source archive at 5219900 passed 1,229 tests with the single Git-history test skipped. That test passed separately in a full checkout. Linux passed 1,230 tests with one warning and 147 subtests. On revision 4aa1a20 the independently built Windows and Linux interim archives were identical (33,592,994 bytes, SHA-256 `632da03dfb78eaaae19acc29b97bdd80776c14465a931eb50139057d65b65d23`). Both readers rebuilt 5,600 votes. The complete study still requires the 512 feedback decisions and the other follow-ups.

Both Turb fixed-command pilots completed despite the logging warnings. The six pilots passed their field-mask and outcome checks. The remaining 129 panels are in progress. A new [independent distance reader](../paper/wave10/review/distances.py) links the paired distance measurements to the separately packaged interventions, recalculates the 48 first histories and checks geometry and matched block summaries. All 62 focused Windows tests passed on synthetic or already released inputs. The actual paired records require both parent releases.

## 2026-12-20 04:27 China Standard Time · Marginal risk and block counts

Rechecked 122,880 ordered policy–start combinations in the 32 independent blocks. All five arms had zero recorded failures on both KS and Jets. Each of the five missing Turb ratios in this set comes from the same untreated failure. No arm answers the 1% population question at high confidence from these counts alone. The [block risk analysis](../docs/WAVE10_BLOCK_RISK.md) allows arbitrary dependence within a fit. For zero failures the pointwise 95% upper limit is 8.94% and is sharp at that observation. The original 26-of-32 test has power only 27.79% at a true block win probability of 75%. Added the matched failure table to the primary review reader and the report. The six-family summary and its shared-label sensitivity retain the original decisions and wait for the separate feedback release. The interim report rebuilt twice, including 42 tables and 22 figures. All 49 focused Windows tests passed. The independent paired-distance check also passed its 62 Linux tests.

## 2026-12-20 04:34 China Standard Time · Complete external training-stream sensitivity

The [96 fits and 120 evaluations](../docs/WAVE10_CG_EPOCHS.md) finished without retries. Reconstructing from the compact release on Windows matched the original five tables from Linux byte for byte and the parsed summary exactly. Ten of the 144 exposed votes changed out of 1,728 in total. All 17 original passes and all 37 non-passes remain. None of the four directions whose theoretical ranges crossed the threshold changed count. On the eight affected ControlGym KS blocks pH gain changes by +0.24 points at H20 but −28.02 at H100. One block contributes −25.85 of this difference. The interval includes zero. The lower decile also varies widely. The [figure](wave10_figures/cg_epochs.png) compares all eight labels, including the extreme outcome. No new independent votes or study jobs were added.

The 549 technical checks now indexed comprise 327 file inspections, six mask replays and these 216 assignments. Windows passed 42 focused tests. The interim analysis has 44 tables and 23 figures. The earlier independent Windows and Linux builds with the marginal-risk reader agreed (33,594,185 bytes, SHA-256 `0c02d37b0ce081d1926567debcdf8be4c5fdefd67bac45026a961b20d3f27c13`).

## 2026-12-20 04:44 China Standard Time · Independent evidence rebuild

A clean Linux checkout of db8838d passed `python scripts/reproduce_wave10.py --statistics --partial --workers 12 --only evidence` in 176.6 seconds. The reproduction rebuilt 30 products, including the six ControlGym tables and ledger, the risk of failure on a random refit and the numerical exhibits. The external technical brief now requests explicit checks of the population risk limit and the difference between frequency decisions and large changes on individual training labels. The first development-stream pilot passed. The second is running on a different card. The accelerator replay has begun on the original six pilot assignments, starting with the three panels at label 42. The development and replay work uses only slots released by the larger studies.

## 2026-12-20 05:07 China Standard Time · Cumulative checks at the square-root scale

The [new limit](../docs/WAVE10_CRITICAL_WINDOW.md) covers cumulative comparisons for nonexpansive dynamics with a full or partial immediate margin. At a full margin, zero effort floor and check length asymptotic to the square root of the scoring horizon, the limiting worst ratio divided by horizon lies strictly between 0.584570150 and 0.584570151. The equality examples use nonlinear free dynamics. An integer calculation enclosed 48 coefficients. A separate differential equation check agreed. The first finite implementation failed its startup check before scoring. The corrected version retained the 183 failed cumulative checks at length 32. All 10,097,008 sums pass at the other eight lengths, with 4,071,012 component charges increasing. Independent geometric sums also recover the failed count. The manuscript must distinguish this limiting statement from finite bounds, separate comparisons and turbulent trajectories.

The anonymous [four-packet verifier](../paper/wave10/review/GUIDE.md) links the intervention timings to the parent histories. Before the new limit, 49 focused Linux tests passed, including deliberate changes of status, charge and date. The current offline supplement has 29 readers planned for a complete release. Windows passed 117 focused tests, and the interim analysis rebuilt twice with 45 tables and 24 figures. The earlier evidence rebuild passed on Windows in 340.2 seconds with the same 30 products as Linux.

Both training-stream pilots finished successfully. Their 14 remaining assignments started on eight devices. The six accelerator replay pilots reconstructed all 1,536,000 native command vectors exactly and agreed on the field-charge, cumulative-charge and physical-alarm checks. The full technical replay started in three groups after capacity was released. Each of the eight shards uses the same roster and skips verified pilot jobs. No pilot adds a block to a test.

## 2026-12-20 05:24 China Standard Time · Completed the training-stream corrections

The [development check](../docs/WAVE10_STREAM_REPAIR.md) finished all 16 refits and their Turb panels without a retry. Across all three training schedules, all 32 configuration means were positive at 20 decisions and negative by 200. The 500-decision paired changes ranged from −4.63 to +3.93 points. No fit from this screen enters the primary comparison. Windows reproduced five Linux CSV files byte for byte and the decoded metadata matched. The independent reader reproduced 480 development endpoints and 1,320 paired summaries, together with the original and corrected 1,728 external votes. The technical index has 565 of 1,744 records. Report generation initially looked for the wrong column prefix for confidence limits. After fixing the reader, the report rebuilt twice with 46 tables and 25 figures. All 57 focused Windows tests passed.

## 2026-12-20 05:26 China Standard Time · Checking the last charge separately

The [limiting analysis](../docs/WAVE10_CRITICAL_WINDOW.md) now gives a strict separation for every positive finite limit of the check length over the square root of the horizon. Retaining all shorter cumulative comparisons and adding a separate check on just the final charge of each full window suffices. At unit length and full margin, the limiting upper bounds are below 9/16 for zero price and below 0.549 for a price of 0.01. The cumulative-only sharp coefficients exceed 0.58457 and 0.57009 respectively. The argument leaves open sharpness of the new bound. An independent numerical integral and a rational lower sum both certify the strict examples. Windows passed 92 focused checks, then another 37 after updating the reproduction commands. The development release passed 57 checks on Linux as well. All 24 fixed-input CPU workers and all 48 independent refit replay workers continue to accrue process time.

## 2026-12-20 05:33 China Standard Time · Offline audit and feedback exhibits

The Linux checkout passed 92 targeted tests. The initial archive command used an invalid suffix for an interim release and stopped before packaging. After using the required partial name, both platforms produced the same 33,596,181 bytes with SHA-256 `ce98323ed18c63be7a049aac3c70925e89bd4d98481ad9a952ce917ad99a2d18`. The 22 independent readers reproduced all 5,600 released votes. The unmodified scripts can generate this interim packet with `python scripts/build_wave10_supplement.py --partial`.

Before the last feedback unit closed, we prepared the display of all eight stressed conditions per readout, all 16 events and all 26 paired utility comparisons. Synthetic checks exercise missing gains, partial intervals and corrupt votes. Windows passed 80 focused tests. The new displays will activate only on the complete feedback release. No independent performance estimates were used in preparing these displays. A completed accelerator shard took the final ten outstanding indices of a longer shard in decreasing order. The existing runner skips previously verified receipts.

## 2026-12-20 05:56 China Standard Time · Every-step veto and path dependence

All 192 [veto assignments](../docs/WAVE10_VETO_RESULTS.md) closed without a retry. Each of the 30,720,000 one-period comparisons was available. On Turb, 1,089 of 2,048 starts with C lost despite positive aggregate local savings in every discretization. The corresponding counts were five for the field readout and zero for every proposer on Jets. Linux and Windows independently regenerated the same 21 summary files. The first Linux scratch run lacked the linked preflight input and stopped before analysis. Adding the release inputs resolved it. A Windows test caught a new guard that also required synthetic examples to reproduce the real counts. Restricting that guard to the real manifest restored all 80 focused tests. The six pilot assignments for the prespecified crossing diagnostic passed. The remaining ones are running on eight cards.

The final powered-feedback assignment and all 327 accelerator replays also completed. Their separate audits are in progress. All six paired CPU feedback pilots passed and 30 workers started the remaining online replays. These technical checks reuse previously assigned conditions.

## 2026-12-20 05:59 China Standard Time · Reconstructing the executed commands

All 759 primary action tensors in the [implementation audit](../docs/WAVE10_ACTUATION_AUDIT.md) had identical native digests. Of 97,152,000 decisions, 115 included paired NaNs. All 159,232,000 recorded charges and alarm indicators matched in native replay. With exactly the accelerator readings, the largest finite coordinate errors for the explicit double and host single reconstructions were 3.65e−5 and 2.16e−5 respectively after rounding up. Neither changed any nonfinite class. The [six CPU integration probes](../docs/WAVE10_FIXED_FEEDBACK.md) are a different calculation. In Turb, 117 of 256 distinct starts had a new alarm on at least one arm under replay of fixed controls. [Per-start details](wave10_archive/actuation/differences.csv) retain overlapping arms. The larger fixed versus online comparison remains blinded until all panels have been validated.

Two scratch paths for the platform analysis lacked either the release manifest or the new replay file. Supplying both under a common input root fixed the analysis. Six tables and metadata files matched across systems. Windows passed 79 focused tests. The Linux veto tests also passed all 80 after preserving a separately rendered PNG outside the clean checkout. All 192 margin assignments cleared validation. The first six paired state distance checks have begun.

## 2026-12-20 06:04 China Standard Time · Closing the feedback and margin panels

All 392 [feedback assignments](../docs/WAVE10_RETURN_RESULTS.md) and 192 [margin assignments](../docs/WAVE10_MARGIN_PROTOCOL.md) passed export without retries. The two feedback implementations agreed on 512 decisions. The Linux and Windows summaries differed in the last two binary places of a single confidence limit. W at 0.9 times its calibration was clean and positive on each task, but the L baseline at 1.5 gained an additional 1.85 points in Jets and 0.87 in Turb. The 191-test sensitivity kept 79 of 83 positive tests. The independent packet recounted all 6,112 block decisions.

All 21 margin and window summaries matched across platforms. The intervention reader reproduced 21,480 statistics from 134 arrays. On Turb 270 of 512 C starts showed strict reversal under the two-period comparison on all three schemes, with zero left if the second charge also had to be favorable on its own. This extra analysis is retrospective to the executed actions. We have not inferred what actively enforcing the extra condition would do. Windows passed 149 margin and window checks and 77 checks covering reporting, feedback and multiplicity. Linux independently rebuilt the veto study from the release arrays and passed the 79 technical checks for actuation. The working paper now has eight pages before references. Its appendix remains under review.

## 2026-12-20 06:08 China Standard Time · A prospective check on new starts

The [new design](../docs/WAVE10_CHARGE_PROTOCOL.md) addresses the difference between observing a violation of an individual future charge and actually rejecting that action. Reuse the same 32 frozen fits, draw 1,024 new starts, and pair cumulative and separate acceptance under the same simulator budget at each preview length. Both rules must meet the full immediate margin. No primary event or training choice changes. This descriptive check has its own input certificate and will leave the earlier 191 tests untouched. CPU tests with synthetic inputs use a separate scalar implementation of the comparison and explicit propagation of each pulse. The Linux release meanwhile passed 226 targeted checks.

## 2026-12-20 06:15 China Standard Time · Independent checks of selection and prefix accounting

The fresh experiment is pinned to `5a8c42b` with assignment receipt `fd3e258`. Preflight verified 64 input banks and 1,024 starts, with certificate `f50945c12d97e6974ca2490df273e7a2a6109b9bc5d38a42ab9af0b8af19edfb`. Six pilots started and no policy statistics have been read. A separate NumPy reader now reconstructs eligible sets, the charged decision, the objective gap, observed alarms and the truncated prefix totals for each trace. Twenty targeted tests passed, including rejection of changed decisions and altered historical inputs.

All six separate state-distance replay pilots passed and the remaining 186 assignments started. Linux reproduced 40 published products for the feedback and margin studies and the family corrections. Its two independent audit packets were byte-identical to the Windows outputs, covering 21,480 intervention estimates and the 512 new feedback votes. A duplicate table label in the local manuscript stopped the build. Giving the two tables distinct labels restored the clean build with eight main pages.

## 2026-12-20 06:20 China Standard Time · Pinned reproduction plan

The dry run recovered 32,642 core jobs in 138 groups from 37 revisions, the 7,470 supplemental assignments and four subsequent ledgers of 192, 24, 192 and 192 jobs. Use `python scripts/replay_wave10_supplements.py --with-core --with-veto --with-shear --with-margin --with-charge`. The final count of 40,712 includes the pending charge comparison. The interim report still counts only 40,520 released assignments. The statistical families and the 1,744 separately indexed technical checks are unchanged. The six charge pilots must complete before the remaining 186 jobs. All 108 inventory, reproduction and related Windows checks and 59 targeted Linux tests passed.

## 2026-12-20 06:27 China Standard Time · Pointwise inspection at the critical scale

The [separate-charge proof](../docs/WAVE10_SEPARATE_LIMIT.md) characterizes the sharp limit by an optimization over unit-vector curves. The argument passes from the Gram matrices of erased histories to a curve, and realizes feasible curves using finite-dimensional maps with a scalar actuator. Requiring a nonexpansive free step remains essential. The [rational checks](../paper/wave10/review/critical.py) bracket the resulting coefficient at six settings. With full margin, zero effort floor and normalized length one, the limit lies strictly between 0.53735 and 0.56188. The cumulative limit is about 0.58457. These coefficients do not bound the observed turbulence experiments.

All 32 Windows tests of the critical regime passed. In particular the tests compare actual charged greedy pulses with the freely continued alternatives, and check the square completion for the new upper bound. The interim report rebuild matched exactly. Linux completed the 40,712-assignment dry run and 108 inventory checks. The paired charge pilot and the two replays remain in flight.

## 2026-12-20 06:37 China Standard Time · Checking reported decisions on a second implementation

On both Windows and Linux the interim supplement ran 22 readers, recovered 5,600 ordered votes, and produced SHA-256 `673a089352c47e54880d9246445348ec7f7a5311c19ff4f9943823ec55751137`. This covers the new separate-charge arithmetic and the earlier three empirical packets. The private manuscript source rebuilt with identical extracted text on all 81 pages. Linux passed 120 checks of the limiting bound, other horizons and packet generation.

The new [anonymous review program](../paper/wave10/review/CHARGES.md) will independently check 17,800 estimates from the fresh charge comparison. It restores all three-solver event intersections on the original starts, including missing-value masks. Windows passed 111 checks of the reader, reports, simulation plan and review bundle. The test panel is synthetic. All result displays remain gated on completion and validation of the actual study. The final supplement now specifies 30 readers.

## 2026-12-20 06:41 China Standard Time · A separate precision question for Jets

The [new protocol](../docs/WAVE10_JETS_PRECISION.md) fixes 320 fresh datasets and training draws for the five original internal policies on Jets. It addresses the one-percent target while allowing arbitrary dependence among the 256 starts of a fit. The only inferential upper limit concerns the fraction of starts with a failure on any of the five matched policies. This bound applies by inclusion to each of them. The actual upper limit is unknown. We will report failed and unavailable runs. The earlier samples, directions, model choices and frozen primary results remain separate. No new starts for this precision study have been generated.

## 2026-12-20 06:53 China Standard Time · Jets preparation and independent export checks

The [assignment receipt](wave10_archive/planning/jets_precision_lock.json) pins the 640 jobs to `23c9c78`. Both initial preparation jobs finished and the other 318 entered the CPU queue. Evaluation is locked until all initial fields clear the comparison against earlier inputs. No new effectiveness or failure result is available.

A rehearsal on previously recorded Jets and Turb runs verified 1,280,000 ordered charges plus their prefix costs and first alarms. Synthetic tests cover coincident alarms, a failed training block, unavailable references, changed fees and the integer comparison with one percent. The new [exporter](../scripts/export_wave10_precision.py) and [summary](../scripts/summarize_wave10_precision.py) each accept the published earlier certificates for an isolated reproduction.

## 2026-12-20 06:57 China Standard Time · Second implementation of the precision check

On constructed 320-block arrays, the [isolated reader](../paper/wave10/review/REFITS.md) reproduced the marginal and paired counts, timing histograms, 1,000 descriptive estimates and 20,000-draw percentile intervals. Its integer root search agreed with the decimal calculation to 20 decimal places. The tests include a fit that fails, the same start alarming twice and a repeated initial field. These are synthetic checks only. The complete supplement now requires twelve empirical packets and 31 readers.

## 2026-12-20 07:04 China Standard Time · Expanded reproduction plan

The Windows dry run restored the 32,642 primary jobs, the original 7,470 supplements and all 1,240 follow-ups. The last 640 have separate preparation and evaluation ledgers. The replay checks the input clearance before launching either evaluation pilot. The original integration-step experiments that use higher precision remain in the historical plan. Linux passed 49 checks of the isolated Jets reader and related review materials. The new data are still in preparation.

## 2026-12-20 07:07 China Standard Time · All 192 one-period interventions

The [event-time analysis](../docs/WAVE10_CROSSING_RESULTS.md) covers 38,913 selected periods from the 4,096 existing starts. All reconstructed original charges agreed exactly. Windows and Linux produced identical tables and JSON after using LF on both. An independent reader reproduced 15,552 event counts with intervals. Reintegrating 24 assigned examples using a flux formulation and wider convolution grids gave a maximum absolute discrepancy below 4.62e−14 across 1,440 charges.

For C with a veto on the finest Turb scheme, removing the drive only for the first higher period eliminates 1,375 of 1,413 excess charges on strict loss paths. Removing advection eliminates 132. At fixed period 50, the same drive deletion eliminates 70 but creates 15 excesses. Jets shows first excesses even with zero strict reversals. These results concern a selected period. They supply no long-horizon estimate under a changed equation. The technical inventory now includes 1,090 checks.

After inspecting these marginal results we will examine the eight signs jointly on each start. Test whether retaining the drive determines the sign across all four advection and viscosity settings, and symmetrically check the other two terms. Separately reconstruct the drive-amplitude dependence of the affine single-period comparisons with advection absent, both with and without viscosity. Use all three grids, both policies, both endpoints, both time rules and the original strict intersection. Report ambiguity and missing entries. These are additional descriptive questions on the same records. They do not change the earlier hypotheses.

## 2026-12-20 07:18 China Standard Time · Joint signs and drive response

The full 41,352-job dry run passed on Linux as well as Windows. Linux passed all 49 checks for the original event analysis and reproduced the anonymous intervention archive byte for byte. The later [joint calculations](../docs/WAVE10_DRIVE_SWITCHES.md) use those same records. On 1,166 of the 1,413 strict Turb C loss paths at the fine step, the first paid excess follows the drive switch at all four settings of advection and viscosity. The corresponding count at period 50 is 53 of 2,048. With advection disabled and viscosity retained, an interior positive excess between two negative endpoints occurs on one of 1,413 selected paths. The plotted example identifies that observation.

The new Windows reader reproduced 3,384 additional descriptive intervals, all sign patterns and the drive thresholds independently by bisection. The earlier 15,552 endpoints and 1,440 numerical replay checks still pass. All 256 possible sign patterns have unit tests. The expanded intervention archive has SHA-256 `162a37ba448f431b86846e42bb28312f006f89000044c515fc48eea43d50d74d`. The Jet and pulse-selector studies are still running.

## 2026-12-20 07:32 China Standard Time · Strict separation for affine free steps

The [affine limit](../docs/WAVE10_AFFINE_LIMIT.md) proves that the nonlinearity used in the cumulative example is necessary to reach the general critical coefficient. It also proves a strict gap for separate inspections. Both statements allow arbitrary common drives, time-varying nonexpansive linear parts and increasing finite dimension. The cumulative proof uses a shorter prefix that would have to fail. The separate proof uses two explicit squared norms and a stationary 24-cell Gram matrix. The rational reader bounds a local affine objective by 3.095371 while a general example exceeds 3.120146 in the same normalization. These numbers are intermediate values in the proof. Windows passed 69 checks on the two limits and the supplement, including 21 new tests. No floating-point optimum enters the bounds.

Linux independently matched the expanded event packet byte for byte and regenerated 29 veto products including all sign patterns. The distance replay, the prospective charge and Jets studies, and the host arithmetic checks remain in progress.

## 2026-12-20 07:37 China Standard Time · Same-start timing across schemes

Before inspecting paired distance outcomes, specify an [additional timing comparison](../docs/WAVE10_ORDER_COMPARISON.md) on the assigned starts. We know the parent policy outcomes. Compare first higher charge and first cumulative loss separately against first guarded growth. Preserve ties, censoring, mixed orders and unavailable paths. This adds no independent starts.

Linux also passed all 69 tests of the critical transition, affine case and supplement. The Linux interim archive used 22 readers. An initial attempt on each platform used an invalid name for an interim archive and was rejected before writing it. Repeating with the required partial suffix resolved the packaging error. The revised manuscript compiled from its isolated source package with identical extracted text on all 86 pages.

## 2026-12-20 07:40 China Standard Time · Ordering checks before release

Added a paired table and independent reader for 33 metrics across 16 task and policy combinations, retaining the order of starts within each of the 32 complete blocks. Synthetic tests checked all 343 possible triples of order, censoring, tie and unavailable status. Windows passed 56 checks covering the new figure, replay, analysis and report. Both platforms also produced the same interim supplement with SHA-256 `a75a7bcce043df3fc3caf1716982b4f0c9875dedf676b940850d660f1d91e44a`.

## 2026-12-20 07:44 China Standard Time · External review and evidence links

Windows and Linux passed the same 56 order, reporting and reproduction tests. The interim report regenerated with 65 tables and 31 figures. The external brief distinguishes a positive sum of local savings, a veto at each reached state and a one-period change of the equation. A local link check covering the current Wave-10 documents, readers and reports found a broken relative path in the archived copy of the ControlGym protocol. A forwarding page now resolves it without touching the frozen protocol or its checksum. All 1,601 checked local links resolve in this revision.

## 2026-12-20 07:52 China Standard Time · Linear interpolation and a portable intervention

Added a comparison with the linear operator interpolation result of Bousselmi, Hendrickx and Glineur. The affine proof uses their forward Gram inequality. The restriction on histories withdrawn at different times and the resulting strict asymptotic gaps concern the present control comparison.

The [standalone CPU example](../paper/wave10/review/SIMULATION.md) now runs all three privileged experiments on new inputs. A Windows exercise used two starts per comparison, eight decisions and 2,992 one-period advances across the branches. On a shorter independent run every recorded array and each audit agreed exactly with the corresponding research functions. Windows passed 39 tests of the example, release bundle and supplements. Demonstration data are excluded from the studies.

## 2026-12-20 07:57 China Standard Time · Full charge dispatch and review checks

The six charge pilots finished successfully. At 07:53 the worker accepted the remaining 186 jobs on all eight cards with the same lock. We inspected only completion and computing resources. The Jets preparations and host checks continue.

The full reproduction plan now includes the Jets preparation and evaluation switch in both the report and simulation guide. The review builder checks both optional exercises against their current source, the 111 input receipts and the crossing data. A first report test read the older text while the report was being regenerated. All 55 tests passed after regeneration. The standalone CPU examples ran through all three plants and all three filters on Windows. No new control outcomes enter the study from these exercises.

## 2026-12-20 08:00 China Standard Time · Input verification for the additional Jets blocks

Windows and Linux generated the same seven-file CPU example, SHA-256 `43e9e0ebf4b58fcde8c01f9ec0786a7bbaf6096a20c83b217cffbdcdee4e2ec8`. The standalone programs completed on both.

Before examining any of the 320 additional Jets outcomes, prepare a separate input reconstruction. It imports only the extracted data-generation functions in an isolated working directory. From the assigned seeds, regenerate all five splits, evaluation inputs and eight sets of training extension inputs for every fit. Save digests only. Compare to the study receipts after the complete export. This repeats input generation alone. It adds no model or fit to the study and cannot certify independence. A synthetic resume test checks that reversing start order is rejected.

## 2026-12-20 08:06 China Standard Time · Jets input clearance

All 320 preparations completed. The frozen comparison checked 76,488 earlier starts, 337,920 new starts and 262,400 seed assignments. The clearance digest is `162f8fe674866694afb55ecd71f83093cd18a848ac854ab135104fea7472aac4`. The two preassigned GPU pilots started at 08:04:35. The independent CPU input reconstruction is separate from these tasks and remains in progress.

Both Windows input pilots differed from the independent Linux draws on initial fields and noise. Their held external forcing and observation masks matched. We added a paired diagnostic holding the Gaussian input and Fourier filter fixed. The first diagnostic counted additional draws for decorrelated goals, causing the start-order assertion to fail. The correction preserves the full draw sequence then selects the initial fields entering the five split payloads. The frozen study routines are unchanged.

## 2026-12-20 08:13 China Standard Time · Isolating two platform differences

The two GPU pilots passed their assignment checks. At 08:07:24 the remaining 318 new Jet refits were released to eight cards. No outcome comparison has been opened. For the first two datasets the independent input diagnostic now agrees on the exact start order within each installation. Windows and Linux differed at 84,791 of 8,650,752 Gaussian draws and 5,922,329 initial field entries. Providing only the Linux Gaussian array to the Windows computation removed every discrepancy in these initial fields. Changing AVX512 to AVX2 on the original Linux host left all nine paired comparisons identical. The [statistics](wave10_archive/evidence/refit_precision.json) contain only digests and summaries. Auxiliary arrays remain outside Git.

## 2026-12-20 08:31 CST · A correct posterior can increase the cost of greedy control

Independent regeneration of all 320 Jets input recipes exited successfully, with 337,920 starts, 1,600 split payloads and 2,560 teacher digests. The two platform checks point to the same Linux draws. Matching all records to the jobs awaits the complete cohort. The GPU workers are evaluating the preassigned jobs. No comparisons from a partially observed cohort entered the analysis.

Added [a sharp comparison of earlier and later information](../docs/WAVE10_EARLIER.md) for a fixed, exactly calibrated one-step controller. The derivation uses orthogonal conditional increments. A change in posterior second moments affects the total cost through a signed quadratic form. In unforced positive self-adjoint systems, the sharp H500 expectation ratio for advancing information one period is 1.488476135. The two-mode example reaches 1.482540338. A second construction fixes four equally likely initial fields and two point sensors. Both first readings remove half the estimation error, yet the corresponding H500 savings relative to waiting are −3.8350% and 14.4862%. All four schedules receive both readings from decision two. This is an analytical construction with selected parameters, separate from the efficacy evidence.

The interval code and independent sampled fields agree at all 500 prefixes on two grids per example. A sign-formatting bug discovered while checking the reported negative decimal interval was corrected and tested before release. 108 joint reader, report, reproduction and numerical tests passed on Windows. The interim report includes both comparisons. No simulation or test assignment changed.

The interim anonymous ZIP was verified from the archive in isolation on Windows, including 23 readers and the new numerical certificate. The digest is `c8272903a60f77d5ec882722b0a7faaf3f8e49ef55a0e899674ba28235d996c4`. This is deliberately marked partial. Nine empirical readers become available only in the complete package.

## 2026-12-20 08:42 CST · Numerical control for changing the panel width

The prospective Jets evaluation uses a single five-arm panel while the earlier independent flow panels had width four. Before inspecting any outcome in the 320-block study, we specified an [additional technical comparison](../docs/WAVE10_PANEL_WIDTH.md) to test if the simultaneous grouping changes measured energy, actions, alarms or H500 status. It will use existing checkpoints only. One technical assignment per block compares a repeat with two four-arm groupings, sharing exactly the same starts. The one-percent assessment and 191 earlier directional tests are unchanged. The parent study must be complete before this comparison is run.

The earlier information comparison at 86e2661 passed the same 108 tests on Linux. Its CSV and decimal certificates matched the Windows outputs byte for byte. The parent input-only checks for 64 charge banks and 76,488 earlier Jets starts also agree on the two platforms.

## 2026-12-20 08:53 CST · Distance replay and event ordering

All eight workers finished the 192 preassigned panels. A path indexing error blocked the first private export before it opened any histories. The failed log was retained. Commit 1d3801e fixed the gate, with 16 ledger tests passing on each platform. The replay code and raw receipts were unchanged. A fresh export checked all 38,400,000 original measurements across 12,288,000 controlled periods without a mismatch or unavailable path. All seven JSON and CSV files matched byte for byte on Windows and Linux. A separate NumPy reader checked 3,360 estimates and the 48 complete examples.

Every one of the 24,576 policy and scheme records showed guarded distance growth. For C local on Turb the 283/512 starts losing on all three schemes had growth before cumulative loss on each. The median first growth was already period two in all Turb cells. Jets had no final loss even though 87 of 99 temporary losses came before growth. No retrospective bound with full margin gave a factor of two or less. The [analysis](../docs/WAVE10_SEPARATION_RESULTS.md) separates loss, timing and causal claims. No independent samples or directional tests were added.

## 2026-12-20 09:00 CST · Validation before comparing panel widths

At 798f7c5 the exporter was tested with artificial, full-size 256-start, 500-period traces and a deliberately damaged record, independently of the prospective outcomes. Windows and Linux passed the 74 related width and precision tests across the two implementations. The summary code separates positions where a tensor's bytes changed, numerical discrepancies, missing costs, and failures added or lost by regrouping. It checks that an earliest disagreement among three histories affects at least two of the three pairs. Tests cover a missing zero reference, a failed preparation, repeated policies and differences that disappear by the last period. The technical budget is now 2,064 scheduled checks, 1,282 of them already reconstructible at this point. The 41,352 scientific assignments and the preregistered Jets risk calculation are unchanged.

## 2026-12-20 09:04 CST · Independent verification of numerical grouping

The standalone reader reproduces all 16 comparisons of paired records, 80 first-discrepancy distributions, 400 horizon and metric combinations and both zero references in the regrouped failure calculation. A separate 320-block synthetic test injected a change of denominator, a latent alarm, a byte change, an unavailable training block and malformed receipts. The expected discrepancies were recovered and malformed evidence rejected. No fresh control endpoint was inspected. 152 relevant tests passed on Windows.

The [charge input certificate](wave10_archive/charge/preflight.json.gz) is included to link the upcoming Jets release to all 76,488 earlier starts. This is an input-only record with 64 banks produced before the charge evaluation. It does not assert completion of the charge experiment. Partial verification uses the presence of an actual release manifest to distinguish the two.

## 2026-12-20 09:13 CST · Full-size rehearsal fixed on block zero

Before opening the prospective outcomes, [one software check](../docs/WAVE10_REFIT_REHEARSAL.md) was fixed on the first nominal Jets block. The complete anonymous example can train directly from a published block number. Training accepts an archive of input identities. A separate command reads the archived endpoint observations only after the CPU fit and evaluation. With no control endpoint available, a Linux isolation check matched the first block's training fields, ordered training and evaluation starts, evaluation bank and eight teacher streams to the previously regenerated receipts. Windows passed 34 example, input and packet tests. Matching the task inputs does not ensure the optimizer's device-specific random draws are identical.

This adds one CPU reconstruction to the technical plan for a total of 2,065 checks. It supplies no additional independent observation. The 320-block threshold, four comparison panels and original assignments remain fixed.

## 2026-12-20 09:24 CST · Dependence and changed labels

The [sensitivity calculation](../docs/WAVE10_RISK_SENSITIVITY.md) was fixed at 88f188e before opening the new Jets outcomes. Two independent calculations verify why an all-clean sample of 320 fits could support a sub-percent upper limit under independent blocks while the same counts could fail to do so with one exceptionally risky dependent pair. An explicit construction has mean risk 1.008125% and an all-clean probability above 5%. With independence restored, 51 changed labels concentrated in one block or 57 spread over different blocks are enough to reverse a hypothetical all-clean decision. The [integer brackets](wave10_archive/evidence/risk_design.json) use no observations. These examples change neither the registered procedure nor any empirical labels.

## 2026-12-20 09:32 CST · Connecting the anonymous input and outcome packets

Linux at 86e2661 rebuilt 445 statistical products plus the associated checks in 2,766 seconds using an isolated copy. This partial rehearsal excludes the later studies. It does not certify the final release.

The anonymous outer verifier now checks ordered identities across all 111 original input banks and 320 prospective assignments. It independently rehashes each split's ordered starting-field digests for the latter. Windows matched the 111 public input records to their actual evaluation identities, and 101 related tests passed. Synthetic substitutions of blocks, masks, teachers, training labels, bank identities and within-split positions were rejected. The check runs in both short and full modes. The original 320-block outcome file is still unopened. The linkage reads supplied fingerprints and cannot prove the provenance of a simulation.

## 2026-12-20 09:36 CST · Preparing to report the one-block CPU check

The Windows and Linux tests of the input links passed 101 cases on each system. The anonymous primary package matched byte for byte (SHA-256 `8d07436ee4ab98c0fdfbbb6ec7f73008fc02902aa5c86df09df494897fa55967`). Reporting for the separate CPU reconstruction now checks all 30 rows against recomputed endpoints, including failure changes in either direction and unavailable means. A synthetic change at an earlier horizon prevented publication. 91 relevant Windows tests passed. The assigned reconstruction will start after the parent and input checks finish.

## 2026-12-20 09:48 CST · Prospective Jets risk study completed

The full historical replay command reconstructed 32,642 primary and 7,470 supplementary assignments plus five follow-ups, for 41,352 planned scientific jobs. The current release contains 41,160. The separate charge study accounts for the remaining 192. No simulations were launched by the plan check.

Both integrity runs and all 318 remaining Jets runs finished before unsealing control outcomes. The 320 preparations and 320 joint fits and evaluations had no failed attempts. Across 204,800,000 evaluated policy periods there were **zero joint failures in 81,920 starts**. Under block independence the prespecified one-sided 95% upper limit is **0.931798%**. The guarantee concerns a start under the specified five policies and multi-jump Jets simulator. Three starts had negative gain under C. The [results](../docs/WAVE10_JETS_PRECISION_RESULTS.md) retain all horizons and every pair.

C gained 52.734% at 500. It improved on S by 1.288 percentage points and D by 0.251. C gained more than D on 42,639 starts. The lower-tenth difference between policies was 0.116 points with a descriptive interval crossing zero. In the lower tenth of paired changes, switching to C lost 7.518 points. No direction or superiority claim was added to the earlier 191 tests.

The Linux and Windows exports agreed on all nine CSV and JSON files. The anonymous NumPy reader recomputed 1,000 estimates. Ordered input generation agreed on all new splits and teacher and evaluation inputs. The cross-archive check matched 431 input banks. Rebuilding the standalone example on Windows and Linux gave the same digest. The updated report and 152 related tests passed on Windows after the new results page resolved its link. Separate regrouping and CPU training checks are under way, retaining the parent outcomes unchanged.

### 过渡尺度的四个系数

在相同的局部裕量与价格下，[完整排序](../docs/WAVE10_CRITICAL_ORDER.md)补上了原来无法直接比较的一对。即使允许一般非扩张演化，逐期核验的最坏首项系数仍严格小于仿射演化只核对各前缀总和的系数。归一化的窗口长度可取任意正有限常数。五条平移曲线、17 个参数区间共 88 个旋转及末段单频构造通过[精确检查](../paper/wave10/review/ordering.py)，另以原始函数分段积分及更细的旋转网格复核。原有 48 组区间和轨迹表重建一致。这个定理没有增加实验样本，也没有判定任意给定流动上两种控制的实际代价次序。

### 从复核结果直接读出主结论

[匿名统计包](../paper/wave10/review/AUDIT.md)加入首尾弦长的精确核验后，完整包共 33 个读取程序。只要选择原始主比较，就会从通过复算的表中生成 `FINDINGS.md`。先列出 12 组均值差、描述性区间及独立拟合块通过数，再按实际核验范围补充缺失上界、撤控、模拟器否决、长窗口与稀有事件。只读取本次核验产生的表。快速模式只显示主比较。三组经验材料与理论的部分包通过 24 项预检。另在本机从实际端点复算干预的 21,480 项和 Jets 的 1,000 项统计，检查摘要对两种下尾和跨求解器事件的不同表述。完整包仍需等各后续实验结束。

### 外部系统逐期比较的追加方案

在[外部试验的三套系统](../docs/WAVE10_CG_RESULTS.md)上复用原有 96 组拟合。独立选择 24,576 个有待核查的新初态。六种提案分别跑未经否决、按项目代价否决和按原生代价否决，包含原始线性滤波、同训练预算的 C、S、D、FIR 及特权全场。原生计费先于状态推进，必须将下一期的零动作计费一起比较，最后一期归零。原 54 项外部检验不变。执行前先核对数据、权重、种子与初态碰撞，未通过的记录不得替换。[预定比较和失败处理](../docs/WAVE10_CG_VETO_PROTOCOL.md)。

### CPU 全闭环的配对结果

[192 个原批次](../docs/WAVE10_HOST_RESULTS.md)在 CPU 上重新测量和执行动作，全部完成。15 个判定的总票数与原平台都相同。480 个块中有 10 次判定翻转，全部在 Turb，其中 6 次随未控参考失效位置改变，另 4 次来自全部参考有效的 C 与 D 比较。C 相对零控制在 8,189 个共同有效起点中有 993 次符号改变。两平台失败记录都保留，未作删行均值。Windows 和 Linux 的 5 份表及核验文件一致。

### ControlGym KS 两个历史初态重复

在固定代码 b0d0573、清单 63e684a 下，三套原生环境的工程检查及两端各 8 项单测通过。首次预检于 10:29:53 停止，当时还没有运行任何指定的闭环任务。随后仅检查输入，发现 47,808 个历史起点与 24,576 个新配号之间有两组 KS 场在单精度下重复，双精度不同。一次关联其他块的训练数据，一次关联其他块的测试数据。未替换或删去任何配号。撤回 KS 与全部历史初态独立的声明。[两个配号的完整来源、处理及原检查](../docs/WAVE10_CG_VETO_INPUT_AUDIT.md)已记录。描述性检查继续使用原来的 576 项配置、权重及执行代码。

### 外部追加研究的输入归档与复算

输入审计版本 2b68b23 与清单 ed30646 保留原 576 项配号和计算内核。10:34:30 产生[完整输入凭据](wave10_archive/cg_veto/preflight.json.gz)，核对全部 96 组训练与测试关系、480 个原来拟合的策略和两处已明确的 KS 重复。Linux 原生核验 11 项通过，Windows 通过其中 10 项，原生双精度逐位核验限原运行环境。10:34:35 启动三个任务的首个 C 分块。没有读取指定轨迹的结果。Windows 用额外工程种子、构造末期计费和损坏记录的 19 个测试核查[新导出程序](../scripts/export_wave10_cg_veto.py)，需完成全部 576 项方可导出。

### 预先指定的 Jets 第 0 块从种子复算

10:42:56 单线程 CPU 完成[匿名程序的完整训练和 H500 闭环](../docs/WAVE10_JETS_PRECISION_RESULTS.md)，耗时 59.8 分钟。512,000 个局部核算均有定义，累计恒等式的最大残差是 6.46 × 10⁻¹⁶ 以下。归档对照和匿名核算生成字节一致的[30 行结果](wave10_archive/rehearsal/comparison.csv)。两次五策略联合失效均为 0/256，不过 S 减 D 的均值从 +1.901 变为 −2.572 个百分点。所有五组原始代价逐起点都改变。此处重训的设备与数值实现同时改变，无法把排序改变归于一个因素，也不构成新增独立拟合块。

### 外部计费的离线复核

[按起点复算](../paper/wave10/review/NATIVE.md)加入匿名材料，完整版本共 34 个读取程序。归档中包含旧的 47,808 个初态和新配号 24,576 个初态在两种精度下的摘要。结局仍未读取。用真实初态摘要和预先构造的代价做整包测试，核对 6,912 行分块结果、216 行策略、72 项同目标检查及两组 KS 关联。另从真实记录复算第一批 Jets CPU 复验。Windows 的 77 项复核测试通过。外部正式队列仍在试跑。

### 纳入额外 576 项的完整调度与依赖校验

[一键复现](../docs/WAVE10_REPRODUCTION.md)加入 `--with-native`。按历史版本从 Git 恢复配号，重跑时先从本次运行导出原外部 2,112 项记录以核对复用关系，之后依次进行工程演练、输入核对、三项先导和同清单全量运行。全量计划变为 41,928 项研究作业，另有 2,065 项技术检查。未发布的实验不计入当前报告。Windows 上 88 项清单和报告回归测试通过。上次回归指出报告还在展示原命令，按更新后的生成程序重建并复检。

### 复算指南中的时点与样本

Linux 从 71f808b 的历史版本恢复完整 41,928 项配方，没有启动重训。新图和匿名摘要按项目、原生各自的目标给出 H100 局部节省、实际收益和反转，同时保留包括报警与排除报警的两种计数。全量配号中每个任务的分母是 8,192。实际结果尚未解封。构造试验包含 129 个反转且恰有 1 个报警的块，核对严格多数边界、输入历史、图形数据和中文表格。摘要字段已统一。Windows 复核测试 46 项、数据及报告测试 19 项各自通过。

### 同一权重下的并行分组复核

11:00:50 两个先导和其余 318 块均完成，11:01:33 完成全量导出。共执行 532,480,000 个策略决策，320 块无中止或重试。[16 个配对的五类信号](wave10_archive/panel_width/trace.csv)共 25,600 对张量的指纹全部一致，各期记录值也未见差异。两套四策略组合使用各自的参考路径，任一参考失败均计入联合失败。[五个期限](wave10_archive/panel_width/risk.csv)均保持 0/81,920。Windows 和 Linux 的五份表格、核验结果和清单逐字节一致，匿名程序重新计算全部配对和风险上限。分组实验只用于技术复核，原推断样本量不变。

### 审稿入口、理论表述和书目复核

[研究判断](../docs/WAVE10_NOVELTY_AUDIT.md)区分了即时比较本身的局限、窗口保证的数学条件和方法优势需要的证据。[复审入口](../docs/EXTERNAL_REVIEW_BRIEF.md)列出 320 块独立性的依赖条件、训练时序敏感性与跨块初态重合。扫描当前 152 份说明中的 1,828 个仓库内相对链接，均能定位到 Git 中的文件或目录。历史段落及页内锚点另计。

草稿中检查长度与期限平方根之比趋于一、零价格、完整裕量时的两个单独上界已更正。首项分别为 H 与 16H/π²，取小得到 H，同时利用两种要求时累计检查的首项约为 0.585H。[过渡尺度证明](../docs/WAVE10_CRITICAL_WINDOW.md)和原独立计算不变。正文和附录使用的 51 个引文键均能解析，[书目](../paper/wave10/references.bib)中 33 个 DOI 经过 Crossref 复核。更正一篇预印本题名，补齐三项 DOI 及若干卷页。匿名源码独立重建共 99 页，正文 8 页，逐页文本一致。仍需作者核对证明、原文和署名责任。

### 外部三环境转入全量运行，复核当前版本

11:21:28 三个 ControlGym 先导均通过，11:22:02 在原配号上继续其余 573 个作业。每个进程限一个 CPU 线程，最多 96 个并发。早先发现的 [KS 单精度重复](../docs/WAVE10_CG_VETO_INPUT_AUDIT.md)保留。12:02 只核查调度、日志时间和设备状态，外部正确退出 67/576，逐项和累计约束的比较完成 63/192。固定动作回放 135/135 已完成，在线重算 113/135。作业成功不可替代对失效路径的核查。

提交 3366afb 的 Linux 完整仓库通过 1,566 个测试与 147 个子测试。Windows 从 Git 归档独立解包通过 1,564 项。两项跳过中，历史源码恢复在 Windows 完整仓库重跑通过，KS 初态的双精度逐位一致只在原 Linux 数值环境验证。对新增 18 行外部对照、16 行费用和 8 行配对差的排版使用独立构造数据，检查重复键、错误分母和区间缺项。构造数据未进入归档。

### 同一起点上固定命令与恢复反馈的配对复核

13:45:47 CPU 在线组完成。两种运行各 135 批，共 270 次重算。先核对原始权重、输入、固定命令指纹、未控轨迹与六批先导掩码，再比较结局。Windows 和 Linux 首次复算的五张表和核验结果逐字节一致。匿名程序依序核对 99,840 条 H500 记录、450 行汇总、720 行事件和 1,500 行配对差。每个环境仍是原来的 1,280 个起点。独立 32 块的 [CPU 复核](../docs/WAVE10_HOST_RESULTS.md)另计。

Turb 的 C 从固定命令的 795 次物理报警降至在线 0 次。在线平均收益 −19.36%，负收益或未定义从 8,771 增到 9,342，差 +5.576 个百分点 [4.287, 6.924]。四组在五个数据集上都观察到报警率降低、不良率升高。固定回放的四项平均收益均未定义。KS 的 C 收益变化为 +18.292 个百分点，Jets 为 +0.000061 个百分点。

见到结果后追加[分层计数](wave10_archive/feedback_pair/transitions.csv)，用原始代价独立重算 1,560 层，未增加假设检验。在 C 的 795 条报警记录中有 47 条转为非负收益，双方均未报警时有 831 条新亏损和 213 条恢复。保留所有未定义记录。Windows 回归测试 59 项通过。匿名源码在隔离目录中重建，100 页文本一致，正文仍为 8 页。

### 在离线复算包中说明配对变化和依赖假设

Linux 在 1e42d3b 重新生成交叉回放全表，与 Git 逐字节一致。独立读取程序通过 14 个专项测试。回放包的 SHA-256 为 `2a685c25b9ec77992086b0f9020523bded3423b548685fa101ae8a6d72c34adb`，与 Windows 一致。随后在同一版本复验原始输入、CPU 小实验和物理干预统计，三个独立附件在两台机器上也逐字节一致。

[审查入口](../paper/wave10/review/GUIDE.md)加入固定回放与在线报警及不良率的对应表，生成时检查方向与分母。Jets 联合失败上界的复算日志显示四种假设分组，每一项都经过整数比较。Windows 的 46 项相关测试通过，重新验证 1,000 个统计量，核对同一权重下 16 组比较。风险上界对依赖的敏感性不用于改变实验的预定判据。

### 在作出选择时检查每期费用

14:50:07 完成全部 192 项，14:51:09 通过全量导出，无额外尝试。独立审计 12,288,000 条执行选择、61,440,000 个候选和 122,449,920 个后续分支。Windows 与 Linux 的原十份结果逐字节一致。独立程序复算 17,800 个估计并检查新增的 2,048 条逐起点记录。54 项回归测试通过。

[逐项实验](../docs/WAVE10_CHARGE_RESULTS.md)中，累计两期和四期规则给 Turb 的 C 带来 268 和 258 个三种计算共同反转。对这些路径事后要求各期都通过，交集为零。实际选择时加入逐项限制后，两种预见长度仍各有 253/512 个共同反转，最细设置下平均收益 −6.47% 和 −5.90%。两组间的配对改善区间都含零。真场分别剩 1 和 2 个，Jets 为零。所有期限均未出现报警。

[事后配对](wave10_archive/charge/matching.csv)显示 196 个起点在两种逐项窗口下都反转，另有各 57 个仅在一种长度下反转。C 的四组都反转的有 151 个起点。观察到一个起点在两种提案、两种规则、两个窗口和三种离散化中全部反转。保留该组全部 16 个起点作数值复核。此举受到当前结果启发，不能作为新的独立测试。

### 追加真场数值复核的设计

6731396 的 Linux 原始逐期表、匿名包与 Windows 一致，29 项测试通过。利用[新协议](../docs/WAVE10_FIELD_CASE_PROTOCOL.md)核查上述事后选出的唯一共同起点。在同一 16 个起点上，固定使用真场提案和四期逐项选择。另写通量形式并细化到最高 256 平方网格和每期 160 子步。两个 CPU 设置另以梯度形式直接积分该起点。所有设置均将原单精度读出系数提升到双精度参与计算。八项代数与短程积分测试通过。在全部设置完成前只看技术进度。这十项复核不会改变已登记的效应量或频率检验。

### 真场复核进入全量运行，匿名复算增加交叉校验

在 acdacba 固定计算实现和输入。Windows 与 Linux 各通过 9 项短时测试。15:03:41 十项工程演练完成，独立读取程序重算 780 次选择标签，两个相同网格设置的短程 CPU 和加速卡记录在绝对、相对容差 2×10⁻⁸ 内一致。15:04:05 开始完整 500 期计算。核对 15:10 前后的调度信息，八卡中的两项和 CPU 中的一项已经结束。对整组不提前读取收益。

重新核对[匿名读取程序清单](../paper/wave10/review/verify.py)，发现旧的总数校验仍假定 33 项，而当时实际已有 34 项。已改为独立核对全部名称，计入真场复核后为 35 项。用隔离的构造端点检查 65,000 次选择和 650 行汇总，并用原始投影摘要验证所选块。相关 Windows 回归分批 77 项、75 项通过，测试集合有重合。新列入的 10 次复算单独计入[技术清单](../docs/WAVE10_TECHNICAL_INDEX.md)。当前 101 页草稿的正文 8 页，已核对新加入的两张表。

### 三个外部环境的局部比较与最终主清单

北京时间 15:22:32，576 项 [ControlGym 检查](../docs/WAVE10_CG_VETO_RESULTS.md)全部执行完毕。原生控制实例独立重放 2,304 次，全部通过。原来冻结的 32 个拟合块按任务复用。保留两处 KS 单精度历史重合。Windows 和 Linux 原列联表及清单校验七个文件一致。后补[同一起点的事后交集表](wave10_archive/cg_veto/matching.csv)，保留前期全部 54 项检验及其原有结论。Windows 相关回归通过 62 项、跳过 1 项。

KS 上 FIR 的项目检查和原生检查各有 26 个块反转过半，交集仅 14 个块过半。4,109 个起点有共同反转，占 50.16% [47.51, 52.76]，含一条历史重合记录。两种检查都明显改善原控制器，原生检查后仍低于零动作 0.408 个百分点。Burgers 与 Allen–Cahn 全部提案的反转数均为零。全部任务、规则和前缀均未出现报警或无效总代价。

[主清单](wave10_manifest.json)已独立索引 32,642 项核心、7,470 项补充和 1,816 项后续研究，共 41,928 项。技术复核另列，尚有真场复核在运行。匿名草稿编译正文 8 页，全稿 102 页，隔离源码重编译后逐页文本一致。阶段性报告当前含 85 张表、37 张图。

### 外部超支量级与换算

d91eaf6 在 Linux 补过全部 63 个相关用例，包含 Windows 因原生双精度字节不同而跳过的初态校验。此版本的外部复算包在两端字节相同。进一步[事后拆开计分与反馈](../docs/WAVE10_CG_VETO_RESULTS.md)，估计相同起点的损失量级。KS 中 FIR 有 3,426 个共同反转在两个目标下同时多付超过 1%，982 个超过 5%。保留项目轨迹改评分改变 70 个盈亏判定，保留评分改用原生轨迹改变 804 个。已直接用末态差和动作代价重算 18 组交叉表，得到同样的计数。新增模拟端点的边界测试覆盖等号和缺失值。全程没有更换控制器、重新选起点或增加方向检验。

### 离线摘要和跨平台核对

377d2e6 的外部统计在 Linux 未产生文件差异，Linux 64 项回归测试通过，两端重新生成的外部匿名包相同。对 156 份文档核查 1,923 个项目内链接，全部能定位。补充离线摘要中的共同反转和所选全场案例表，保留设置、计入所有报警和无效代价。摘要单元测试 8 项通过。另从临时目录用独立 Python 进程和端点包重算三项外部任务、72 组规则核对及 18 张交叉统计，核实 KS 的共同反转和超支阈值。截至 15:39:56，真场复核完成 7/10。继续等所有设置结束。

### 两份清单的完成条件

技术核对按 15 组汇总，分成 1,020 项 CPU 和 1,055 项加速卡。修订说明中沿用的旧组数。匿名统计与理论包按 14 个分项包、4 项额外核对、17 个有限计算计入 35 个读取程序，逐个核对报告和复现指南中的计算入口。主清单与技术清单两者都齐全后才能生成完整报告。Windows 对相关发布条件、摘要和文档计数的 47 项回归通过。2fb07b0 的 Linux 摘要与汇总测试 32 项通过。北京时间 15:46:57，真场作业完成 9 项，最后一项完成 280/500 步。

### 原始研究与技术清单收束

真场复核按先前[方案](../docs/WAVE10_FIELD_CASE_PROTOCOL.md)全部完成。用独立读取程序复核全部 65,000 次命令选择，重算 650 条端点。原选起点未能保持亏损，在 128 网格 80 子步时两种实现仍各亏约 3.17%，更细的四个空间设置收益均高于 22%。最细网格的另一条反转来自位置 1，不能替换原先选定的位置 15。无报警、无无效收益。[结果](../docs/WAVE10_FIELD_CASE_RESULTS.md)。Linux 与 Windows 三份汇总一致。主研究 41,928 项，另列技术检查 2,075 项，旧清单不并入接下来的新增研究。当前稿件正文 8 页、全文 103 页。最终反方审阅在新实验结束和稿件整合后开展。

### 增补研究单列

在 57f7560 之后按补充任务独立开发。cb2d199 的[精确延拓](../docs/WAVE10_RISK_V1.md)含七项工程验证与十一项 H500 开发对照。首批 2,240 项动作选择与独立判定相同，恒等式最大绝对偏差 1.42×10⁻¹⁴。首批 H500 两条 Turb 例子中 C 的局部筛选均亏损，Jets 未见亏损。样本仅用于开发。c527629 的日程在分配任何任务之前遇到元组和 JSON 数组回读类型不一致。保留原尝试，以 2bf8163 规范化类型并断言全部配置与原定清单相同。[分支标签](../docs/WAVE10_RISK_BRANCHES.md)八项试跑通过，已用原有冻结拟合采集训练专用标签。新分支和终端标签全部独立保存。

### 2026-12-20 16:58 北京时间，旧研究复算及新增机制开发

原研究的 2d228c4 检出在 Linux 通过 1,592 项测试和 147 个子测试。匿名离线包 226,572,091 字节，SHA-256 为 `273f60dc7bf69e3011013e9702d77200e5b465991a44cddf8f23857c1050625f`。两端独立生成的内部补充包完全相同。Windows 首次打包在回放检查子进程退出，单独重放通过。第二次在干预区间复算发生内存分配失败。保留两次失败，Linux 构建后核对外层及内部哈希，Windows 单进程关 MKL 快速内存缓存后按原脚本通过全部 35 项检查。重算 15,552 组事件与区间、3,384 个描述性区间，另以 24 个样例核对 1,440 次收费，最大误差 4.62×10⁻¹⁴。该包仅覆盖原研究。

[新增核算](../docs/WAVE10_RISK_REDUCE.md)以 53008f6 读取精确树，保留[逐起点结果](wave10_risk/trees/starts.csv)、[判定区间](wave10_risk/trees/intervals.csv)及[独立梯度](wave10_risk/trees/derivatives.csv)。1,332 个起点、前缀和窗口组合的最大恒等式残差 1.10×10⁻¹¹。每组两个开发起点，不能将同起点的动作当独立证据。在 m=1、H500 上，九个 Turb 条件合计 6,241 个非零且存在尾部的动作，范数和低频对齐的回顾性界均未判出符号。两个 Jets 条件 1,893 个动作中，加入低频对齐后判出 23 个且无误判。C 的两条 Turb 筛选路径平均局部节省 13.226，平均剩余增费 1,566.835，平均收益 −30.254%。这是几项大数相减的结果，距离增长本身无法判定亏损。

7b60c26 的 37 项规划规则已在每个流场 16 个起点、H20 通过试跑。2bf8163 的训练标签已完成。独立校准、查重和开发统计分开进行。原生 KS 首次试跑遇到隔离包没有包含已锁定的历史方案文件，按同一提交补齐文档后同一配置通过五臂原生回放，保留两次记录。以上未开启新增确认结果。

### 2026-12-20 17:23 北京时间，补充研究仍处于开发

旧协议 2d228c4 独立重算 502 个产品及相应检查，1,722.4 秒通过。已有 41,928 个主任务及技术复核不因补充研究而更改。增补开发分开使用 worker1，保留阶段日志和历次提交。01b7d31 的[输入预留](wave10_risk/reservations/planned.json)安排每个二维任务 32 个新块，查核已有输入后未见计划种子冲突。计划不含确认结果，仍需逐项检查实际生成的数据。旧输入按 Linux 重建。Windows 重建摘要有差异，[额外的独立 CPU 理论核验](../docs/WAVE10_RISK_RESOLUTION.md)另列，不归为旧起点复跑。

开发真模型两步联合计划在 Turb 8 个起点收益 +18.52%，单脉冲 +13.22%，两组的零控制与真场反馈完全配对。真实未来驱动和模拟器属于额外权限。在独立的 3×64 个起点上，估计状态加四步零终端联合优化三个 Turb 块均亏损，真场投影三个块均获益。Jets 的四步 Riccati 联合规划中 19/192 个无效，单脉冲中 13/192 个无效。保留全部分子和分母。前置的物理报警并不能区分动力学增长与积分误差，将按固定命令和重算闭环分别诊断。

首跳前已知的配对场和驱动方向给出[有条件的瞬时方向判据](../docs/WAVE10_RISK_JUMP.md)。在每类 192 个开发起点上，Turb 可判定 111 个，Jets 114 个，均与瞬时斜率吻合。但到第八期，原网格分别有 22 和 7 次反向。该界需要额外的配对分支，不能充当部署时的安全保证。混合工况前缀训练和交叉验证按完整拟合块隔离。校准后门控的 H500 全时刻检查已经在 v7/coverage 启动，比较旧历史上的离线选择和各自真实闭环，另列 H20 的六个开发试跑。

### 2026-12-20 17:56 北京时间，增补确认前核对

三个开发块的独立真场单脉冲与真场联合规划，在 Turb 的 H500 收益为 +7.82% 和 +9.30%，在 Jets 为 +58.84% 和 +58.95%。两者共用线性锚点、零终端和四步时域。纯传感器历史的[原始 C 训练组](wave10_risk/senstrain/manifest.json)和[新拟合开发组](wave10_risk/sensx/manifest.json)另外封存。独立 CPU [整周期核算](../docs/WAVE10_RISK_RKBOUND.md)在原网格的 Turb 和 Jets 各判出 55/192 和 120/192，细网格为 34/192 和 120/192。第八期仍有反向，不能推导远期保证。

[增补登记方案](../docs/WAVE10_RISK_PREREGISTRATION.md)以完整拟合为单位。开发期反方核对后增加父进程退出码、逐作业准入、独立干预输入摘要、首跳和远期有效性分开计数、真场旁路失效归因、真场单脉冲对照与块通过率区间。投影增量须另与未投影比较。Windows 335 项测试通过。Linux 隔离测试 334 项通过，因未拷贝全部历史收据跳过一项。首次隔离测试包漏带树清单，修正打包后通过。试读程序将旧的低网格双截面加密数据交给三截面预测器时按设计遭拒。复查新计划低网格全有 20、50、250 期，加密组只做数值检验。在支持各自定义的七组旧数据上逐任务试读通过。未更改时期或填充缺失标签。

### 2026-12-20 17:58 北京时间，增补家族已登记

新组只用 bcb37baffedb8db71c4e7aefaf38d1229231ac53。UTC 09:57:55 生成[登记收据](wave10_risk/registration/lock.json)，SHA-256 为 `3eed30d18b97c50b3888d5f6108f7bcebf570e16bab5155801c14b8860be9c5c`。数据制备及全量重训各 64 项，独立块检查与 1,536 项评估使用[锁定清单](wave10_risk/registration/examine.json)。启动数据制备时尚未执行新评估。每任务 32 个独立训练集和拟合，完整条件每块 256 个起点。确认期看技术状态，所有结果整组校验后一次解封。锁对应的 Git 检出与后续汇总提交分离。

[四项吞吐核对](wave10_risk/bench/blocks.jsonl.gz)只用旧开发输入。每项执行 1,896,704 个起点分支期。Turb 每项约 766 秒，约 2,476 期/秒。Jets 每项约 198 秒，约 9,586 期/秒。峰值已分配显存低于 8 GiB。七条件延拓预计约 60 卡时，加原始 C 传感器对照、规划和加密，约 76 至 85 卡时。连同作业启动与读写，八卡约 10 至 11 小时。试跑不增加独立开发样本数。

### 2026-12-20 18:10 北京时间，开发期规划和计算成本复核

[规划与状态对照](../docs/WAVE10_RISK_CONTROL_RESULTS.md)和 [Jets 加密回放](../docs/WAVE10_RISK_RICCHECK_RESULTS.md)完成。重算 880 项终点、176 项计时、130 对配对差、60 项加密终点和 12 项故障时钟。16 项测试在两端通过，Windows 和 Linux 重建六张表逐字节相同。额外核实模型训练、校准、匹配和预测来源共 114 项。初版资源核对将匹配文件中的轨迹哈希误读为物理输入哈希，按原生成代码单独核对两者，未改动训练文件。原先 32 个无效 Jets 组合在 128²、40 子步下都恢复为有限费用，Riccati 两种规则分别仍有 192/192 亏损。128²、20 子步下仍有 18 个原无效，另新增 25 个无效。保留两条观测和求解时序例外。

确认组使用独立源码目录，所有新增分析代码仅操作已开启的开发组。64 项制备通过，六卡重训已完成 44 项，另两卡做全时刻分支检查。本节未读取确认终点。

### 2026-12-20 18:17 北京时间，新增实际输入核验

64 项制备和 64 项独立重训均已退出成功。[实际输入收据](wave10_risk/registration/inputs.json)的 SHA-256 为 `ea4dab1bc6a1b64ef91d156cf9f075962b91eb4115d3f0b20fb5c04fccfdde18`。在核验覆盖范围内，52,736 个训练或评估原始初态、同样数量的投影、16,384 条评估驱动及噪声行、512 条教师流均无新增重复或历史精确重合。历史核验覆盖已列出的 Wave-10 记录，不排除未记录的输入、局部前缀或近似相同的值。历史 394 条复核记录与归档一致。部分旧开发输入按配方重建，单独核对实际收据。固定标签 42 仅用于确定性 FIR，没有跨块训练样本复用。

[独立核对](../paper/wave10/review/risk_registration.py)不调用模拟器，重算五个清单文件和输入文件的摘要，逐项验证 64 个锚点、256 个观察器及全部 1,536 项干预配置。九项出错模拟和完整性测试通过。未读取确认结果。新版开发对照 c44d53b 只使用原开发起点，13 项解析和权限测试及两组共 1,440 条试跑决策通过，随后启动六个 H500 作业。开发读取程序单独提交，确认组保持 bcb37ba。

### 2026-12-20 18:23 北京时间，旧开发输入的固定方向结果

[两步菜单试验](../docs/WAVE10_RISK_CROSSMODEL.md)的 432,000 个闭环决策均无故障。每个任务用三个已知开发拟合各 16 个起点。相对 v3 同一控制器，原 64 起点批量改前 16 个后 48,000 次选择无变化，收益最大绝对偏差小于 2.5×10⁻¹³ 个百分点。首次计时汇总把方法轴和时间轴调换，维度检查拒绝读取。按每种方法 500 个事件重新读取，未改原始时间。九种两期预测模型在 Turb 固定 C 方向下全都亏损。即使给真实状态、真实积分器、完整打分和两期外力预览，平均收益仍为 −13.07%，38/48 亏损。Jets 对应为 +52.72%。[逐端点](wave10_risk/development/model_outcomes.csv)、[同一状态的排序差](wave10_risk/development/model_probes.csv)和[批宽核验](wave10_risk/development/model_width.csv)分列。

按开发发现新增独立的[方向替换](../docs/WAVE10_RISK_DIRECTION.md)。对相同状态的共同长度提案及整体符号干预先做解析和数值检查。19 个用例、640 个 H20 决策通过后启动 6 项 H500。既有确认分配全部不变。用已关闭的 350 项流场开发结果，另行核对未干预输入与事前保留配方中是否有同样种子、原场、投影、驱动和噪声，均可定位。未完组不纳入这个计数。

### 2026-12-20 18:29 北京时间，方向和幅度的配对开发对照

008ed81 的 6 项 H500 作业均成功，192,000 个独立演进的决策均无技术失败，复用同一批旧状态的真实预览比较。f0f9162 校验输入、射线长度、命令和末期计费。[完整说明和图](../docs/WAVE10_RISK_DIRECTION_RESULTS.md)。相同到达状态下，等长真场方向比 C 方向的短期最低费用低 267/288 次。按各自状态重新执行，Turb 等长规则的收益差为 +6.14 个百分点，两者仍亏。允许真场提案使用自身幅度后增至 +16.87%，最差十分之一 +3.25%，48 个起点全部获益。动作 RMS 由 0.058 增至 0.127。只翻转符号时为 −11.94%。三拟合、特权真场和未来外力，属于新增确认之外的事后诊断。12 项输入与比较复核在 Windows 和 Linux 通过，7 张统计表完全一致。当前只剩两项旧开发全时刻检查，确认评估尚未开始。

### 2026-12-20 18:41 北京时间，盲测八卡启动和开发集 P1 收束

确认组在 worker1 于 18:31:44 同时分配首批 examine_0000 至 examine_0007，调度主进程 545706，每张卡单进程。继续使用 bcb37ba 的原始归档与锁，未读取确认结果。十八项全延拓开发作业已自然退出成功。当前工作量日志核对不包含确认组。

[配对图与 P1 结论](../docs/WAVE10_RISK_FEEDBACK_RESULTS.md)。全部 54 条历史的策略差分误差小于 2.1 × 10⁻¹¹。Turb 上原始 C 的三个起点用零余量做离线筛选都呈正代理量，实际重跑均亏损。Turb 原始 C 和 D 的 6 条配对历史在 13 期均覆盖全部候选，但在 500 期均存在未覆盖项。Jets 校准后的 6 条历史仅 3 条行动，活跃的 58 次选择中有 56 次低估增费。三个拟合不能用来估计普遍失覆盖概率。对照的 192 起点中，Jets 的两个提案器采用尺度余量时均在每个起点输给幅度匹配控制。保留负结果。无需扩大 P1。

[开发账目](wave10_risk/work/work.csv)涉及 49 个作业组。一次启动前中止、一次因缺少登记文档失败并重试，保留故障类型、原诊断摘要及服务器原始错误。共完成 436 项，385 项卡作业 12.4709 卡时，51 项 CPU 作业含重试累计 3.4418 进程小时。流场工作量列只汇总有场周期记录的作业。376 项[物理记录](wave10_risk/work/development_inputs.csv)均可匹配事前保留输入，按方案复用不重复计为独立样本。登记时冻结的三个训练组与全部 21 个模型文件通过摘要核对。392 项风险测试通过，另新增 3 项账目测试。Windows 和 Linux 独立执行 13 项新增测试，覆盖、筛选、物理干预及设备工时七张表逐字节相同，资源收据重读一致。

### 2026-12-20 18:54 北京时间，预测器独立重拟合

首批八项确认技术退出成功，平均 770.2 秒，下一批八卡自动领取。未打开结果。开发期[按工况分解](../docs/WAVE10_RISK_FORECAST_RESULTS.md)复算 17,164 行与所有校准箱，Windows 和 Linux 的 9,404 行汇总相同。七项新测试通过。复核 104 个投影特征计分作业的训练来源并独立重拟合，跨平台预测偏差小于 3.41 × 10⁻¹⁰。仅一组新开发拟合时，Jets 特权历史的投影版混合 AUROC 为 .930，组内为 .486。纯传感器的两值分别为 .923 与 .552。冻结传感器排列和真实一步筛选差异很大，后续在旧开发输入上检查重建算子与重训，不改确认试验。

### 2026-12-20 18:58 北京时间，新几何条件的训练数据

[开发重训方案](../docs/WAVE10_RISK_TRANSFER.md)使用原三个开发训练集和同一组固定起点。只在 worker1 CPU 上操作。六组 n16、H20 试跑通过，改动执行器后的训练输入 Gram 最大误差低于 5.25 × 10⁻⁸，读出与原生输入算子的最大差异为 3.50 × 10⁻¹⁰ 以内。实际输入、首帧投影及传感器相同，方向标签和动作随控制空间更改。18 个 CPU 进程已开始 144 项原尺寸训练流重建。新增测试中，三步合成训练与原 C 代码逐权重哈希完全一致。

### 2026-12-20 19:06 北京时间，几何条件闭环试跑

geo13 初始数据、模型和计分的独立源码版本为 6e609cd、9dab952、338d339。八个计分预检在 19:04 结束，16 个起点，20 个决策期，联合读取和 29,440 个物理场周期。原始与预检路径第一步提案及方向一致，参考积分、初态、驱动和噪声逐项配对，原始无效分子、分母和报警数均为零。传感器位置、物理读出和输入算子摘要与既有四条件逐一相符。九项控制与三项独立读表测试通过，全批归档测试留待结果产生后。全训练流 45/144，确认组 16/1,536，八卡持续运行。两套资料分离。

### 2026-12-20 19:22 北京时间，固定历史重抽外力

[开发条件分布](../docs/WAVE10_RISK_FUTURES.md)。同一个第 50 期提案及相同的局部真费用，后续外力可以改变净增费的符号。Jets 试跑原续段至 H100 为 −0.19736，四个新续段均为正，五条实际反馈路径均仍省费。两项试跑核对输入权重、活动决策和截至首段的账目后，19:17:50 启动 192 个旧开发起点的扩展。仅在 worker1 上使用 24 个低优先级 CPU 插槽，累计 6,144 个计划外力重抽和 192 个原续段。两类目标不可互换。已用合成分布独立验证误差分解和八个主检验，其中检验逐一核算所有可能的 0 至 32 个达标块及缺项。GPU 上只读状态与计时。未打开确认组方向。

### 2026-12-20 19:34 北京时间，几何条件的训练过程及独立核验

144 项教师重建在 19:24:32 正常关闭。7,114,752 个观察时刻中 461 个失效后时刻不用于损失，21 条记录均先有有限报警后有非有限结果。原布局与执行器 Turb 12、Jets 4，单频 3、1，跨频 1、0。保留全部训练轨迹和首个告警。全部 24 项观察器重训及同一批样本的 FIR 在 19:29:56 结束，800 次更新和权重身份均核对，FIR 正规方程残差最大 9.993 × 10⁻¹⁶。96 项完整计分在 19:30 启动主进程 596946。独立复算的 H100 两个试跑共 14 项，仍在等待最后两组 256² 积分。确认仍只读进度。新增[逐起点复核](../docs/WAVE10_RISK_START_AUDIT.md)在四个旧开发参考和十个已关闭开发作业上预演，完整确认模式要求唯一解封凭据。

### 2026-12-20 19:45 北京时间，开发脉冲与反馈及空间加密

[逐起点配对图](wave10_risk/figures/pulse_feedback.png)与[条件表](../docs/WAVE10_RISK_DEVELOPMENT.md)。第 50 期当期获准而长期单脉冲增费的提案两任务各 87 个，其所在实际持续反馈路径有 75 个和 0 个亏损。所属历史三个拟合各 64 起点。不是 87 个独立重训。图中的横坐标需要看到未来。操作性预测另列。

[H100 脉冲独立通量](../docs/WAVE10_RISK_FUTURE_FLUX.md)14 项 19:44:17 完成，无失效。Jets 同一脉冲在原驱动省费、四条重抽均增费，七种时空精度都保留。Turb 首次重抽在 128² 加密变为增费，从初态使用 256² 加密则轻微省费。Windows 和 Linux 独立低网格全轨迹复算一致。完整 H500 未来重抽仍进行中。新增[方法配对表程序](../paper/wave10/review/risk_confirm_control.py)仅用合成输入和旧开发作业验证，主比较保持登记版本。

### 2026-12-20 20:00 北京时间，数值比较与预测分层

[独立复核](../docs/WAVE10_RISK_START_AUDIT.md)增加按完整块比较网格、脉冲、反馈与首跳，以及把混合 AUROC 的计数拆成四类可复算的配对。Windows 和 Linux 18/18 项通过。首个 Linux 测试目录缺训练特征与跳转档案，补同一份开发数据后完整通过。四个旧试跑中 H50 前缀预报筛选历史反转，Turb、Jets 混合排序分别 .832、.878，同条件同拟合内分别 .485、.547。单脉冲风险的同起点异工况比较分别 .504 和 .429。仅作开发演练。没有读取未解封确认方向。19:58 采样八卡 98.8% 至 100%，每卡约 15 GiB，保持单进程。

### 2026-12-20 20:14 北京时间，条件风险与信息边界

[已知来流下首跳方向的概率](../docs/WAVE10_RISK_ROTATION_LAW.md)。192 个旧 CPU 分块逐值重建此前 57,600 个子步幅度区间。Turb 全幅加密组的 192 条已知历史里，仅 81 条整周期概率区间支持超过半数的方向，90 条区间为 [0,1]。Jets 相同规模分组为 192、0，实测 17 个方向错。补充[条件遗憾分析](../docs/WAVE10_RISK_INFORMATION.md)固定在 192 项未来重抽的完整结果读取前，限定于两个候选、实际已知历史与条件随机数假设，不属于原确认。首次系数提取缺模块路径，PID 627600 未生成条目。627731 完成首批四起点，627837 完成其余复算并核对已有分块。对应日志全部保留。

### 2026-12-20 20:51 北京时间，首跳范围、交替观测与末段检验

[首跳做功分区](../docs/WAVE10_RISK_SECTORS.md)的全部 960 份均通过，原网格和加密网格上的完整支撑判定分别从 55、34 增至 99、85。保留所有多数方向与实测不符的情况。两平台独立重算一致至数值容差。只读确认家族的启动、心跳和退出记录，80/1,536 项完成，8 张卡在跑。

[交替测量](../docs/WAVE10_RISK_SCAN.md)的六组原训练流有 17 段报警或失效，其中 16 段非有限。54 份读出正规方程残差均低于 1.28×10⁻¹⁵。20 期试跑的手工历史重算动作误差为零，分解残差低于 1.1×10⁻¹⁵。完整组 24 个作业 20:41 启动，主进程 652845。最初 Windows 例程名和布局键未通过测试，已在调度前修正。Linux 首次临时测试缺旧复算包，补入只读来源后与 Windows 均 18 项通过。新[末八期协议](../docs/WAVE10_RISK_TAIL.md)在已知当前驱动和年龄下，只在开发历史检验净费用方向与实际反馈。所有新增 CPU 任务限 worker1。

### 2026-12-20 20:57 北京时间，单个未来区段的干预

[未来相位干预](../docs/WAVE10_RISK_ONE_PHASE.md)首组 18 个与其余 72 个作业全部完成。90 个条件各五种积分，全部 450 个结果有效。两项 Jets 单段 y 相位干预的同一对选项在所有复算上都能给第 50 期提案相反的 H100 价值，Turb 无同类记录。两项复算表跨平台逐字节匹配。两条历史都来自旧开发资料。当前八卡组至少 88 项完成，未解封。CPU 末段试跑没有报警或失效，492 期的六个完整前缀 20:51 启动。

### 2026-12-20 21:08 北京时间，剩余费用的小样本复算

[末段检查](../docs/WAVE10_RISK_TAIL.md)已贯通两条短历史。四种反馈的分账误差均小于 10⁻¹⁵。两个有未知转向的首期均外包过宽，不能定向。双平台离线复算六张表一致。Windows 13 项通过、整组检查待数据。Linux 独立读表和边界测试 8 项通过、1 项待数据。谱场另用只允许指定复数列的读取器。早期篡改测试使用无穷端点加常数没有改变输入，改为选取有限项后验证。已完成 5/6 组 H492 前缀。八卡确认进度 96/1,536，仅检查心跳及完成标记。

### 2026-12-20 21:23 北京时间，从初态核算连续角度

六组 H492 前缀与两次[完整末段试跑](../docs/WAVE10_RISK_TAIL.md)通过。末段费用最大误差 Turb 1.60×10⁻¹⁵、Jets 4.17×10⁻¹⁷。Turb 的 30 个可行未知段计算均触及上限，Jets 的 36 个均在预算内，不能以计算可用代替符号可判。21:20 起运行剩余 118 项，主进程 685995。

[连续角度案例](../docs/WAVE10_RISK_ANGLE.md)使用独立整数积分，原点从已存的初始谱场开始。前缀作业 initial_0000_e4dbf76405 用 37.1 秒，至第 82 期价差 +0.26891，双精度通量复算最大出入 1.10×10⁻¹⁴。最左、最右两个小区间各五个角度的整个后缀未见越界。21:20 起 12 个 CPU 槽补齐剩余 62 个区间，主进程 686014。双平台各 9 项整数测试通过，最初检验脚本对布尔掩码取负的写法已在启动前更正。盲测八个进程仍正常，仅依据状态估计北京时间明日 04:03 收齐。

### 2026-12-20 21:32 北京时间，固定历史的角度风险

[Jets 旧例的条件计算](../docs/WAVE10_RISK_ANGLE.md)65 份工作全部完成。八次累计检查省费，第九次转亏。只改变 83–91 期的一维相位，至第 92 期全部增费，第 93 期才有不同方向。H100 省费概率下界 50.5004%，平均却至少多付 0.02813。知道其他条件的最优二元选择是零，仍比预知该角度多付至少 0.06358。对原始离散算例和选定历史的条件结果，不是样本总体推断。两个平台各 14 项测试，3,489 次通量交叉核验，前缀和 3 个完整整数区间跨平台一致。首次紧凑读取因源码换行表示不同而中止，已核对 CRLF 归档字节。盲测未动。

### 2026-12-20 21:34 北京时间，末段五种真实反馈

[末八期实验](../docs/WAVE10_RISK_TAIL.md)收齐全部 120 个末段起点与加密配对。600 次实际结算与 1,920 次决策分支通过。Local 上可能换相的提案中，Turb 可判 0/187，Jets 可判 108/175，无误判。Bound 在原网格两项任务上末段损失均为 0/48，但平均收益比 Hold 低 .527 和 .874 点。全程 Turb 仍有 44/48 亏损。保留保守性和开销的负面证据。正式盲测保持封存。

### 2026-12-20 21:48 北京时间，额外未来信息的条件风险

[释放未来随机性的试验](../docs/WAVE10_RISK_REVEAL.md)保持 Jets 第 50 期的脉冲不变，基本未来在 50 之后完全重抽。每组另九条与其共享指定信息。引入精确整数变换加速，跨核复算公共前缀、换号附近区间及越界保护。首个旧范围试跑中，仅共享时间的后续在第 71 期触及网格涡量 10 的计算上限。保留旧执行，另版只扩充零次参考允许范围。原有九条全部整数与第十条至 70 的记录均匹配，独立通量 50 个端点通过。reveal21/draw 21:45:26 开始，主进程 707549，36 个 CPU 槽共 512 个作业。按单组 45.49 秒估算为 26 进程小时。两平台均 30 项测试通过，等待数据的 1 项后验检查单列。八卡确认组未解封。

### 2026-12-20 22:24 北京时间，Turb 剩余成本与末次换相

在[末期试验](../docs/WAVE10_RISK_LAST.md)中将一次响应扩到三次，四条开发试跑的 19 组不同提案全部完成。10 个 Local 到达场中 8 个可判，2 个有合法异号见证。起点 9 在 493 期脉冲后的七次累计结算均省费，至 500 却必然增费。494 期的脉冲最终仅取决于是否换相。固定历史下，独立报反概率 .25 的预警不会改善最优符号判错率，但对 494 期的二选一，平均能少付至少 .000850。保留全程和受限菜单的区别。14 项本地测试通过，1 项等待全量。其余 44 条于 22:19:19 启动，主进程 739103。全部留在 worker1 的 CPU。八卡 confirm 尚未解封。

### 2026-12-20 22:30 北京时间，三阶外包与反馈

末段两批共 48 条历史已收齐。原 Local 全部 187 次可能换相，其中 44 次最早可能在第 500 期换相。三阶可判 42 次，其余两次均有异号见证。重开反馈时 Guard1 在自己的 44 次中可判 43 次。和 Hold1、Preview1 三者实际历史逐条一致，Guard1 的平均区间计算多耗 56.57 秒每起点。全程六种规则均有 44/48 条亏损。两平台各 15 项测试通过，13 张表逐字节一致，Windows 完成一次独立整数复算。59 份纯整数重跑与平流式三种网格复查于 22:28 启动。八卡作业仍封存。

### 2026-12-20 22:35 北京时间，未来信息量和预报极限

[Jets 条件实验](../docs/WAVE10_RISK_REVEAL.md)全部闭合。2,048 组十种延拓，9/20,480 个费用方向未定。只知道历史时增费概率在 [.69568,.75601]，最佳二选一相对预知全部未来的期望遗憾至少 .05402。已知切换日期时，相位相对幅度的最优 Brier 改善至少多 .04962。36 个单侧同时界，含两个相位非加性交互的下界 .02001。64 组三网格的 3,200 个端点无越界或符号变化，Windows 和 Linux 各 36 项测试通过，八表逐字节一致。这是选定单条开发历史上的条件问题。保留此前失败尝试和条件分布不同的反例。

### 2026-12-20 22:42 北京时间，时序与空间采样

[交错与轮换](../docs/WAVE10_RISK_SCAN.md)完成 24 个 H500 作业，3,456 条受控和 384 条零轨迹。Turb 的时差项降低，学习后的共同路径 MSE 反而在三拟合上全部升高，长期收益提高 .557 个百分点，仍为 −14.391%。Jets 的前两项均改善，长期收益差 +.080 个百分点，一拟合下降。每种方法在相同起点和读数时钟上逐次闭环。两平台各 18 项测试通过，五张逐起点和汇总表字节一致，保留训练无效前缀。只作三次旧拟合的描述。

### 2026-12-20 22:44 北京时间，终期决策复核

[终期整数与时空复算](../docs/WAVE10_RISK_LAST.md)的 59 个不同事件均精确重现。127 个含重复驱动的条目通过名义网格和两种加密，未变号。完整结果与日志均保留，辅助包装器更换目录后未能写退出标记，另核对两份产物、逐任务结束、脚本断言与进程退出，未补写标记。另有 [143 次多期未知决策](../docs/WAVE10_RISK_RENEW.md)，试组 3 个作业 14 个决策中 7 个见到严格异号，其余 33 个作业已按既定表启动，仅使用旧数据。

### 2026-12-20 22:51 北京时间，未知外力可翻转的到达决策

[36 份多期历史](../docs/WAVE10_RISK_RENEW.md)全部闭合，143 次决策中有 54 次证明异号，27 次仅固定日期改变该次换相的方向或幅度即可。98 次 Local 采纳中有 30 次可翻转，9 次原实现增费。499 个日期的半步长差分与伴随绝对差至多 2.74×10⁻¹⁰。Windows 与 Linux 四表一致。另启动独立网格检查及两期未知的定向全支持计算。新旧确认流程保持隔离。

### 2026-12-20 22:59 北京时间，逐分支独立积分

[143 次多期来场](../docs/WAVE10_RISK_RENEW.md)全部重现。平流形式独立重建来场和 1,233 项配对价格。另用 NumPy 整数重现全部 286 份定点收据。严格异号的 54 对在时间、时空加密后仍异号，另有两项未选中候选换号。下一步已按[预定单坐标干预](../docs/WAVE10_RISK_CUBE.md)在 143 个时点覆盖 1,620 份不同的驱动，其中 249 份直接回指旧整数收据。确认组仍封存。

### 2026-12-20 23:12 北京时间，单坐标与自适应信息

[1,620 个合法未来](../docs/WAVE10_RISK_CUBE.md)全部严格定向。20/143 次决策缺任一项就可能选错，[自适应读取且允许随机化](../docs/WAVE10_RISK_QUERY.md)也需要 4 项才能保证选对。允许随机预选问题后，自适应的额外平均收益很小。核对两类各 715 个预算和实际枚举函数，四维至多三问的自适应表有 8,406 种，预选 942 种。Windows、Linux 各 26 项测试通过，11 表一致。有限菜单事后开发，不能代替连续分布或总体收益。

### 2026-12-20 23:23 北京时间，终点前两期与连续信息的试算

34 份[两期区间](../docs/WAVE10_RISK_RENEW.md)全部完成。含已证异号的完整 38 次中，21 次统一省费、7 次统一增费、4 次异号、6 次跨零。继续单独细化全部未定的 6 次。另有[连续分布计算](../docs/WAVE10_RISK_PATCH.md)四个角单元通过，12 个独立检查最大偏差 1.71×10⁻¹⁴。首次写表函数导入不正确，已修复复算，无需改动任何价格或作业。其余 252 项在独立目录执行。

### 2026-12-20 23:32 北京时间，有限表与连续条件风险

[询问问题的两个证明](../docs/WAVE10_RISK_QUERY.md)已写入匿名稿。独立乘积坐标与严格异号给出连续期望遗憾严格为正的条件。对于事件专属的阈值表，保证选对需要读取的最坏项数恰好是各自有翻转作用的项数，715 行核验一致。读数模型、随机决策树下界和信息价值计算有明确前例，不作优先权主张。六项区间重组、预算停止、强制最早换相和时间权重等 16 项本地检查通过。确认组未解封。

### 2026-12-20 23:45 北京时间，匿名定点复算包

[独立离线包](../docs/WAVE10_RISK_DECISION_PACKET.md)在 Windows 与 Linux 的空目录通过核验。59 个来场、1,620 个不同外力、715 个预算与原计算一致。另启动包内的纯 NumPy 复算两次决策和 Linux 全量复算。匿名稿已包含终期界、连续先验和查询证明，正文 8 页，未投稿。补充分区的内部标签与早期开发的 refine 重名，导出目的地分为 refine_renew 与既有 refine，旧目录保持原样。

### 2026-12-20 23:52 北京时间，规划和门控复算

[880 行开发时钟](../docs/WAVE10_RISK_CONTROL_RESULTS.md)和[反馈筛选](../docs/WAVE10_RISK_FEEDBACK_RESULTS.md)已接入匿名稿。新增两项排版核查通过，核对分母、时延访问条件、动作数和失败时的缺失值。两张附表和五个窗口从 CSV 生成，正文 8 页。纯 NumPy 已逐整数复算四阶终点案例，五阶与独立打包复算继续。

### 2026-12-21 00:00 北京时间，执行器与传感器迁移

[迁移复算](../docs/WAVE10_RISK_TRANSFER_RESULTS.md)共 286 项。10,752 条 H500 闭环完成，训练失效 21 条独立保留。Jets 平移后冻结 C 全亏，重训后全正，线性校正仍亏 6/192。Turb 更换执行器后 FIR 在单频 3/3 块和跨频 2/3 块超过重训 C。五张表在两个平台逐字节相同。八卡确认组只查进度，15:58 UTC 完成 200/1,536 项。

### 2026-12-21 00:11 北京时间，连续先验与命令重放

[连续先验](../docs/WAVE10_RISK_PATCH.md)完成 256 个单元、516 个独立平流价格。原先有限表给出的四项必要读数有两次低估，已证至少 22/143 次在连续核上三次自适应读取仍有正的条件期望遗憾。Windows 首次整表读取内存不足，改为分块整数边缘和，五张表与 Linux 原全表逐字节相同。纯 NumPy 两种展开阶数均通过逐整数复算。[固定命令对照](../docs/WAVE10_RISK_SWAP.md)小试六块同支撑重放完全一致，输入均方最大误差 1.43×10⁻¹⁴。现已启动 H500 组 72 块，PID 827152。

### 2026-12-21 00:30 北京时间，两期完整分类和输入预留

[六个未定动作的 384 个分区](../docs/WAVE10_RISK_RENEW.md)全数核对。入口变量遮蔽已改正。未来最多两期未知的 82 次中，59 次必省、17 次必亏、6 次异号，已定向的 76 次与实际费差方向一致。[四项独立复核协议](../docs/WAVE10_RISK_EXCHANGE.md)已在先前确认与正式命令重放开封前登记。把既有 v10 输入摘要从头重建后，新增两种流场各 32 个拟合块，未发现种子相撞。开始生成独立训练数据。

### 2026-12-21 00:31 北京时间，连续支持的全部变量

[逐坐标补查](../docs/WAVE10_RISK_STAR.md)完成 33/33，重复包括两次连续核定量分析。现在 54 次原多期异号中，52 次必须询问全部四项，2 次日期已定也必须询问另三项。计入原来的一步通过和拒绝。独立平流检查 261 个价格全部在原网格整数界内，时间加密无变号，时空同时加密 9 点变号、5 个证据结构失效。这一结论不外推到细网格。四个测试通过，六张基本表跨平台一致。

### 2026-12-21 00:50 北京时间，本轮边界与发布核验

收束点是 v10/examine 的 1,536 项完整家族。00:45:40 的调度记录为 240 项正常退出、8 项运行、无失败。未看确认输出，设备空出后不再接下一轮。按实测耗时更新的预计结束时刻为 04:18，按完成状态决定是否解封。[只读核验](../docs/WAVE10_RISK_START_AUDIT.md)新增单独的 ZIP 与算力核对程序。首次测试中将卡号排序当成尝试顺序，已改为按是否最终成功索引，连同块、起点、控制、预测、数值灵敏度的 26 项测试通过。未更改冻结代码。

此前启动的重复未来、固定命令重放、匿名整数复算按原作业继续。独立的 g30 输入准备在已检查范围内未见已知相撞，8 组既有开发训练的权重摘要重建一致。g30/refits 在 00:37:59 已以 48 个 CPU 进程启动，清单共 192 项。输入与教学流的最终重复排查仍待全部重训完成，不判定全新样本有效性。本轮不接 g30 控制评价，不与前八项合并检验。未启动的扩展和新分辨率试验均留待另行安排。

### 2026-12-21 00:59 北京时间，封存期复算演练

[八项主检验匿名入口](../paper/wave10/review/CONFIRMATION.md)及原有五类复核用例，Windows 和 Linux 各通过 29 项。Linux 首轮缺旧跳变与基准文件，补入只读开发副本后两项跳过均已执行。合成的固定相位无效分母应同时影响物理方向和预测，初次测试只预期后者，已修正测试期望。另用合成表检验中英文展示，涵盖拒绝重复行、缺失与发布数字不符，2 项通过。匿名稿补入八项设计、信息时钟、估计量与功效，尚未读取测试数值。00:59:43 完成 265/1,536，八个工作进程在运行。本次只做原组收束。

### 2026-12-21 01:08 北京时间，固定前缀的 192 项已收齐

01:02:04，future14/suffix 正常结束。192 份来场、6,144 条条件重抽、另 192 份原续段。已关单后只做汇总、复算和排版。两个流场的 96/96 份历史中的单次动作相对零都随重抽换号，完整反馈是 Turb 89/96、Jets 0/96。原驱动下 CPU 与先前 GPU 比较，前 50 期 9,600 个筛选结果相同，到 H500 的 Turb 单脉冲与闭环分别有 28 和 5 个结局换号。限定同一 CPU 前缀及离散化的[条件误差与遗憾界](../docs/WAVE10_RISK_INFORMATION.md)、[平台敏感性与图](../docs/WAVE10_RISK_FUTURES.md)已归档。20 项测试通过，两个系统的八张 CSV 逐字节一致。八卡同组已完成 287/1,536 项，未开封。

### 2026-12-21 02:38 北京时间，命令重放与整数复算关闭

02:27:35，[72 个固定命令重放](../docs/WAVE10_RISK_SWAP.md)全部成功。11,520 条 H500 重放的同支撑费用逐期完全一致，无报警或无效。对 Turb 的单频匹配 FIR，固定原命令换算子为 −6.91 点，固定新命令换算子为 +13.15 点。匹配闭环改善不只来自输入几何。原三拟合为开发样本。五张表跨平台逐字节一致，11 项测试通过，稿件和中文表的 60 格各自与 CSV 符合。

02:29:31，[匿名定点包](../docs/WAVE10_RISK_DECISION_PACKET.md)从指定来场全部重新积分成功。59 个来场、143 组菜单、1,620 个不同未来、715 项预算，四张表与 Windows 快速复算的 SHA-256 相同，3 项测试通过。八卡确认清单截至 02:36 已有 488 项正常退出。不同作业种类的运行时间有差异，按实际退出时刻收束。

### 2026-12-21 04:07 北京时间，补充重训封存

03:46:53 完成 g30/refits 全部 192 项，04:03:59 完成原始层核验。[训练归档](../docs/WAVE10_RISK_EXCHANGE_TRAINING.md)逐项列出 256 套 C 与 FIR、按三种执行器配对的 512 份教学输入、393,216 条教学轨迹中触发报警的 226 条及屏蔽的 5,465 帧。仅在可比输入的核验范围内未见历史重复。没有评价 G1–G4。便携训练复核与确认表复算入口的三个测试通过。04:05:48 八卡已关闭 938/1,536 项，尚未解封。

### 2026-12-21 04:53 北京时间，八卡确认整组关闭并解封

04:40:01，worker1 的 v10/examine 以 1,536/1,536 正常退出，无重试。04:41 八张卡利用率均为零，未接后续任务。原登记程序核验三组文件后于 04:44:16 写入唯一解封凭据，04:44:47 汇总结束。[八项确认](../docs/WAVE10_RISK_CONFIRMATION.md)通过块数依次为 32、32、32、0、11、0、0、0。外力干预和真场联合对照通过，五项预测未通过。物理方向在加密网格保持，仍有逐起点换号。授权范围止于本轮收束。

20 张表的 43,808 行在 Windows 和 Linux 独立复算，18 张逐字节相同，两张有微小浮点差。匿名配对包从支付和标签重建全部 256 个块判断。检查发现历史审计 CSV 的默认行尾转换与发布收据不符，已改检出属性，旧三张表用干净检出和 Git 归档逐字节通过。原登记 435 个源码及协议文件按 Windows 归档方式全部符合。确认、数值、封包及验证脚本 70 项测试通过，原始归档字节比对另 1 项通过。剩余 2,048 对的独立 CPU 核算与审稿复核还在进行。

### 2026-12-21 05:09 北京时间，本轮收束并暂停

04:56:13，原登记的[独立 CPU 核算](../docs/WAVE10_RISK_CONFIRMATION_RK.md)全部成功退出。512 个分片、2,048 对、153,600 次子步比较未见区间越界或已判方向错误。Turb 原网格与细网格各可判 141/512、77/512，Jets 各 325/512，延长到八期均有反例。首次连接紧凑记录时读者索取了未导出的 prefix 字段，已改为从所有原始配置核验。原记录与登记代码不变。Windows 与 Linux 同时核对过原始支付与 64 组方向保留。另归档 v10 输入准备和重训收据，披露教学告警。g30 仍然只有重训。

独立[反方模拟评审](../docs/WAVE10_FINAL_REVIEW.md)给出 7/10，弱接收，信心 4/5，建议 Negative Results。读者独立复算了八项主检验，未为后加入的 CPU 核验打分。第 5 项的两个未见条件分别仅 0 和 7 块达标，按登记先平均再比最佳基线为 11。Turb 第 50 期净增费在时空加密时有 69/128 次换号。真场联合相比连续首动作多 1.71 点，不能把相对固定方向菜单的改善都归于多步规划。已补充 35 行逐条件结果，明确理论适用集，并把 Jets 固相显示值由 −10.57% 修正为 −10.56%。[报告](wave10_analysis_report.md)已生成并复核，含 12 节、93 张表、39 幅图。

相关测试 633 项通过，1 项因没有可选的 flux 全组档案跳过。该组未启动，本轮不为补齐测试而新增实验。报告和发布读者另行复验 18 项通过。匿名增补包首次在 Windows 上因文件名排序差异未通过，已逐行核对名称与摘要，两个系统独立运行成功。旧私稿保存在本地 `output/review/prior-to-v10`。新稿正文 8 页，共 132 页。用 166 个文件的源码 ZIP 和固定模板在干净目录重编，132 页文字与交付 PDF 逐页一致。稿件、源码与匿名包仅在本地保存，未向会议提交。

05:08:50 再核对 worker1，八卡利用率均为 0%，每张占用 2 MiB，当前用户未见 Wave 10 训练或积分进程。没有向新队列派发。保留原 41,928 项主清单、2,075 项技术复核、已锁定源码和所有历史文件。按用户指定的 1,536 项边界暂停，未安排后续自动任务。
