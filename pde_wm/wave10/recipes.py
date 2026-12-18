"""Versioned recipes. All hyperparameter searches use development data only."""
from __future__ import annotations

import hashlib
import itertools
import json

ENV = dict(ks="ks1d_burnin", jets="ns2d_jets_switch", turb="ns2d_turb_switch", legacy="ns2d_jets")
FIXED = {"linear", "zero_res", "zero", "dmdc", "oracle"}
TRAIN = [101, 102, 103]


def job(kind, hypothesis, **cfg):
    key = dict(kind=kind, **cfg)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    label = "_".join(str(cfg[k]) for k in ("env", "ds", "method", "seed") if k in cfg)
    return dict(experiment_id=f"{kind}_{label}_{digest}", hypothesis=hypothesis, **key)


def schedules(env):
    return ["multi_jump", "drift"] if env in ("turb", "jets") else ["stationary"]


def recipe(phase, envs=("ks", "jets", "turb"), datasets=(42,), seeds=TRAIN):
    if phase.startswith(("internal_","replica_")):
        from .internal_study import recipes
        yield from recipes(phase)
        return
    if phase.startswith("external_confirm_"):
        from .external_confirm import recipes
        yield from recipes(phase)
        return
    if phase.startswith("external_candidate_"):
        from .external_candidate import recipes
        yield from recipes(phase)
        return
    if phase.startswith("external_"):
        from .external import recipes
        yield from recipes(phase)
        return
    if phase in ("withdraw_cpu","withdraw_gpu"):
        from .withdrawal_refine import recipes
        yield from recipes(phase,envs,datasets,seeds)
        return
    if phase=="transport":
        from .transport import recipes
        yield from recipes(phase,envs,datasets,seeds)
        return
    if phase.startswith("decision_"):
        from .decision import recipes
        yield from recipes(phase, envs, datasets, seeds)
        return
    for env, ds in itertools.product(envs, datasets):
        if phase in ("continuation_fit","continuation_pilot","continuation_test"):
            if ds not in (42,202709) or env not in ("turb","jets","ks"):
                raise ValueError("The continuation pilot is for development only")
            arms=[]
            for obj,cov in itertools.product(("kf_state","kf_joint"),("offline","extended")):
                if phase=="continuation_fit":
                    yield job("continuation","Refit linear dynamics and measurement maps on the same coverage.",
                              env=env,ds=ds,seed=42,objective=obj,coverage=cov,sensors="default",device="cpu",protocol=1)
                arms.extend([[obj,cov,scale,"history"] for scale in (.25,.5)])
            if phase!="continuation_fit":
                pilot=phase=="continuation_pilot"
                for sched in (schedules(env)[:1] if pilot else schedules(env)):
                    yield job("panel","Separate linear identification from history length and access to continuations.",
                              env=env,ds=ds,seed=42,schedule=sched,arms=arms,n=32 if pilot else 64,
                              horizon=500,device="cuda",protocol=1)
        elif phase.startswith("harmonic_"):
            from .harmonics import NAMES
            if env not in ("turb","jets") or ds not in (42,202709):
                raise ValueError("Development-only observation study")
            if phase=="harmonic_stream":
                for shard in range(8):
                    yield job("teach","Read symmetry-related sensors on the identical training paths.",env=env,ds=ds,
                              shard=shard,n=256,horizon=192,device="cuda",protocol=1,collect_harmonics=True)
                continue
            for sensors in NAMES:
                key=dict(env=env,ds=ds,sensors=sensors)
                if phase=="harmonic_fit":
                    for obj,cov in (("load_filter","forcing"),("fir","extended")):
                        yield job(obj,"Fit deterministic causal controls at fixed sensor count.",**key,
                                  seed=42,objective=obj,coverage=cov,device="cpu",protocol=1)
                elif phase=="harmonic_train":
                    for s in seeds:
                        for obj,cov in (("direct","forcing"),("contrast","extended"),
                                        ("direct","extended"),("state","extended")):
                            yield job("observer","Recover task directions with the same training budget.",**key,
                                      seed=s,objective=obj,coverage=cov,updates=800,device="cuda",protocol=1)
                elif phase in ("harmonic_pilot","harmonic_test"):
                    pilot = phase=="harmonic_pilot"
                    for s in ((seeds[0],42) if pilot else (*seeds,42)):
                        if s==42:
                            arms=[["load_filter","forcing",q,"forcing_span"] for q in (.25,.5,1.)]
                            arms.extend([["fir","extended",.25,a] for a in ("history","forcing_span")])
                        else:
                            arms=[["direct","forcing",q,"forcing_span"] for q in (.25,.5,1.)]
                            arms.extend([[obj,"extended",.25,a] for obj in ("contrast","direct","state")
                                         for a in ("history","forcing_span")])
                        for schedule in (["multi_jump"] if pilot else schedules(env)):
                            yield job("panel","Swap directly observed quadratures at equal sensor budget.",**key,
                                      seed=s,schedule=schedule,n=32 if pilot else 64,horizon=500,
                                      arms=arms,device="cuda",protocol=1)
                elif phase=="harmonic_baseline":
                    for method in ("linear","dmdc","ph","gru","free"):
                        for t in ([42] if method in FIXED else seeds):
                            yield job("eval","Recalibrate classical and MPC controls for each harmonic layout.",**key,
                                      method=method,seed=t,n=64,horizon=500,schedule="multi_jump",cohort="dev",
                                      mode="adaptive",steps=6,policy="original",detail=True)
                else:
                    raise ValueError(phase)
        elif phase in ("load_fit","load_train","load_test"):
            if env not in ("jets","turb") or ds not in (42,202709):
                raise ValueError("Development load-filter comparison")
            for sensors in ("default","task_grid"):
                if phase=="load_fit":
                    yield job("load_filter","Predict actuator load from action-corrected sensor increments.",
                              env=env,ds=ds,seed=42,objective="load_filter",coverage="forcing",
                              sensors=sensors,device="cpu",protocol=1)
                elif phase=="load_train":
                    if sensors=="task_grid":
                        for s in seeds:
                            yield job("observer","Predict actuator load from matched alternative sensors.",
                                      env=env,ds=ds,seed=s,objective="direct",coverage="forcing",
                                      sensors=sensors,updates=800,device="cuda",protocol=1)
                else:
                    for sched in schedules(env):
                        for s in (*seeds,42):
                            if s==42:
                                arms=[["load_filter","forcing",scale,"forcing_span"] for scale in (.25,.5,1.)]
                            else:
                                arms=[["direct","forcing",scale,"forcing_span"] for scale in (.25,.5,1.)]
                                if sensors=="task_grid":
                                    arms.extend([["contrast","extended",scale,"forcing_span"]
                                                 for scale in (.125,.25,.5)])
                            yield job("panel","Compare causal recurrent and linear predictions of actuator loads.",
                                      env=env,ds=ds,schedule=sched,seed=s,n=64,horizon=500,
                                      arms=arms,sensors=sensors,device="cuda",protocol=1)
        elif phase=="force_cross":
            from .forcing import NULLS
            if env not in ("jets","turb") or ds not in (42,202709):
                raise ValueError("Development forcing intervention")
            # Five fixed rotation draws, as well as a matched-norm control.
            for seed in (*seeds,42):
                arms = []
                if seed!=42:
                    arms = [["contrast","extended",.25,m] for m in
                            ("history","forcing_span","matched_norm","orthogonal",*NULLS)]
                    yield job("panel","Separate actuator geometry from restricted dimensionality at fixed gain.",
                              env=env,ds=ds,schedule="multi_jump",seed=seed,n=64,horizon=500,
                              arms=arms,device="cuda",protocol=1)
                methods = ("fir",) if seed==42 else ("state","direct","contrast")
                arms = [[obj,"extended",s,"forcing_span"] for obj in methods for s in (.125,.25,.5)]
                if seed!=42:
                    arms.extend([["direct","forcing",s,"forcing_span"] for s in (.25,.5)])
                for sched in schedules(env):
                    yield job("panel","Vary estimation, scale and disturbance under a fixed force projection.",
                              env=env,ds=ds,schedule=sched,seed=seed,n=64,horizon=500,
                              arms=arms,device="cuda",protocol=1)
        elif phase=="force_oracle":
            if env not in ("jets","turb") or ds not in (42,202709):
                raise ValueError("Development forcing oracle")
            yield job("physical","Privileged reference using contemporaneous loads or full field.",
                      env=env, ds=ds, schedule="multi_jump", n=32, horizon=500,
                      device="cuda", phase_oracle=True, protocol=1)
        elif phase in ("force_train","force_screen"):
            if env not in ("jets","turb") or ds not in (42,202709):
                raise ValueError("Development phase-forcing experiment")
            for seed in seeds:
                if phase=="force_train":
                    yield job("observer","Predict actuator load from previous actions and sparse observations.",
                              env=env, ds=ds, seed=seed, objective="direct", coverage="forcing",
                              sensors="default", updates=800, protocol=1, device="cuda")
                else:
                    arms = [["contrast","extended",.25,mode] for mode in
                            ("history","forcing_span","orthogonal","random_span","matched_norm")]
                    arms.extend([["direct","forcing",s,"forcing_span"] for s in (.25,.5,1.)])
                    yield job("panel","Separate forcing direction, magnitude and delayed sensing.",
                              env=env, ds=ds, schedule="multi_jump", seed=seed, n=32, horizon=500,
                              arms=arms, device="cuda", protocol=1)
        elif phase in ("panel_cpu","panel_cpu_smoke"):
            if ds not in (42,202709):
                raise ValueError("Development data only")
            for seed in ([42] if phase=="panel_cpu_smoke" else [*seeds,42]):
                objs = ("fir",) if seed==42 else ("contrast","state","direct")
                arms = [[obj,coverage,s,"history"] for coverage in ("extended","offline")
                        for obj in objs for s in (.25,.5)]
                yield job("panel","Pair sensor-only controllers with the original CPU control matrix.",
                          env=env,ds=ds,schedule=schedules(env)[0],seed=seed,n=64,
                          horizon=500 if phase=="panel_cpu" else 20,arms=arms,
                          device="cpu",match_cpu=True,protocol=1)
        elif phase.startswith("grid_"):
            from .design import NAMES
            if ds not in (42,202709):
                raise ValueError("Layout selection is development-only")
            if phase == "grid_fit":
                yield job("design", "Hold the number and precision of point sensors fixed and vary their positions.",
                          env=env, ds=ds, device="cpu", protocol=1)
            elif phase == "grid_stream":
                for shard in range(8):
                    yield job("teach", "Verify a bit-identical teacher and read additional sensor layouts.",
                              env=env, ds=ds, shard=shard, n=256, horizon=192, device="cuda",
                              collect_grid=True, protocol=1)
            elif phase == "grid_fir":
                for sensors in NAMES:
                    yield job("fir", "Estimate the actuator readout with fixed ridge and matched measurements.",
                              env=env, ds=ds, seed=42, objective="fir", coverage="extended", sensors=sensors,
                              device="cpu", protocol=1)
            elif phase == "grid_train":
                for sensors, seed, objective in itertools.product(NAMES, seeds, ("state","contrast","direct")):
                    yield job("observer", "Use identical training and deployment layouts, with matched streams.",
                              env=env, ds=ds, seed=seed, objective=objective, coverage="extended",
                              sensors=sensors, updates=800, protocol=1, device="cuda")
            elif phase == "grid_test":
                for sensors in NAMES:
                    for s in schedules(env):
                        for seed in (*seeds,42):
                            models = ("state","contrast","direct") if seed != 42 else ("fir",)
                            arms = [[obj,"extended",scale,"history"] for obj in models for scale in (.25,.5)]
                            yield job("panel", "Ablate the geometry of a fixed sensor budget under two feedback scales.",
                                      env=env, ds=ds, schedule=s, seed=seed, n=64, horizon=500,
                                      sensors=sensors, arms=arms, device="cuda", protocol=1)
            elif phase == "grid_baseline":
                for m, sensors in itertools.product(("linear","dmdc","ph","free","gru"), NAMES):
                    for t in ([42] if m in FIXED else seeds):
                        yield job("eval", "Compare recalibrated filters using identical train-only layouts.",
                                  env=env, ds=ds, seed=t, method=m, n=64, horizon=500, schedule=schedules(env)[0],
                                  cohort="dev", mode="adaptive", steps=6, policy="original", detail=True,
                                  sensors=sensors)
            else:
                raise ValueError("Unregistered measurement design")
        elif phase in ("fir_fit", "fir_panel"):
            if ds not in (42, 202709):
                raise ValueError("Development FIR only")
            for coverage in ("offline", "extended", "noact"):
                if phase == "fir_fit":
                    yield job("fir", "Integrate training corruption in a fixed eight-tap ridge estimator.",
                              env=env, ds=ds, seed=42, objective="fir", coverage=coverage, sensors="default",
                              device="cpu", protocol=1)
            if phase == "fir_panel":
                arms = [["fir", c, s, "history"] for c in ("offline", "extended", "noact") for s in (.25, .5)]
                for sched in (*schedules(env), "id", "ood"):
                    h = (20 if env == "ks" else 16) if sched in ("id","ood") else 500
                    yield job("panel", "Compare fixed finite-memory and recurrent observers under identical control.",
                              env=env, ds=ds, seed=42, schedule=sched, n=64, horizon=h,
                              arms=arms, cohort="short" if h<500 else "dev", device="cuda", protocol=1)
        elif phase == "noact":
            if ds not in (42, 202709):
                raise ValueError("Development only")
            for seed in seeds:
                for objective in ("state", "contrast", "direct"):
                    yield job("observer", "Remove the action channel during both supervised learning and control.",
                              env=env, ds=ds, seed=seed, objective=objective, coverage="noact",
                              sensors="default", updates=800, protocol=1, device="cuda")
        elif phase == "switch":
            from .switching import CUTS, TARGETS
            for source in recipe("work_audit", [env], [ds], seeds):
                for target in TARGETS:
                    yield job("switch", "Measure downstream effects of a controlled prefix with paired zero tails.",
                              env=env, ds=ds, seed=source["seed"], n=64, horizon=500, schedule=source["schedule"],
                              device="cuda", source=source["experiment_id"], target=target, cuts=list(CUTS), protocol=1)
        elif phase == "work_audit":
            if ds not in (42, 202709):
                raise ValueError("Development only")
            for seed in seeds:
                arms = [[obj, cov, .25, "history"] for obj, cov in
                        (("state", "extended"), ("contrast", "extended"), ("direct", "extended"),
                         ("contrast", "offline"), ("contrast", "noact"))]
                yield job("panel", "Decompose true one-step saving at the same state and exogenous forcing.",
                          env=env, ds=ds, schedule=schedules(env)[0], seed=seed, n=64, horizon=500, arms=arms,
                          device="cuda", protocol=1, work_audit=True)
        elif phase == "noact_panel":
            if ds not in (42, 202709):
                raise ValueError("Development only")
            for seed in seeds:
                arms = [[obj, cov, .5, history] for obj in ("state", "contrast", "direct")
                        for (cov, history) in (("noact", "history"), ("extended", "noact"),
                                               ("extended", "history"))]
                yield job("panel", "Separate action-channel confounding from temporal state inference.",
                          env=env, ds=ds, schedule=schedules(env)[0], seed=seed, n=64, horizon=500, arms=arms,
                          device="cuda", protocol=1)
        elif phase in ("feedback_pilot", "feedback_screen"):
            if ds not in (42, 202709):
                raise ValueError("Development only")
            options = [("direct", "policy8"), ("direct", "policy1"), ("direct", "scratch8"),
                       ("direct", "onpolicy"), ("contrast", "policy8"), ("contrast", "joint8"),
                       ("state", "policy8"), ("state", "joint8")]
            if phase == "feedback_pilot":
                for objective, coverage in options:
                    yield job("feedback", "Control for distribution shift and access to a differentiable PDE.",
                              env=env, ds=ds, seed=seeds[0], objective=objective, coverage=coverage,
                              chunks=256, n=32, span=8, scale=.5, device="cuda", protocol=1)
            else:
                for obj, cov in options:
                    arms = [[obj, cov, scale, "history"] for scale in (.1, .25, .5, .75)]
                    yield job("panel", "Check realized long-horizon costs after on-policy calibration.",
                              env=env, ds=ds, seed=seeds[0], schedule=schedules(env)[0],
                              n=32, horizon=500, arms=arms, device="cuda", protocol=1)
        elif phase in ("panel_stress", "panel_short", "panel_transfer"):
            if ds not in (42, 202709):
                raise ValueError("Only development data can screen a feedback intervention")
            specs = []
            if phase == "panel_stress":
                options = [dict(mask="drop50"), dict(mask="blackout"), dict(noise_std=.5),
                           dict(sensors="shifted"), dict(reset=True)]
                specs.extend((schedules(env)[0], 500, o) for o in options)
                if env in ("jets", "turb"):
                    specs.extend(("drift", 500, dict(intensity=x)) for x in (.5, 1.5, 2.))
            elif phase == "panel_short":
                specs.extend((s, 20 if env == "ks" else 16, dict(cohort="short")) for s in ("id", "ood"))
            elif ds == 202709:
                specs.extend((s, 500, dict(train_ds=42)) for s in schedules(env))
            for schedule, h, opts in specs:
                history = "reset" if opts.pop("reset", False) else "history"
                arms = [[objective, coverage, scale, history] for coverage in ("offline", "extended")
                        for objective in ("contrast", "state") for scale in (.25, .5)]
                for seed in seeds:
                    yield job("panel", "Test exogenous shift and history without changing the controller.",
                              env=env, ds=ds, schedule=schedule, seed=seed, n=64, horizon=h,
                              arms=arms, device="cuda", protocol=1, **opts)
        elif phase == "panel_dev":
            if ds not in (42, 202709):
                raise ValueError("Development data only")
            for seed in seeds:
                for coverage in ("extended", "offline"):
                    arms = [[obj, coverage, scale, "history"]
                            for obj in ("state", "contrast", "direct", "rank")
                            for scale in (.25, .5)]
                    for s in schedules(env):
                        yield job("panel", "Isolate the observer loss from the amount of training coverage.",
                                  env=env, ds=ds, schedule=s, seed=seed, n=64, horizon=500, arms=arms,
                                  device="cuda", protocol=1)
        elif phase == "panel_pilot":
            if ds not in (42, 202709):
                raise ValueError("Pilot requires development data")
            for coverage in ("offline", "extended"):
                # Compare the same transfer gains across all observers, no privileged inputs.
                arms = [[objective, coverage, scale, "history"]
                        for objective in ("state", "contrast", "direct", "rank")
                        for scale in (.25, .5, .75, 1.)]
                for s in schedules(env):
                    yield job("panel", "Test how actuator-direction supervision transfers to physical control.",
                              env=env, ds=ds, schedule=s, seed=seeds[0], n=16, horizon=500,
                              arms=arms, device="cuda", protocol=1)
        elif phase in ("observer_pilot", "observer_train", "observer_layout"):
            if ds not in (42, 202709):
                raise ValueError("Reserved datasets require a locked observer matrix")
            for seed in (seeds[:1] if phase == "observer_pilot" else seeds):
                for coverage in ("extended", "offline"):
                    for objective in ("state", "contrast", "direct", "rank"):
                        if phase == "observer_layout" and objective in ("direct", "rank"):
                            continue
                        yield job("observer", "Compare state and decision losses on matched histories.",
                                  env=env, ds=ds, seed=seed, objective=objective, coverage=coverage,
                                  sensors="shifted" if phase == "observer_layout" else "default",
                                  updates=800, protocol=1, device="cuda")
        elif phase in ("teach", "confirm_teach"):
            if phase == "teach" and ds not in (42, 202709):
                raise ValueError("Training coverage is reserved until lock")
            for shard in range(8):
                yield job("teach", "Use training-only continuations for paired observer supervision.",
                          env=env, ds=ds, shard=shard, n=256, horizon=192, device="cuda", protocol=1)
        elif phase == "physical":
            if ds not in (42, 202709):
                raise ValueError("This diagnostic is for development only")
            for s in schedules(env):
                yield job("physical", "Compare privileged actuator work and full-state one-step planning.",
                          env=env, ds=ds, schedule=s, n=64, horizon=500, device="cuda", protocol=1)
        elif phase == "prepare":
            yield job("prepare", "One train-only anchor and classical controller for all arms.", env=env, ds=ds)
        elif phase in ("banks", "solver_banks", "stress_banks", "confirm_banks"):
            spec = []
            if phase == "banks":
                spec.extend((s, "dev", 1, 1.) for s in schedules(env))
                spec.extend((s, "short", 1, 1.) for s in ["id", "ood"])
                if ds == 42 and env != "legacy":
                    spec.extend((s, "e4", 1, 1.) for s in schedules(env))
            if phase == "solver_banks":
                spec.extend((s, "e4", r, 1.) for s in schedules(env) for r in (2, 4))
            if phase == "stress_banks" and env in ("jets", "turb"):
                spec.extend(("drift", "dev", 1, x) for x in (.5, 1.5, 2.))
            if phase == "confirm_banks":
                spec.extend((s, "confirm", 1, 1.) for s in schedules(env))
            for sched, cohort, r, intensity in spec:
                yield job("bank", "Hold physical time, initial states and exogenous inputs fixed.",
                          env=env, ds=ds, schedule=sched, cohort=cohort, refine=r, intensity=intensity)
        elif phase == "train":
            for method in ("ph", "free", "gru", "linear", "zero_res", "lowrank"):
                for seed in ([42] if method in FIXED else seeds):
                    yield job("train", "Freeze representation and minibatch random stream before evaluation.",
                              env=env, ds=ds, method=method, seed=seed,
                              epochs=0 if method in FIXED else 60, device="cpu")
        else:
            yield from evaluation(phase, env, ds, seeds)


def evaluation(phase, env, ds, seeds):
    if ds not in (42, 202709) and not phase.startswith("confirm"):
        raise ValueError("Development phases cannot consume reserved datasets")
    first = seeds[0]
    sched = schedules(env)[0]

    def control(method="ph", seed=first, schedule=sched, cohort="dev", n=16, horizon=100,
                mode="adaptive", steps=6, policy="original", detail=True, **kw):
        if method in FIXED:
            seed = 42
        return job("eval", "Compare control on paired exogenous inputs, including all failures.",
                   env=env, ds=ds, method=method, seed=seed, schedule=schedule, cohort=cohort, n=n,
                   horizon=horizon, mode=mode, steps=steps, policy=policy, detail=detail, **kw)

    def original(method, seed, schedule, **kw):
        return control(method, seed, schedule, cohort="e4", n=32, horizon=500, legacy=True,
                       steps=20, save_states=True, **kw)

    if phase == "e4_check":
        for s in schedules(env):
            for m in ("ph", "gru", "linear"):
                for train in ([42] if m == "linear" else (42, 43, 44)):
                    yield original(m, train, s)
    elif phase == "replay":
        for s in schedules(env):
            for train in (42, 43, 44):
                source = original("ph", train, s)
                for ref, scale in [(1, 1.), (2, 1.), (4, 1.), (1, .25), (1, .50), (1, .75)]:
                    yield job("replay", "Separate solver failure from a finite executed policy prefix.",
                              env=env, ds=ds, method="ph", seed=train, schedule=s, cohort="e4",
                              n=32, horizon=500, source=source["experiment_id"], refine=ref, scale=scale)
    elif phase == "isolate":
        for s in schedules(env):
            for r in (2, 4):
                yield original("ph", 42, s, refine=r)
            for x in (.25, .5, .75):
                yield original("ph", 42, s, scale=x)
            for mode in ("no_update", "projection", "alternate", "fixed"):
                yield original("ph", 42, s, mode=mode)
            for length in (2, 12):
                yield original("ph", 42, s, length=length)
            for m in ("zero", "dmdc"):
                yield control(m, schedule=s, cohort="e4", n=32, horizon=500, save_states=True)
    elif phase == "oracle":
        for s in schedules(env):
            yield control("oracle", schedule=s, horizon=20, steps=2, length=3)
            yield control("oracle", schedule=s, horizon=100, steps=2, length=3)
            for m in ("linear", "ph", "free", "gru"):
                for mode in ("projection", "adaptive"):
                    yield control(m, schedule=s, steps=2, length=3, mode=mode)
    elif phase == "filter_pilot":
        for m in ("linear", "free", "ph"):
            for mode in ("adaptive", "fixed", "no_history", "no_update", "clip", "mix0.5"):
                yield control(m, mode=mode)
            for mode in ("adaptive", "fixed"):
                for budget in (2, 20):
                    yield control(m, steps=budget, mode=mode)
        for mode in ("mix0.25", "mix0.75", "fixed0", "adaptive0", "alternate"):
            yield control(mode=mode)
        for mode in ("adaptive", "fixed"):
            yield control("gru", mode=mode)
    elif phase == "mpc_pilot":
        for m in ("linear", "free", "ph", "gru"):
            for budget in (1, 2, 5, 6, 10, 20, 40):
                yield control(m, steps=budget)
            for policy in ("action", "smooth", "trust", "uncertainty", "anchor", "fallback"):
                yield control(m, policy=policy)
            for x in (.25, .5, .75):
                yield control(m, scale=x)
    elif phase in ("stress_pilot", "stress_base"):
        configs = [dict(mask="drop50"), dict(mask="blackout"), dict(noise_std=.5),
                   dict(sensors="shifted"), dict(mode="no_history")]
        for opt in configs:
            for m in ("linear", "dmdc", "ph", "free", "gru"):
                if m == "dmdc" and opt.get("mode") == "no_history":
                    continue
                for t in ([42] if m in FIXED else seeds[:1] if phase == "stress_pilot" else seeds):
                    yield control(m, t, n=16 if phase == "stress_pilot" else 64, horizon=500, **opt)
        if env in ("turb", "jets"):
            for x in (.5, 1., 1.5, 2.):
                for m in ("linear", "dmdc", "ph", "free", "gru"):
                    for t in ([42] if m in FIXED else seeds[:1] if phase == "stress_pilot" else seeds):
                        yield control(m, t, "drift", n=16 if phase == "stress_pilot" else 64,
                                      horizon=500, intensity=x)
    elif phase == "matched_law":
        for m in ("linear","ph","gru","free"):
            for t in ([42] if m in FIXED else seeds):
                for scale,mode in itertools.product((.25,.5),("adaptive","fixed")):
                    yield control(m,t,n=64,horizon=500,policy="work",scale=scale,mode=mode,detail=False)
    elif phase == "subspace_state":
        if env != "ks":
            raise ValueError("The expanded subspace study uses KS")
        for m in ("linear", "free", "ph", "gru"):
            for t in seeds:
                yield control(m, t, n=64, horizon=500, mode="subspace", objective="state",
                              coverage="extended", observer_seed=t)
    elif phase == "mechanism":
        # Deliberately use the first schedule on both datasets for each of the four controllers.
        for m in ("linear", "free", "ph", "gru"):
            for t in ([42] if m in FIXED else seeds):
                for scale in (1., .25, .5):
                    params = {} if scale == 1. else dict(scale=scale)
                    yield control(m, t, horizon=500, n=64, **params)
                for mode in ("fixed", "gate_task", "gate_state"):
                    yield control(m, t, horizon=500, n=64, mode=mode)
            for t in seeds:
                for loss in ("state", "contrast"):
                    yield control(m, t, n=64, horizon=500, mode="observer", objective=loss,
                                  coverage="extended", observer_seed=t)
                if env == "ks":
                    yield control(m, t, n=64, horizon=500, mode="subspace", objective="contrast",
                                  coverage="extended", observer_seed=t)
    elif phase == "gate_pilot":
        for m in ("linear", "free", "ph", "gru"):
            for mode in ("gate_task", "gate_state"):
                yield control(m, mode=mode, horizon=500)
            for scale in (.25, .5, 1.):
                yield control(m, policy="work", scale=scale, horizon=500)
            for mode in ("observer", "subspace"):
                for objective in ("state", "contrast"):
                    yield control(m, objective=objective, observer_seed=first, coverage="extended",
                                  mode=mode, horizon=500)
    elif phase == "long_pilot":
        # H100 screening exposed saturation and large negative effects even when
        # the single-step objective improved. Test each intervention at H500.
        for m in ("linear", "free", "ph", "gru"):
            for budget in (1, 2, 5, 6, 10, 20, 40):
                yield control(m, horizon=500, steps=budget)
            for policy in ("action", "smooth", "trust", "uncertainty", "anchor", "fallback"):
                yield control(m, horizon=500, policy=policy)
            for x in (.1, .25, .5, .75):
                yield control(m, horizon=500, scale=x)
            for mode in ("fixed", "alternate", "clip"):
                yield control(m, horizon=500, mode=mode)
        for mode in ("no_history", "no_update", "projection", "mix0.25", "mix0.5", "mix0.75"):
            yield control(mode=mode, horizon=500)
    elif phase == "filter_cross":
        # Complete the requested B1 matrix once its central interventions are verified.
        for m in ("linear", "free", "ph"):
            for mode in ("adaptive", "fixed", "no_history", "no_update", "clip", "mix0.5"):
                for budget in (2, 6, 20):
                    yield control(m, steps=budget, mode=mode)
            for mode in ("mix0.25", "mix0.75", "fixed0", "adaptive0"):
                yield control(m, mode=mode)
    elif phase == "short":
        for s in ("id", "ood"):
            for m in ("ph", "free", "gru", "linear", "lowrank", "zero_res", "dmdc", "zero"):
                for seed in ([42] if m in FIXED else seeds):
                    for mode in (["adaptive", "fixed"] if m in ("ph", "free", "linear", "gru") else ["adaptive"]):
                        yield control(m, seed, s, "short", n=64, horizon=None, mode=mode, steps=20)
    elif phase == "transfer" and ds == 202709:
        for s in schedules(env):
            for m in ("linear", "dmdc", "ph", "gru", "free", "lowrank"):
                for seed in ([42] if m in FIXED else seeds):
                    for mode in (["adaptive", "fixed"] if m == "ph" else ["adaptive"]):
                        yield control(m, seed, s, n=64, horizon=500, steps=20, mode=mode, train_ds=42)
    elif phase == "development":
        for s in schedules(env):
            for m in ("zero", "linear", "dmdc", "ph", "gru", "free", "lowrank", "zero_res"):
                for seed in ([42] if m in FIXED else seeds):
                    yield control(m, seed, s, n=64, horizon=500, steps=20, save_states=True)
                    if m in ("ph", "free", "linear", "gru"):
                        yield control(m, seed, s, n=64, horizon=500, steps=20, mode="fixed")
    else:
        raise ValueError(f"Unknown phase: {phase}")
