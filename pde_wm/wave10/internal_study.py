"""Immutable registry of internal Wave-10 confirmation assays.

No environment, dataset, treatment or training selection depends on any
outcome. Only the assignment of whole tasks to certified resources varies.
This module imports no simulator and opens no data files during planning.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

from .recipes import FIXED, job, schedules
from . import replication

STUDY = "wave10-internal-v1"
PROTOCOL = 1
DATA_SEEDS = (310017,310019,310031,310043,310049)
SEEDS = (211,223,227,229,233,239,241,251)
ENVS = ("turb","jets","ks")
N = 256
SLICE = 64
FIXED_SEED = 42
MAIN = {"ks":.5, "turb":.25, "jets":.25}
DESIGNS = ("cosine_grid","sine_grid","sufficient_grid")
NULLS = ("random_span","random2","random3","random4","random5")
LOCK = "17d51641161de7e1bc1775c57de0d9bd52f5726656e2bfc124db6aba7ca34011"
DOC = Path(__file__).resolve().parents[2]/"docs"/"WAVE10_INTERNAL_PREREGISTRATION.md"
STAGES = ("generate","prepare","banks","train","teach","observer","fir","load","continuation",
          "gpu_main","gpu_ablate","gpu_geometry","gpu_short","gpu_shift","gpu_refine","gpu_drift",
          "cpu_main","cpu_panel","cpu_subspace","cpu_short","cpu_shift",
          "harmonic_stream","harmonic_train","harmonic_fit","harmonic_test","harmonic_cpu",
          "task_design","task_stream","task_train","task_fir","task_test","task_refine","task_cpu",
          "withdraw")
PHASES = tuple("internal_"+s for s in STAGES)
ALL_PHASES = (*PHASES,*replication.PHASES)
RESERVED = (*DATA_SEEDS,*replication.REPLICA_DATA)


def signature(path=DOC):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def sealed():
    return DOC.is_file() and LOCK==signature()


def validate(task):
    tag = task.get("preregistration",{})
    stage = tag.get("phase") if isinstance(tag,dict) else None
    if stage not in ALL_PHASES or not sealed():
        raise ValueError("Unregistered internal assay or preregistration digest mismatch")
    for spec in recipes(stage):
        if spec["experiment_id"]==task["experiment_id"] and spec==task:
            return
    raise ValueError("Changed internal trial")


def config_digest():
    # Independent of the local filesystem, data, Git and device assignments.
    h = hashlib.sha256()
    for phase in ALL_PHASES:
        for cfg in recipes(phase):
            h.update(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()+b"\n")
    return h.hexdigest()


def shifts(env,short=False):
    if short:
        for split in ("id","ood"):
            yield dict(schedule=split,cohort="short",horizon=20 if env=="ks" else 16,refine=1,intensity=1.)
        return
    sched=schedules(env)[0]
    for s,r,f in ([(sched,2,1.)] if env=="ks" else
                  [(sched,2,1.),("drift",1,1.),("drift",2,1.),("drift",1,2.)]):
        yield dict(schedule=s,cohort="confirm",horizon=500,refine=r,intensity=f)


def main_condition(env):
    return dict(schedule=schedules(env)[0],cohort="confirm",horizon=500,refine=1,intensity=1.)


def law(obj,scale,coverage="extended",history="history"):
    return [obj,coverage,scale,history]


def recipes(phase):
    if phase in replication.PHASES:
        yield from replication.recipes(phase)
        return
    if phase not in PHASES:
        raise ValueError(phase)
    name = phase.removeprefix("internal_")
    # Smaller, predeclared secondary panels for retiming, drift, and alternate arrays.
    small = name in ("cpu_shift","gpu_shift","task_cpu","task_refine") or name.startswith("harmonic_")
    datasets = DATA_SEEDS[:3] if small else DATA_SEEDS
    training = SEEDS[:5] if small else SEEDS
    if name=="withdraw":
        yield from withdrawal_tasks(phase)
        return
    for ds,env in itertools.product(datasets,ENVS):
        if env=="ks" and (name.startswith(("harmonic_","task_")) or name in ("load","gpu_geometry","gpu_drift")):
            continue
        def make(kind,hypothesis,**kw):
            reg=dict(study=STUDY,phase=phase)
            return job(kind,hypothesis,env=env,ds=ds,preregistration=reg,**kw)

        def panel(cond,t,arms,**kw):
            return make("panel","Estimate fixed, paired causal feedback effects on independent starts.",
                        **cond,seed=t,n=N,arms=arms,device="cuda",protocol=1,**kw)

        normal = main_condition(env)
        scale = MAIN[env]
        if name=="generate":
            yield make("generate","Check the independence and contents of the reserved data.",
                       n=N,protocol=1,device="cpu")
        elif name=="prepare":
            yield make("prepare","Cache training-only maps and the historical classical controller.")
        elif name=="banks":
            conditions = [normal,*shifts(env,True),{**normal,"refine":2}]
            if env!="ks":
                conditions.append({**normal,"schedule":"drift"})
            if ds in DATA_SEEDS[:3]:
                conditions.extend(c for c in shifts(env) if c["schedule"]=="drift" and
                                  (c["refine"]!=1 or c["intensity"]!=1.))
            for condition in conditions:
                yield make("bank","Cache the shared physical path, noise and zero control.",
                           **{k:v for k,v in condition.items() if k!="horizon"})
        elif name=="train":
            for m in ("ph","free","gru","lowrank","linear","zero_res"):
                for t in ((42,) if m in FIXED else training):
                    yield make("train","Compare dynamics with a common training anchor.",
                               method=m,seed=t,epochs=0 if m in FIXED else 60,device="cpu")
        elif name=="task_design":
            yield make("design","Use only training data to allocate a fixed number of measurement sites.",
                       device="cpu",protocol=1)
        elif name=="task_stream":
            for j in range(8):
                yield make("teach","Verify and re-read training episodes at alternative positions.",
                           shard=j,n=N,horizon=192,device="cuda",protocol=1,collect_grid=True)
        elif name=="task_train":
            for obj,t in itertools.product(("state","contrast","direct"),training):
                yield make("observer","Use identical sensors and simulator-assisted coverage for matched heads.",
                           seed=t,objective=obj,coverage="extended",sensors="task_grid",updates=800,
                           device="cuda",protocol=1)
            for t in training:
                yield make("observer","Estimate current load on the fixed task-selected sites.",
                           seed=t,objective="direct",coverage="forcing",sensors="task_grid",updates=800,
                           device="cuda",protocol=1)
        elif name=="task_fir":
            yield make("load_filter","Fit the same corrected-increment filter on task-selected sites.",
                       seed=42,objective="load_filter",coverage="forcing",sensors="task_grid",device="cpu",protocol=1)
            yield make("fir","Fit the same ridge control at task-selected sites.",
                       seed=42,objective="fir",coverage="extended",sensors="task_grid",device="cpu",protocol=1)
            for a in ("kf_state","kf_joint"):
                yield make("continuation","Refit the same linear filter on the alternative sensor history.",
                           seed=42,objective=a,coverage="extended",sensors="task_grid",device="cpu",protocol=1)
        elif name in ("task_test","task_refine"):
            for t in (*training,42):
                obj=("fir","kf_state","kf_joint") if t==42 else ("contrast","state","direct")
                arms=[law(a,q) for a in obj for q in (.25,.5)]
                arms.extend(law("load_filter" if t==42 else "direct",q,"forcing","forcing_span") for q in (.5,1.))
                for sched in schedules(env):
                    yield panel({**normal,"schedule":sched,"refine":2 if name=="task_refine" else 1},
                                t,arms,sensors="task_grid")
        elif name in ("teach","harmonic_stream"):
            for j in range(8):
                yield make("teach","Generate or verify identical train-only simulator continuations.",
                           shard=j,n=N,horizon=192,device="cuda",protocol=1,
                           collect_harmonics=name=="harmonic_stream")
        elif name=="observer":
            arms = [(obj,cov) for obj in ("state","contrast","direct") for cov in ("extended","offline")]
            arms.append(("rank","extended"))
            if env!="ks":
                arms.append(("direct","forcing"))
            for t,(obj,cov) in itertools.product(training,arms):
                yield make("observer","Match histories and isolate loss, coverage and prediction target.",
                           seed=t,objective=obj,coverage=cov,sensors="default",updates=800,device="cuda",protocol=1)
        elif name=="continuation":
            for a,cov in itertools.product(("kf_state","kf_joint"),("offline","extended")):
                yield make("continuation","Match the continuation data with a deterministic Kalman filter.",
                           seed=42,objective=a,coverage=cov,sensors="default",device="cpu",protocol=1)
        elif name in ("fir","load","harmonic_fit"):
            targets = {"fir":[("fir","extended"),("fir","offline")],
                       "load":[("load_filter","forcing")],
                       "harmonic_fit":[("fir","extended"),("load_filter","forcing")]}[name]
            for g,(obj,cov) in itertools.product(DESIGNS if name=="harmonic_fit" else ("default",),targets):
                yield make(obj,"Fit one deterministic linear reference per measurement design and stream.",
                           seed=42,objective=obj,coverage=cov,sensors=g,device="cpu",protocol=1)
        elif name=="harmonic_train":
            for g,t,(obj,cov) in itertools.product(DESIGNS,training,(
                    ("contrast","extended"),("state","extended"),("direct","extended"),("direct","forcing"))):
                yield make("observer","Keep training and test measurement maps identical.",
                           seed=t,objective=obj,coverage=cov,sensors=g,updates=800,device="cuda",protocol=1)
        elif name=="gpu_main":
            for t in (*training,42):
                arms = [law(a,scale) for a in (("fir","kf_state","kf_joint") if t==42 else ("contrast","state","direct"))]
                yield panel(normal,t,arms,work_audit=True)
        elif name=="gpu_ablate":
            other = .25 if scale==.5 else .5
            for t in (*training,42):
                obj = ("fir","kf_state","kf_joint") if t==42 else ("contrast","state","direct")
                arms = [law(a,other) for a in obj]+[law(a,scale,"offline") for a in obj]
                if t!=42:
                    arms.append(law("rank",scale))
                yield panel(normal,t,arms)
        elif name=="gpu_geometry":
            for t in (*training,42):
                if t==42:
                    arms = [law("fir",.25,"extended","forcing_span"),
                            law("load_filter",.5,"forcing","forcing_span"),
                            law("load_filter",1.,"forcing","forcing_span")]
                else:
                    arms = [law("contrast",.25,"extended",m) for m in
                            ("forcing_span","matched_norm","orthogonal",*NULLS)]
                    arms += [law(a,.25,"extended","forcing_span") for a in ("direct","state")]
                    arms.extend(law("direct",q,"forcing","forcing_span") for q in (.5,1.))
                yield panel(normal,t,arms)
        elif name in ("gpu_shift","gpu_short","gpu_refine","gpu_drift"):
            if name=="gpu_refine":
                conditions = [{**normal,"refine":2}]
            elif name=="gpu_short":
                conditions = list(shifts(env,True))
            elif name=="gpu_drift":
                conditions = [{**normal,"schedule":"drift"}]
            else:
                conditions = [c for c in shifts(env) if c["schedule"]=="drift" and
                              (c["refine"]!=1 or c["intensity"]!=1.)]
            for condition,t in itertools.product(conditions,(*training,42)):
                arms = [law(a,scale) for a in (("fir","kf_state","kf_joint") if t==42 else ("contrast","state","direct"))]
                if env!="ks":
                    arms += [law("fir" if t==42 else "contrast",.25,"extended","forcing_span"),
                             law("load_filter" if t==42 else "direct",.5,"forcing","forcing_span"),
                             law("load_filter" if t==42 else "direct",1.,"forcing","forcing_span")]
                yield panel(condition,t,arms)
        elif name=="harmonic_test":
            for g,t in itertools.product(DESIGNS,(*training,42)):
                obj=("fir",) if t==42 else ("contrast","state","direct")
                arms=[law(a,.25,"extended",m) for a in obj for m in ("history","forcing_span")]
                arms.extend(law("load_filter" if t==42 else "direct",q,"forcing","forcing_span") for q in (.5,1.))
                for sched in schedules(env):
                    yield panel({**normal,"schedule":sched},t,arms,sensors=g)
        elif name.startswith("cpu_") or name in ("harmonic_cpu","task_cpu"):
            yield from cpu_tasks(make,name,env,normal,scale,training)
        else:
            raise ValueError("Missing registered phase")


def cpu_tasks(make,name,env,normal,scale,training):
    """Use the same CPU batch extent, inputs, zero trajectory and control period."""
    def trial(m,t,offset,case,mode="adaptive",policy="original",**kw):
        return make("eval","Match initial states, training maps, planner and classical references.",
                    method=m,seed=t,n=SLICE,offset=offset,**case,mode=mode,steps=20,length=6,
                    policy=policy,detail=False,**kw)

    def rows(methods):
        for m in methods:
            for t in ((42,) if m in FIXED else training):
                yield m,t

    for offset in range(0,N,SLICE):
        if name=="cpu_main":
            for m,t in rows(("linear","dmdc","zero_res","free","lowrank","ph","gru")):
                yield trial(m,t,offset,normal)
                if m in ("linear","ph","gru","free"):
                    yield trial(m,t,offset,normal,"fixed")
                    yield trial(m,t,offset,normal,policy="work",scale=scale)
        elif name=="cpu_panel":
            for t in (*training,42):
                arms=[law(a,scale) for a in (("fir",) if t==42 else ("contrast","state","direct"))]
                if env!="ks":
                    arms.append(law("fir" if t==42 else "contrast",.25,"extended","forcing_span"))
                yield make("panel","Pair the selected causal rules with CPU MPC and the CPU zero path.",
                           **normal,seed=t,n=SLICE,offset=offset,device="cpu",arms=arms,protocol=1,match_cpu=True)
        elif name=="cpu_subspace":
            if env=="ks":
                for m,t,objective in itertools.product(("linear","free","ph","gru"),training,("state","contrast")):
                    for mode in ("subspace","observer"):
                        yield trial(m,42 if m=="linear" else t,offset,normal,mode,objective=objective,
                                    coverage="extended",observer_seed=t)
        elif name in ("cpu_short","cpu_shift"):
            for cond in shifts(env,name=="cpu_short"):
                for m,t in rows(("linear","dmdc","ph","free","gru","lowrank")):
                    yield trial(m,t,offset,cond)
                    if m in ("linear","ph"):
                        yield trial(m,t,offset,cond,"fixed")
        elif name in ("harmonic_cpu","task_cpu"):
            for g in (DESIGNS if name=="harmonic_cpu" else ("task_grid",)):
                for m,t in rows(("linear","dmdc","ph","free","gru")):
                    yield trial(m,t,offset,normal,sensors=g)
        else:
            raise ValueError(name)


def withdrawal_tasks(phase):
    base_phase="internal_gpu_main" if phase=="internal_withdraw" else "replica_main"
    for c in recipes(base_phase):
        if c["seed"]==42:
            continue
        a=c["arms"][0]
        if a[:2]!=["contrast","extended"] or len(c["arms"])!=3 or not c["work_audit"]:
            raise ValueError("Wrong source for withdrawal")
        yield job("switch","Check the downstream costs of covered prefixes at fixed physical horizon.",
                  env=c["env"],ds=c["ds"],seed=c["seed"],n=N,horizon=500,schedule=c["schedule"],
                  device="cuda",source=c["experiment_id"],target="_".join(map(str,a)),cohort="confirm",
                  cuts=[0,10,20,50,100,200,250,500],protocol=1,preregistration=dict(study=STUDY,phase=phase))
