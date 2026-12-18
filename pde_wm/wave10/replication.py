"""Supplement the crossed study with independent dataset and training pairs.

Every replication has its own dataset, teacher population, training draw,
and 256 test starts. A binary outcome counts once for a whole replication.
Crossed training and trajectory counts never enter the binomial test.
"""
from __future__ import annotations

import math

from .recipes import job, schedules

# Fixed disjoint pseudorandom streams, including derived seeds. Deliberately
# choose a stride larger than the built-in +17 shift of the forcing generator.
BLOCKS=tuple((511013+137*j,601+2*j) for j in range(32))
REPLICA_DATA=tuple(d for d,t in BLOCKS)
STAGES=("generate","prepare","banks","design","teach","stream","quadrature","observer","fir",
        "main","geometry","layout","withdraw")
PHASES=tuple("replica_"+s for s in STAGES)
ALPHA=.05
FAMILY=53


def endpoints(env):
    tests=[("contrast",q) for q in ("zero","state","direct","fir")]
    if env!="ks":
        tests += [("projected",q) for q in ("zero","contrast","norm","random_mean","direct_projected","fir_projected")]
        tests += [("task_half",q) for q in ("zero","direct_half")]
        tests += [("task_load",q) for q in ("zero","default_load","task_half","task_recurrent")]
        tests += [("cos_load",q) for q in ("zero","sin_load","default_load","task_load")]
    tests += [("reversal","majority"),("withdrawal","early"),("withdrawal","middle")]
    return tests


def binom_tail(wins,n,p=.5):
    if not (0<=wins<=n and n>0 and 0.<=p<=1.):
        raise ValueError("Invalid sign count")
    return sum(math.comb(n,j)*p**j*(1.-p)**(n-j) for j in range(wins,n+1))


def lower_bound(wins,n,family=FAMILY):
    if not wins:
        return 0.
    lo,hi=0.,1.
    for _ in range(64):
        mid=.5*(lo+hi)
        if binom_tail(wins,n,mid)<ALPHA/family:
            lo=mid
        else:
            hi=mid
    return lo


def recipes(phase):
    from .internal_study import STUDY,N,MAIN,NULLS,ENVS,law,main_condition
    if phase not in PHASES:
        raise ValueError(phase)
    name=phase.removeprefix("replica_")
    if name=="withdraw":
        from .internal_study import withdrawal_tasks
        yield from withdrawal_tasks(phase)
        return
    for d,t in BLOCKS:
        for e in ENVS:
            if e=="ks" and name in ("design","stream","quadrature","geometry","layout"):
                continue
            def make(kind,**kw):
                return job(kind,"Test the frequency of reliable wins over independent training and data draws.",
                           preregistration=dict(study=STUDY,phase=phase),env=e,ds=d,**kw)
            def panel(seed,arms,**kw):
                return make("panel",**main_condition(e),seed=seed,arms=arms,n=N,device="cuda",protocol=1,**kw)
            s=MAIN[e]
            if name=="generate":
                yield make("generate",n=N,protocol=1,device="cpu")
            elif name=="prepare":
                yield make("prepare")
            elif name=="banks":
                yield make("bank",schedule=schedules(e)[0],cohort="confirm",refine=1,intensity=1.)
            elif name=="design":
                yield make("design",device="cpu",protocol=1)
            elif name in ("teach","stream"):
                for j in range(8):
                    yield make("teach",shard=j,n=N,horizon=192,device="cuda",protocol=1,collect_grid=name=="stream")
            elif name=="quadrature":
                for j in range(8):
                    yield make("teach",shard=j,n=N,horizon=192,device="cuda",protocol=1,collect_harmonics=True)
            elif name=="observer":
                targets=[(a,"default") for a in ("contrast","state","direct")]
                if e!="ks":
                    targets.append(("direct","task_grid"))
                for a,g in targets:
                    yield make("observer",seed=t,objective=a,coverage="extended",sensors=g,
                               updates=800,device="cuda",protocol=1)
                if e!="ks":
                    yield make("observer",seed=t,objective="direct",coverage="forcing",sensors="task_grid",
                               updates=800,device="cuda",protocol=1)
            elif name=="fir":
                yield make("fir",seed=42,objective="fir",coverage="extended",
                           sensors="default",device="cpu",protocol=1)
                if e!="ks":
                    for g in ("default","task_grid","cosine_grid","sine_grid"):
                        yield make("load_filter",seed=42,objective="load_filter",coverage="forcing",sensors=g,
                                   device="cpu",protocol=1)
            elif name=="main":
                yield panel(t,[law(a,s) for a in ("contrast","state","direct")],work_audit=True)
                arms=[law("fir",s)]
                if e!="ks":
                    arms.append(law("fir",s,"extended","forcing_span"))
                    arms.append(law("load_filter",1.,"forcing","forcing_span"))
                yield panel(42,arms)
            elif name=="geometry":
                arms=[law("contrast",s,"extended",m) for m in ("forcing_span","matched_norm",*NULLS)]
                arms.extend([law("direct",s,"extended","forcing_span"),law("direct",.5)])
                yield panel(t,arms)
            elif name=="layout":
                yield panel(t,[law("direct",.5),law("direct",.5,"forcing","forcing_span")],sensors="task_grid")
                for g in ("task_grid","cosine_grid","sine_grid"):
                    yield panel(42,[law("load_filter",1.,"forcing","forcing_span")],sensors=g)
            else:
                raise ValueError(name)


def seed_audit(dataset_ids,labels):
    """Check the principal derived Torch streams for overlap across experiments.

    Each random source is shared only intentionally across PDEs and methods.
    The teacher seed and +17 apply separately to controls and to forcing.
    """
    seen={}
    def add(key,tag):
        if key<0 or key>=2**32 or key in seen:
            raise ValueError(f"Seed collision at {key}: {seen.get(key)} and {tag}")
        seen[key]=tag
    for k in (20301,20302,62019,960010):
        add(k,"algorithm")
    for d in dataset_ids:
        for root in (d,740000+d,740017+d):
            add(root,("data",d))
        for i in range(8):
            v=5_000_000+100*d+i
            add(v,("act",d,i))
            add(v+17,("fp",d,i))
    for t in labels:
        add(t,("initialization",t))
        for j in range(800):
            add(8_000_000+t*10000+j,("observer",t,j))
        for j in range(1,61):
            add(50000+t+1000*j,("residual",t,j))
    return len(seen)
