"""Synthetic evidence only. Neither reserved data generator runs here."""
from types import SimpleNamespace

import numpy as np
import pytest

from pde_wm.wave10 import internal_study as plan, replication as rep
from scripts import summarize_wave10_replication as trial


def test_digest_and_replication_fit_coverage():
    assert plan.sealed() and plan.config_digest() in plan.DOC.read_text(encoding="utf-8")
    assigned, fits, trials, sources, replays = {},set(),set(),set(),set()
    counts=[0,0]
    for j,phases in enumerate((plan.PHASES,rep.PHASES)):
        for phase in phases:
            for c in plan.recipes(phase):
                counts[j]+=1
                assert c["experiment_id"] not in assigned
                assigned[c["experiment_id"]]=c.get("device","cpu")
                if not j:
                    continue
                k,e,d=c["kind"],c["env"],c["ds"]
                if k in ("observer","fir","load_filter"):
                    fits.add((e,d,c["sensors"],c["seed"],c["objective"],c["coverage"]))
                if k=="panel":
                    if c.get("work_audit"):
                        sources.add(c["experiment_id"])
                    for obj,cov,scale,mode in c["arms"]:
                        trials.add((e,d,c.get("sensors","default"),c["seed"],obj,cov))
                if k=="switch":
                    replays.add(c["source"])
    assert sources==replays and len(sources)==96
    assert trials==fits
    assert counts==[22187,3520]
    assert list(assigned.values()).count("cuda")==6179


def synthetic(e="turb"):
    n=plan.N
    def const(val):
        return np.full((1,1,n),float(val))
    def new(gain):
        return SimpleNamespace(gain=const(gain), J0=const(10.))
    panels={name:new(0) for a,b in rep.endpoints(e) for name in (a,b)}
    panels.update({k:new(.25) for k in plan.NULLS})
    panels.update(contrast=new(-1),projected=new(.5),cut50=new(-2),cut250=new(-3))
    selected={name:dict(n=n,first_latent=[-1]*n,first_nonfinite=[-1]*n,
                        first_physical=[-1]*n) for name in panels}
    selected["contrast"]["audit"]=dict(saving=[.1]*n)
    selected["cut50"]["by_horizon"]={"50":dict(raw_cost=[1]*n,zero_cost=[2]*n)}
    lag={str(t):[.1]*n for t in (100,200,250)}
    return panels,selected,lag


def index(args):
    return {(v["left"],v["right"]):v for v in trial.criteria("turb",*args)}


def test_three_directional_outcomes_and_strict_ties():
    p,s,lag=args=synthetic()
    results=index(args)
    assert results["reversal","majority"]["first"]==1.
    assert results["withdrawal","early"]["first"]==50.
    assert results["withdrawal","middle"]["first"]==pytest.approx(3.)
    assert results["withdrawal","middle"]["second"]==-1.
    for k in [("reversal","majority"),("withdrawal","early"),("withdrawal","middle"),
              ("projected","random_mean")]:
        assert results[k]["win"]==1
    assert results["contrast","zero"]["win"]==results["task_half","zero"]["win"]==0
    s["contrast"]["audit"]["saving"][:128]=[0.]*128
    p["cut250"].gain.fill(-2)
    s["cut50"]["by_horizon"]["50"]["zero_cost"][3]=0
    results=index(args)
    assert not any(r["win"] for (a,b),r in results.items() if a in ("reversal","withdrawal"))
    assert results["withdrawal","early"]["failed_starts"]==1


@pytest.mark.parametrize("alarm",["first_latent","first_physical","first_nonfinite"])
def test_one_alarm_loses_the_entire_affected_batch_only(alarm):
    p,s,lag=args=synthetic()
    s["contrast"][alarm][0]=215
    s[plan.NULLS[3]][alarm][4]=1
    r=index(args)
    assert not r["reversal","majority"]["win"]
    assert not r["withdrawal","middle"]["win"] and r["withdrawal","early"]["win"]
    assert not r["projected","random_mean"]["win"] and r["projected","zero"]["win"]
    p["zero"].gain[0,0,2]=np.nan
    assert not any(i["win"] for i in index(args).values())


def test_batch_assignment_is_an_ordered_complete_diagonal():
    rows=[dict(environment=e,left=a,right=b,training_label=t,dataset=d,win=int(i<26),
               failed_starts=0) for e in plan.ENVS for a,b in rep.endpoints(e)
          for i,(d,t) in enumerate(rep.BLOCKS)]
    summary=trial.test_rows(rows)
    assert len(summary)==53 and all(x["wins"]==26 and x["passes"] for x in summary)
    rows[-1]["training_label"]=rows[0]["training_label"]
    with pytest.raises(ValueError,match="block"):
        trial.test_rows(rows)
    with pytest.raises(ValueError,match="block"):
        trial.test_rows(rows[:-1])


def test_block_effects_keep_cuts_and_mean_of_random_outcomes():
    from scripts.wave10_replication_effects import block_effects
    e="turb"
    panels,selected,lag=synthetic(e)
    for name in ("reversal","majority","early","withdrawal","middle","random_mean"):
        panels.pop(name,None)
        selected.pop(name,None)
    for cut in (0,10,20,50,100,200,250,500):
        if f"cut{cut}" not in panels:
            panels[f"cut{cut}"]=panels["zero"]
            selected[f"cut{cut}"]=selected["zero"]
        lag.setdefault(str(cut),[0.]*plan.N)
    selected["contrast"]["first_latent"][9]=100
    selected[plan.NULLS[0]]["first_physical"][17]=31
    for name,p in panels.items():
        p.J=p.J0*(1-p.gain*.01)
        p.field=p.J
        p.action=np.zeros_like(p.J)
        p.physical=np.asarray(selected[name]["first_physical"])[None,None]>0
        p.latent=np.asarray(selected[name]["first_latent"])[None,None]>0
        p.numerical=np.zeros_like(p.physical)
    events=index((panels,selected,lag))
    rows,contrasts,accounting=block_effects(e,*rep.BLOCKS[0],panels,selected,lag,events)
    lookup={r["arm"]:r for r in rows}
    assert lookup["cut50"]["failure"]==0.
    assert lookup["cut100"]["failure"]==1./plan.N
    assert lookup["random_mean"]["failure"]==1./plan.N
    assert lookup["random_mean"]["gain"]==pytest.approx(.25)
    assert len(contrasts)==len(rep.endpoints(e))-3+9
    q=next(r for r in accounting if (r["start"],r["stop"])==(50,250))
    assert q["total_pp"]==pytest.approx(-1.)
    assert q["immediate_pp"]==pytest.approx(3.)
    assert q["downstream_pp"]==pytest.approx(-4.)
    assert q["reversal"]==1.
    events["projected","norm"]["first"]=7.
    with pytest.raises(ValueError,match="differ"):
        block_effects(e,*rep.BLOCKS[0],panels,selected,lag,events)
