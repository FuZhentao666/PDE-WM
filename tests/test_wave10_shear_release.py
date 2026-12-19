from copy import deepcopy

import numpy as np
import pytest
import torch

from pde_wm import wave10_shear as s
from pde_wm.wave10_batch_stats import tails
from scripts import export_wave10_shear as exp, summarize_wave10_shear as stats


def test_locked_plan():
    lock=exp.read(exp.reg.PIN)
    assert [len(grp) for grp in exp.plan(lock).values()]==[7,7,7,3]
    for key in ("source_sha256","config_sha256","protocol_sha256","labels"):
        with pytest.raises(ValueError):
            exp.plan(dict(lock,**{key:"4"*64}))


def test_fixed_history_pair():
    v=np.arange(3*32,dtype=float).reshape(3,32)
    d={k:v for k in ("gain","saving","cost","effort","failure","adverse",*s.TERMS)}
    same=stats.differences(d,{k:x-1. for k,x in d.items()})
    assert same["gain"]==same["gain_lo"]==same["gain_hi"]==1.
    assert same["cvar10"]==pytest.approx(1.)
    assert same["win"]==1.
    fixed={k:x[:,:1] for k,x in d.items()}
    assert stats.differences(d,fixed)["gain"]==15.5
    assert stats.differences(fixed,fixed)["adverse_hi"] is None
    assert stats.per_phase(dict(gain=v),"mean")["cvar10"]==pytest.approx(33.125)
    assert stats.per_phase(dict(gain=v),1)["gain_hi"] is not None


def test_history_resampled_as_one_unit():
    v=np.random.default_rng(350).normal(size=(3,32))
    weights=stats.counts(32)[:29]
    samples=stats.tail_samples(v,weights)
    brute=[np.mean([tails(np.repeat(row,w))[1] for row in v]) for w in weights]
    np.testing.assert_allclose(samples,brute)
    assert stats.interval(np.array([7.]))==(None,None)
    assert stats.interval(np.full(32,3.))==(3.,3.)
    assert stats.interval(np.full(32,np.nan))==(None,None)
    v[0,0]=np.nan
    with pytest.raises(ValueError):
        stats.tail_samples(v)
    assert stats.per_phase(dict(gain=v),"mean")["cvar10"] is None


def test_links_for_all_panels():
    existing=set()
    for g in s.SCHEMES:
        for axis,a in s.contexts(g):
            for info in s.INFO:
                for p in s.RULES:
                    existing.add((g,axis,a,info,p))
    assert len(existing)==24*4*7
    for item in existing:
        links=list(stats.design(*item))
        assert all(k!=item and k in existing for _,k in links)
        assert len(links)==len(set(links))
        assert {k[-1] for tag,k in links if tag=="policy"}=={"clip","reset","linear","plan"}-{item[-1]}


def test_short_independent_audit():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data=s.inputs("parallel",.37,16,n=s.N,h=7)
        trace=s.simulate(data,dict(side=16,cutoff=4,substeps=3,advection=False),"cpu",False)
        m=s.audit(trace,.37,data["noise"].numpy(),ends=(7,))
        exp.independent(trace,m)
        t=deepcopy(m)
        t["by_horizon"]["7"]["local"][1][20]+=.1
        with pytest.raises(ValueError):
            exp.independent(trace,t)
    finally:
        torch.set_num_threads(old)


def test_bad_denominator_and_alarm():
    z=np.ones((3,246))
    first=-np.ones_like(z,dtype=int)
    m=dict(by_horizon={"20":{"cost":z}},first_physical=first,first_monitor=first,first_nonfinite=first)
    first[1,0]=17
    z[0,0]=0.
    z[2,2]=np.nan
    d=stats.read_panel(m,20)
    assert d["failure"][1].all() and not d["invalid"][1].any()
    assert d["failure"][0].all() and d["adverse"][0].all()
    assert d["failure"][2,2] and d["invalid"][2,2]
    assert not d["failure"][2,3]
