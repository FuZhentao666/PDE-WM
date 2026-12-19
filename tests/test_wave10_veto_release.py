"""Constructed ledgers for the veto release. No reads of reserved runs."""
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
import pytest
import torch

from pde_wm import wave10_veto as s
from scripts import export_wave10_veto as ex
from scripts import summarize_wave10_veto as stats


def ledger(n=2):
    # A synthetic cost ledger, with a better immediate score and a dearer continuation.
    h = s.H
    energy = torch.ones(25,n,h,dtype=torch.double)
    energy[1:21:2,:,0] = .9
    energy[1:21:2,:,1:] = 2.
    energy[2:21:2,:,1:] = 2.1
    trial = torch.full((10,n,h,8),.1)
    taken = torch.ones((10,n,h),dtype=torch.bool)
    stopped = torch.zeros(4,n,h,dtype=torch.double)
    for j,(arm,cut) in enumerate(s.CUTS):
        stopped[j,:,:cut] = energy[2*arm+1,:,:cut]
        stopped[j,:,cut:] = 2.1
        energy[21+j,:,cut:] = 2.1
    work = torch.zeros(9,n,h,4,dtype=torch.double)
    work[:,:,:,0] = torch.diff(energy[:9],dim=2,prepend=energy[:9,:,:1]*0+1.)
    for arm in range(4):
        k = 2*arm+2
        work[k,:,1:,0] = energy[k,:,1:]-energy[k-1,:,:-1]
    return dict(initial=torch.ones(n,dtype=torch.double),energy=energy,trial=trial,action=trial.clone(),
                invalid=~taken,latent=~taken,selected=taken,work=work,stopped=stopped)


def test_release_protocol():
    groups = ex.plan(ex.read(ex.reg.PIN))
    assert set(groups)=={e+"_"+grid for e in s.TASKS for grid in s.SCHEMES}
    assert all(len(g)==32 for g in groups.values())
    assert len(set(stats.PAIRS))==len(stats.PAIRS)


def test_complete_ledger_and_independent_checks(monkeypatch):
    monkeypatch.setattr(s,"N",2)
    trace = ledger()
    good = ex.verify_local(trace)
    record = dict(configuration=dict(env="jets",ds=1,scheme="low"),metrics=s.audit(trace),checks=good)
    data,events,cross = defaultdict(list), Counter(), {}
    stats.process(record,data,events,cross)
    assert len(data["paired"])==len(stats.PAIRS)*len(s.ENDS)
    a = cross["jets",1,500,"contrast_veto"]["low"]
    assert a["strict"].all() and (a["gain"]<0).all()
    assert data["withdrawal"][0]["prefix_opposed"]==1.
    assert data["order"][1]["strict"]==data["order"][1]["clear"]==1.
    assert data["witness"][1]["external_negative"]==1.
    assert data["order"][1]["crossings"]==1.
    w = data["work"][2]
    assert w["gain"]<0 and w["gain"]==pytest.approx(w["external_pp"]+w["effort_pp"])
    for k,idx in (("energy",(2,0,0)),("energy",(21,0,50)),("action",(1,0,0,0)),("selected",(1,0,0))):
        bad = deepcopy(trace)
        bad[k][idx] = 0.
        with pytest.raises(ValueError):
            ex.verify_local(bad)
    r = deepcopy(record)
    r["checks"]["contrast_veto"]["total"][0] += .1
    with pytest.raises(ValueError,match="accumulated saving"):
        stats.process(r,data,events,{})


def test_solver_agreement_requires_identical_starts():
    y = np.array([True,True,True])
    x = np.array([True,True,False])
    z = np.array([True,False,True])
    parts = {k:dict(valid=y,reversal=v,strict=v) for k,v in zip(s.SCHEMES,(x,z,y))}
    a = stats.agreement(parts)
    assert a["intact"]==1 and a["majority"]==0 and a["strict_count"]==1 and a["disagreement"]==2
    parts["wide"] = dict(valid=x,reversal=x,strict=x)
    a = stats.agreement(parts)
    assert a["intact"]==0 and a["majority"]==0 and a["majority_lower"]==1 and a["missing"]==1
    parts.pop("wide")
    with pytest.raises(ValueError,match="Incomplete"):
        stats.agreement(parts)


def test_failed_trial_with_finite_chosen_path_is_not_a_gain():
    bad = np.array([False,True])
    a = stats.score(dict(cost=np.ones(2),effort=np.zeros(2),physical=~bad,numerical=bad,
                         latent=bad),np.full(2,2.))
    assert a["metrics"]["cost"]==1. and a["metrics"]["gain"] is None
    assert a["metrics"]["invalid"]==.5 and a["metrics"]["invalid_cost"]==0.
    assert a["gain"][0]==50. and a["metrics"]["failure"]==1.
    assert a["metrics"]["cvar10"] is None


def test_contractive_two_stage_witness_in_exact_units():
    from fractions import Fraction as F
    from pde_wm.wave10_stage_order import witness
    x, y = F(23,100), F(1,4)
    fee = (x*x+y*y)/100
    z = (y*y/2,(y/2)**2/2)
    b = (z[0],(9*x/10)**2/2)
    e = (x*x/2,b[1])
    paid = (e[0]+fee,b[1])
    assert z[0]-paid[0]==F("0.003646") and sum(z)-sum(paid)==F("-0.009966")
    m = lambda v: np.array([v],dtype=float)
    table = witness(np.array([.125]),m(z),m(b),m(e),m(paid),np.ones((1,2),dtype=bool))
    assert table["first"]==[2] and table["incoming"][0]>0 and table["crossings"]==[1]
    assert table["inherited"]==[0.] and table["new"]==pytest.approx([-.013612])


def test_no_witness_for_unobserved_data_or_an_equal_zero_path():
    from pde_wm.wave10_stage_order import witness
    x = np.ones((2,2))
    ok = x>0
    ok[1,0] = False
    table = witness(x[:,0],x,x,x,x,ok)
    assert table["first"]==[-1,-1] and table["valid"]==[True,False]
    assert table["crossings"]==[0,-1]
    assert table["new"]==[0.,None] and table["untreated"]==[None,None]


def test_untreated_work_identity_is_checked_on_all_steps():
    v = ledger()
    v["work"][4,0,240,0] += .5
    with pytest.raises(ValueError,match="Untreated work gap"):
        ex.verify_local(v)


def test_full_veto_report(tmp_path,monkeypatch):
    from scripts.wave10_report_followups import veto
    out=tmp_path/"veto"
    out.mkdir()
    trace=ledger(n=64)
    metrics=s.audit(trace)
    checks=ex.verify_local(trace)
    def sample(folder):
        for c in ex.reg.tasks():
            yield dict(configuration=c,metrics=metrics,checks=checks,earlier_attempts=[])
    original=stats.aggregate
    monkeypatch.setattr(stats,"aggregate",lambda *args:original(*args,B=19))
    monkeypatch.setattr(ex,"records",sample)
    stats.summarize(out)
    result=veto(tmp_path)
    assert "30,720,000" in result and "2048 / 0 / 0" in result
