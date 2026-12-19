"""Synthetic pulse problems and unassigned CPU fields only."""
from copy import deepcopy
from math import sqrt

import numpy as np
import pytest
import torch

from pde_wm import wave10_window as w, wave10_margin as m
from scripts import summarize_wave10_windows as pub, export_wave10_margin as exporter


def test_shift_and_first_two_reference_errors():
    # Scalar entries are energies. Free columns have h entries and tails have h-1.
    raw=lambda *x:np.array([x],float)
    v=w.compare(raw(11,12,8),raw(10,14,15),raw(9,10,14),raw(14,13),raw(13,15.5))
    assert v["two"]==pytest.approx([2+1.5+1])
    assert v["next"]==pytest.approx([-1.5])
    assert v["worse_next"]==1 and v["worse_two"]==0
    assert v["drop"]==-5 and v["first_gap"]==1 and v["second_gap"]==-2
    assert v["shift"]==-.5 and v["sum_abs"]==4.5 and v["max_abs"]==2
    assert v["residual"]==-1.5 and v["roundoff"]==0
    with pytest.raises(ValueError):
        w.compare(raw(1,2),raw(1,2),raw(1,1),raw(1,2),raw(1,2))


def test_score_uses_the_selector_addition_order():
    p=np.array([[1.,1.]])
    q=np.array([[1.-2.**-52,1.]])
    large=np.array([[1.e7]])
    v=w.compare(p,p,q,large,large)
    assert v["two"][0]==0 and v["worse_two"][0]==0


def synth(h=500):
    # Rescale all coefficients of the analytic example to keep every input below .3.
    A=np.array([[498.,-2*sqrt(498)],[2*sqrt(498),498.]])/500.
    z=np.array([1.,23/sqrt(498)])*.1
    x=z.copy()
    f=lambda u:z+(u-z)@A.T
    E=lambda u:np.square(u).sum(-1)/2
    commands=[]
    energy=[]
    dist=[]
    tail=[]
    for t in range(h):
        y=f(x)
        # A small reduction makes the full margin strict beyond the registered tolerance.
        cmd=-.995*50/51*y[0]
        choices=y+np.outer(m.SCALES,[cmd,0.])
        commands.append(np.full(8,cmd))
        energy.append(E(choices))
        dist.append(E(choices-y))
        tail.append(E(f(choices)) if t<h-1 else np.zeros(5))
        x=choices[-1]
    repeated=lambda x,n=8:torch.tensor(np.array(x)).repeat(n,1,1,1)
    flags=torch.zeros((8,1,h),dtype=torch.bool)
    trial=repeated(commands)
    return dict(initial=torch.tensor([E(z)]),zero=torch.full((1,h),E(z),dtype=torch.float64),
                energy=repeated(energy),distance=repeated(dist),tail=repeated(tail,4),
                trial=trial,choice=torch.full((8,1,h),4),executed=trial.clone(),
                invalid=flags,latent=flags.clone())


@pytest.fixture(scope="module")
def example():
    before=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        trace=synth()
        audit=m.audit(trace)
        exporter.independent(trace,audit)
        windows=w.derive(trace,audit)
        yield trace,audit,windows
    finally:
        torch.set_num_threads(before)


def test_extreme_ratio_and_strict_shrinking_prefix(example):
    trace,audit,windows=example
    for arm in w.ARMS:
        row=deepcopy(audit["rows"][arm])
        # Finite alerts must not suppress a comparison.
        row["physical"][0]=4
        row["latent"][0]=25
        part=windows[arm]
        for h in m.ENDS:
            v=pub.outcome(row,audit["rows"]["zero"],part,h)
            assert not v["missing"][0] and (v["max_abs"]<1.e-14).all()
            assert all(bool(v[k][0])==(h>=48) for k in pub.EVENTS)
            assert v["min_one"]>0 and v["min_next"]>0 and v["min_two"]>0
            assert v["saving_pp"]==pytest.approx(v["two_pp"]+v["drop_pp"],abs=1.e-8)
        assert v["saving_pp"][0]==pytest.approx(-7450.23280591)
        assert v["two"][0]==pytest.approx(7.959483658875362,abs=1.e-9)


def test_shrunk_end_is_not_scored_twice(example):
    trace,audit,base=example
    c=deepcopy(trace)
    c["tail"][:,:,19,0]+=2.
    v=w.derive(c,audit)
    for arm in w.ARMS:
        assert base[arm]["20"]==v[arm]["20"]
        assert base[arm]["50"]["two"][0]+2==pytest.approx(v[arm]["50"]["two"][0])
        assert base[arm]["50"]["drop"][0]-2==pytest.approx(v[arm]["50"]["drop"][0])


def test_invalid_continuation_has_two_distinct_effects(example):
    trace,_,_=example
    c=deepcopy(trace)
    c["tail"][:,:,19,3]=float("nan")
    # At the terminal decision of the prefix an immediate decision remains well defined.
    for i in m.LONG:
        c["choice"][i,:,19]=0
        c["executed"][i,:,19]=0
    audit=m.audit(c)
    win=w.derive(c,audit)
    for arm in w.ARMS:
        for h in m.ENDS:
            v=pub.outcome(audit["rows"][arm],audit["rows"]["zero"],win[arm],h)
            missing=h>20 or arm.endswith("_continuation")
            row=pub.block(v)
            assert row["missing_count"]==int(missing) and (row["two"] is None)==missing
            if missing:
                assert row["joint"]==0 and row["any_two"] is None
                assert all(x==[None] for x in win[arm][str(h)].values())


@pytest.mark.parametrize("key,value",[("min_one",-1.),("worse_two",500),("two",0.),("drop",2.),
                                      ("residual",3.),("max_abs",-1.),("min_next",None),("worse_next",True)])
def test_algebraic_tampering_rejected(example,key,value):
    _,audit,base=example
    w2=deepcopy(base)
    w2["contrast_continuation"]["500"][key][0]=value
    with pytest.raises(ValueError):
        w.validate(w2,audit)


def test_registered_agreement_and_guard(example):
    _,audit,base=example
    arm="contrast_full"
    p=deepcopy(base[arm])
    p["500"]["sum_abs"]=[1000.]
    v=pub.outcome(audit["rows"][arm],audit["rows"]["zero"],p,500)
    assert v["joint"] and v["pointwise"] and not v["guarded"]
    all_solvers={k:{key:np.full(16,flag) for key,flag in v.items()} for k in m.source.SCHEMES}
    bad=all_solvers["low"]
    for k in pub.EVENTS:
        bad[k][:8]=False
    out=pub.compare(all_solvers)
    assert out["joint"]==.5 and out["joint_majority"]==0 and out["joint_different"]==.5
    bad["joint"][7]=True
    assert pub.compare(all_solvers)["joint_majority"]==1
    bad["missing"][0]=True
    assert pub.compare(all_solvers)["joint_majority"]==0
    all_solvers.pop("low")
    with pytest.raises(ValueError):
        pub.compare(all_solvers)


def test_paired_tables(example):
    _,audit,windows=example
    products={k:[] for k in pub.GROUPS}
    cross={}
    for scheme in m.source.SCHEMES:
        c=dict(env="jets",ds=42,scheme=scheme)
        pub.process(dict(configuration=c,metrics=audit,windows=windows),products,cross)
    assert len(cross)==20
    assert sum(pub.compare(v)["joint_majority"] for v in cross.values())==16
    assert len(products["windows"])==60 and len(products["window_pair"])==30
    assert all(r["two_pp"]==0 for r in products["window_pair"])
