"""Aggregate only matched blocks and keep a common threshold on every grid."""
import numpy as np
import pytest
from scripts import summarize_wave10_resolution as report
from pde_wm.wave10_batch_stats import path_metrics


def test_agreement_tracks_individual_flips():
    x=np.array([1,1,0,0],bool)
    y=np.array([1,0,1,0],bool)
    masks=dict(half=x,quarter=x,low=x,wide=y,fine=y)
    v=report.agreement(masks)
    assert v["original"]==v["fine"]==.5
    assert v["all_five"]==v["three"]==.25
    assert v["wide_minus_low_lost"]==v["wide_minus_low_new"]==.25
    assert v["wide_minus_low"]==0.
    assert v["fine_minus_wide_new"]==0.
    masks.pop("quarter")
    with pytest.raises(ValueError):
        report.agreement(masks)


def test_rounding_guard_and_invalid_start_stay_in_denominator():
    def build(u):
        x=np.asarray(u,float)
        return dict(**path_metrics(x,np.ones(len(u))),state=x,effort=np.zeros(len(u)))
    roles={"zero":build([1]*4),"own_plus":build([.95,.93,.99,.9]),
           "own_minus":build([.9,.989999,.98,.9])}
    ok,m=report.assess(roles,"own",500,53)
    assert ok.tolist()==[True,False,False,True]
    assert m["both_one"]==.5 and m["regret_margin"]>1.25
    roles["own_minus"]=build([None,.989999,.98,.9])
    ok,m=report.assess(roles,"own",500,53)
    assert ok.tolist()==[False,False,False,True] and m["both_one"]==.25
    assert m["failure"]==m["invalid"]==.25 and m["regret_margin"] is None
    roles["own_plus"]["effort"][0]=.1
    with pytest.raises(ValueError,match="sign"):
        report.assess(roles,"own",500,53)


def test_no_ghost_high_modes():
    n=report.s.N
    z=[1.]*n
    v=dict(cost=z,effort=[0.]*n,state=z,high=[.01]*n)
    d=dict(first_nonfinite=[-1]*n,first_physical=[-1]*n,by_horizon={str(h):v for h in report.s.ENDS})
    assert report.arm(d,500,z,"wide","zero")["tail_fraction"]==pytest.approx(.01)
    with pytest.raises(ValueError,match="band"):
        report.arm(d,500,z,"low","zero")
    with pytest.raises(ValueError):
        report.alarm([0]*n,20)
