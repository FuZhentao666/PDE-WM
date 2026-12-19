import math

import numpy as np
import pytest

from paper.wave10.review import flips,weights
from scripts.check_wave10_flips import expected,fluctuations,forward,limits,power


@pytest.mark.parametrize("segments",[1,2,4,7])
def test_coefficients_vs_revealing_independent_signs(segments):
    z,c,lo,hi=forward(segments)
    assert 0<lo<hi<1
    n,d=flips.matrix(segments,False),flips.matrix(segments,True)
    rows=np.array([(x/flips.UNIT,y/flips.UNIT) for x,y in flips.enumerate_pairs(n,d)])
    np.testing.assert_allclose(rows[:,0],z,atol=1.e-9,rtol=1.e-11)
    np.testing.assert_allclose(rows[:,1],c,atol=1.e-9,rtol=1.e-11)
    np.testing.assert_allclose(rows.mean(0),[expected(500,segments,g) for g in (False,True)],rtol=1.e-11)
    np.testing.assert_allclose(fluctuations(500,segments),np.cov(rows.T,bias=True),atol=1.e-8,rtol=1.e-10)


def test_exact_full_counts_and_coupling():
    r=flips.exact()
    assert r["wins"]==19334 and r["paths"]==32768
    assert r["moment_ceiling"]<.963 and r["upper_probability"]<1.e-4
    assert r["aggregate_gain"]>22.9
    assert -61.74<r["paired_low"]<r["paired_high"]<-61.73
    assert r["maximum_ratio_floor"]>182


def test_denominator_clearing_and_strict_command():
    for sign in (-1,1):
        x,y,d=1,-1,1
        for _ in range(500):
            x,y,d=249*x-y,51*(498*x+249*y-499*sign*d),d*flips.D
            assert x%17 and y%17==0 and abs(50*x)<3*d
    for i in (0,1,1.5,43,183):
        f=flips.bound_moment(int(i*flips.SCALE))/flips.SCALE
        assert f>=math.exp((1-i)/5)-1.e-15


def test_first_future_moment():
    a=np.array([[0.,2.],[.5,1.]])
    m=np.array([[1.,-.4],[-.4,2.]])
    op,q=power(a,m,17)
    x=np.array([.7,.4])
    v=x
    total=0.
    for _ in range(17):
        v=a@v
        total+=v@m@v
    np.testing.assert_allclose(v,op@x)
    assert q.shape==(2,2) and math.isclose(x@q@x,total)


def test_limit_constants_and_resonance_exclusion():
    info,rows=limits()
    assert len(rows)==157
    assert info["mean_U"]==pytest.approx(.18350173111)
    assert info["Catalan"]==pytest.approx(.91596559418)
    assert info["variance_U"]==pytest.approx(.02432441218)
    np.testing.assert_allclose(flips.limits(1.4),[25.92745,-35.69581,60.63722],atol=1.e-5)
    assert flips.laplace(0)==1.
    assert flips.laplace((math.pi*49/2)**2)*4/(math.pi*49)<1.e-23
    for t in (-1.,0.,math.pi/2,math.pi):
        with pytest.raises(ValueError):
            flips.limits(t)


def example():
    # Three quarters of starts save 10 on an untreated cost of 20.
    # The remaining quarter each lose 4 on a cost of one.
    z=np.full((1,1,256,4),-1.)
    z[...,0]=20.
    z[:,:,192:,0]=1.
    c=z.copy()
    c[...,0]=10.
    c[:,:,192:,0]=5.
    return z,c


def test_weights_and_ties():
    z,c=example()
    r=weights.compare(c,z,z)
    assert r["share"]==.75 and r["paired_pp"]==-62.5 and r["pooled_pp"]>0.
    assert weights.ballots(r)==dict(paired=0,pooled=1,majority=1)
    assert weights.ballots(weights.compare(c,c,z))==dict(paired=0,pooled=0,majority=0)


def test_alarm_or_invalid_start_loses_under_every_rule():
    z,c=example()
    c[0,0,0,1]=9.
    r=weights.compare(c,z,z)
    assert r["paired_pp"] is not None and not any(weights.ballots(r).values())
    z[0,0,0,0]=np.nan
    r=weights.compare(c,z,z)
    assert r["invalid"]==r["failures"]==1
    assert r["paired_pp"] is r["pooled_pp"] is r["share"] is None
    assert not any(weights.ballots(r).values())
