"""Tests of the charging rule, two threshold proofs and the rational enclosures."""
from fractions import Fraction as F
import math

import numpy as np
import pytest

from paper.wave10.review import joint
from scripts import check_wave10_joint as physics


def contains(interval, exact):
    assert F(interval.lo, joint.UNIT) <= exact <= F(interval.hi, joint.UNIT)


def test_outward_grid():
    for x in (F(-11,7), F(0), F(1,11), F(99,7)):
        a = joint.box(x)
        contains(a, x)
        contains(a.square(), x*x)
        for y in (F(-3,19), F(0), F(23,13), F(9,17)):
            b = joint.box(y)
            contains(a+b, x+y)
            contains(a-b, x-y)
            contains(a*b, x*y)
            if y > 0:
                contains(a/b, x/y)
            else:
                with pytest.raises(ValueError):
                    a/b
        if x >= 0:
            y = a.root()
            assert (F(y.lo,joint.UNIT))**2 <= x <= (F(y.hi,joint.UNIT))**2
    with pytest.raises(TypeError):
        joint.box(.5)
    with pytest.raises(ValueError):
        joint.Bounds(2,1)


@pytest.mark.parametrize("gamma,rho", [(0,0),(F(1,2),0),(1,0),(1,F(1,100)),(1,5)])
@pytest.mark.parametrize("q2", [F(1,4), F(1), joint.Q2])
def test_price_of_last_charge(gamma,rho,q2):
    for H in (3,4,6,23):
        for point in (False,True):
            lo,hi = joint.endpoint(H,q2,gamma,rho,point)
            assert joint.REPORT <= lo <= hi <= lo+2
            if gamma == 1:
                physical=physics.isolated(H-1,point,H,float(q2),float(rho))
                assert lo/joint.REPORT - 1.e-12 <= physical <= hi/joint.REPORT + 1.e-12


def test_analytic_thresholds_across_horizons():
    for H in range(2,121):
        point,cum=joint.twice(H)
        assert 1 <= point <= cum <= H
        for separate,cut in ((True,point),(False,cum)):
            for m in (cut-1,cut):
                if m < 1:
                    continue
                if m == 1:
                    value = H
                elif m == H:
                    value = 1
                else:
                    value=physics.isolated(m,separate,H,q2=1.,price=0.)
                assert (value <= 2+1.e-12) == (m == cut)
    assert joint.twice(500) == (444,445)


@pytest.mark.parametrize("m", [2,4,8,12,28,151,152,444,499,500])
def test_changing_drive(m):
    T,L,(lo,hi),saving=joint.path(500,m)
    result=physics.changing(m)
    assert (T,L) == (result["initial"],result["expanding"])
    assert lo/joint.REPORT-1.e-10 <= result["ratio"] <= hi/joint.REPORT+1.e-10
    assert (lo>joint.REPORT) == (m<=151)
    assert result["smallest_drop"]>0 and saving > 0
    assert result["inspected"] == 500*m - m*(m-1)//2


@pytest.mark.parametrize("m", [2,7,250,265,419,443,444,445,499])
def test_sharp_values_and_necessary_lengths(m):
    z=joint.geometric(500,joint.Q2)
    # The direct recurrence multiplies the binary64 square root, once per step.
    step = F.from_float(math.sqrt(float(joint.Q2)))
    sampled = joint.geometric(500,step**2)
    for point in (True,False):
        hit=joint.single(z,m,1,F(1,100),point)
        assert (hit.lo > 2*joint.UNIT) == (m < (444 if point else 445))
        numerical=physics.isolated(m,point)
        lo, hi = hit.bracket()
        assert lo/joint.REPORT <= numerical <= hi/joint.REPORT
        reference=joint.single(sampled,m,1,F(1,100),point)
        assert abs(reference.lo/joint.UNIT-numerical) < 2.e-12
    if m>=265:
        assert joint.certified_sum(z,m,F(1,100))
    if m>=419:
        assert joint.certified_point(z,m,F(1,100),joint.Q2)


def test_half_turns_and_partial_blocks():
    for k in (8,17):
        for m in (3,17,30,50,99):
            row=physics.turns(100,m,k)
            assert row["constructed"]+1e-10 >= row["lower"]
            assert row["blocks"]==math.ceil(100/(m+k-1))
    with pytest.raises(ValueError):
        physics.turns(20,3,2)
    with pytest.raises(ValueError):
        joint.schedule(4,1)


def test_prefix_energy_certificate_on_vector_trajectories():
    rng = np.random.default_rng(731)
    n,steps,dimensions=1024,18,5
    scale=1.02
    v=rng.normal(size=(n,steps,dimensions))
    v/=np.linalg.norm(v,axis=-1,keepdims=True)
    z=rng.normal(size=v.shape)
    x=np.zeros_like(z)
    for i in range(steps):
        # Shared, nonlinear nonexpansive step with arbitrary translation.
        y=z[:,i] if i==0 else z[:,i]+np.tanh(x[:,i-1])-np.tanh(z[:,i-1])
        r=(y*v[:,i]).sum(1,keepdims=True)/scale*v[:,i]
        x[:,i]=y-r
        assert np.all((x[:,i]*r).sum(1) >= .02*(r*r).sum(1)-1e-12)
    for length in (2,5,18):
        u=1.-2./length
        gap=np.square(x[:,:length]-z[:,:length]).sum((1,2))
        rhs=length*np.square(z[:,:length]+u*x[:,:length]).sum((1,2))
        assert np.all(gap<=rhs+1.e-10)
