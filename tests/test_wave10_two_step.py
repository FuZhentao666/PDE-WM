"""Numerical and rational checks of the two-period loss certificates."""
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from paper.wave10.review import two_step as t
from scripts import check_wave10_two_step as sim,build_wave10_supplement as pack


def test_separate_factors():
    result=t.run()
    assert result["pivots"]==result["other_pivots"]==1996
    assert 448.64919<result["guarded"]<result["joint_example"]<448.674016
    assert 476.5236516<result["example"]<476.5236519
    assert result["least_slack"]>1.19e-9


def test_rational_moments():
    for b in (F(1,4),t.B):
        for n in (0,1,2,17):
            assert t.moments(n,b)==tuple(sum(b**i*i**j for i in range(n)) for j in range(3))


@pytest.mark.parametrize("name",["two_optima.csv","two_step.csv"])
def test_corruption_detected(name):
    seq=t.read(Path(t.__file__).with_name(name))
    alt=name.startswith("two_opt")
    with pytest.raises(ValueError,match="Nonexistent"):
        t.upper(seq[:-1],alt)
    bad=seq.copy()
    bad[0]=(-1,*bad[0][1:])
    with pytest.raises(ValueError,match="multipliers"):
        t.upper(bad,alt)
    bad=seq.copy()
    bad[2]=tuple(2*v for v in bad[2])
    with pytest.raises(ValueError,match="pivot"):
        t.upper(bad,alt)


@pytest.mark.parametrize("mode",[False,True])
def test_polarization_correct(mode):
    a=[F(100),F(2),F(20),F(1),F(2)]
    b=[F(4),F(8),F(30),F(6),F(3)]
    z,p,w,r,fee=map(F,[3,8,-1,2,4])
    y=z-p
    x=y-r
    H=(t.OPT_HIGH if mode else t.HIGH)*z*z
    H-=x*x+fee
    H-=a[0]*(x*r-fee)
    H-=(a[0]-1)*(fee-2*t.RHO*r*r)
    H-=a[1]*(y*(p-w) if mode else (z-w)**2-y*y)
    H+=a[2]*p*p+a[3]*w*w+a[4]*(p-w)**2
    H-=t.B*(b[2]*(p+r)**2+b[3]*p*p+b[4]*r*r)
    assert H==t.form(a,b,optimal=mode)(z,p,w,r)


@pytest.mark.parametrize("mode",[False,True])
def test_fixed_axis_and_exact_costs(mode):
    rows,err=sim.replay(mode)
    assert len(rows)==500 and err<1.e-12
    assert all(r["cost"]>=0 and r["baseline"]>=0 for r in rows)
    if mode:
        assert rows[-1]["ratio"]==pytest.approx(float(t.lower()[0]),abs=5.e-9)
    assert rows[-1]["additional"] is None


@pytest.mark.parametrize("single",[False,True])
def test_both_actual_rules_select_the_full_proposal(single):
    x=sim.guarded_replay(single)
    assert x["calls"]==x["full"]==1000 and x["minimum_surplus"]>1.e-9
    assert x["minimum_extra"]>2.e-8 and 448.649<x["ratio"]<448.650


def test_exactly_optimal_single_input_in_three_dimensions():
    # Work in the original, unrotated frame. The two charge gradients vanish independently.
    z,g=[],[]
    v=np.eye(3)[0]
    gap=np.zeros(3)
    j=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,0.]])
    z.append(v*(sim.C*.054))
    g.append(v)
    gap+=.054*v
    for k,b in t.turns():
        y=float(b)*(j@v)
        z.append(y+gap)
        v=np.r_[sim.turn(float(k))@v[:2],0.]
        g.append(v)
        gap+=v*(v@y/sim.C)
    mu=float(t.OPT_HIGH/(t.OPT_HIGH-1))
    z.append(gap-mu*(gap@(j@v))*(j@v))
    z.extend([(1-mu)*gap]*(500-49))
    g.extend([np.eye(3)[2]]*(500-48))
    total=baseline=0.
    x=prev=np.zeros(3)
    for i,(a,v) in enumerate(zip(z,g,strict=True)):
        ref=sim.Q**i*a
        y=ref+sim.Q*(x-prev)
        u=-v@y/sim.C
        x=y+v*u
        assert abs(v@x+.02*u)<1.e-12
        if i:
            assert abs(g[i-1]@y)<1.e-12
        total+=x@x+.02*u*u
        baseline+=ref@ref
        prev=ref
    assert total/baseline==pytest.approx(float(t.simultaneous(False)[0]),abs=2.e-9)


@pytest.mark.parametrize("name",["two_optima.csv","two_step.csv","two_turns.csv","two_step.py"])
def test_isolated_reader(name):
    assert name in pack.audit.STATIC
    pack.clean_text(name,(pack.SOURCE/name).read_bytes())
