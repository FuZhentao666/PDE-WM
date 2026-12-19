"""Independent checks of the finite window bound and its signed residual correction."""
from fractions import Fraction
import itertools

import numpy as np
import pytest

from paper.wave10.review import windows as exact
from scripts import check_wave10_windows as numeric


@pytest.mark.parametrize("H,m,expected",[(1,1,1),(2,1,3+2*np.sqrt(2)),(3,2,2+np.sqrt(3)),
    (4,3,3),(500,500,1),(500,445,(np.sqrt(500/445)+np.sqrt(55/445))**2), (500,499,1.09362997)])
def test_integer_constants(H,m,expected):
    a,b=exact.interval(H,m,Fraction(1))
    assert a/1.e8-1.e-14<=expected<=b/1.e8+1.e-14 and b-a<=1
    if m==445:
        assert b<200000000 and exact.interval(H,m-1,1)[0]>200000000


@pytest.mark.parametrize("q2",[Fraction(0),Fraction(1),Fraction(1,4),Fraction(99,100),Fraction(3,2)])
def test_partial_lengths_and_dual_weights(q2):
    for H in range(1,14):
        last=np.inf
        for m in range(1,H+1):
            a,b=exact.interval(H,m,q2)
            assert b/1.e8<=last+1.e-8
            checked=numeric.diagnostics(H,m,q2,(a,b,10**8))
            last=b/1.e8
            if checked is not None:
                assert a/1.e8-1.e-9<=checked[0]<=b/1.e8+1.e-9


def test_cut_distribution():
    for q in (.88,1.,1.05):
        for m in (1,2,3,11,29):
            for r in range(1,m+1):
                p=numeric.mixture(m,r,q)
                j=np.arange(m)
                a=q**(2*j)
                masses=np.zeros(r)
                for i,s in enumerate(a/a.sum()):
                    for k,t in enumerate(p):
                        masses[min(i,k)]+=s*t
                np.testing.assert_allclose(masses,a[:r]/a[:r].sum(),rtol=1.e-10,atol=1.e-12)


@pytest.mark.parametrize("q",[0.,.8,1.,1.15])
def test_signed_bound_without_acceptance_assumptions(q):
    """All 2^6 drives with all 2^6 actions, plus no action. Includes effort and unfavorable cuts."""
    h=6
    load=np.array(list(itertools.product((-2.,1.),repeat=h)))
    inputs=np.vstack([np.zeros(h),np.array(list(itertools.product((-1.,2.),repeat=h)))])
    z=np.zeros(len(load))
    x=np.zeros((len(inputs),len(load)))
    J0=0.
    J=0.
    advantages=[]
    for t in range(h):
        z=q*z+load[:,t]
        J0=J0+z*z
        y=q*x+load[:,t]
        u=inputs[:,t,None]
        x=y+u
        J=J+x*x+.02*u*u
        a,b=y.copy(),x.copy()
        diff=[a*a-b*b-.02*u*u]
        for i in range(t+1,h):
            a,b=q*a+load[:,i],q*b+load[:,i]
            diff.append(a*a-b*b)
        advantages.append(np.cumsum(diff,axis=0))
    for m in range(1,h+1):
        K,penalty=numeric.correction(h,m,q,advantages)
        assert penalty.min()<0<penalty.max()
        assert np.max(J+penalty-K*J0)<1.e-8
        if m==h or q==0:
            np.testing.assert_allclose(J+penalty,np.broadcast_to(J0,J.shape),atol=1.e-10)


def test_only_one_comparison_is_insufficient():
    assert float(exact.single_length())>3+2*np.sqrt(2)
    for h,m in [(3,0),(2,3),(0,1),(4,1.5)]:
        with pytest.raises(ValueError):
            exact.interval(h,m,1)
    with pytest.raises(ValueError):
        exact.interval(6,2,-1)


def test_signed_nonlinear_cuts():
    a=numeric.nonlinear(17,2,1.)
    assert a["worse_charge"]>0 and a["worse_prefix"]==0
    assert numeric.nonlinear(18,7,.9,screen=False)["worse_prefix"]>0
