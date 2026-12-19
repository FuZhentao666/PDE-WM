"""Worst-case comparison with common forcing, arbitrary directions and actual charges."""
from fractions import Fraction as F
from itertools import product
import math

import numpy as np
import pytest

from paper.wave10.review import driven as d
from scripts import check_wave10_driven as calc


def fraction_test(H,q2,gamma,price,L):
    """Direct completion of squares, no projective coordinates or monotonicity assumption."""
    g,r=F(gamma),F(price)
    a=2/((1+g)*(1+2*r))
    b=1-a
    v=1-2*g*a/(1+g)
    P=F(0)
    order=[]
    for h in range(1,H+1):
        slope=L-v-a*a*P
        if slope<=0 or h==H:
            return (slope>0)-(slope<0),h,1+sum(order)
        j=1/(L-1)
        k=(v-a*b*P)/slope
        free=(j+1)**2-L*j*j+P
        aligned=v*(k+1)**2-L*k*k+P*(b-a*k)**2
        order.append(aligned>free)
        assert order==sorted(order)
        P=q2*max(aligned,free)


@pytest.mark.parametrize("h",[2,3,6,9])
def test_independent_rational_pivots(h):
    for gamma,price,q2 in product((0,F(2,11),F(1,2),1),(0,F(1,100),F(1,2),2),(F(3,5),1,F(7,5))):
        bound=d.certify(h,q2,gamma,price)
        for L in (F(bound["low"]),F(bound["high"]),F(1000),F(101,100)):
            assert d.classify(h,q2,gamma,price,L)==fraction_test(h,q2,gamma,price,L)


@pytest.mark.parametrize("q2",[F(0),F(9,16),F(1),F(9,4)])
def test_closed_forms_and_degeneracies(q2):
    assert d.classify(1,q2,0,0,F(10,9))==(1,1,1)
    for h in (2,3,5,15):
        exact=sum(q2**j for j in range(h))
        if q2:
            assert d.classify(h,q2,1,0,exact)==(0,h,1)
            assert d.locate(h,q2,1,0)==pytest.approx(float(exact))
            if q2==1:
                assert d.locate(h,q2,0,0)==pytest.approx(1/math.tan(math.pi/(4*h))**2)
        else:
            assert d.classify(h,q2,0,0,F(10,9))[0]>0
    with pytest.raises(ValueError):
        d.classify(2,q2,-1,0,2)
    with pytest.raises(ValueError):
        d.parameters(1,F(-1,100))


def test_every_short_schedule_and_exact_witness():
    for H in range(2,6):
        for q,g,r in product((.5,1.,1.2),(0.,.5,1.),(0.,.5,1.)):
            assert calc.enumerate_paths(H,q,g,r)==2**H
    for g,r in product((F(0),F(1,2),F(1)),(F(0),F(1,100),F(1,2))):
        meta=d.certify(25,F(18,19),g,r)
        data=calc.verify(meta)
        assert len(data)==25 and np.max(np.abs(data[:,7]))<1
        assert np.max(np.abs(data[:,9]-float(g)*data[:,10]))<1.e-9


def multiaxis(H,q,gamma,price,dim,rng):
    """Optimize the forcing by SVD after random rotations and rank-one proximal maps."""
    n=H*dim
    gap=np.zeros((dim,n))
    records=[]
    for t in range(H):
        Q=np.linalg.qr(rng.normal(size=(dim,dim)))[0]
        A=q*Q@np.diag(rng.uniform(.8,1.,size=dim))
        Z=np.eye(n)[t*dim:(t+1)*dim]
        Y=Z+A@gap
        axis=rng.normal(size=dim)
        axis/=np.linalg.norm(axis)
        effective=price+rng.uniform(0.,.1)
        step=rng.uniform(0.,1.)*2/((1+gamma)*(1+2*effective))
        command=-step*axis@Y
        X=Y+np.outer(axis,command)
        records.extend([X,np.sqrt(2*effective)*command[None]])
        gap=X-Z
    return np.linalg.svd(np.vstack(records),compute_uv=False)[0]**2


@pytest.mark.parametrize("dim",[2,3,5])
def test_arbitrary_axes_and_price_slack(dim):
    rng=np.random.default_rng(dim*29)
    for H,q,gamma,price in product((2,5,11),(.55,1.,1.1),(0.,.5,1.),(0.,.01,.8)):
        achieved=multiaxis(H,q,gamma,price,dim,rng)
        K=d.locate(H,q**2,gamma,price)
        assert achieved<=K+2.e-9


def test_gap_and_price_limits():
    for g,cost in ((1,0),(1,F(1,100)),(0,F(1,100)),(F(1,2),0)):
        lo,hi=d.upper_from_gap(500,cost,g)
        bound=d.locate(500,1,g,cost)
        assert lo<=bound<=hi
    with pytest.raises(ValueError):
        d.upper_from_gap(500,0,0)


def test_projection_lift_even_outside_the_margin():
    rng=np.random.default_rng(20260111)
    for _ in range(100):
        x,y,z=rng.normal(size=(3,5))
        e=rng.uniform(0.,.1)
        slack=x@y-x@x-2*e
        X=np.r_[x,np.sqrt(2*e),np.sqrt(abs(slack))]
        Y=np.r_[y,0,2*np.sqrt(max(0,-slack))]
        Z=np.r_[z,0,2*np.sqrt(max(0,-slack))]
        P=np.outer(X,X)/(X@X)
        assert np.allclose(P@Y,X)
        assert np.dot(Y-Z,Y-Z)==pytest.approx(np.dot(y-z,y-z))
        assert np.linalg.norm(x-z)**2<=np.linalg.norm(y-z)**2+np.linalg.norm(Z-P@Z)**2+1.e-12
