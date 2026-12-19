"""Numerical checks independent of the exact active-set calculation and constructive proof."""
import math
from fractions import Fraction
import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar

from paper.wave10.review import margins as m
from scripts.check_wave10_margins import forward,trajectories


@pytest.mark.parametrize("H",[2,3,9,50,500])
@pytest.mark.parametrize("L",[1,1.001,1.2,2])
def test_minimizer(H,L):
    power = (float(L)**np.arange(1,H))
    for gamma in [0,.2,.5,.98,1.]:
        d,k=m.minimum(H,Fraction(str(gamma)),Fraction(str(L)))
        f=lambda x:1+gamma*x*x+np.sum(np.maximum(1-x*power,0.)**2)
        val=minimize_scalar(f,method="bounded",bounds=(0.,1.),options={"xatol":1.e-13})
        assert f(float(d))==pytest.approx(val.fun,rel=1.e-9)
        assert float(k)==pytest.approx(H/val.fun,rel=1.e-9)
        if H<100:
            assert k==m.nonlinear(H,Fraction(str(gamma)),Fraction(str(L)))


def test_rational_inequalities():
    data=m.verify()
    assert data["forms"]==28400 and len(data["nonlinear"])==128
    for item in data["linear"]:
        h,g=item["horizon"],float(Fraction(item["gamma"]))
        delta=(math.sqrt((h-1)**2+4*h*g**2)-h+1)/2
        assert float(Fraction(item["factor"]))==pytest.approx((h+delta)**2/(h*(1+g)**2))


def test_relu_example_nonexpansive_and_greedy():
    H,price=500,.01
    d=(H-1)/(H-1+(1+2*price)**2)
    p=torch.tensor(np.random.default_rng(852).normal(size=(2,1000,3)),dtype=torch.float64)
    out=forward(p,d,price)
    assert (out.norm(dim=-1)<=p.norm(dim=-1)+1.e-13).all()
    assert ((out[1]-out[0]).norm(dim=-1)<=(p[1]-p[0]).norm(dim=-1)+1.e-13).all()
    trace=trajectories(H,price)
    assert trace[0,7]==pytest.approx(-d)
    assert not trace[1:,7].any()
    assert torch.allclose(trace[1:,0],torch.full_like(trace[1:,0],1-d))
    assert torch.allclose(trace[:,3],torch.ones_like(trace[:,3]))
    j,z,r=m.positive_price(H)
    assert trace[-1,-1]==pytest.approx(float(j))
    assert trace[-1,-2]==pytest.approx(float(z))
    assert r==Fraction(195352000682,796314337)


@pytest.mark.parametrize("h",[2,5,20])
def test_linear_with_shortfall_and_limited_proposals(h):
    # A multiplier above one times the true minimizer may violate the ray condition.
    rng=np.random.default_rng(333+h)
    for _ in range(100):
        x=z=rng.normal(size=4)
        j=ref=add=0.
        gamma=rng.random()
        delta=(math.sqrt((h-1)**2+4*h*gamma**2)-h+1)/2
        k=(h+delta)**2/(h*(1+gamma)**2)
        for t in range(h):
            a=rng.normal(size=(4,4))
            a/=np.linalg.norm(a,2)
            b=rng.normal(size=4)
            y,z=a@x,a@z
            u=np.clip(-rng.uniform(0.,2.)*(b@y)/(b@b+.02),-.3,.3)
            x=y+b*u
            stage=x@x/2+.01*u*u
            saving=y@y/2-stage
            deficit=max(0.,gamma*((x-y)@(x-y)/2+.01*u*u)-saving)
            add+=deficit*((h+delta)/(1+gamma) if t==0 else h-t)
            j+=stage
            ref+=z@z/2
        assert j<=k*ref+add+1.e-10
