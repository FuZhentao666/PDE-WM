from fractions import Fraction as F
import numpy as np
import pytest

from pde_wm import wave10_greedy as g


def direct(A,B,R,y,h):
    cost=0.
    for _ in range(h):
        u=-np.linalg.solve(B.T@B+2*R,B.T@y)
        x=y+B@u
        cost+=.5*x@x+u@R@u
        y=A@x
    return cost


@pytest.mark.parametrize("n,m",[(1,1),(2,1),(8,2),(6,6),(5,8)])
def test_inverse_formula_without_commutation(n,m):
    rng=np.random.default_rng(93+n)
    x=rng.normal(size=(n,n))
    A=(x+x.T)/2
    A*=.89/np.linalg.norm(A,ord=2)
    B=rng.normal(size=(n,m))
    v=rng.normal(size=(m,m))
    R=v@v.T+.17*np.eye(m)
    y=rng.normal(size=n)
    for h in (1,2,15,None):
        assert .5*y@g.matrix(A,B,R,h)@y==pytest.approx(direct(A,B,R,y,h or 500),rel=1e-12)
    G0=np.linalg.inv(np.eye(n)-A@A)
    assert np.linalg.eigvalsh(G0-g.matrix(A,B,R)).min()>-1.e-11


def test_two_rate_exact_prefix_and_infinite_certificate():
    r=g.exact()
    assert r["changes"]==[[1,1],[245,-1],[1031,1]]
    assert r["samples"][499]["gain"]==pytest.approx(-3.7949766313454987,abs=1e-12)
    assert r["finite_lower_gap"]>.91
    q=F(999,1000)
    A=np.diag([float(q),float(q**4)])
    y=A@np.array([.4,-1])
    for h in (1,245,500,1031):
        c=direct(A,np.ones((2,1)),np.array([[.01]]),y,h)
        assert r["samples"][h-1]["greedy"]==pytest.approx(c,rel=1.e-12)
    with pytest.raises(ValueError):
        g.exact(stop=500)


@pytest.mark.parametrize("h",[2,3,5,10,25,50,100,500,1000])
def test_constructive_finite_horizon_failure(h):
    q=F(100*h-1,100*h)
    x,certificate=g.finite_witness(q,h)
    assert certificate>0 and sum(t*t for t in x)<1
    A=np.diag([float(q),float(q**4)])
    y=A@np.asarray(x,float)
    cost=direct(A,np.ones((2,1)),np.array([[.01]]),y,h)
    zero=direct(A,np.zeros((2,1)),np.ones((1,1)),y,h)
    assert cost>zero


@pytest.mark.parametrize("h",[2,3,8,25])
def test_majorant_as_shortest_vector_bound(h):
    for t in (F(-1),F(0),F(2,3),F(1),F(11,10)):
        v=[t**j for j in range(h)]
        r=[F(h-j,h)-F(h-j-1,h)*t for j in range(h)]
        assert sum(a*b for a,b in zip(r,v))==1
        assert g.majorant(t,h)==sum(b*b for b in r)>=1/sum(a*a for a in v)


def test_three_frequency_exception_is_an_exact_tie_in_the_limit():
    q=F(1,2)
    r=g.three()
    assert r["tail_ratio_upper"]<.59
    assert all(F(z["saving"])<0 for z in r["steps"][1:])
    A=np.diag([float(q**(k*k)) for k in (1,2,3)])
    y=A@np.array([float(F(v)) for v in r["initial"]])
    G=g.matrix(A,np.ones((3,1)),np.array([[.01]]))
    G0=np.linalg.inv(np.eye(3)-A@A)
    np.testing.assert_allclose((G0-G)@y,0,atol=1.e-16)
    assert .5*y@G@y==pytest.approx(float(F(r["common_cost"])),abs=1.e-18)


def test_same_rate_does_not_mean_one_dimensional_state():
    A=.91*np.eye(5)
    B=np.array([2.,1.,0.,3.,4.])[:,None]
    for h in (1,4,20,300):
        G=g.matrix(A,B,np.array([[.3]]),h)
        assert np.linalg.eigvalsh(G).max()<=sum(.91**(2*i) for i in range(h))+1.e-11


@pytest.mark.parametrize("A,R",[(np.eye(2),np.eye(1)),(np.array([[0.,.2],[0.,0.]]),np.eye(1)),
                                 (.9*np.eye(2),-np.eye(1))])
def test_assumptions(A,R):
    with pytest.raises(ValueError):
        g.matrix(A,np.ones((2,1)),R)
