from fractions import Fraction
import numpy as np
import pytest
import torch

from pde_wm.wave10_stage_bound import all_impulses,continuation,envelope,shear_values,simulate_shear


def test_first_order_continuation_sums_exactly_over_realized_path():
    rng = np.random.default_rng(108)
    A = rng.normal(size=(7,3,3))*.47
    b = rng.normal(size=(7,3))
    pulses = rng.normal(size=(7,3))
    M,g = continuation(A,b)
    def cost(x,pulses):
        J = 0.
        for a,f,d in zip(A,b,pulses):
            x = a@x+f+d
            J += .5*(x@x)+.015*(d@d)
        return J
    x = rng.normal(size=3)
    actual = cost(x,pulses)-cost(x,pulses*0)
    terms = 0.
    for a,f,d,m,q in zip(A,b,pulses,M,g):
        y = a@x+f
        terms += y@m@d+q@d+.5*(d@m@d)+.015*(d@d)
        x = y+d
    assert actual==pytest.approx(terms,abs=1.e-12)


@pytest.mark.parametrize("margin",[0.,.12])
def test_bound_attained_and_never_exceeded(margin):
    rng = np.random.default_rng(439)
    for dim in (1,2,4,15):
        b = rng.normal(size=(dim,dim))
        M = np.eye(dim)+b.T@b
        g,d = rng.normal(size=(2,dim))
        fee = .022
        radius = 5.*(1.+np.linalg.norm(d)+1./np.linalg.norm(d))
        value,y = envelope(M,g,d,fee,radius,margin)
        excess = lambda w: w@(M@d)+g@d+.5*(d@M@d)+fee
        saving = lambda w: -w@d-.5*(d@d)-fee
        assert np.linalg.norm(y)<=radius+1.e-10
        assert saving(y)==pytest.approx(margin,abs=1.e-10)
        assert excess(y)==pytest.approx(value,abs=1.e-9)
        points = rng.normal(size=(200,dim))
        points *= radius/np.maximum(1.,np.linalg.norm(points,axis=1))[:,None]
        assert (excess(points[saving(points)>=margin])<=value+1.e-10).all()


def test_safe_subspace_and_forcing_obstruction():
    m = np.diag([1.1,1.1,2.])
    ker = np.eye(3)[:,:2]
    assert all_impulses(m,[0,0,2],ker)["passes"]
    assert not all_impulses(m,[0,0,2],np.eye(3))["passes"]
    assert not all_impulses(m,[1,0,2],ker)["passes"]
    assert all_impulses(m,[1,0,2],ker*0)["passes"]
    for scale in (1.e-2,1.e-4,1.e-6):
        assert envelope(m,[1,0,2],ker[:,0]*scale,scale**2,1.,scale**2)[0]>0
        assert envelope(m,[0,0,2],ker[:,0]*scale,scale**2,1.,scale**2)[0]<0
        assert envelope(m,[0,0,0],np.ones(3)*scale,scale**2,1.,scale**2)[0]>0


def test_ball_boundary_and_invalid_inputs():
    m = np.eye(2)
    assert envelope(m,[0,0],[0,0],0.,1.)[0]==0.
    assert envelope(m,[0,0],[2,0],0.,1.)[0]==0.
    for d,r in (([0,0],.01),([2,0],.01),([1,0],-.01)):
        with pytest.raises(ValueError):
            envelope(m,[0,0],d,r,1.)
    with pytest.raises(ValueError):
        envelope(m*.9,[0,0],[1,0],0.,1.)


def test_exact_unforced_columnar_shear():
    first,total = shear_values(2)
    assert first==Fraction("-.002384") and total==Fraction(".00764725")
    assert shear_values(500)[1]>total
    assert shear_values(1)[1]==first
    with pytest.raises(ValueError):
        shear_values(0)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        predicted = np.array([first,total],float)
        v = np.array([simulate_shear(24,n) for n in (64,128)])
        err = np.max(abs(v-predicted),axis=1)
        assert err[1]<2.e-8 and err[1]<.09*err[0]
    finally:
        torch.set_num_threads(old)
