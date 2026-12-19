"""Check the potential in state coordinates, directly solve each actuation, and verify the sensor."""
from fractions import Fraction as F
import numpy as np
import pytest
from scipy.optimize import lsq_linear

from paper.wave10.review import transport as tr
from scripts.check_wave10_transport import example,modal,spatial


def potential(maps, v, first):
    h = len(maps)+1
    w = [float(q[1]) for q in tr.weights(h, first)]
    value = 0.
    for i, a in enumerate(maps):
        z = a@v
        value += w[i]*(v@v-z@z)
        v = z
    return value+w[-1]*(v@v)


@pytest.mark.parametrize("h",[1,2,3,8,25])
@pytest.mark.parametrize("limit",[.025,1.e5])
def test_changing_nonnormal_and_clipped(h,limit):
    rng = np.random.default_rng(33449+h)
    n = 7
    def transition():
        a = rng.normal(size=(n,n))
        return a/np.linalg.norm(a,2)
    maps = [transition() for _ in range(h)]
    x = z = rng.normal(size=n)
    j = j0 = 0.
    for i, a in enumerate(maps):
        y = a@x
        z = a@z
        w = potential(maps[i+1:],y,i==0)
        b = rng.normal(size=(n,4))
        r = np.diag([.0,.05,.6,2])
        u = lsq_linear(np.vstack([b,np.sqrt(2*r)]),np.r_[-y,np.zeros(4)],
                       bounds=(-limit,limit),method="bvls",tol=1.e-13).x
        x = y+b@u
        stage = x@x+2*u@r@u
        after = potential(maps[i+2:],maps[i+1]@x,False) if i+1<h else 0.
        assert stage <= x@y+1.e-11
        assert stage+after <= w+1.e-11
        j += stage
        j0 += z@z
    assert j <= float(tr.factor(h))*j0+1.e-10


@pytest.mark.parametrize("h",[1,2,3,4,11,50,100])
def test_cyclic_matrix_construction(h):
    e = F(1,4096)
    a = np.zeros((h+1,h+1))
    a[0,0] = float(e)
    a[1:,1:] = np.roll(np.eye(h),1,axis=0)*float(1-e)
    assert np.allclose(a.T@a, a@a.T)
    y = np.r_[1.,1./h,np.zeros(h-1)]
    b = np.r_[1.,-1.,np.zeros(h-1)]/np.sqrt(2.)
    x = z = np.linalg.solve(a,y)
    j = j0 = 0.
    for _ in range(h):
        x,z = a@x,a@z
        cmd = -b@x/(b@b+2*float(e))
        x += b*cmd
        j += x@x+2*float(e)*cmd**2
        j0 += z@z
    assert j/j0 == pytest.approx(float(tr.cyclic(h,e)),rel=1.e-12)
    assert tr.cyclic(h,0) == tr.factor(h)
    assert tr.verify_steps(h,True) == tr.verify_steps(h,False) == h


def test_overshoot_bound_requires_more_than_strict_savings():
    h = 20
    y = np.array([1.,0])
    a = np.diag([.001,.999])
    x = np.array([0.,.99])
    assert x@x < y@y and x@x > x@y
    reference = sum(.001**(2*i) for i in range(h))
    controlled = sum(.99**2*.999**(2*i) for i in range(h))
    assert h*reference > controlled > float(tr.factor(h))*reference


def test_point_readout_all_active_coordinates():
    cfg = example(h=15,r=10)
    rng = np.random.default_rng(147)
    x = rng.normal(size=len(cfg["k"]))+1j*rng.normal(size=len(cfg["k"]))
    x[-1] = cfg["b"][-1]*rng.normal()
    u = np.real(np.vdot(cfg["b"],cfg["step"]*x))
    assert u == pytest.approx(np.sqrt(2)*x.real.sum()/(2*cfg["z"]),abs=1.e-13)
    a = modal(cfg)
    assert np.max(abs(a-modal(cfg,match_held=True))) < 1.e-12
    for grid in (1024,2048):
        assert np.max(abs(a-spatial(cfg,grid))) < 1.e-10
    with pytest.raises(ValueError):
        spatial(cfg,2*cfg["k"][-1])
    with pytest.raises(ValueError):
        example(d=.99)
    # Squaring an int32 wave number would silently corrupt the fast decay.
    wide = example(h=500,r=128)
    assert np.exp(-wide["nu"]*float(wide["k"][-1])**2) == pytest.approx(.01)
    assert 119.28 < modal(wide)[-1,-1] < 119.30
