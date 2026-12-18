import numpy as np
import pytest

from pde_wm import wave10_corner_mode as modes
from pde_wm.wave10_phase import operators


def test_formula_and_crossing():
    b = np.linspace(-2.,2.,121)
    for d in (0.,1.e-4,.02,.25,.8,1.,2.):
        np.testing.assert_allclose(np.abs(modes.update(d,b))**2-1.,modes.excess(d,b),atol=1.e-14)
        if d:
            c = modes.threshold(d)
            assert abs(modes.excess(d,c))<1.e-12
            assert modes.excess(d,c*.99)<0<modes.excess(d,c*1.01)
    with pytest.raises(ValueError):
        modes.threshold(0)


@pytest.mark.parametrize("env",["jets","turb"])
def test_corner_and_dt_rescale(env):
    pde,_,_ = operators(env,0)
    v = np.random.default_rng(3).normal(size=(128,2))
    c = np.max(abs(v).sum(1))*pde.dt*64/(2*np.pi)
    b_max = np.max(np.abs(v @ np.array([[21,21],[-21,21]])))*pde.dt
    x = modes.corner(pde,c)
    assert x["ratio"]*modes.threshold(x["d"])==pytest.approx(b_max)
    y = modes.corner(pde,c,2)
    assert y["ratio"]<x["ratio"]
    assert y["d"]*2==x["d"]
    refined,_,_=operators(env,0,2)
    assert y["ratio"]==pytest.approx(modes.corner(refined,c/2)["ratio"])
