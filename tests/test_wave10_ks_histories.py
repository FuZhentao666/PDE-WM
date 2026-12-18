import numpy as np
import pytest
from scripts.audit_wave10_ks_histories import decompose,reduce_paths,verify


def test_decomposition_is_symmetric():
    g = np.random.default_rng(982)
    n = g.uniform(.001,2.,(2,2,4,500))
    d = g.uniform(.05,1.5,(2,4,500))
    v = decompose(n,d)
    w = decompose(n[::-1,::-1],d[::-1])
    for k in ("estimator","history_numerator","history_denominator","abs_estimator","abs_history"):
        np.testing.assert_allclose(v[k],-w[k],atol=1.e-13)
    assert len(reduce_paths(v))==5
    with pytest.raises(ValueError):
        verify(dict(v,estimator=v["estimator"]*.5))


def test_reversal_despite_uniformly_smaller_error():
    n = np.full((2,2,1,1),2.)
    n[1] = 1.
    d = np.array([[[4.]],[[1.]]])
    v = decompose(n,d)
    assert v["delta_relative"].item()==.5
    assert v["estimator"].item()==-.625
    assert v["history_numerator"].item()==0.
    assert v["history_denominator"].item()==1.125
    assert v["delta_absolute"].item()==-1.
    with pytest.raises(ValueError):
        decompose(n,d*0.)


def test_shared_first_step():
    n = np.array([.4,.25]).reshape(2,1,1,1).repeat(2,axis=1)
    d = np.ones((2,1,1))
    v = decompose(n,d)
    assert v["history_denominator"].item()==0. and v["history_numerator"].item()==0.
    assert v["estimator"].item()==v["delta_relative"].item()
