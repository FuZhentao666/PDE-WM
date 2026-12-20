import numpy as np
import pytest
import torch
from pde_wm import wave10_risk_heads as h


def bundle():
    c = dict(policy="raw", horizon=500, periods=h.panel.DATES, n=2)
    idx = torch.tensor(c["periods"])-1
    x = torch.zeros((500,2,4*11+5+9), dtype=torch.float64)
    u = x.new_full((500,2,8), .1)
    b = x.new_zeros(len(idx),500,5,2,3)
    b[torch.arange(len(idx)),idx,1:,:,0] = -2
    b[0,-1,1:,:,1] = 4
    y = dict(positions=idx, branch=b, action=u, projected=x[:,:,:5], x=x, y=x[:,:,:3],
             initial_free=x.new_ones(500,2)*5, proposed=x.new_ones(500,2)*3.0001,
             bad=torch.zeros(500,2,dtype=torch.bool))
    return c,y


def test_single_effort_and_tail():
    c,y = bundle()
    z = h.examples(c,y,torch.randn(5,8))
    assert z["diff"].shape == (26,5)
    assert z["x"].shape == (26,53)
    assert z["tx"].shape == (26,10)
    assert z["diff"][0,-1] == pytest.approx(2.0001)
    assert z["direct"][0,1] == pytest.approx(-2+.0001/16)
    assert z["left"][0,0] == 500 and z["left"][-1,0] == 1
    assert (z["diff"][-1]==z["direct"][-1]).all()
    assert not z["diff"][:,0].any()


def test_invalid_prefix_and_wrong_provenance():
    c,y = bundle()
    y["bad"][49,1] = True
    z = h.examples(c,y)
    assert np.isfinite(z["diff"][:5]).all()
    assert np.isnan(z["diff"][5::2]).all()
    y["branch"][0,0,0,0,0] = 1.
    with pytest.raises(AssertionError):
        h.examples(c,y)
    with pytest.raises(AssertionError):
        h.examples(dict(c, policy="veto"),y)


def test_equivalent_scales_and_transfer():
    c,y = bundle()
    z = h.examples(c,y)
    a,b = z["u"], z["left"]
    expected = h.size(a,b)
    assert (expected > 0).all()
    np.testing.assert_allclose(h.size(torch.tensor(a),torch.tensor(b)),expected)
    y["x"][...,44:49] = 300.
    np.testing.assert_array_equal(h.examples(c,y)["x"],z["x"])
