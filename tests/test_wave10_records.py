"""Negative tests for cross-seed and per-slice pairing."""
import numpy as np
import pytest

from pde_wm.wave10.records import Group, rate_ci_power


def sample(t, offset=0, pair="abc"):
    a=dict(raw_cost=[t, 5.], zero_cost=[10., 10.], gain=[(10.-t)*10., 50.],
           state_cost=[t, 5.], action_cost=[0.,0.])
    return dict(offset=offset,n=2,pair_id=pair,by_horizon={"20":a},first_physical=[-1,-1],
                first_nonfinite=[-1,-1],first_latent=[-1,-1])


def test_no_duplicate_training_labels_and_fixed_baseline():
    g, l = Group(), Group()
    for ds in (11, 13):
        for k in (0,2):
            l.add(ds,42,sample(5.,k),"linear")
            for seed in (111,113,117):
                g.add(ds,seed,sample(3.,k),"candidate")
    a = g.horizon(20,4)
    b = l.horizon(20,4)
    assert a.J.shape == (2,3,4)
    assert a.J0.shape == (2,1,4)
    s = a.compare(b,50)
    assert s["design"]["reference_rows"] == 1
    assert s["delta_gain_pp"]["estimate"] == pytest.approx(10.)
    with pytest.raises(ValueError):
        g.add(13,111,sample(3.,2),"duplicate")
    with pytest.raises(ValueError):
        g.horizon(20,5)


def test_permuted_order_and_missing_cells_are_fatal():
    g, b = Group(), Group()
    g.add(1,101,sample(1),"ok")
    b.add(1,101,sample(1,pair="other"),"mismatched")
    with pytest.raises(ValueError):
        g.horizon(20).compare(b.horizon(20),50)
    g.add(2,102,sample(1),"unpaired")
    with pytest.raises(ValueError):
        g.horizon(20)
    b.add(1,102,sample(2,pair="new"),"rehashed")
    with pytest.raises(ValueError):
        b.horizon(20)


def test_power_training_variation_does_not_shrink_with_more_trajectories():
    t = np.broadcast_to(np.array([1., 2., 3.])[None,:,None], (2,3,10))
    info = rate_ci_power(t)
    assert info["variance"]["train"] == pytest.approx(1.)
    assert info["targets"][1]["normal_se"] == pytest.approx(info["targets"][0]["normal_se"])
    assert info["targets"][3]["normal_se"] < info["targets"][0]["normal_se"]
    assert rate_ci_power(t[:1]) is None
