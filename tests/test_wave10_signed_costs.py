"""Geometric and decision bounds should hold without assuming a PDE model."""
import numpy as np
import pytest

from pde_wm.wave10_signed_costs import window, contrasts, radii
from scripts.audit_wave10_signed_costs import arrays


def test_arbitrary_affine_prediction():
    rng = np.random.default_rng(804)
    x, d = rng.normal(size=(2, 768, 31))
    fields = (np.stack([x, x+d, x-d])**2).sum(axis=2)
    fees = rng.uniform(0.,1.,size=(1,len(x)))
    metric = contrasts(window(fields+np.concatenate([0.*fees,fees,fees]),500),window(fields,500))
    for key in ("affine_incompatible","two_wins","nonconvex","uniform_error","regret"):
        assert not metric[key].any()
    np.testing.assert_allclose(metric["orientation"],-200.*(x*d).sum(1)/fields[0])


def test_distance_to_both_sides_of_annulus():
    # Exact midpoint can be too large or too small. Checking convexity alone misses the latter.
    f=np.array([[4.,1.,4.,4.],[1.,25.,1.,9.],[1.,1.,9.,1.]])
    exact=(f,f,f)
    np.testing.assert_allclose(radii(exact),[.5,1.,0.,0.])
    result=contrasts(exact,exact)
    np.testing.assert_equal(result["nonconvex"],[True,False,False,False])
    np.testing.assert_allclose(result["uniform_error"],[37.5,0,0,0])
    np.testing.assert_allclose(result["regret"],[37.5,0,0,0])


def test_two_fair_binary_menus_and_separate_choice_set():
    rng=np.random.default_rng(6)
    z,p,m=rng.uniform(.01,3.,size=(3,5000))
    c=np.array([z,p,m])
    bound=contrasts((c,c,c),(c,c,c))["regret"]
    # Evaluate all possible strict menu decisions of a convex scalar score with ties retaining zero.
    all_regrets=[]
    for plus,minus in ((False,False),(False,True),(True,False)):
        regret=((p if plus else z)-np.minimum(p,z)+(m if minus else z)-np.minimum(m,z))*50./z
        assert np.all(regret>=bound-1.e-10)
        all_regrets.append(regret)
    np.testing.assert_allclose(np.min(all_regrets,axis=0),bound,atol=1.e-10)
    # On a single menu with both signs available the better side is attainable by an affine score.
    both=(p<z)&(m<z)
    assert both.any() and (bound[both]>0.).all()
    slope=np.where(p[both]<m[both],-1.,1.)
    chosen=np.where(slope<0.,p[both],m[both])
    np.testing.assert_array_equal(chosen,np.minimum(p[both],m[both]))


def test_float32_envelope_and_subtraction():
    rng=np.random.default_rng(21)
    x=(10.**rng.uniform(-4.,4.,size=(3,32,500))).astype(np.float32)
    partial=x.cumsum(axis=-1)
    for a,b in ((0,20),(20,50),(50,100),(100,200),(200,500),(0,500)):
        _,lo,hi=window(partial[:,:,b-1],b,partial[:,:,a-1] if a else None,a)
        true=x[:,:,a:b].sum(-1,dtype=np.float64)
        assert (lo<=true).all() and (true<=hi).all()
    near=np.array([[1.],[1.-1.e-6],[1.-2.e-6]])
    values=contrasts(window(near,500),window(near,500))
    assert values["two_wins"][0] and not values["two_wins_margin"][0]


def test_bad_triples_and_unequal_effort_are_rejected():
    x = np.ones((3,5))
    with pytest.raises(ValueError):
        window(x[:2],100)
    with pytest.raises(ValueError):
        window(x,100,2*x,20)
    with pytest.raises(ValueError):
        window(x*np.nan,100)
    with pytest.raises(ValueError):
        contrasts(window(x*0,100),window(x,100))
    records={k:{"by_horizon":{"20":{"raw_cost":[1.+v]*256,"state_cost":[1.]*256,
                                      "action_cost":[v]*256}}}
             for k,v in [("zero",0.),("g4",.1),("reverse",.2)]}
    with pytest.raises(ValueError,match="charges"):
        arrays(records,4)
