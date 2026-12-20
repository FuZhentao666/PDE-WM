"""Keep search heuristics distinct from the integer and adjacency certificate."""
import copy
import numpy as np
import pytest

from paper.wave10.review import risk_star as s


def test_basis_and_support():
    p=dict(L=4,age=8)
    v=np.array([1.,0.,.6,-.8])
    w=s.projected(s.GRID,v)
    for i in (0,14,83,140):
        j=[int(s.GRID[i])]*2+[801]
        np.testing.assert_allclose(.801*w[i].ravel(),s.w.coordinates(j,v),rtol=0.,atol=1.e-14)
    for row in ([1,0,0,801],[2,0,0,799],[2,-72,1,1299]):
        with pytest.raises(ValueError):
            s.probe(row,p)
    rng=np.random.default_rng(271)
    tab=rng.normal(size=(3,5,5,2))
    ix=[0,35,70,105,140]
    np.testing.assert_allclose(s.interpolate(tab)[:,ix][:,:,ix],tab,atol=1.e-12)


def test_integer_star_and_damage():
    p=dict(L=4,age=8)
    v=np.ones((3,141,141,2))
    v[0,21,91,0]=-1.
    opt=s.stars(v,p)[0]
    assert s.shape(opt["points"],p)==[0,1,2,3]
    args=[]
    for j,row in enumerate(opt["points"]):
        m=6 if j else -6
        price=dict(bills=[0,m,0,0,0],error=1,lower=m-1,upper=m+1,radii=[1,2])
        args.append(dict(s.probe(row,p),result=price))
    log=dict(attempts=[dict(opt,method="adjoint",ids=list(range(5)),success=True)],
             rows=args,seconds=0.,table=None)
    assert s.check(log,p,np.zeros(8))==[-1,1,1,1,1]
    broken=copy.deepcopy(log)
    broken["attempts"][0]["points"][2][2]=0
    with pytest.raises(ValueError):
        s.check(broken,p,np.zeros(8))
    log["rows"][0]["result"]["lower"]=-8
    with pytest.raises(ValueError):
        s.check(log,p,np.zeros(8))


def test_forced_date_and_no_star():
    p=dict(age=14,L=5)
    a=np.ones((1,141,141,2))
    assert s.active(p)==[1,2,3] and not s.stars(a,p)
    a[0,71,71,0]=-2.
    center=s.stars(a,p)[0]["points"]
    assert len(center)==4 and s.shape(center,p)==[1,2,3]
    assert s.dependencies([-1,1]*8)==[3]
    with pytest.raises(ValueError):
        s.dependencies([0]+[1]*15)


def test_star_mixture_is_tight_at_one_missing_read():
    from fractions import Fraction as F
    from paper.wave10.review import risk_star_review as sr
    losses=[5,14,2,6,1]
    price=sr.pressure(losses,3)
    mix=[price/m for m in losses]
    assert sum(mix)==1 and all(m*q==price for q,m in zip(mix,losses))
    assert sr.pressure(losses,1)>price and sr.pressure(losses,0)<min(losses[0],max(losses[1:]))
    assert sr.cube.fmt(sr.pressure([s.Z]*5,3))=="0.200000000000"
    assert sr.pressure([1,1,1,1,1],1)==F(3,7)
    with pytest.raises(ValueError):
        sr.pressure([0,1,2,3],2)
