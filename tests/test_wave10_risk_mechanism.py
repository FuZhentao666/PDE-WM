import numpy as np
import pytest
from pathlib import Path
from paper.wave10.review import risk_mechanism as m


def test_tie_distance_and_tolerance():
    a=np.array([-5.,-5.,1.,0.,-2.,np.nan])
    q=np.array([4.,6.,1.,0.,1.75,0.])
    fee=np.array([.1,.1,0.,.01,.25,0.])
    d=a+q+fee
    v=np.isfinite(d)
    z=m.relative(a,q,fee,d,v)
    good=np.isfinite(z)
    assert np.isnan(z[[3,5]]).all() and z[4]==0.
    for scale in (.99,1.,1.01):
        altered=d[good]-scale*z[good]*(np.abs(a[good])+q[good])
        np.testing.assert_allclose(altered,(1.-scale)*d[good],atol=1.e-12)
    with pytest.raises(AssertionError):
        m.relative(a,q,fee,d+fee,v)


def test_development_aggregate():
    root=Path("results/wave10_risk")
    if not all((root/name/"manifest.json").exists() for name in ("factors","modes","phase")):
        pytest.skip("development data not attached")
    plots=m.base(root)
    stats,ranks=m.rows(root)
    assert len(stats)==180 and len(ranks)==1440
    for e,w in plots.items():
        idx=[x for x in stats if x["env"]==e and x["period"]==50 and x["variant"]=="base"]
        assert len(idx)==3 and sum(r["n"] for r in idx)==192
        assert sum(r["accepted_costly"] for r in idx)==((w["d"]>0)&w["accepted"]).sum()
        assert sum(r["clear05"] for r in idx)==(np.abs(w["ratio"])>.05).sum()
        assert np.sign(w["d"]).tolist()==np.sign(w["ratio"]).tolist()


def test_bad_item_stays_assigned():
    n=4
    valid=np.ones((1,5,n),bool)
    valid[0,-1,0]=False
    d=np.ones((1,5,n))
    d[0,-1,-1]=-1.
    field=np.ones((1,n,8))
    x=dict(gain=np.ones((5,n)),valid_branch=valid,net=d,alignment=d-1,square=np.ones_like(d),fee=d*0.,
           proposed=field,direction=field,target=field,accepted=np.zeros((1,n),bool),S1=d,local_square=d,
           S16=d,amplification=d)
    row,rank=m.diagnostics({"fit":0},x,0)
    assert row["n"]==4 and row["invalid"]==1 and np.isnan(row["net"]) and np.isnan(row["margin"])
    assert all(r["n"]==4 and r["invalid"]==1 and np.isnan(r["auroc"]) for r in rank)
