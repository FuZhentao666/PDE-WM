import copy
import numpy as np
import pytest
from pde_wm import wave10_risk_sensor as s


def data(c):
    n=c["n"]
    rng=np.random.default_rng(c["initial"])
    x=dict(y=rng.normal(size=(500,1,n,16)), action=rng.normal(size=(500,1,n,8)),
           cost=np.full((500,1,n),.5), zero=np.ones((500,n)), bad=np.zeros((500,1,n),bool))
    x["cost"][50:,0,::2]=2.
    return x


def test_history_and_labels():
    c=dict(s.config("senstrain")[0],n=4)
    r=data(c)
    d,z=s.sample(c,r)
    assert z["event"].shape==(4,4) and (z["event"]==[1,0,1,0]).all()
    for k in ("cost","y","action"):
        r[k][20:]=np.nan
    a,b=s.sample(c,r)
    for x,y in zip(a[0],d[0]):
        np.testing.assert_equal(x,y)
    assert np.isnan(b["event"]).all() and np.isnan(b["loss"]).all()


def test_strict_flip():
    c=dict(s.config("senstrain")[0],n=4)
    r=data(c)
    r["cost"][:20]=1.
    r["bad"][-1,0,3]=True
    _,z=s.sample(c,r)
    np.testing.assert_equal(z["event"][:,0],[1,1,0,1])
    assert np.isnan(z["event"][:,3]).all()


def test_assignment():
    cs=[c for c in s.config("senstrain") if c["fit"]==0 and c["env"]=="turb"]
    assert len(cs)==6
    with pytest.raises(ValueError):
        s.fit([(cs[0],data(cs[0]))])
    y=[(c,data(c)) for c in cs]
    model=s.fit(y)
    with pytest.raises(ValueError):
        s.evaluate(model,*y[0])
    with pytest.raises(AssertionError):
        s.fit(y+y)
    t=s.config("sensx")[0]
    x=data(t)
    z=s.evaluate(model,t,x)
    assert z["prob"].shape==(4,7,64) and np.isfinite(z["pred"]).all()
    r=copy.deepcopy(x)
    r["cost"][:]=4
    a=s.evaluate(model,t,r)
    for key in ("prob","pred"):
        np.testing.assert_array_equal(a[key][:,:-1],z[key][:,:-1])
