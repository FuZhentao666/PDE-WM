from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from paper.wave10.review import risk_last_review as r, risk_last_grid as g


def ident():
    p=[0]*len(r.core.LABELS)
    p[0]=r.Z
    drive=np.array([1.,0.,0.,1.])
    a=dict(arms=[0],t=499,interval=[r.Z-1,r.Z+1],witness=[],series=[])
    for k in (1,2,3):
        row=dict(degree=k,bills=[0,0],poly=p.copy(),lower=r.Z-1,upper=r.Z+1,
                 prior_error=1,error=1,periods=1,scale=r.Z,radii=[0,0])
        row.update(r.core.narrow(row,drive,True))
        a["series"].append(row)
    return a,drive


def test_tamper():
    a,v=ident()
    r.check_model(a,v,True)
    for case in range(6):
        b=deepcopy(a)
        row=b["series"][0]
        if case==0:
            row["upper"]+=1
        elif case==1:
            row["eligible"][0]-=1
        elif case==2:
            row["degree"]=3
        elif case==3:
            row["poly"][-1]=1
        elif case==4:
            b["t"]=498
        elif case==5:
            b["interval"][0]+=1
        with pytest.raises(ValueError):
            r.check_model(b,v,True)


def test_advective_independent():
    op=g.Advective((64,21,40))
    flux=g.flux.Flux(64,21,1000.,.1/40)
    rng=np.random.default_rng(991)
    field=g.fft.rfft2(rng.normal(size=(2,64,64)),norm="forward")*op.mask
    force=field*.2
    np.testing.assert_allclose(op.rotate(field,force),flux.slopes(field,force)[0],rtol=1.e-11,atol=1.e-14)
    np.testing.assert_allclose(op.step(field,force),flux.step(field,force),rtol=1.e-11,atol=1.e-14)
    current=np.array([0.,-1.,.8,.6])
    for k in range(-70,71,7):
        q=[k,-k,801]
        np.testing.assert_allclose(g.turn(current,q),np.array(r.core.produce(current,q),float),rtol=0,atol=5.e-16)


def test_guard_not_preview():
    n=np.array([2,1,1,0,0,0,0,0])[:,None]*np.ones((8,5),int)
    available=np.ones((8,5),bool)
    order=available.copy()
    order[:,1:]=n[:,1:]==0
    order[1,2:]=True
    order[2,2]=True
    order[2,4]=True
    y=dict(unknown=n,free=2+0*n,offered=1+0*n,local=available,bad=~available,
           hold=-1-0*n,actual=-1-0*n,accepted=order)
    receipts=[dict(arms=[0,3],interval=[-3,-1],t=494),dict(arms=[0,3],interval=[-3,2],t=495)]
    before=r.selectors(y,receipts)
    y["actual"][1,:]=2
    order[1,4]=False
    after=r.selectors(y,receipts)
    assert (before[:4]==after[:4]).all() and before[4,1] and not after[4,1]
    assert not before[3,2] and before[4,2]


@pytest.mark.skipif(not Path("results/wave10_risk/last").exists(),reason="wait for completed engineering audit")
def test_registered_panel(tmp_path):
    data=r.review(Path("results/wave10_risk"),tmp_path)
    assert len(data)==48
    events=sum(sum(0 in a["arms"] for a in row[-1]) for row in data.values())
    assert events==44
