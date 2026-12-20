from copy import deepcopy
from fractions import Fraction as F

import numpy as np
import pytest

from paper.wave10.review import risk_renew_witness as w


def test_plans():
    for age in range(1,15):
        for h in range(1,9):
            assert w.plan(age,h)==sorted({min(h,j-age+1) for j in range(9,15) if j>=age})
    assert w.plan(14,8)==[1] and w.plan(2,8)==[8]


def test_rounding():
    v=np.array([.6,-.8,.8,.6])
    for a in (-70,0,70):
        for amp in (801,1299):
            q=w.z.produce(v,[a,49,amp])
            for i in (0,2):
                x,y=q[i:i+2]
                assert 0<=x*x+y*y-F(amp,1000)**2<F(1,2**115)
                assert float(x)*v[i]+float(y)*v[i+1]<-.309*amp/1000


def fixture():
    v=np.array([1.,0.,0.,1.])
    slope=np.array([.1,-.34,.051,.222])
    probes=[dict(r=1,trial=t,price=(-1)**(i+1)/2,estimate=0.) for i,t in enumerate(w.targets(slope,v))]
    deriv=dict(r=1,gradient=slope.tolist(),test=slope@w.V,half=0.,difference=0.)
    data=dict(age=14,L=3,derivatives=[deriv],probes=probes,held=0.,immediate=0.,small=0,large=1,proofs=[])
    for i,center in enumerate((-w.Z//2,w.Z//2)):
        data["proofs"].append(dict(index=i,bills=[0,0,center,0],error=6,radii=[1,1],
                                   lower=center-6,upper=center+6))
    return data,v


def test_witness_must_be_proven():
    data,v=fixture()
    assert w.audit(data,v)["opposite"]
    for path,new in [(("probes",0,"trial"),[73,70,801]),(("proofs",0,"lower"),-4),
                     (("proofs",0,"index"),1),(("derivatives",0,"r"),2),
                     (("probes",0,"price"),-.2),(("derivatives",0,"half"),np.nan)]:
        other=deepcopy(data)
        other[path[0]][path[1]][path[2]]=new
        with pytest.raises(ValueError):
            w.audit(other,v)
    data["proofs"][0]=dict(index=0,failed="radius")
    assert w.audit(data,v)==dict(positive=True,negative=False,opposite=False,stopped=1)


def test_zero_and_fee():
    op=w.flow.Flux(64,21,1000.,.0025)
    state=np.zeros((64,33),complex)
    jets=np.zeros((8,64,33),complex)
    v=np.array([0.,1.,0.,1.])
    cmd=np.full(8,.25)
    z=w.b.constant(op,40,state,jets,cmd,v,3)
    p=w.search(op,z,13)
    np.testing.assert_allclose(z["cost"],.25**2/100,atol=1.e-16)
    for q in p["probes"]:
        assert abs(q["price"]-.25**2/100)<1.e-15
    assert max(abs(d["test"]) for d in p["derivatives"])<1.e-14
