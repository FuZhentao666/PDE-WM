from itertools import product
import numpy as np
import pytest
from paper.wave10.review import risk_sector_review as p


def unit(angles):
    return np.stack((np.cos(angles),np.sin(angles)),axis=1).ravel()


def sample():
    sim=p.sim
    spec=dict(grid=16,cutoff=4,substeps=4,dt=.0025,reynolds=300.)
    op=sim.rr.operator(spec)
    phi=np.array([.74,-.21])
    initial=.8*unit(phi)
    pair=np.zeros((2,16,9),complex)
    pair[:,2,1]=.33-.17j
    pair[1,0,4]=.1+.2j
    pair[0,-2,1]=.3+.04j
    sets=[sim.model(pair,initial,spec,i) for i in range(10)]
    arrays={k:np.stack([z[k] for z in sets]) for k in sets[0]}
    arrays["initial"]=initial
    return arrays,op,spec,phi,pair


def test_all_sectors_and_their_boundaries():
    x,op,spec,phi,pair=sample()
    cells,region=p.prediction(x)
    assert len(cells)==9 and region[0]<region[1] and region[2]<=region[3]
    def response(drive):
        z=pair.copy()
        f=p.sim.rr.cpu.forcing(drive,op.n)
        for _ in range(spec["substeps"]):
            z=op.step(z,f)
        return .5*np.diff(op.inner(z,z))[0]
    for amp in (.8,1.3):
        cost=response(amp*unit(phi))
        for a,b in product((-3,-2,-1,0,1,2,3),repeat=2):
            drive=amp*unit(phi+np.pi+np.array([a,b])*p.ARC)
            diff=response(drive)-cost
            row,flags=p.test_case(x,drive,diff,diff,cells,dict(test=region))
            assert not any(row[k] for k in ("poly_miss","sector_miss","gpu_sector_miss"))
            assert row["sectors"]==2**int(abs(a)==1)*2**int(abs(b)==1)
            assert not flags[0]["wrong"] and not flags[0]["miss"]


def test_case_tampering_and_exhaustion():
    x,op,spec,phi,pair=sample()
    x["center"][2,0]+=.01
    with pytest.raises(ValueError):
        p.prediction(x)
    x["center"][2,0]-=.01
    x["exhausted"][0]=2
    x["charge"][0]=np.inf
    _,h=p.prediction(x)
    np.testing.assert_array_equal(h,[-np.inf,np.inf,0.,1.])
    s=np.array([-.3,.2,.1,.7])
    np.testing.assert_array_equal(p.combine(h,s),s)
    with pytest.raises(ValueError):
        p.combine(s,np.array([.23,.25,.45,.72]))


def test_angular_integral_partitions_without_overlap_weighting():
    c=np.array([1.,.14,-.85,-.2])
    phi=np.array([.1,-.1])
    ref=p.sim.directions(unit(phi))
    x=c.reshape(2,2)
    v=np.column_stack(((x*ref).sum(1),ref[:,0]*x[:,1]-ref[:,1]*x[:,0]))
    prior=p.law.probability(v)[0]
    whole=[]
    for key in p.sim.SECTORS[1:]:
        mid=p.sim.middle(ref,key)
        v=p.sector((c,.5,0.),(c,.5,0.),ref,mid)
        whole.append(v[2:])
    lo,hi=np.mean(whole,axis=0)
    assert lo<=prior[1] and hi>=prior[0]
    assert max(abs(lo-prior[0]),abs(hi-prior[1]))<.0006
