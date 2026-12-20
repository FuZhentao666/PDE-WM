"""Source separation, conditional law, event indexing and exact-kernel checks."""
from copy import deepcopy
from fractions import Fraction as F
import numpy as np
import pytest
from paper.wave10.review import risk_reveal as r


def test_locked_streams_and_group_identity():
    ids=[r.seed(i,j) for i in range(2048) for j in range(len(r.LABELS))]
    assert len(set(ids))==len(set(x%2**32 for x in ids))==20480
    assert r.fingerprint(r.schedules(0))=="ce20ad898253c8a0ab9ad6e984db9f68000fc5f6b5862dd86b552ff523fe686c"
    assert r.fingerprint(r.schedules(2047))=="4b0836eb4c060c9908625707a6546be45340b4662c974c28081adb7fba7c211d"
    with pytest.raises(ValueError):
        r.seed(0,10)
    with pytest.raises(ValueError):
        r.seed(2048,0)


def test_shared_information_design():
    total=repeat=0
    seen=set()
    for i in range(r.GROUPS):
        q=r.schedules(i)
        r.validate(q)
        base=q["fresh"]
        assert tuple(base) not in seen
        seen.add(tuple(base))
        for k,x in q.items():
            same=58 if k=="fresh" else r.common(base,x)
            if k.startswith("t"):
                assert same>=int(k[1:])
            if k in r.COMPONENTS:
                assert same==base[0][0]-1
            assert [u for u in base if u[0]<=same]==[u for u in x if u[0]<=same]
            repeat+=int(same==100)
            total+=100-same
    assert total==665240 and repeat==112


def test_exact_residual_lifetime():
    class Ends:
        def __init__(self,k):
            self.k=k
        def uniform(self,n):
            return min(n-1,self.k)
        def grain(self):
            return self.k
    for last in (76,77,80,83,89,90):
        age=90-last+1
        if last==76:
            with pytest.raises(ValueError):
                r.renew(90,[(last,1,2,3)],r.Stream(6))
            continue
        starts=[]
        for i in range(15-max(9,age)):
            t=r.renew(90,[(last,1,2,3)],Ends(i))
            starts.append(t[1][0] if len(t)>1 else 101)
        assert starts==[min(101,last+d) for d in range(max(age,9),15)]
    with pytest.raises(ValueError):
        r.renew(60,[(61,0,0,0)],r.Stream(8))


@pytest.mark.parametrize("key",["SA","SP","SAX","SAY","t80"])
def test_damage_shared_component(key):
    q=deepcopy(r.schedules(13))
    idx=1 if key.startswith("t") else r.COMPONENTS[key][-1]
    row=list(q[key][0])
    row[idx]+=1
    q[key][0]=tuple(row)
    with pytest.raises(ValueError):
        r.validate(q)


def test_exact_cell_centers_and_force():
    a=r.a
    seed=a.phase.read(a.FIXED,"jets")["before"][-1]
    C=a.phase.fx
    for vals in (0,r.M-1):
        rows=[(t,vals,vals,vals) for t in (59,68,77,86,95)]
        for j,(t,py,px,b) in enumerate(r.centers(seed,rows)):
            shift=.6+.8*(vals+.5)/r.M
            assert b==F(4,5)+F(2*vals+1,4*r.M)
            assert abs(np.exp(1j*float(py))-np.exp(1j*(float(seed[0])+(j+1)*shift*np.pi)))<2.e-14
            assert abs(np.exp(1j*float(px))-np.exp(1j*(float(seed[1])+(j+1)*shift*np.pi)))<2.e-14
            f=r.force(py,px,b)
            y=(f[0,0,0,:,:33]+1j*f[0,0,1,:,:33])/r.m.Q
            y0=C.flow.forcing(C.coefficients(np.array([float(py),float(px),float(b)])),64)
            np.testing.assert_allclose(y,y0,rtol=0.,atol=4.e-15)
    assert float(r.GAP/r.Z)==2.**-54


def test_duplicate_suffix_and_bad_trace():
    q=r.schedules(101)
    assert r.common(q["fresh"],q["fresh"])==100
    head=dict(state="f"*64,error=1)
    dummy={k:dict(steps=0,status="upstream",shared=100,last=100,values={}) for k in q}
    with pytest.raises(ValueError):
        r.check(dict(group=101,inputs=r.fingerprint(q),seed=r.seed(101,0),prefix=head["state"],runs=dummy),head)


def test_wider_scalar_equivalence():
    q=r.a.phase.read(r.a.FIXED,"jets")
    w=np.repeat(r.a.field(q["initial"])[:,None],2,axis=0)
    z=r.a.forcing(q["before"][0])[None].repeat(2,axis=0)
    z[1,0]+=r.a.command(q["action"],r.a.field(q["jets"]))
    args=(w,[31*r.v.UNIT]*2,z,r.GAP)
    a,ra=r.v.step(*args)
    b,rb=r.wide.step(*args,r.m.fft)
    np.testing.assert_array_equal(a,b)
    assert ra==rb
    with pytest.raises(ValueError):
        r.wide.physical(np.repeat(w,3,axis=1),r.m.fft)


def test_scalar_threshold_extended():
    # A single shear with peak 11.25 retains a norm below eight and vanishing transport.
    z=np.zeros((1,1,2,64,64),np.int64)
    for k in (4,8):
        z[:,:,0,k,0]=45*r.m.Q//16
    z=r.m.real_field(z)
    with pytest.raises(ValueError,match="grid omega"):
        r.m.slope(z,np.zeros_like(z))
    result,_=r.wide.slope(z,np.zeros_like(z),r.m.fft)
    err=(result/r.m.Q+z/r.m.Q*r.m.R2/100)
    assert np.max(np.abs(err))<1.e-12
    # Largest allowed scalar product and its negative fit in int64.
    for x in (38*r.m.Q,-38*r.m.Q):
        for y in (8*r.m.Q,-8*r.m.Q):
            assert int(r.m.mul(np.int64(x),np.int64(y)))==x*y//r.m.Q
