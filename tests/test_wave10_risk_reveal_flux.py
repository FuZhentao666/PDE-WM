"""Independent input reconstruction and counterexample tests for the resolution audit."""
import numpy as np
import pytest
from paper.wave10.review import risk_reveal_flux as m


def test_all_assigned_sources():
    assert len(m.roster("pilot"))==3 and len(m.roster("resolve"))==189
    q=m.a.phase.read(m.a.FIXED,"jets")
    current=q["before"][-1]
    for i in m.GROUPS:
        x,sha=m.inputs(i,current)
        source=m.study.schedules(i)
        assert sha==m.study.fingerprint(source)
        for j,name in enumerate(m.LABELS):
            rows=source[name]
            cuts=np.flatnonzero((np.diff(x[j],axis=0)!=0).any(1))+51
            np.testing.assert_array_equal(cuts,[r[0] for r in rows])
            assert np.min(x[j,:,2])>=.8 and np.max(x[j,:,2])<=1.3
            for t,y,a,b in rows:
                ph=(x[j,t-50,:2]-x[j,t-51,:2])%(2*np.pi)
                target=(.6+.8*(np.array([y,a],dtype=float)+.5)/2**60)*np.pi
                np.testing.assert_allclose(ph,target,atol=1.e-13,rtol=0.)
            if j in range(1,5):
                np.testing.assert_array_equal(x[j,:10*j+1],x[0,:10*j+1])
    with pytest.raises(ValueError):
        m.inputs(1,current)


def test_integer_phase_overlap():
    q=m.a.phase.read(m.a.FIXED,"jets")
    begin=q["before"][-1]
    x,_=m.inputs(32,begin)
    for j,(k,book) in enumerate(m.study.schedules(32).items()):
        for t,py,px,b in m.study.centers(begin,book):
            np.testing.assert_allclose(x[j,t-50],list(map(float,(py,px,b))),rtol=0.,atol=7.e-15)


def test_counts_and_energy():
    d=dict(history=np.ones(49),drivers=np.ones((10,51,3)),trace=np.zeros((51,10,4)),
           counts=np.ones(51),fee=np.array(0.))
    z,ok=m.audit(d)
    assert ok.all() and not z.any()
    d["counts"][2]=2
    with pytest.raises(ValueError):
        m.audit(d)
    d["counts"][:]=1
    d["trace"][2,3,2]=1.
    with pytest.raises(AssertionError):
        m.audit(d)
