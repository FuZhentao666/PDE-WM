from itertools import product

import numpy as np
import pytest

from paper.wave10.review import risk_rksector as s


def old(z):
    return np.column_stack((np.cos(z),np.sin(z))).ravel()


def test_rotation_cover():
    phases=np.array([.41,-.97])
    initial=.91*old(phases)
    assert abs(s.COS-np.cos(4*np.pi/15))<1.e-15
    assert abs(s.SIN-np.sin(4*np.pi/15))<1.e-15
    a=.4*np.pi/3+2.e-5
    assert np.cos(a)>s.BOUND
    for k,u in enumerate(s.SECTORS):
        mid,c,scale=s.chart(initial,k)
        want=phases if u is None else phases+np.array(u)*4*np.pi/15
        np.testing.assert_allclose(mid.ravel(),old(want),rtol=0.,atol=5.e-16)
        for b in s.audit.MIN[:1].tolist()+s.audit.MAX[:1].tolist():
            for a0,a1 in product((-a,0,a),repeat=2):
                y=b*old(want if u is None else want+np.pi+np.array([a0,a1]))
                assert np.max(np.linalg.norm(((y-c)/scale).reshape(2,2),axis=1))<s.MAX[0]


def test_propagate_work_on_all_ten_centers():
    spec=dict(grid=16,cutoff=4,substeps=5,dt=.0025,reynolds=100.)
    op=s.rr.operator(spec)
    phi=np.array([.59,-.42])
    ini=old(phi)
    pair=np.zeros((2,16,9),complex)
    pair[:,2,1]=.24+.1j
    pair[1,-3,2]=.1j
    pair[1,0,4]=.12-.02j
    energy=lambda z:.5*np.diff(op.inner(z,z))[0]
    for idx,key in enumerate(s.SECTORS):
        q=s.model(pair,ini,spec,idx)
        assert q["exhausted"]==0 and 0<q["charge"]<1.e-3
        for b,turn in product((.8,1.3),(-1,0,1)):
            ph=phi if key is None else phi+np.pi+np.array(key)*(4*np.pi/15)+turn*np.array([1,-1])*(2*np.pi/15)
            want=b*old(ph)
            f=s.rr.cpu.forcing(want,op.n)
            z=pair.copy()
            for _ in range(spec["substeps"]):
                z=op.step(z,f)
            w=np.r_[1.,(want-q["center"])/q["scale"]]
            val=w@q["matrix"]@w
            assert abs((energy(z)-energy(pair))-val)<q["charge"]


def test_undefined_phase_is_rejected():
    with pytest.raises(ValueError):
        s.chart(np.zeros(4),0)


def test_sector_index():
    with pytest.raises(ValueError):
        s.chart(np.ones(4),10)
