import numpy as np
import pytest
from paper.wave10.review import risk_rkresponse as r


def test_equivalent_work_and_nonzero_projection():
    spec=dict(grid=16,cutoff=4,dt=.0025,substeps=3,reynolds=100.)
    pair=np.zeros((2,16,9),np.complex128)
    pair[:,2,1]=.2+.1j
    pair[1,0,4]=.3+.01j
    pair[1,-2,1]=.12-.08j
    old=np.array([0.,1.,-1.,0.])
    archived=r.cert.enclose(pair,old,spec)
    value,m=r.linear_response(pair,old,spec,archived)
    v=m[1:,0]+m[0,1:]
    assert np.linalg.norm(v)>1.e-7
    np.testing.assert_allclose(value,[[v[1],-v[0]],[-v[2],-v[3]]])
    archived[1,0,3]+=.001
    with pytest.raises(AssertionError):
        r.linear_response(pair,old,spec,archived)


def test_normalized_sha(tmp_path):
    p=tmp_path/"original"
    p.write_bytes(b"a\r\nb\r\n")
    k=r.rr.sha(p)
    p.write_bytes(b"a\nb\n")
    assert r.compatible(p,k)
    p.write_bytes(b"a\nc\n")
    assert not r.compatible(p,k)
