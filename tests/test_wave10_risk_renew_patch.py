from fractions import Fraction as F
import itertools
from math import sin,cos,pi,hypot
import numpy as np
import pytest

from paper.wave10.review import risk_renew_patch as p


def test_amplitude_and_angles():
    v=np.array([.6,.8,-.8,.6])
    for i,j in itertools.product(range(8),repeat=2):
        a=p.center(v,i,j)
        for angle,index in ((i,0),(j,2)):
            x,y=v[index:index+2]
            for amp,pos in itertools.product((.8,1.3),range(11)):
                b=pi*(.6+.1*(angle+.1*pos))
                u=amp*(cos(b)*x-sin(b)*y)
                w=amp*(cos(b)*y+sin(b)*x)
                assert hypot(u-float(a[index]),w-float(a[index+1]))<float(p.SCALE)
    assert F(1,4)**2+F(21,20)*F(13,10)*F(44,35*8)**2<F(25,256)


@pytest.mark.parametrize("d", (3,4))
def test_origin_and_axes(d):
    v=np.array([1.,0.,0.,1.])
    origin=p.center(v,3,1)
    q=p.forcing(origin,d)
    assert q.shape[1]==(35 if d==3 else 70)
    np.testing.assert_array_equal(q[0],q[1])
    assert np.max(np.abs(q[:,5:]))==0
    assert q[0,1,0,4,0]==-2*p.SCALE*p.z.Q
    assert q[0,4,1,0,4]==-p.SCALE*p.z.Q


def test_record_lengths():
    assert len(p.z.LABELS)==210 and len(p.high.LABELS)==1001
    assert len([k for k in p.high.LABELS if len(k)<=8])==495
    v=np.array([1.,0.,1.,0.])
    row=dict(x=0,y=2,L=3,hold=None,rows=[dict(length=i,failed="test") for i in (2,1)])
    assert p.audit(row,v,np.zeros(8))==[-2,-2]
    with pytest.raises(ValueError):
        p.audit(dict(row,y=0),v,np.zeros(8))
