from copy import deepcopy
from fractions import Fraction as F
import itertools
import numpy as np
import pytest
from paper.wave10.review import risk_cube as c

V=[[1,3],[-12,45],[16,-34],[801,1299]]


def test_minimax():
    for a,b in itertools.product(range(0,13),repeat=2):
        r,q=c.price(a,b)
        assert r==min(a,b)
        if a+b:
            p=F(b,a+b)
            assert p*a==(1-p)*b==q
        for k in range(13):
            t=F(k,12)
            assert q<=max(t*a,(1-t)*b)


def test_identifiability():
    z=[(5,7) if p[1] else (-2,-1) for p in c.BITS]
    for m in c.BITS:
        axes=[j for j,k in enumerate(m) if k]
        q=c.solve(V,list(range(16)),z,axes)
        assert q["cells"]==2**sum(m)
        assert q["det_lo"]==int(not m[1])
        assert q["mix_lo"]==F(5,6)*int(not m[1])
        assert q["mix_hi"]==F(14,9)*int(not m[1])
    z[0]=None
    q=c.solve(V,list(range(16)),z,[])
    assert q["mix_lo"]==F(5,6) and q["mix_hi"] is None
    assert len(c.groups([[1,1],*V[1:]],range(4)))==8


def source():
    example=dict(L=3,age=11,probes=[dict(r=1,trial=[-12,16,801]),dict(r=1,trial=[45,-34,1299])],
                 proofs=[dict(index=0,bills=[0,3,-4,-1],error=1,radii=[2,2],lower=-3,upper=-1)])
    return example


def test_data_and_backlinks():
    p=source()
    a=c.design(p)
    assert len(a["menu"])==9 and len(set(a["labels"][8:]))==1
    a["tests"]=[dict(index=0,source=0,seconds=0)]+[
        dict(index=i,source=None,seconds=0,failed="test") for i in range(1,9)]
    assert c.inspect(p,a,np.zeros(8))==[(-3,-1)]+[None]*8
    b=deepcopy(a)
    b["tests"][0]["source"]=2
    with pytest.raises(ValueError):
        c.inspect(p,b,np.zeros(8))
    a["labels"][13]=0
    with pytest.raises(ValueError):
        c.inspect(p,a,np.zeros(8))
    p["age"]=14
    assert len(c.design(p)["menu"])==8


def test_interior_levels():
    p=source()
    p["age"]=13
    a=c.design(p)
    assert len(a["menu"])==16
    assert {f["r"] for f in a["menu"]}=={1,2}
    for i,bit in enumerate(c.BITS):
        q=a["menu"][a["labels"][i]]
        assert [q["r"],*q["trial"]]==[b[j] for b,j in zip(a["values"],bit)]
