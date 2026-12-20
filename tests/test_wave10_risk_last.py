"""Deterministic arithmetic checks. No confirmation or training data."""
from fractions import Fraction as F
from math import prod, comb
import numpy as np
import pytest
from paper.wave10.review import risk_turb_last as z


def test_products():
    for d,n in enumerate(z.COUNT):
        left,right,start=z.products(n)
        assert n==comb(d+4,4) and len(left)==len(right)==comb(d+8,8)
        for j,i in enumerate(start):
            end=len(left) if j+1==len(start) else start[j+1]
            items=list(zip(left[i:end],right[i:end]))
            assert len(items)==len(set(items))
            for x,y in items:
                assert tuple(sorted(z.LABELS[x]+z.LABELS[y]))==z.LABELS[j]


def test_half_spectrum_and_payment():
    field=np.zeros((64,33),np.complex128)
    field[1,0]=.25+.125j
    field[-1,0]=3j
    field[0,0]=1
    base=z.incoming(field)
    x=z.unknown(5)
    x.fill(0)
    x[:,0]=base[:,0]
    x[1,2]=2*base[0,0]
    p=z.polynomial(x)
    expected=5*z.Z//16
    assert p[0]==0 and p[2]==p[z.LABELS.index((1,1))]==expected
    assert sum(p)==2*expected
    assert z.pay(x,[0,0])==0
    np.testing.assert_array_equal(base,z.m.real_field(base))


def test_bounds_directed():
    rng=np.random.default_rng(1762211)
    for _ in range(40):
        x,y=map(int,rng.integers(-10**9,10**9,size=2))
        g,h=map(int,rng.integers(-10**8,10**8,size=2))
        for v in ((x,y),(-x,-y),(1,0),(1,1)):
            limit=z.upper_linear((g,h),v)
            for i in range(-72,73,3):
                c,s=F(i*i-10000,i*i+10000),F(200*i,i*i+10000)
                a,b=v
                dot=(g*a+h*b)*c+(h*a-g*b)*s
                for r in (F(79999,131000),F(130001,131000)):
                    d=dot*r
                    if d>=0:
                        assert limit>=0 and limit**2*(a*a+b*b)>=d*d
                    elif limit<0:
                        assert limit**2*(a*a+b*b)<=d*d
    assert z.upper_linear((10**8,0),(1,0))<0


def test_poly_cap_vs_hold():
    y=np.array([1.,0.,0.,1.])
    p=[0]*len(z.LABELS)
    p[1]=10*z.Z
    p[4]=z.Z
    p[6]=-z.Z//100
    lo,hi=z.bound(p,z.UNIT)
    case=dict(poly=p,error=z.UNIT,periods=1,lower=lo,upper=hi)
    new=z.narrow(case,y,False)
    all_=z.narrow(case,y,True)
    a=z.evaluate(p,y)
    assert lo<=new["eligible"][0]<=new["eligible"][1]<0<a<=all_["eligible"][1]<=hi
    for trial in z.choices(case,y):
        v=z.produce(y,trial)
        for x,t in (v[:2],v[2:]):
            assert abs(x*x+t*t-F(trial[2],1000)**2)<F(1,2**117)
        value=sum(c*prod(v[i]/z.SCALE for i in label) for c,label in zip(p,z.LABELS))
        assert new["eligible"][0]<=value<=new["eligible"][1]
    with pytest.raises(ValueError):
        z.produce(y,[0,71,801])


def test_radii_and_terms():
    y=np.array([1.,0.,0.,1.])
    field=np.zeros((64,33),np.complex128)
    x=z.incoming(field)
    f=z.known_drive(y)
    q,r=z.step(x,[0,0],f)
    assert np.all(q[0]==q[1]) and z.polynomial(q)==[0]*len(z.LABELS)
    assert r[0]==r[1] and 0<r[0]<z.Z//10**10
    v=z.precise(q)
    for j,row in enumerate(q):
        assert v[j][0]**2>=sum(int(u)**2 for u in row.ravel())*z.UNIT**2
    with pytest.raises(ValueError):
        z.step(q*0,[0,0],f*5)
    with pytest.raises(ValueError):
        z.intersection([{"degree":1,"eligible":[0,1]},{"degree":2,"eligible":[2,3]},{"degree":3}])
    assert z.intersection([dict(degree=k,failed="test") for k in (1,2,3)]) is None
