from fractions import Fraction as F
from math import cos,sin,pi
from itertools import product
import numpy as np
import pytest
from paper.wave10.review import risk_arc_game as a


def test_margins_and_clock():
    # The first date carries the only costly example. The third row represents four equally likely holds.
    l=np.array([3,-1,-5],np.int64)[:,None,None,None]
    fixed,curve=a.bounds(l,l,6)
    assert curve[0]["adaptive_hi"]==a.fmt(3,6*a.P,True)
    assert curve[1]["adaptive_hi"]==a.fmt(0,6*a.P,True)
    assert F(curve[5]["fixed_lo"])<=F(1,6)<=F(curve[5]["fixed_hi"])
    assert next(v for v in fixed if v["known"]=="date" and v["metric"]=="regret")["hi"]=="0.000000000000"
    lo=np.full((3,1,1,1),-1,np.int64)
    _,uncertain=a.bounds(lo,-lo,3)
    assert F(uncertain[0]["adaptive_lo"])==0 and F(uncertain[5]["adaptive_hi"])==1
    assert F(uncertain[-1]["adaptive_hi"])==0
    with pytest.raises(ValueError):
        a.results(lo,lo,2)


def test_queries_change_second_coordinate():
    v=np.zeros((3,2,2,1),np.int64)
    v[0,0]=v[1:, :,1]=1
    v[0,1]=v[1:, :,0]=-1
    fixed,curves=a.results(np.maximum(v,0),np.maximum(-v,0),3)
    assert curves[2]==(2,0)
    assert curves[0][0]==6 and curves[1][0]==curves[1][1]
    assert fixed["date+y+x"]==0


@pytest.mark.parametrize("n,B",[(8,1),(32,4),(128,17)])
def test_directional_prices(n,B):
    rng=np.random.default_rng(478)
    phase=np.array([.6,.8,-.8,.6])
    p=[int(k)*a.Z//10**8 for k in rng.integers(-100000,100000,210)]
    for j in range(15,len(p)):
        p[j]//=1000
    p[1]+=a.Z//15
    p[4]-=a.Z//25
    lo,hi=a.z.bound(p,20)
    row=dict(error=20,lower=lo,upper=hi,poly=p)
    for y,x in ((0,0),(7,7),(3,4)):
        l,h=a.patch_prices(dict(y=y,x=x),row,phase,n,B)
        base=np.array(a.patch.center(phase,y,x),float)
        for u,v,b in product((0.,.98,1.),(.14,1.),(0.,.5,1.)):
            angle=np.array([y+u,x+v])*.1*pi+.6*pi
            force=[]
            for w,(c,s) in zip(angle,phase.reshape(2,2)):
                force.extend((c*cos(w)-s*sin(w),s*cos(w)+c*sin(w)))
            eta=(np.array(force)*(.8+.5*b)-base)/float(a.R)
            truth=sum(c*np.prod(eta[list(index)]) for c,index in zip(p,a.z.LABELS))/a.Z
            i,j,k=min(int(u*n/8),n//8-1),min(int(v*n/8),n//8-1),min(int(b*B),B-1)
            assert l[i,j,k]/a.P<=truth<=h[i,j,k]/a.P


@pytest.mark.parametrize("dates,slab",[(3,3),(4,1),(5,17),(6,2)])
def test_exact_marginals_match_dense_integers(dates,slab):
    rng=np.random.default_rng(220821)
    z=rng.integers(-1500000000,1500000000,(3,11,7,4),dtype=np.int64)
    lo=z-rng.integers(0,3000000,z.shape,dtype=np.int64)
    hi=z+rng.integers(0,3000000,z.shape,dtype=np.int64)
    lo[:,2,0,0]=hi[:,2,0,0]=0
    for regret,upper in product((False,True),repeat=2):
        assert a.reduced_endpoint(lo,hi,dates,regret,upper,slab)==a.endpoint(lo,hi,dates,regret,upper)
    with pytest.raises(ValueError):
        a.reduced_endpoint(hi,lo,dates,True,True,slab)
