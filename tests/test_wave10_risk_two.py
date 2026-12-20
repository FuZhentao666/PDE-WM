import itertools
import pytest
import numpy as np
from paper.wave10.review import risk_two_response as w


@pytest.mark.parametrize("n,count,mx",[(70,495,16),(126,1287,24)])
def test_products(n,count,mx):
    left,right,start=w.products(n)
    end=np.r_[start,len(left)]
    assert np.max(np.diff(end))==mx and len(left)==len(right)==count
    for i,label in enumerate(w.LABELS[:n]):
        choices={tuple(sorted(terms)) for k in range(len(label)+1) for terms in itertools.combinations(label,k)}
        got=[w.LABELS[j] for j in left[start[i]:end[i+1]]]
        assert choices==set(got) and len(choices)==len(got)
        for j in range(start[i],end[i+1]):
            assert tuple(sorted(w.LABELS[left[j]]+w.LABELS[right[j]]))==label


def test_split():
    record=[]
    def sample(x,inverse):
        record.append(len(x))
        return x*int(inverse)
    a=np.arange(3*2*126*2*64*64).reshape(3,2,126,2,64,64)
    np.testing.assert_array_equal(w.partition(sample)(a,True),a)
    assert record==[252]*3


def test_unions():
    assert w.merge([-3,2],[],[1],3)==[-3,2]
    assert w.merge([1,5],[dict(eligible=[-5,-2])],[1,2,3],3)==[-5,5]
    assert w.merge([-3,-2],[dict(failed="failed")],[1,2],3) is None
    assert w.sign(w.intersect([dict(eligible=[-5,3]),dict(eligible=[1,5])]))==1
    with pytest.raises(ValueError):
        w.merge([1,2],[],[1,3],3)
    with pytest.raises(ValueError):
        w.intersect([dict(eligible=[-2,-1]),dict(eligible=[2,3])])


def test_cap_with_single_rotation():
    p=[0]*len(w.LABELS)
    p[1]=w.Z
    lo,hi=w.bound(p,0)
    x,y=w.restrict(dict(lower=lo,upper=hi,poly=p,error=0,periods=2),np.array([1.,0.,0.,1.]))
    assert x<=-.99*w.Z and -.19*w.Z<y<-.18*w.Z
    # Compare a small polynomial energy predicate against direct values.
    p[112]=w.Z//10
    p[948]=-w.Z//40
    lo,hi=w.bound(p,1)
    assert lo<-w.Z and hi>w.Z
    for k in range(-70,71):
        angle=w.last.produce(np.array([1.,0.,0.,1.]),[k,25,1299])
        q=[z/w.SCALE for z in angle]
        from math import prod
        value=sum(p[i]*prod(q[j] for j in w.LABELS[i]) for i in (1,112,948))
        assert lo<=value<=hi


def test_cost_and_slope_constants():
    # The field/transform caps give a componentwise residual below 5e6 q per coefficient.
    assert np.sqrt(2)*(24*90000+128*(2500+128))+1500+2002*31<5_000_000
    assert w.Z%(2*w.Q*w.Q)==0
    assert max(w.COUNT)==126 and len(w.LABELS)==1001
