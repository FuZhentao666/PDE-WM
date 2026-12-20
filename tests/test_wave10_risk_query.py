from copy import deepcopy
from fractions import Fraction as F
import pytest
from paper.wave10.review import risk_query as q, risk_query_compare as c, risk_query_exhaust as x

TESTS=(0xff00,0xf0f0,0xcccc,0xaaaa)


@pytest.mark.parametrize("k,s,a",[(0,2,2),(1,10,10),(2,70,166),(3,942,8406),(4,65536,65536)])
def test_count(k,s,a):
    st=x.static(TESTS,k)
    ad=x.adaptive(TESTS,k)
    assert len(st)==s and len(ad)==a and st<=ad
    if k<4:
        assert all(q.realizable(TESTS,m,k) for m in ad)
        assert all(q.static_map(TESTS,m,k) for m in st)


def test_no_fake_witnesses():
    # A one-query rule must read a single coordinate.
    target=1
    lo=hi=[100]*16
    witness=dict(prior=[q.MASS//16]*16,mixture=[[0,q.MASS]])
    v=q.check(TESTS,target,lo,hi,1,witness)
    assert v["det_lo"]==100 and v["mix_lo"]==F(100,16)
    for name in ("prior","mixture","mass"):
        b=deepcopy(witness)
        if name=="prior":
            b[name][0]-=1
        elif name=="mixture":
            b[name][0][0]=target
        else:
            b["mixture"][0][1]+=1
        with pytest.raises(ValueError):
            q.check(TESTS,target,lo,hi,1,b)


def test_threshold_requires_every_query():
    g=c.star(2,TESTS,[15]*16,[16]*16)
    assert g["center"]==1 and g["mix_lo"]==3 and g["mix_hi"]==F(16,5)
    q.table(2,[-1,-2,-2,-2,2])
    assert not q.realizable(TESTS,2,3) and q.realizable(TESTS,2,4)
    assert c.star(q.ALL-2,TESTS,[15]*16,[16]*16)==g
    with pytest.raises(ValueError):
        q.table(2,[0,-2,-2,-2,2])


def test_search_and_exact_bounds():
    a,b=[j+2 for j in range(16)],[j+2 for j in range(16)]
    value=c.star(1<<7,TESTS,a,b)["mix_lo"]
    for static in (True,False):
        v=q.search(TESTS,1<<7,a,b,3,static)
        x=q.check(TESTS,1<<7,a,b,3,v,static)
        assert x["mix_lo"]<=value<=x["mix_hi"]
        assert x["mix_hi"]-x["mix_lo"]<F(1,10**6)


def test_adaptive_only():
    # Inspect date then reveal x on the first branch and y on the second.
    y=(TESTS[0]&TESTS[1])|((q.ALL^TESTS[0])&TESTS[2])
    assert q.realizable(TESTS,y,2)
    assert not q.static_map(TESTS,y,2)
    assert q.best(TESTS,y,[1]*16,2)[0]==0
    assert q.static_best(TESTS,y,[1]*16,2)[0]==4
