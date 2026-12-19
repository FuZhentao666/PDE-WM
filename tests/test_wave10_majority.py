"""Independent exact enumeration and strict inequalities for the majority sensitivity."""
from itertools import combinations
from fractions import Fraction

import numpy as np
import pytest

from paper.wave10.review import majority as m


def test_count_every_small_subset_including_ties_and_invalid_starts():
    for n in range(1,10):
        for r in range(n+1):
            for bad in range(n-r+1):
                for k in range(1,n+1):
                    sets=list(combinations(range(n),k))
                    wins=sum(1 for s in sets if max(s)<n-bad and sum(i<r for i in s)*2>k)
                    assert m.favorable(n,r,bad,k)==(wins,len(sets))
    with pytest.raises(ValueError):
        m.favorable(9,8,2,3)


def test_joint_margin_equalities_fail():
    z=np.full((1,5),100.)
    cost=np.array([[110.,120.,130.,90.,130.]])
    s=np.array([[.125,.25,.5,.5,.5]])
    ok=np.array([[1,1,1,1,0]],bool)
    counts={(r["local_pp"],r["loss_pp"]):r for r in m.grid(ok,ok&(s>0)&(cost>z),s,cost,z,"test")}
    assert counts[0,0]["events"]==3
    assert counts[0,10]["events"]==2
    assert counts[.25,10]["events"]==1
    assert counts[.5,10]["events"]==0
    assert counts[.5,10]["n"]==5 and counts[.5,10]["failed"]==1


def test_block_first_sampling_and_failure_penalty():
    ok=np.ones((2,12),bool)
    ok[0,-1]=False
    blocks,rows=m.probabilities(ok,ok,"test")
    assert len(blocks)==2 and len(rows)==12
    for r in rows:
        assert Fraction(int(r["favorable"]),int(r["subsets"]))==1-Fraction(r["m"],24)
    assert rows[-1]["probability"]==.5


def test_finite_alarm_excludes_all_containing_subsets():
    a={f"cut_demo_{k}":np.ones((32,256,4)) for k in m.CUTS}
    for x in a.values():
        x[...,2]=501
    a["cut_demo_0"][...,3]=0
    a["cut_demo_500"][...,1]=2
    a["cut_demo_0"][0,3,2]=435
    v,e,_,_,_=m.events(a,"demo")
    assert v.sum()==e.sum()==8191 and not v[0,3]
