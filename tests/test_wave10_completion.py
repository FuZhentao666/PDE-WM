"""Synthetic checks of the all-assigned upper envelopes."""
from itertools import combinations
from fractions import Fraction as F

import numpy as np
import pytest

from paper.wave10.review import bounds as b


def test_coincident_reference_failure_retains_start():
    cost=np.array([[[.2,8.,np.nan],[1.,2.,3.]]])
    zero=np.array([[[1.,1.,np.nan]]])
    out=b.summary(cost,zero)
    assert out["missing"]==2 and out["adverse_at_least"]==2
    assert out["ordinary_mean_available"]==0
    hi=100*(1-sum(F.from_float(v) for v in (.2,8.,1.,2.))/6)
    assert F(out["mean_sup_lo"])<=hi<=F(out["mean_sup_hi"])
    assert out["starts_to_positive"]==1 and out["cells"]==6 and out["starts"]==3


@pytest.mark.parametrize("n",[1,4,10,13,32])
def test_tail_and_optimistic_completion(n):
    z=np.ones((2,1,n))
    x=np.arange(4*n,dtype=float).reshape(2,2,n)
    x[-1,-1,-1]=np.nan
    row=b.summary(x,z)
    g=100*(1-np.nan_to_num(x))
    tail=np.mean(np.repeat(np.sort(g,axis=2),10,axis=2)[:,:,:n])
    assert float(row["cvar10_sup_hi"])==pytest.approx(tail)
    assert int(row["cells"])==4*n


def test_matches_all_joint_start_repairs():
    z=np.array([[[1.,2.,1.,4.]],[[4.,1.,2.,1.]]])
    c=np.array([[[1.,12.,0.,4.],[3.,1.,2.,1.]],[[8.,2.,4.,8.],[3.,8.,2.,0.]]])
    out=b.summary(c,z)
    gains=(100*(1-c/z)).mean(axis=1).ravel()
    def achievable(k):
        return any(sum(100 if i in sub else v for i,v in enumerate(gains))>0
                   for sub in combinations(range(8),k))
    assert out["starts_to_positive"]==min(k for k in range(9) if achievable(k))
    assert b.summary(z,z)["starts_to_positive"]==1


def test_no_capping_large_losses_and_ambiguous_roundoff():
    z=np.ones((1,1,2))
    c=np.full_like(z,1.e180)
    row=b.summary(c,z)
    assert row["starts_to_positive"]==2
    assert float(row["mean_sup_hi"])<-1.e181
    with pytest.raises(ValueError,match="SCALE"):
        b.summary(np.array([[[np.nextafter(1.,0.)]]]),np.ones((1,1,1)))


@pytest.mark.parametrize("bad",[-1.,np.inf])
def test_nonnegative_cost_requirement(bad):
    z=np.ones((2,1,11))
    with pytest.raises(ValueError,match="Invalid cost"):
        b.summary(np.full_like(z,bad),z)
