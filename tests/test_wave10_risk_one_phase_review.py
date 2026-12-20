from pathlib import Path
import numpy as np
import pytest

from paper.wave10.review import risk_one_phase_review as review


def test_each_grid_has_both_but_no_shared_witness():
    x=np.array([[-1,1,-1,0],[1,-1,-2,0]],float)
    ok=np.ones_like(x,bool)
    u=review.stable(x,ok)
    assert not u["robust_pair"] and u["stable_minus"]==1 and u["stable_plus"]==0
    assert u["mixed"]==2 and u["low_index"]==2 and u["high_index"]==-1
    x[:,3]=[2,4]
    v=review.stable(x,ok)
    assert v["robust_pair"] and v["smallest_high"]==2 and v["largest_low"]==-1
    ok[0,3]=False
    z=review.stable(x,ok)
    assert not z["robust_pair"] and z["unknown"]==1


def test_missing_reference():
    a=np.array([1.,0.,-1.,1.,np.nan])
    ok=np.array([1,1,1,0,0],bool)
    z=review.effects(a,ok,np.nan)
    assert z["invalid"]==2 and z["unverified"]==5 and z["flips"]==0
    assert z["both"] and z["negative"]==1 and z["positive"]==1 and np.isnan(z["span"])
    assert review.effects(a,ok,-1.)["flips"]==1


def test_actual_tables():
    root=Path("results/wave10_risk")
    if not (root/"one_phase/manifest.json").exists():
        pytest.skip("optional outcomes")
    rows,pairs=review.tables(root)
    assert len(rows)==90 and len(pairs)==18
