from pathlib import Path
import numpy as np
import pytest
from paper.wave10.review import risk_reveal_grid_review as a


def test_paired_replay_and_coverage():
    v=np.ones((51,10))
    flag=np.ones_like(v,dtype=bool)
    store={(i,k):(v,flag,"a") for i in a.f.GROUPS for k in a.f.GRIDS}
    change=v.copy()
    change[-1,3]=-1.
    store[0,"full"]=change,flag,"a"
    broken=flag.copy()
    broken[-1,4]=False
    store[32,"time"]=v,broken,"a"
    line=dict(poly=[a.rr.Z],error=0)
    result=dict(values={str(t):line for t in a.f.study.TIMES})
    row=dict(inputs="a",runs={k:result for k in a.f.LABELS})
    sample=[row]*2048
    records=list(a.records(store,sample))
    assert len(records)==3200
    report=list(a.report(records))
    assert report[4]["time_invalid"]==1 and report[4]["full_diff"]==1
    assert report[4]["time_max"] is None and report[4]["full_max"]==2.
    assert all(d["outside"]==0 for d in report)
    line["poly"][0]=a.rr.Z*2
    assert all(d["integer_miss"] for d in a.records(store,sample))
    with pytest.raises(ValueError):
        list(a.report(records[1:]))


def test_closed_inventory():
    root=Path("results/wave10_risk")
    if not (root/"reveal_flux"/"starts.npz").exists():
        pytest.skip("resolution audit in progress")
    data,work=a.inventory(root)
    assert len(data)==len(work)==192
    assert len(list(a.records(data)))==3200
