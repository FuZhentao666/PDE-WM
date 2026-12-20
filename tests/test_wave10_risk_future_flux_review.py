from pathlib import Path
import numpy as np
import pytest
from paper.wave10.review import risk_future_flux_review as audit


def test_digest_roundtrip():
    from pde_wm.wave10 import common
    import torch
    for n in (np.float32(1.5),np.float64(1.),np.int64(15),np.array([1.,1.1]),np.ones((2,3,4),complex),np.array([True])):
        assert audit.tensor_id(n)==common.tensor_id(torch.from_numpy(np.asarray(n)))


def test_failed_pair_retained():
    truth=np.ones((2,51,5))
    value=truth.copy()
    value[:,50,4]=-3
    value[0,50,3]=-4
    ok=np.ones_like(truth,bool)
    ok[0,50,3]=False
    result=audit.summarize({("turb",0,1):{"low":0,"fine":1}},
               dict(delta=value,valid=ok,trace=np.zeros((2,51,5,4)),fee=np.ones(2),reference=truth,
                    origin_energy=np.ones((2,1))),(50,100))
    r=next(x for x in result if x["scheme"]=="low" and x["h"]==100)
    assert r["both"] and r["invalid"]==1 and r["source_flip"]==1 and r["fine_flip"]==0
    assert np.isnan(r["d3"]) and r["d4"]==-3 and np.isnan(r["source_difference"])


@pytest.mark.parametrize("pilot",[True,False])
def test_archives(pilot):
    root=Path("results/wave10_risk")
    if not (root/("flux_demo" if pilot else "flux")/"manifest.json").exists():
        pytest.skip("optional archive")
    groups,x,h,_=audit.verify(root,pilot)
    rows=audit.summarize(groups,x,h)
    assert len(rows)==(56 if pilot else 360)
    assert all(row["starts"]==5 for row in rows)
