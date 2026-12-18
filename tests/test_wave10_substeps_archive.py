import numpy as np
import pytest
import torch
from scripts import export_wave10_substeps as archive, summarize_wave10_substeps as analysis
from pde_wm.wave10.common import tensor_id
from pde_wm.wave10.records import Panel


def test_archived_factor_sign_and_invalid_history():
    x=np.ones((32,500),dtype=np.int64)
    x[:3,1:98]=8
    x[:,490:]=64
    hit=x==64
    m=dict(factor_hash=tensor_id(torch.from_numpy(x)),limit_steps=hit.sum(1).tolist(),max_factor=x.max(1).tolist(),
           nominal_substeps=40,steps=(40*x.sum(1)).tolist(),rule="strict",
           histogram={str(k):int((x==k).sum()) for k in archive.LEVELS})
    b=archive.factors(x,hit)
    steps,flags=archive.levels(b,m)
    assert np.array_equal(steps,x) and np.array_equal(flags,hit)
    with pytest.raises(ValueError):
        archive.levels(b,dict(m,rule="fixed64"))
    with pytest.raises(ValueError):
        archive.levels(b,dict(m,steps=x.sum(1).tolist()))
    x[2,2]=3
    with pytest.raises(ValueError):
        archive.factors(x,hit)


def test_solver_estimates_have_distinct_untreated_paths():
    def panel(c,z):
        a=np.array(c,float)[None,None,:]
        bad=np.zeros_like(a,dtype=bool)
        return Panel((42,),(42,),("zero:"+str(z),),a,np.array(z,float)[None,None,:],bad,None,bad,0.*a,a)
    a=panel([1.,4.],[2.,2.])
    b=panel([2.,2.],[1.,4.])
    r=analysis.changes(a,b)
    assert r["cost_change"]["estimate"]==.5 and r["gain_change"]["estimate"]==0.
    assert r["zero_cost_change"]["estimate"]==-.5
    assert r["sign_flip"]["estimate"]==1.
    with pytest.raises(ValueError):
        a.compare(b)
    b.J[0,0,0]=np.nan
    r=analysis.changes(a,b)
    assert r["sign_flip"]["estimate"] is r["gain_change"]["ci95"] is None
    assert r["invalid_change"]["estimate"]==-.5


def test_complete_crossed_integrators():
    schedules={}
    for c in archive.trials():
        assert len(archive.origin(c)[1])==64
        schedules.setdefault(c["source"],set()).add(c["rule"])
    assert len(schedules)==36 and all(s==set(analysis.SOLVERS)-{"fixed32"} for s in schedules.values())
