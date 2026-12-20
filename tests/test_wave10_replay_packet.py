"""The independent reader must reject mismatched costs and labels."""
from __future__ import annotations

import numpy as np
import pytest

from paper.wave10.review import replay as audit
from pde_wm.wave10.statistics import _replicates
from scripts import summarize_wave10_feedback_pair as public


@pytest.mark.parametrize("d,t",[(5,8),(5,1),(1,1)])
def test_bootstrap_draws_agree(d,t):
    rng=np.random.default_rng(32)
    x=rng.normal(size=(d,t,256,7))
    x[...,3]=2
    x[-1,0,3,5]=np.nan
    got=audit.bootstrap(x,829)
    target=np.quantile(_replicates(x,[],829,20261217),[.025,.975],axis=0)
    np.testing.assert_allclose(got,target,atol=1.e-12,equal_nan=True)


def sample():
    values={}
    primary={}
    rng=np.random.default_rng(17)
    for e in audit.TASKS:
        for k in audit.CONTROLLERS:
            shape=(5,audit.size(k),256)
            x=np.zeros((3,*shape,6))
            x[...,:5]=np.cumsum(rng.uniform(.5,2.,size=x[...,:5].shape),axis=-1)
            x[...,5]=-1
            if k=="zero":
                x[2]=x[1]
            if k=="contrast":
                x[1,0,0,22,4:]=[np.nan,500]
                x[2,0,0,23,-1]=31
            if e=="turb" and k=="direct":
                x[0,0,0,12,4:]=[np.nan,422]
            p=np.full((*shape,4),-1.)
            p[...,:2]=x[0,...,4:]
            values[e+"_"+k]=x
            primary["cross_"+e+"_"+k]=p
    return values,primary


def test_counts_invalid_costs_and_join():
    x,p=sample()
    result=audit.analyze(x,p,draws=35)
    rows=result["discordance"]
    u=next(row for row in rows if (row["scope"],row["environment"],row["arm"],row["horizon"],
           row["event"],row["reference"])==("pilot","turb","any_control",500,"physical","fixed"))
    assert (u["reference_only"],u["online_only"],u["both"],u["neither"])==(1,1,0,254)
    for r in result["differences"]:
        if r["arm"]=="contrast" and r["horizon"]==500 and r["reference"]=="fixed":
            assert (r["delta"] is None)==(r["metric"] in ("gain_pct","cost"))
    swapped=x["jets_state"][:,:,::-1]
    with pytest.raises(ValueError,match="primary"):
        audit.validate(swapped,p["cross_jets_state"],"state")
    a=x["ks_zero"]
    a[2,0,0,0,-1]=1
    with pytest.raises(ValueError,match="untreated"):
        audit.validate(a,p["cross_ks_zero"],"zero")
    a=x["turb_direct"]
    a[0,0,0,12,-1]=211
    with pytest.raises(ValueError,match="primary"):
        audit.validate(a,p["cross_turb_direct"],"direct")


def test_inconsistent_prefix_alarm_or_reference():
    x,p=sample()
    a=x["jets_fir"]
    a[2,0,0,1,3]=np.nan
    with pytest.raises(ValueError,match="declined"):
        audit.validate(a,p["cross_jets_fir"],"fir")
    a[2,0,0,1,4]=np.nan
    with pytest.raises(ValueError,match="plant flag"):
        audit.validate(a,p["cross_jets_fir"],"fir")


def test_report_equivalence_on_saved_order():
    x,p=sample()
    run=audit.analyze(x,p,draws=29)
    cells={}
    for e in audit.TASKS:
        for arm in audit.CONTROLLERS:
            z=x[e+"_"+arm]
            for i,ds in enumerate(audit.DATA):
                for j,t in enumerate(public.labels(arm)):
                    for b,m in enumerate(audit.RUNS):
                        cells[e,ds,t,arm,m]=dict(cost=z[b,i,j,:,:5].T,
                                                 first_physical=z[b,i,j,:,5].astype(int),
                                                 action="same")
    tables=public.tables(cells,repeats=29)
    for key,rows in run.items():
        expected=[{k:str(v) if v is not None else "" for k,v in r.items()} for r in tables[key]]
        audit.compare(key,rows,expected[::-1])
        expected[4]=expected[3]
        with pytest.raises(ValueError,match="duplicate rows"):
            audit.compare(key,rows,expected)

def test_transition_matrix_keeps_ties_missing_references_and_both_alarms():
    x,p=sample()
    block=x["jets_fir"]
    one=x["jets_zero"]
    one[1:,...,:5]=1.
    one[1:,0,0,2,:5]=0.  # Undefined gain even for a finite charge
    block[1:,...,:5]=1.
    block[1:,...,5]=-1
    block[1,0,0,0,4:]=[np.nan,493]
    block[2,0,0,0,4:]=[1.,348]
    block[2,0,0,1,4:]=[2.,360]
    block[1,0,0,3,4:]=[3.,28]
    block[2,0,0,4,4]=2.
    c,f=audit.validate(block,p["cross_jets_fir"],"fir")
    table=list(audit.transition_rows("jets","fir",c,f,one[...,:5]))
    a,b,d,g=table[:4]
    assert [q["paths"] for q in (a,b,d,g)]==[253,1,1,1]
    assert a["ok_to_ok"]==251 and a["ok_to_loss"]==a["undefined_to_undefined"]==1
    assert g["undefined_to_ok"]==d["loss_to_ok"]==b["ok_to_loss"]==1
    assert all(q["training_label"]==42 for q in table)
