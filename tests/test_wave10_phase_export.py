"""Standalone trace checks using a miniature synthetic development panel."""
from pathlib import Path

import torch
import pytest

from scripts import export_wave10_phase as e
from pde_wm.wave10.telemetry import summarize
from pde_wm.wave10.common import ident,tensor_id


def fixture(tmp_path):
    n,h=2,500
    name=["zero","g4","reverse"]
    inp={"initial":"s0","forcing":"f","noise":"eta"}
    a=torch.randn(n,h,8)*.01
    action=torch.cat([torch.zeros_like(a),a,-a],0)
    field=torch.ones(len(action),h)
    charge=.01*action.square().mean(2)
    cost=field+charge
    cumulative=[]
    total=torch.zeros(len(cost))
    for x in cost.unbind(1):
        total=total+x
        cumulative.append(total)
    zero_field=field[:n]
    cfg=dict(n=n,jet=4,horizon=h,kind="parity")
    common=dict(horizon=h,n=n,input_id=ident(inp),zero=tensor_id(zero_field),period=.1,dt=.01,substeps=10)
    t=dict(action=action,field=field,effort=charge,cost=cost,cumulative=torch.stack(cumulative,1),
           physical_flag=torch.zeros_like(field,dtype=torch.bool),module=torch.zeros_like(field,dtype=torch.long),
           readout_flag=torch.zeros_like(field,dtype=torch.bool))
    bank=dict(common,pair_id=ident(common),eval_seed=911,offset=0)
    bank["zero"]=zero_field
    m=dict(common=common,inputs=inp,evaluation_seed=911,replay=dict(negated_source=tensor_id(-a),
           exact_effort=tensor_id(charge[n:n*2])),rows={})
    for i,tag in enumerate(name):
        trace={k:v[n*i:n*(i+1)] for k,v in t.items()}
        rec=summarize(trace,bank)
        rec.update(action_sha256=tensor_id(trace["action"]),first_readout=[-1]*n)
        m["rows"][tag]=rec
    p=tmp_path/"trace.pt"
    torch.save(dict(trace=t,labels=name,inputs=inp),p)
    return cfg,m,p


def test_rebuild_reverse_trace(tmp_path):
    cfg,m,p=fixture(tmp_path)
    assert e.check_trace(cfg,m,p)["verified_reverse_steps"]==1000
    m["rows"]["g4"]["by_horizon"]["20"]["raw_cost"][1]=5
    with pytest.raises(ValueError,match="telemetry"):
        e.check_trace(cfg,m,p)


def test_reverse_and_label_substitution_detected(tmp_path):
    cfg,m,p=fixture(tmp_path)
    data=torch.load(p,weights_only=True)
    action=data["trace"]["action"]
    action[-1,7,0]*=-1.
    m["rows"]["reverse"]["action_sha256"]=tensor_id(action[-2:])
    torch.save(data,p)
    with pytest.raises(ValueError,match="sign replay"):
        e.check_trace(cfg,m,p)
    data["labels"][1]="g0"
    torch.save(data,p)
    with pytest.raises(ValueError,match="arm labels"):
        e.check_trace(cfg,m,p)


def test_registry_is_complete_and_separates_all_cohorts():
    assert len(e.registry(False))==44
    rows=e.registry(True)
    assert len(rows)==236
    for c in rows:
        if c["ds"] in (42,202709):
            assert "independent" not in e.shard(c)
        else:
            assert "independent" in e.shard(c)
        assert e.shard(c).startswith("records/")
