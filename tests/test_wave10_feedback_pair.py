"""Paired CPU replay is a diagnostic on an immutable crossed design."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import replay_wave10_feedback_pair as f
from pde_wm.wave10.common import tensor_id


def test_crossed_configurations():
    tasks,_=f.read_parent(Path(__file__).resolve().parents[1]/"results")
    assert len(tasks)==135 and len({c["ds"] for c in tasks})==5
    assert [(c["env"],c["seed"]) for c in tasks[:6]]==[(e,t) for t in [42,211] for e in sorted(f.base.TASKS)]
    for c in tasks:
        dst=f.arguments(c)
        assert dst.pop("device")=="cpu" and c["device"]=="cuda"
        assert all(v==c[k] for k,v in dst.items())
        assert dst["work_audit"] and len(dst["arms"])==3


def example():
    n,h=f.N,f.H
    a=torch.zeros((2*n,h,8))
    a[n:,0]=1
    x=torch.ones((2*n,h))
    cost=x.cumsum(1)
    flags=torch.zeros_like(cost,dtype=torch.bool)
    flags[n+1,0]=True
    flags[n+1,231:]=True
    cost[n+1,231:]=float("nan")
    flags[n+2,499]=True
    t=dict(cumulative=cost,field=x,physical_flag=flags)
    spec=dict(active={"contrast":dict(index=1)},actions=[tensor_id(a[:n]),tensor_id(a[n:])],task="t",input_id="x")
    c=dict(preregistration=dict(phase="internal_gpu_main"),n=n,horizon=h,refine=1,device="cuda",kind="panel")
    r=f.endpoints(spec,t,a)
    stamp=dict(mode="fixed",parameters=f.digest(f.arguments(c)),task="t",commit="abc",roster=f.ROSTER_SHA,
               inputs="x",threads=1,device="cpu",result=f.digest(r),specification=f.digest(spec),
               seconds=5.,mask="0"*64)
    return dict(receipt=stamp,data=r),c,spec


def test_first_times_and_missing_suffix():
    rec,c,spec=example()
    f.validate(rec,c,spec,"abc","fixed")
    row=rec["data"]["contrast"]
    assert row["first_invalid"][:3]==[-1,232,-1] and row["first_physical"][:3]==[-1,1,500]
    assert [v[1] for v in row["cost"]]==[20.,50.,100.,200.,None]
    assert row["cost"][-1][2]==500.
    assert f.first(np.zeros((256,500),bool))==[-1]*256
    for key,value in (("first_invalid",501),("first_physical",-1),("first_invalid",200)):
        bad=deepcopy(rec)
        bad["data"]["contrast"][key][1]=value
        bad["receipt"]["result"]=f.digest(bad["data"])
        with pytest.raises(ValueError):
            f.validate(bad,c,spec,"abc","fixed")


def test_which_actions_may_change():
    rec,c,spec=example()
    rec["data"]["contrast"]["action"]="b"*64
    r=rec["receipt"]
    r.update(result=f.digest(rec["data"]))
    with pytest.raises(ValueError,match="command"):
        f.validate(rec,c,spec,"abc","fixed")
    r.update(mode="online",mask=None)
    f.validate(rec,c,spec,"abc","online")
    rec["data"]["zero"]["action"]="e"*64
    r.update(result=f.digest(rec["data"]))
    with pytest.raises(ValueError,match="command"):
        f.validate(rec,c,spec,"abc","online")
