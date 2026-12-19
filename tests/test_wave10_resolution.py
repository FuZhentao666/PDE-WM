"""Allocation, exact parent actions, score closure and full-resolution consistency."""
import pytest
import torch

from pde_wm import wave10_resolution as r
from scripts import run_wave10_resolution as runner


def test_nested_assignments_and_matching_clocks():
    jobs=list(runner.tasks())
    assert len(jobs)==len({v["experiment_id"] for v in jobs})==192
    for i in range(64):
        a,b,c=(jobs[i+j] for j in (0,64,128))
        assert a["parent"]==b["parent"]==c["parent"]
        assert a["indices"]==list(range(0,256,4))
        assert (a["clock"]["cutoff"],b["clock"]["cutoff"],c["clock"]["cutoff"])==(21,42,42)
        assert a["clock"]["dt"]==b["clock"]["dt"]==2.*c["clock"]["dt"]
        assert c["clock"]["dt"]*c["clock"]["substeps"]==a["clock"]["period"]


def test_signed_donor_taken_before_subsampling():
    a=torch.linspace(-1.,1.,256).view(-1,1,1).expand(-1,500,8)
    b=a.roll(1,0)
    cmd=torch.cat([torch.zeros_like(a),a,-a,b,-b])
    out=r.subset(cmd,cmd)
    assert out[3,0,0,0]==a[-1,0,0] and out[3,1,0,0]==a[3,0,0]
    assert out[3,1,0,0]!=out[1,0,0,0]
    cmd[-1,42,7]=0.
    with pytest.raises(ValueError,match="donor"):
        r.subset(cmd,cmd)


def test_replay_double_charge_alarm_and_independent_high_modes():
    torch.manual_seed(411)
    k=r.model
    u=k.project(torch.randn(1,64,64,dtype=torch.float64)*.025)
    basis=torch.cat([k.project(torch.randn(8,64,64,dtype=torch.float64)*.01),k.forcing_basis()])
    drive=k.selectors(torch.tensor([[[.2,.3,1.]]]))
    a=torch.tensor([0.,.5,-.5,.3,-.3]).reshape(-1,1,1,1).expand(-1,1,1,8)
    bank=(u,basis,drive,a)
    lo=r.solve(bank,"jets","low","cpu")
    wide=r.solve(bank,"jets","wide","cpu")
    assert lo["tail"].sum()==0 and wide["tail"].min()>0
    for name,trace in (("low",lo),("wide",wide)):
        x=r.audit(bank,trace,name,(1,))["own_minus"]["by_horizon"]["1"]
        assert x["effort"][0]==.0025
        assert x["cost"][0]==x["state"][0]+.0025
    wide["field"][2,0,0]=float("nan")
    bad=r.audit(bank,wide,"wide",(1,))["own_minus"]
    assert bad["first_physical"]==bad["first_nonfinite"]==[1]
    assert bad["by_horizon"]["1"]["cost"]==[None]
    lo["tail"][0,0,0]=1.e-8
    with pytest.raises(ValueError,match="high modes"):
        r.audit(bank,lo,"low",(1,))
