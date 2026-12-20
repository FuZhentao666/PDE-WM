"""Synthetic end-to-end replay, independent clocks, failure handling and information boundaries."""
import numpy as np
import pytest
import torch
from pde_wm import wave10_risk_control as ctrl


class FakeReader:
    def update(self,t,y,mask,prev):
        assert mask.min()==1
        self.memory=(prev,)
        z=torch.cat([y[:,:1],prev[:,:1]],-1)
        return z,(y[:,:1]+prev[:,:1]).repeat(1,8)


class Toy:
    def __init__(self,c,device):
        self.env = c["env"]
        self.h,self.n,self.g = c["horizon"],c["n"],64
        self.info,self.op = {},self
        self.readers = {c["proposal"]:FakeReader()}
        self.sites = torch.tensor([[0,0],[0,1]])
        self.basis = torch.full((4096,2),.4)
        self.readout = torch.ones(4096,8)*.01
        self.anchor = dict(a_lin=torch.eye(2)*.9,b_lin=torch.ones(2,8)*.2,f_lin=torch.zeros(2))
        self.init = torch.ones(self.n,64,64,dtype=torch.float64)
        self.initial = self.energy(self.init)[0]
        self.noise = torch.zeros(self.h,self.n,2)
        self.force = self.init.new_ones(self.h,self.n,64,64)*.1
        self.force[-1] += c.get("surprise",0)
        self.scales = self.init.new_tensor(ctrl.panel.SCALES)
    def force_action(self,action):
        return action.reshape(-1,8).mean(-1)[:,None,None]
    def advance(self,w,f):
        return w*.9+f
    def physical(self,w):
        return w
    def energy(self,w):
        return .5*w.square().mean((-2,-1)),None


def heads(*a):
    predict = lambda x,u: u.mean(-1)+.1*u.square().mean(-1)
    m = {k:predict for k in ("short","tail","ridge","temporal")}
    m["value"]=lambda x:x[...,0]
    return m,dict(ridge_size=.1,temporal_size=.1,tail_size=.1,ridge_constant=.11),{}


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(ctrl.panel,"Panel",Toy)
    monkeypatch.setattr(ctrl.heads,"restore",heads)


def test_feedback_and_privilege(toy):
    c=dict(ctrl.config("gatetrial")[0],horizon=4,n=2)
    r,m=ctrl.execute(c,"cpu")
    for k in ctrl.SCALES:
        assert m["results"][k]["nonzero"]==8
    assert m["period_steps"]==4*2*(1+len(c["arms"])+10)
    assert r["action"].shape==(4,len(c["arms"]),2,8)
    assert not torch.equal(r["y"][1,0],r["y"][1,3])
    u,mm=ctrl.execute(dict(c,surprise=3),"cpu")
    assert not torch.equal(u["zero"],r["zero"])
    for j,name in enumerate(c["arms"]):
        if name not in ("true_short","true_gate"):
            assert torch.equal(u["action"][:,j],r["action"][:,j])
    r["fee"][0,0,0]+=1
    with pytest.raises(AssertionError):
        ctrl.audit(c,r)


def test_plans(toy):
    c=dict(ctrl.config("planningtrial")[0],horizon=4,n=2,steps=1)
    r,m=ctrl.execute(c,"cpu")
    assert not r["bad"].any()
    assert m["period_steps"]==4*2*(1+len(c["arms"]))
    for j,name in enumerate(c["arms"]):
        if name.startswith("menu_"):
            assert torch.equal(r["action"][0,j],r["action"][0,c["arms"].index(name.replace("_16","_8"))])
    assert torch.isfinite(r["gap"][:,c["arms"].index("joint_zero_4")]).all()


def test_undefined_candidates():
    s=torch.tensor([[0.,0.,1.],[1.,float("nan"),-1.]])
    m=torch.arange(48).reshape(2,3,8)
    a,i,ok=ctrl.raw_choice(s,m)
    assert list(ok.numpy())==[True,False] and not i.any()
    assert torch.equal(a,m[:,0])
    tt=torch.tensor([[False,True],[False,False]])
    assert ctrl.first_time(tt).tolist()==[3,1]


def test_splits():
    plan=ctrl.config("planning")
    gate=ctrl.config("gates")
    assert {c["initial"] for c in gate}=={c["initial"] for c in plan}
    assert not ({c["initial"] for c in gate}&{c["initial"] for c in ctrl.config("tune")})
    for c in gate:
        assert ("raw" in c["arms"])==(c["proposal"]=="direct")
