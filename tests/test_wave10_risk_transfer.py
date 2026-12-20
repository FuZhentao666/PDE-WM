"""No teacher stream or confirmation input is needed for these tests."""
import torch
import pytest
from pde_wm import wave10_risk_transfer as g
from scripts.run_wave10_risk_transfer import prepare


def case(env):
    n=g.V.PHYSICS[env][-2]
    meta=dict(env="ns2d_"+env+"_switch",num_sensors=n,noise_std=.02,
              spatial_dim=2,spatial_shape=(64,64))
    pde=g.common.environment(meta)
    device=torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(317)
        u=pde.sample_initial_state(2,device)
        drive=pde.sample_forcing_schedule(2,3,device=device,mode="multi_jump")[0]
        basis=torch.randn(4096,4)
    return pde,meta,basis,u,drive,torch.full((2,1),.5),torch.zeros(2,3,8)


@pytest.mark.parametrize("env",["turb","jets"])
def test_labels_and_translation(env):
    old=case(env)
    base,m=g.generate(*old,"base",3)
    x,h=base["data"],base["header"]
    assert m["invalid"]==m["alarm"]==0 and m["valid"]==8
    assert x["clean"].shape==x["translated"].shape and not x["clean"].equal(x["translated"])
    assert x["action"].shape==(2,3,8)
    torch.testing.assert_close(x["work"][:,0],old[3].flatten(1)@h["readout"],rtol=1.e-5,atol=1.e-6)
    assert torch.equal(h["translated_sites"],(h["sites"]+torch.tensor([5,7]))%64)
    for v in ("single","mixed"):
        raw,rep=g.generate(*case(env),v,3)
        cur=raw["data"]
        torch.testing.assert_close(cur["clean"][:,0],x["clean"][:,0],rtol=0.,atol=0.)
        assert not torch.equal(cur["work"][:,0],x["work"][:,0])
        assert not torch.equal(cur["action"][:,0],x["action"][:,0])
        assert not torch.equal(cur["clean"][:,1:],x["clean"][:,1:])
        assert rep["gram_roundoff"]<1.e-5
        assert torch.equal(raw["header"]["sites"],h["sites"])


def test_plan_protection(tmp_path):
    jobs=g.roster("signals")
    assert len(jobs)==144 and len(g.roster("signaltrial"))==6
    assert all(c["fit"]<3 and c["backend"]=="cpu" for c in jobs)
    with pytest.raises(AssertionError):
        prepare(tmp_path/"v10"/"signals","signals",jobs,"revision",False)
    work=tmp_path/"geo13"/"signals"
    pending=prepare(work,"signals",jobs[:2],"revision",False)
    assert len(pending)==2
    with pytest.raises(AssertionError):
        prepare(work,"signals",jobs[:2],"other-revision",True)
    with pytest.raises(AssertionError):
        prepare(work,"signals",list(reversed(jobs[:2])),"revision",True)
