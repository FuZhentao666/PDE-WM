"""Regression tests for the external one-command checks. Use off-roster native seeds only."""
import pytest
import torch

from pde_wm import wave10_cg_veto as cv
from scripts import run_wave10_cg_veto as run


def test_native_veto_roster(monkeypatch):
    monkeypatch.setenv("WAVE10_COMMIT","0"*40)
    tasks = list(cv.recipes())
    assert len(tasks)==len({x["experiment_id"] for x in tasks})==run.pins()["jobs"]==576
    assert [x["env"] for x in tasks[:3]]==list(cv.TASKS)
    assert {x["method"] for x in tasks[:3]}=={"contrast"}
    earlier = cv.earlier()
    assert len(earlier)==480
    for t in tasks:
        assert t["device"]=="cpu" and (t["n"],t["horizon"])==(256,100)
        assert t["bank"]==425309+101*t["block"]
        a = t["bank"]*10000 + 3000*cv.TASKS.index(t["env"]) + 2000
        assert t["evaluation_seed"]==a+211 and a+255<2**32
        if t["method"]!="field":
            assert t["seed"]==earlier[t["env"],t["ds"],t["method"]]["seed"]


def test_disjointness_both_precisions_and_streams():
    env = cv.TASKS[0]
    batch = dict(reset_seeds=torch.tensor([33,34]),initial=torch.tensor([[.1],[.2]],dtype=torch.double))
    fields = cv.prior.starts(batch["initial"])
    used = {env:{"f32":set(),"f64":set()}}
    seeds,streams = set(),set()
    cv.insert(env,fields,batch,99,used,seeds,streams)
    with pytest.raises(ValueError,match="reset"):
        cv.insert(env,fields,batch,100,used,seeds,streams)
    batch["reset_seeds"] += 20
    with pytest.raises(ValueError,match="stream"):
        cv.insert(env,fields,batch,99,used,seeds,streams)
    with pytest.raises(ValueError,match="f32"):
        cv.insert(env,cv.prior.starts(batch["initial"]+1e-11),batch,100,used,seeds,streams)
    assert seeds=={33,34} and streams=={99}


def test_cost_timing_prices_ties_and_terminal():
    x = torch.ones(5,dtype=torch.double)
    v = x - torch.tensor([0.,1.e-10,.002,.005,.125],dtype=torch.double)
    u2 = torch.tensor([0.,0.,1.,1.,.25],dtype=torch.double)
    a,b = cv.choices(x,v,u2,False)
    assert a.tolist()==[False,False,True,True,True]
    assert b.tolist()==[False,False,False,True,True]
    p,n = cv.choices(x,v,u2,True)
    assert torch.equal(a,p) and not n.any()


def test_prior_ledger():
    root = cv.ROOT/"results/wave10_archive/cg_blocks"
    if not root.is_dir():
        pytest.skip("Historical public records not present")
    history,banks,ids = cv.records(root)
    used,listed,streams = cv.history(history,banks)
    assert len(ids)==480 and len(banks)==96
    assert len(streams)==36*3*3*2
    assert len(listed)==sum(len(row["f32"]) for row in used.values())==3*(256+3*448+32*448)


@pytest.mark.parametrize("env",cv.TASKS)
def test_native_replay_and_charge(env):
    pytest.importorskip("controlgym")
    a,_ = cv.generate(env,425112,n=2,h=4)
    pack = {"anchor":{"pod_basis":torch.eye(256)[:,:8]*256}}
    w = torch.eye(8)
    for rule in (*cv.RULES,"zero"):
        log = cv.rollout(env,a,pack,w,None,rule)
        assert log["available"].all() and not log["latent"].any()
        assert torch.equal(log["pre"][:,1:],log["field"][:,:-1])
        norm2 = log["action"].double().square().sum(-1)
        torch.testing.assert_close(log["native"],256*log["pre"]+norm2,rtol=1.e-11,atol=1.e-9)
        if rule in ("project","native"):
            effort = log["proposal"].double().square().sum(-1)
            accept = cv.choices(log["free"],log["proposed"],effort,False)[rule=="native"]
            assert torch.equal(log["chose"],accept)
            assert torch.equal(log["action"],log["proposal"]*accept[...,None])
            assert torch.equal(log["field"],torch.where(accept,log["proposed"],log["free"]))
        else:
            assert torch.isnan(log["free"]).all()


def test_policy_events_and_inactive_paths():
    pytest.importorskip("controlgym")
    class Probe:
        def step(self,k,y,mask,prev):
            out = y[:,:8]*0.
            post = out.clone()
            post[0] = 101.
            if k==1:
                out[1,2] = float("nan")
            return out,post,out,dict(prior=prev,posterior=post,covariance_finite=mask[:,0]>0),None

        def mask_failed(self,alive):
            pass

    env = "cg_ac"
    a,_ = cv.generate(env,425112,n=2,h=3)
    log = cv.rollout(env,a,None,None,Probe(),"project")
    assert log["latent"].tolist()==[[True]*3,[False]*3]
    assert log["available"].tolist()==[[True]*3,[True,False,False]]
    assert log["module"][1].tolist()==[0,6,0] and not log["physical"].any()
    assert torch.isnan(log["native"][1,1:]).all()
