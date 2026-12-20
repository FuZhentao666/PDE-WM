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


def test_calibrated_geometry():
    x=torch.eye(4).repeat(3,1).reshape(2,6,4)
    y=2*x.flip(-1)+1
    ok=torch.ones(2,6,dtype=torch.bool)
    buf,r=g.reconstruct(x,y,ok,.01)
    assert r<1.e-10
    torch.testing.assert_close(x@buf["w"]+buf["offset"],y,atol=.001,rtol=1.e-5)
    ok[0,3:]=False
    x[0,3:]=torch.nan
    new,_=g.reconstruct(x,y,ok,.01)
    assert torch.isfinite(new["w"]).all()


def test_original_cpu_weights_are_equal(monkeypatch,tmp_path):
    packet,header=g.generate(*case("jets"),"base",3)
    data,h=packet["data"],packet["header"]
    noise=header["noise"]
    net,trace,first=g.fit_control(data,h,noise,601,3)
    # Redirect all training output to the test directory. No old data or model is opened.
    dst=tmp_path/"cpu_model.pt"
    monkeypatch.setattr(g.observer,"observer_path",lambda *args:dst)
    monkeypatch.setattr(g.observer,"labels",lambda *args:(
        {k:v.clone() for k,v in data.items() if k in ("clean","z","work","action","valid")},
        h["weight"],h["hessian"],"training","anchor",noise))
    original=g.observer.train(None,env="jets",ds=511013,seed=601,objective="contrast",
                              coverage="extended",device="cpu",updates=3)
    assert first==0 and trace[-1]["update"]==3
    assert original["state_id"]==g.common.ident(g.common.hashes(net.state_dict()))


def test_invalid_dependency():
    with pytest.raises(AssertionError):
        g.fetch(dict(group="examine"),"models")
    with pytest.raises(AssertionError):
        g.roster("signals","unexpected")


def toy_tags(variant):
    data,meta=g.generate(*case("jets"),"base" if variant=="layout" else variant,3)
    d,h=data["data"],data["header"]
    net=g.initialized(d,h,602)
    linear,_=g.fir.fit(d,meta["noise"])
    rec={}
    if variant=="layout":
        rec,_=g.reconstruct(d["translated"],d["clean"],d["valid"],meta["noise"])
    return dict(contrast=net.state_dict(),fir=linear.state_dict(),header=h,map=rec)


@pytest.mark.parametrize("variant",["layout","mixed","base"])
def test_geometry_causal_and_order(variant):
    c=dict(env="jets",initial=330196010,noise=350196033,n=2,start=4,horizon=3,bank_n=64,
           bank_horizon=500,variant=variant,arms=list(g.arms(variant)))
    b=toy_tags("base")
    t=b if variant=="base" else toy_tags(variant)
    u=g.physical_inputs(c,t["header"])
    a=g.simulate(c,b,t,u)
    r=len(c["arms"])
    q=g.audit(c,a)
    assert not q["invalid"] and q["periods"]==(3*r+1)*6
    from scripts.reduce_wave10_risk_transfer import point
    y=point(a)
    assert y["mse"].shape==(2*r,2) and y["direction0"].shape==(2*r,2,8)
    assert (y["accepted"][:r]==3).all()
    op,w,force,maps,sites,eps,info=u
    # An unbatched replay of one raw and one checked path with separate command calls.
    for j in (0,r):
        field=w
        reader=g.controller(b,"frozen")
        prior=torch.zeros(2,8)
        for k in range(3):
            y=op.physical(field).float()[:,sites[:,0],sites[:,1]]+eps[k]
            _,d=reader.update(k,y,torch.ones_like(y),prior)
            proposal=-.25*d.clamp(-1.2,1.2).double()
            full=g.advance(op,field,force[k]+g.S.linear_combination(proposal,maps,64),10)
            if j==r:
                free=g.advance(op,field,force[k],10)
                paid=op.energy(full)[0]+.01*proposal.square().mean(1)
                ref=op.energy(free)[0]
                accept=(ref-paid)>1.e-9*torch.maximum(ref,paid).clamp_min(1.)
                field=torch.where(accept[:,None,None],full,free)
                proposal=torch.where(accept[:,None],proposal,0.)
            else:
                field=full
            prior=proposal.float()
            torch.testing.assert_close(a["executed"][k,j],proposal,rtol=1.e-4,atol=2.e-6)
            torch.testing.assert_close(a["cost"][k,j],op.energy(field)[0]+.01*proposal.square().mean(1),
                                       rtol=1.e-5,atol=1.e-6)
    ff=force.clone()
    ff[1:]*=-1.
    alt=g.simulate(c,b,t,(op,w,ff,maps,sites,eps,info))
    assert torch.equal(a["action"][:2],alt["action"][:2])
    assert torch.equal(a["executed"][0],alt["executed"][0])
    a["cost"][0,r,0]+=1
    with pytest.raises(AssertionError):
        g.audit(c,a)
