"""Structural checks performed without opening a designated interacting run."""
import numpy as np
import pytest
from scipy.optimize import minimize
import torch

from pde_wm import wave10_shear as s
from scripts import run_wave10_shear as run


@pytest.fixture(scope="module",autouse=True)
def threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_paired_inputs_and_schedule():
    a=list(run.tasks())
    assert len(a)==24 and len(s.labels())==246
    assert len(set(x["experiment_id"] for x in a))==24
    assert len({x["inputs"]["noise"] for x in a})==1
    assert len({x["inputs"]["forcing"] for x in a})==1
    assert len({(x["axis"],x["amplitude"]) for x in a})==7
    assert run.pins()["jobs"]==24
    for x in a:
        assert 3*x["physics"]["cutoff"]<x["physics"]["side"]
    assert len({x.tobytes() for x in s.noise()})==s.N
    assert np.all(np.abs(s.noise())==.02)


def test_orientation_and_vorticity():
    flow=s.FourierFlow(32,10,1/s.NU,.01)
    t=2*np.pi*np.arange(32)/32
    for axis in ("parallel","transverse"):
        a,b=s.geometry(32,axis,.3)
        p=flow.physical(a[None])[0].numpy()
        x=flow.physical(b[None])[0].numpy()
        np.testing.assert_allclose(p,np.broadcast_to(np.sqrt(2)*np.cos(4*t[:,None]),p.shape),atol=2.e-14)
        y=t[:,None] if axis=="parallel" else t[None,:]
        np.testing.assert_allclose(x,np.broadcast_to(.3*np.sqrt(2)*np.sin(y),x.shape),atol=2.e-14)
        assert np.mean(p*x)==pytest.approx(0.)
        assert np.mean(x*x)==pytest.approx(.09)
        assert abs(x[0,0])<1.e-15
        term=flow.nonlinear((a+b)[None]).abs().max().item()
        assert term<1.e-15 if axis=="parallel" else term>.2
        assert flow.rhs(b[None],s.NU*b).abs().max()<1.e-14


def test_planner_independent_minimizer():
    rng=np.random.default_rng(2783)
    m=rng.normal(size=36)
    f=rng.normal(size=(36,3))
    f[::2]*=.03
    m[::2]*=.04
    pars=tuple(torch.from_numpy(v) for v in s.mpc_parameters())
    trial=s.mpc(torch.from_numpy(m),torch.from_numpy(f),pars).numpy()
    for x,loads,u in zip(m,f,trial):
        def direct(cmd):
            state=x
            cost=0.
            for a,b in zip(cmd,loads):
                state=.9*state+a+b
                cost+=.5*state**2+.01*a*a
            return cost
        ref=minimize(direct,np.zeros(3),method="SLSQP",bounds=[(-.1,.1)]*3,
                     options={"ftol":1.e-13,"maxiter":300})
        assert ref.success and np.max(abs(u))<=.1
        assert direct(u)==pytest.approx(ref.fun,abs=1.e-9)


def test_oracle_does_not_influence_other_commands():
    c=s.Control(2,"cpu")
    torch.manual_seed(112)
    x=torch.randn((3,len(s.labels(2))),dtype=torch.float64)
    f=torch.randn(3,3,dtype=x.dtype)*.2
    z=torch.zeros_like(x)
    c.memory=[x*.02,x*.1,x*-.1]
    u,y,p=c.command(4,x,f,z)
    u1,y1,p1=c.command(4,x,-3*f,z)
    assert torch.equal(u[:,~c.priv],u1[:,~c.priv])
    assert torch.equal(y[:,~c.priv],y1[:,~c.priv])
    assert torch.equal(p[:,~c.priv],p1[:,~c.priv])
    assert not torch.equal(y[:,c.priv],y1[:,c.priv])


@pytest.fixture(scope="module")
def ledger():
    bank=s.inputs("parallel",.375,16,n=3,h=23)
    settings=dict(side=16,cutoff=4,substeps=6,advection=True)
    a=s.simulate(bank,settings,"cpu",False)
    return bank,a


def verify(ledger):
    bank,a=ledger
    return s.audit(a,.375,bank["noise"].numpy(),ends=(4,20,23))


def test_known_shear(ledger):
    bank,a=ledger
    r=verify(ledger)
    assert r["periods"]==3*len(s.labels(3))*23 and r["kkt"]<1.e-12 and r["closure"]<1.e-12
    assert a[...,7].max()<5.e-9
    assert np.max(r["first_monitor"])==-1
    np.testing.assert_allclose(a[...,2],.5*(a[...,0]**2+.375**2),atol=3.e-14)
    b=s.simulate(s.inputs("transverse",.375,16,n=3,h=23),
                 dict(side=16,cutoff=4,substeps=6,advection=False),"cpu",False)
    np.testing.assert_allclose(a.numpy(),b.numpy(),atol=1.e-10)
    t=0.
    for time,w in enumerate(a):
        t=.9*t+s.F[time%3]
        assert abs(float(w[0,0,0])-t)<3.e-9


def test_reset_independent_causal_reference(ledger):
    from pde_wm.wave10_forced import lag_action,F,Q,LOAD
    bank,trace=ledger
    for j in range(3):
        idx=s.labels(3).index(("noisy","robust",j))
        x=F(0)
        obs,cmd=[],[]
        for i in range(len(trace)):
            obs.append(x+F(str(float(bank["noise"][j,i]))))
            u=lag_action("robust",obs,cmd)
            assert abs(float(u)-float(trace[i,0,idx,s.RAW.index("action")]))<1.e-8
            x=Q*x+LOAD[i%3]+u
            cmd.append(u)


@pytest.mark.parametrize("time,index,field",[(0,3,"action"),(4,1,"observed"),(5,20,"yhat"),
      (4,4,"action"),(12,5,"action"),(11,7,"mpc2"),(16,7,"mpc3"),(3,0,"action"),
      (2,1,"energy"),(8,11,"gap_error"),(3,17,"high")])
def test_ledger_rejects_corruption(ledger,time,index,field):
    bank,a=ledger
    trial=a.clone()
    j=s.RAW.index(field)
    if field=="gap_error":
        trial[time,0,index,j]=-1
    elif field=="high":
        trial[time,0,index,j]=5
    else:
        trial[time,0,index,j]+=.01
    with pytest.raises(ValueError):
        verify((bank,trial))


def test_noise_misaligned_and_missing_branch(ledger):
    bank,a=ledger
    with pytest.raises(ValueError):
        s.audit(a,.375,bank["noise"].numpy()[:,::-1],ends=(20,23))
    with pytest.raises(ValueError):
        verify((bank,a[:,:,:-1]))
