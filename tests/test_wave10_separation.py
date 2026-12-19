"""Exact trigonometric checks and independent trajectory exercises. No reserved inputs."""
from copy import deepcopy

import pytest
import torch

from pde_wm import wave10_margin as m
from pde_wm import wave10_separation as s
from pde_wm.wave10_galerkin import FourierFlow
from pde_wm.wave10_veto import inner
from scripts import replay_wave10_separation as runner


class Example:
    def update(self,step,y,mask,prev):
        self.memory=torch.zeros_like(prev)[None]
        return y,y[:,:8]


@pytest.fixture(scope="module",autouse=True)
def single():
    size=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(size)


@pytest.fixture(scope="module")
def data():
    b,_=m.source.inputs("jets",813027,848121,3,5)
    bank=m.subset(b,2)
    trace=m.simulate(bank,"jets","low",Example(),"cpu",False)
    return bank,trace,s.replay(bank,trace,"jets","low","cpu",False,False)


def test_shape_pair(data):
    b,tr,r = data
    other=s.replay(b,tr,"jets","low","cpu",True,False)
    for k in s.FIELDS:
        torch.testing.assert_close(other[k],r[k],rtol=1e-13,atol=1e-15)
    assert (r["viscous"] <= 0).all()
    torch.testing.assert_close(r["free"]-r["zero"],r["alignment"]+r["before"],atol=2.e-14,rtol=1.e-12)
    assert not torch.count_nonzero(r["before"][:,:,0])
    s.verify(tr,r)


@pytest.mark.parametrize("key",["zero","free","paid_field","pulse"])
def test_mandatory_equality(data,key):
    _,tr,r=data
    changed=deepcopy(r)
    changed[key].view(-1)[0]+=1.e-15
    with pytest.raises(s.ReplayMismatch):
        s.verify(tr,changed)


def test_match_nonfinite_positions():
    z=torch.tensor([0.,float("nan"),float("inf"),-float("inf")])
    s.identical(z,z.clone(),"equal")
    with pytest.raises(s.ReplayMismatch):
        s.identical(z,-z,"signed")


@pytest.mark.parametrize("grid,cut,rate,dt,steps",[(64,21,100.,.005,10),(128,42,100.,.0025,20),
                                                  (64,21,1000.,.0025,40),(128,42,1000.,.00125,80)])
def test_pair_expands_while_both_dissipate(grid,cut,rate,dt,steps):
    """The derivative of squared distance divided by two is 3/8 - 5/(2 Re)."""
    f=FourierFlow(grid,cut,rate,dt)
    angle=torch.arange(grid,dtype=torch.float64)*(2*torch.pi/grid)
    x,y=angle[None,:],angle[:,None]
    delta=x.cos()+(2*y).cos()
    common=-x.sin()*(2*y).sin()
    z=common-.5*delta
    u=common+.5*delta
    state=torch.fft.rfft2(torch.stack([z]+[u]*16),norm="forward")*f.keep
    e=f.energy(state)[0]
    torch.testing.assert_close(e,torch.full_like(e,.25))
    a=f.nonlinear(state)
    t,v=s.terms(f,state,a,1,False)
    torch.testing.assert_close(t,torch.full_like(t,3./8),rtol=1.e-13,atol=1.e-15)
    torch.testing.assert_close(v,torch.full_like(v,-2.5/rate),rtol=1.e-13,atol=1.e-15)
    diff=state[1]-state[0]
    # In this separate computation use only the reference gradient and velocity difference.
    u1,v1,_,_=f.physical(f.ops*diff)
    _,_,dx,dy=f.physical(f.ops*state[0])
    assert abs(float(-(f.physical(diff)*(u1*dx+v1*dy)).mean())-.375)<1.e-13
    final,transport,visc=s.integrate(f,state,torch.zeros_like(state),steps,1)
    new=f.energy(final[1]-final[0])[0]
    assert (f.energy(final)[0] < e).all() and new>.5
    assert (new-.5-transport-visc).abs().max()<2.e-10
    assert (inner(f,state,a).abs()<1.e-13).all()


def test_runner_plan():
    v=runner.version()
    assert len(v)==64
    todo=list(runner.registry.tasks())
    assert len(todo)==192 and len({r["experiment_id"] for r in todo})==192
    assert {(todo[i]["scheme"],todo[i]["env"]) for i in (0,1,64,65,128,129)}=={
        (s,e) for s in ("low","wide","fine") for e in ("jets","turb")}
    for n in (1,3,6,8):
        assert all(sum(runner.assigned(i,j,n) for j in range(n))==1 for i in range(len(todo)))
