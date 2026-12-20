"""No controller on the receiver. Known low/high projections and direct independent trajectories."""
import math
import pytest
import torch
from pde_wm import wave10_risk_swap as sw

S=sw.S

def setup():
    gen=torch.Generator().manual_seed(17005)
    jets=S.project(torch.randn((8,64,64),dtype=torch.float64,generator=gen))
    cmd=torch.randn((3,2,2,8),dtype=torch.float64,generator=gen).clamp(-.3,.3)
    u=S.embed(S.project(torch.randn((2,64,64),dtype=torch.float64,generator=gen)),64)
    return jets,cmd,u


def test_common_power_and_sign_pair():
    jets,cmd,_=setup()
    maps,gram,gap=sw.supports(jets,.1)
    assert gap<1.e-11 and sw.command_error(cmd,gram)<1.e-11
    torch.testing.assert_close(maps[2]+maps[3],math.sqrt(2.)*maps[1])
    torch.testing.assert_close(maps[2]+maps[3],2.*maps[4])
    bad=gram.clone()
    bad[3]*=1.01
    with pytest.raises(AssertionError):
        sw.command_error(cmd,bad)


def test_replay_order_and_free():
    jets,cmd,u=setup()
    maps,gram,gap=sw.supports(jets,.1)
    op=S.FourierFlow(64,S.BASE_K,45.,.0025)
    force=torch.zeros(3,2,64,33,dtype=torch.complex128)
    x=sw.replay(op,u,force,maps,cmd,2)
    assert x["cost"].shape==(3,5,2,2)
    for i in range(5):
        w=u
        for t in range(3):
            a=cmd[t,1]
            f=S.linear_combination(a,maps[i],64)
            w=op.step(op.step(w,f),f)
            z=op.energy(w)[0]+.01*a.square().mean(-1)
            torch.testing.assert_close(z,x["cost"][t,i,1],rtol=1.e-12,atol=1.e-14)
    zero=sw.replay(op,u,force,maps,cmd*0.,2)
    assert not zero["fee"].any()
    torch.testing.assert_close(zero["energy"],zero["energy"][:,0:1,0:1].expand_as(zero["energy"]))


def test_receiver_cannot_propagate_back():
    jets,cmd,u=setup()
    maps,_,_=sw.supports(jets,.1)
    op=S.FourierFlow(64,S.BASE_K,45.,.0025)
    force=torch.zeros(3,2,64,33,dtype=torch.complex128)
    base=sw.replay(op,u,force,maps,cmd,1)
    maps[-1].fill_(float("nan"))
    other=sw.replay(op,u,force,maps,cmd,1)
    assert other["bad"][:,-1].all() and other["physical"][:,-1].all()
    assert torch.equal(base["cost"][:,:-1],other["cost"][:,:-1])
    assert torch.equal(base["executed"],other["executed"])
