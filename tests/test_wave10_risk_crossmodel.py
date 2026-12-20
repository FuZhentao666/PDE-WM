"""Isolated information and menu tests with an exactly soluble shear."""
import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_crossmodel as x
from pde_wm.wave10_galerkin import FourierFlow
from scripts.run_wave10_risk import roster


def test_roster_only_reuses_previous_development_inputs():
    assert len(roster("crossmodel"))==6 and len(roster("modeltrial"))==2
    for c,j in zip(roster("crossmodel"),roster("planning"),strict=True):
        assert c["role"]=="development"
        assert all(c[v]==j[v] for v in ("env","fit","initial","noise","horizon"))
        assert (c["bank_n"],c["n"],c["periods"])==(64,16,[1,20,50,250,499,500])
        assert x.workload(c)==dict(paid=80000,prediction=399600,probe=4400,period_steps=484000)


def setup():
    g=8
    op=FourierFlow(8,2,5.,.1)
    b=(np.sqrt(2)*np.cos(np.arange(g)*2*np.pi/g))[:,None]*np.ones((1,g))
    basis=torch.tensor(b.reshape(-1,1))
    z=torch.tensor([[.4],[-.3]],dtype=torch.float64)
    w=x.lift(z,basis,op.keep)
    actions=torch.linspace(0,.24,5,dtype=torch.float64)[None,:,None].expand(2,-1,1)
    antenna=lambda u:x.lift(u.reshape(-1,1),basis,op.keep)
    a=np.exp(-.1/5.)
    plan=x.LQPlan(np.array([[a]]),np.array([[5*(1-a)]]),np.array([0.]),horizon=3)
    return op,plan,basis,z,w,actions,antenna


@pytest.mark.parametrize("left",[1,2,3])
def test_shear_analytic(left):
    op,plan,basis,z,w,menu,antenna=setup()
    torch.testing.assert_close(x.project(op.physical(w),basis),z)
    for rule,(_,source,forecast,_) in x.ARMS.items():
        preview=None if forecast!="known" else torch.stack([antenna(torch.tensor([[.1],[-.2]]))]*min(left,2))
        out=x.score(rule,plan,basis,op,antenna,op.step,w if source!="estimate" else None,
                    z if source=="estimate" else None,menu,left,preview)
        a=np.exp(-.02)
        f=0 if preview is None else torch.tensor([.1,-.2],dtype=torch.float64)[:,None]
        state=z*a+5*(1-a)*(menu[...,0]+f)
        truth=.5*state**2+.01*menu[...,0]**2
        if left>1:
            truth=truth+.5*(state*a+5*(1-a)*f)**2
        torch.testing.assert_close(out,truth,atol=5.e-8,rtol=5.e-8)


@pytest.mark.parametrize("rule",list(x.ARMS))
def test_forbidden_arguments(rule):
    op,plan,basis,z,w,menu,antenna=setup()
    source=x.ARMS[rule][1]
    with pytest.raises(AssertionError):
        x.score(rule,plan,basis,op,antenna,op.step,w if source!="estimate" else None,
                z if source=="estimate" else None,menu,2,None if rule=="preview_full" else w)
    with pytest.raises(AssertionError):
        x.score(rule,plan,basis,op,antenna,op.step,w,z,menu,2,None if rule!="preview_full" else w)
