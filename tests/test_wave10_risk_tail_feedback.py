import numpy as np
import torch
import pytest
from pde_wm import wave10_risk_tail_feedback as f
from pde_wm.wave10 import observer


def example():
    torch.manual_seed(1082)
    n = 64
    p = 16
    net = observer.Observer(p,4,8)
    net.direction.normal_(std=.16)
    drive = torch.tensor([1.,0.,0.,1.],dtype=torch.float64)
    z = f.prior.panel.s.project(torch.randn(10,n,n,dtype=torch.float64))
    x = dict(y=torch.randn(1,p), mask=torch.ones(1,p), hidden=torch.zeros(1,128),
             previous=torch.zeros(1,8), history=drive[None,None].clone(), age=torch.tensor([2]),
             future=drive[None,None].repeat(8,1,1), noise=torch.randn(8,1,p)*.03, threshold=torch.tensor([100.]),
             incoming=z[:1], reference_field=z[1:2], jets=z[2:],
             sensors=torch.cartesian_prod(torch.arange(4)*16,torch.arange(4)*16))
    op = f.cpu.Flux(64,21,1000.,.0025)
    spec = dict(grid=64,cutoff=21,dt=.0025,reynolds=1000.,substeps=1)
    return x,spec,op,net


@torch.no_grad()
def test_feedback_and_heldout_drives():
    x,spec,op,net = example()
    a = f.feedback(op,spec,net,x,0,492)
    x["future"][-1] *= -1
    y = f.feedback(op,spec,net,x,0,492)
    for r in (a,y):
        report = f.review(r)
        assert all(report[k]==0 for k in ("alarm","invalid","unknown","miss","telescoping","unsafe"))
        assert (r["age"][:7]==np.arange(3,10)[:,None]).all()
        for i in range(8):
            for j in range(4):
                e = r["branch"][i,j,:8-i]
                delta = (e[:,1]-e[:,0]).sum()+.01*np.mean(r["action"][i,j]**2)
                np.testing.assert_allclose(delta,r["actual"][i,j])
    for k in ("action","y","executed","limits","cost","age","accepted","hold_take","bound_take"):
        np.testing.assert_array_equal(a[k][:-1,:3],y[k][:-1,:3])
    assert not np.array_equal(a["actual"][-1],y["actual"][-1])
    y["cost"][1,0] += .1
    with pytest.raises(AssertionError):
        f.review(y)


@torch.no_grad()
def test_clock_corrupt():
    x,spec,op,net = example()
    x["future"][0] *= -1
    with pytest.raises(AssertionError):
        f.feedback(op,spec,net,x,0,492)
    with pytest.raises(AssertionError):
        f.roster("guard","bad")
