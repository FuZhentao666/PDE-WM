import math
import torch
from pde_wm.wave10_risk_jump import estimate,KAPPA,config


def test_rotation_envelope_and_mean():
    g=torch.Generator().manual_seed(68219)
    num=10000
    phase=torch.rand(num,2,generator=g,dtype=torch.double)*2*math.pi
    term=torch.randn(num,4,generator=g,dtype=torch.double)
    unit=lambda x:torch.stack((x.cos(),x.sin()),-1).flatten(1)
    u=unit(phase)
    forecast=estimate(term,u)
    angle=math.pi*(.6+.8*torch.rand(num,2,generator=g,dtype=torch.double))
    end=unit(phase+angle)
    mag=.8+.5*torch.rand(num,1,generator=g,dtype=torch.double)
    gap=((end-u)*mag*term).sum(-1)
    assert (gap>=forecast["lower"]).all() and (gap<=forecast["upper"]).all()
    assert (forecast["sign"]*gap>=0).all() and (forecast["sign"]!=0).sum()>1000
    assert abs(math.sin(.4*math.pi)/(.4*math.pi)+KAPPA)<1.e-15
    grid=torch.linspace(.6*math.pi,1.4*math.pi,100001,dtype=torch.double)
    assert abs(float(grid.cos().mean())-KAPPA)<1.e-5


def test_degenerate_and_flipped_slope():
    u=torch.tensor([[1.,0.,1.,0.]],dtype=torch.double)
    assert estimate(u,u)["sign"]==-1
    assert estimate(-u,u)["sign"]==1
    assert estimate(u*0,u)["sign"]==0
    assert estimate(1-u,u)["sign"]==0
    assert [dict(c,scheme="fine") for c in config("jump")]==config("jumpfine")
