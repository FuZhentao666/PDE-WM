import numpy as np
import pytest
import torch

from pde_wm import wave10_phase as phase, wave10_step_audit as sa


@pytest.mark.parametrize("env",["jets","turb"])
def test_native_timestep_and_budget(env):
    pde,_,_ = phase.operators(env,0)
    g = torch.Generator().manual_seed(5)
    u = .15*torch.randn(3,1,64,64,generator=g)
    a = torch.randn(3,8,generator=g)
    fp = torch.rand(3,3,generator=g)
    z = pde.step(u,a,forcing_params=fp)
    f = sa.inputs(pde,u,a,fp)
    x,terms = sa.inspect(pde,u,f,True)
    assert torch.equal(z,x)
    change = .5*(sa.rms(z).square()-sa.rms(u).square())
    torch.testing.assert_close(change,sum(terms.values()),rtol=5.e-5,atol=1.e-5)
    assert (terms["viscous"]<=0.).all()
    assert set(terms)=={"viscous","work","spatial","temporal"}
    z1,empty = sa.inspect(pde,u,f)
    assert torch.equal(z1,x) and empty=={}
    if env=="jets":
        summary,hist = sa.local(pde,u,a,fp,z,torch.tensor([True,False,True]),True)
        assert summary["index"]==[0,2]
        assert len(hist)==len(summary["levels"])==5
        assert all(len(v)==2 for v in summary["budget"].values())
        assert np.max(summary["budget"]["scaled"])<1.e-5
        for entry in summary["levels"].values():
            assert np.max(entry["actual_excess"])<0
        with pytest.raises(ValueError):
            sa.local(pde,u,a,fp,z+1.,torch.tensor([False,True,False]))


def test_exact_shear_without_forcing():
    pde,_,_ = phase.operators("jets",0)
    pde.double()
    u = torch.cos(4*pde.y_grid.double()).expand(1,1,64,64).contiguous()
    z,b = sa.inspect(pde,u,torch.zeros_like(u),True)
    assert float(b["viscous"])<0
    assert max(abs(float(b[k])) for k in ("temporal","spatial","work"))<1.e-14
    assert float(.5*(sa.rms(z).square()-sa.rms(u).square()))==pytest.approx(float(b["viscous"]),abs=1.e-12)
