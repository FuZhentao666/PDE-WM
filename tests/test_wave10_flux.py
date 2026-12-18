from copy import deepcopy

import pytest
import torch

from pde_wm import wave10_flux as work,wave10_phase as ph
from pde_wm.wave10_substeps import LocalClock
from scripts.run_wave10_flux import tasks,PHASES


def test_registrations():
    jobs=[c for p in PHASES for c in tasks(p)]
    assert len(jobs)==len({c["experiment_id"] for c in jobs})==172
    assert len({c["source"] for c in jobs})==32
    for row in jobs:
        others=[c["treatment"] for c in jobs if c["source"]==row["source"]]
        expected=work.POLICIES.keys() if row["method"]!="zero" else ["zero"]
        assert sorted(others)==sorted(expected)


def test_rfft_weights():
    g=torch.Generator().manual_seed(15)
    a,b=torch.randn(2,7,1,64,64,dtype=torch.double,generator=g)
    for x in (a,torch.ones_like(a),(-1.)**torch.arange(64)[None,None,None,:]*torch.ones_like(a)):
        v=work.modal_inner(torch.fft.rfft2(x),torch.fft.rfft2(b))
        torch.testing.assert_close(v,work.inner(x,b),atol=3.e-16,rtol=1.e-11)


@pytest.mark.parametrize("env",("jets","turb"))
def test_native_double_agreement_and_budget(env):
    pde,_,_=ph.operators(env,0)
    g=torch.Generator().manual_seed(17)
    x=torch.randn(4,1,64,64,generator=g)
    a=torch.randn(4,8,generator=g)
    f=torch.rand(4,3,generator=g)
    model=deepcopy(pde).double()
    cmd=torch.einsum("ba,ahw->bhw",a.double().clamp(-1.5,1.5),model.ctrl_curls)[:,None]
    total=work.inputs(model,x.double(),a.double(),f.double())
    z,t=work.integrate(model,x.double(),total,cmd)
    assert torch.equal(z,model.step(x.double(),a.double(),forcing_params=f.double()))
    torch.testing.assert_close(t.sum(1),work.energy(z)-work.energy(x.double()),rtol=1.e-11,atol=2.e-13)
    assert (t[:,2]<=0.).all()
    clock=work.WorkClock()
    before=LocalClock("strict")
    y=clock(pde,x,a,f)
    ref=before(pde,x,a,f)
    assert torch.equal(y,ref) and torch.equal(clock.logs["level"][0],before.choices[0])


def test_higher_ceiling_and_telescoping():
    pde,_,_=ph.operators("jets",0)
    x=torch.arange(1,8,dtype=torch.double)[:,None,None,None]*12.*torch.cos(pde.x_grid).double()
    with pytest.raises(ValueError):
        work.resolution(pde.double(),x)
    x=x.expand(-1,-1,64,-1).contiguous()
    levels,capped,old=work.resolution(pde.double(),x)
    assert old.any() and (levels[old]>64).all() and (levels<=1024).all()
    assert not (capped&~old).any()
    g=torch.Generator().manual_seed(15)
    parts={k:torch.rand((16,26),dtype=torch.double,generator=g) for k in (*work.BUDGET,*work.PARTS)}
    delta=sum(parts[k] for k in work.BUDGET)
    initial=torch.ones(16,dtype=torch.double)
    field=delta.cumsum(1)+initial[:,None]
    fee=field*.01
    charge=(field+fee).float().cumsum(1)
    for h in (1,7,26):
        result=work.totals(parts,field,fee,initial,charge,h)
        assert max(result["relative_error"])<1.e-14
        expected=sum(torch.tensor(result[k],dtype=torch.double) for k in (*work.BUDGET,"initial","effort","accumulation"))
        torch.testing.assert_close(expected,charge[:,h-1].double(),atol=1.e-10,rtol=1.e-12)
