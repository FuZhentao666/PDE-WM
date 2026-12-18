import numpy as np
import pytest
import torch
from pde_wm import wave10_phase as phase, wave10_substeps as local
from pde_wm.wave10_corner_mode import excess
from scripts.run_wave10_substeps import tasks


@pytest.mark.parametrize("re,dt",[(100.,.01),(1000.,.0025)])
def test_local_levels_bound_every_frozen_mode(re,dt):
    V = torch.logspace(-3.,3.,61,dtype=torch.double)
    old = None
    for margin in (1.,.5):
        lev,cap = local.requirements(V,dt,21,re,margin)
        assert (lev<=64).all() and (lev[1:]>=lev[:-1]).all()
        if old is not None:
            assert (lev>=old).all()
        old = lev
        k2 = np.arange(22)**2
        q = (k2[:,None]+k2).ravel()[1:]
        for vel,m,c in zip(V,lev,cap):
            if not c:
                d = q*dt/(2*int(m)*re)
                b = np.sqrt(q)*dt*float(vel)/int(m)
                assert (excess(d,b)<=1.e-14).all()


def test_step_is_independent_of_order_and_uses_only_current_field():
    pde,_,_ = phase.operators("jets",0)
    g = torch.Generator().manual_seed(41)
    state = torch.randn(4,1,64,64,generator=g)
    state[:,0]+=torch.arange(4)[:,None,None]*2.*torch.cos(pde.x_grid)
    a = torch.randn(4,8,generator=g)
    f = torch.rand(4,3,generator=g)
    x = local.LocalClock("regular")
    ans = x(pde,state,a,f)
    assert x.choices[0].unique().numel()>1
    x(pde,state,-a,f*.2)
    assert torch.equal(*x.choices)
    for i in range(4):
        y = local.LocalClock("regular")
        one = y(pde,state[i:i+1],a[i:i+1],f[i:i+1])
        torch.testing.assert_close(ans[i:i+1],one,rtol=0.,atol=2.e-7)
        assert y.choices[0][0]==x.choices[0][i]
    assert all(m.dt*m.substeps==.05 for m in x.models.values())


def test_registry():
    zero,control = list(tasks("zero")),list(tasks("control"))
    assert len(zero)==8 and len(control)==64
    assert len({c["experiment_id"] for c in zero+control})==72
    assert {c["ds"] for c in control}=={42}


@pytest.mark.parametrize("env",("turb","jets"))
def test_arithmetic_and_substeps_are_distinct(env):
    from pde_wm.wave10.bank import step
    from copy import deepcopy
    pde,_,_ = phase.operators(env,0)
    g = torch.Generator().manual_seed(123)
    state = torch.randn(4,1,64,64,generator=g)
    state[:,0]+=torch.arange(4)[:,None,None]*3.*torch.cos(pde.x_grid)
    action = torch.randn(4,8,generator=g)
    force = torch.rand(4,3,generator=g)
    fixed = local.LocalClock("fixed64")
    x = fixed(pde,state,action,force)
    reference = step(deepcopy(pde).double(),state.double(),action.double(),force.double())
    assert torch.equal(x,reference.float())
    assert (fixed.choices[0]==1).all() and not fixed.hit[0].any()
    for rule in ("regular","strict"):
        first,second = local.LocalClock(rule),local.LocalClock(rule+"32")
        first(pde,state,action,force)
        z = second(pde,state,action,force)
        assert torch.equal(first.choices[0],second.choices[0])
        assert torch.equal(first.hit[0],second.hit[0])
        for level,m in second.models.items():
            k = second.choices[0]==level
            # Preserve the original actuator contraction batch. Regrouping
            # before the contraction changes GEMM rounding in float32.
            target = step(m,state,action,force)[k]
            full_force = local.inputs(m,state,action,force)
            native = m._integrate(state[k],full_force[k],m.reynolds)
            assert torch.equal(z[k],native)
            assert torch.equal(z[k],target)
            assert m.dt*m.substeps==pde.dt*pde.substeps


def test_precision_registry():
    rows = [c for phase in ("zero","control","zero_precision","control_precision") for c in tasks(phase)]
    assert len(rows)==len({c["experiment_id"] for c in rows})==180
    assert len({c["source"] for c in rows})==36
    for source in {c["source"] for c in rows}:
        assert {c["rule"] for c in rows if c["source"]==source}==set(local.RULES+local.PRECISION)
