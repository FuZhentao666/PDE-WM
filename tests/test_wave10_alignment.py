"""Physical and information-boundary tests for the sparse alignment experiment."""
import math

import pytest
import torch

from pde_wm import wave10_phase as phase
from pde_wm.wave10.forcing import load_map
from pde_wm.wave10.harmonics import coordinates
from pde_wm.wave10.load_filter import LoadFilter
from pde_wm.wave10.physical import actuator
from scripts import run_wave10_alignment as dispatch


@pytest.mark.parametrize("env",phase.TASKS)
def test_actuator_and_sensor_translation(env):
    original,first,_=phase.operators(env,0)
    moved,second,_=phase.operators(env,4)
    fine,other,_=phase.operators(env,4,2)
    assert fine.dt*2==moved.dt and fine.substeps==moved.substeps*2
    torch.testing.assert_close(actuator(moved),actuator(fine),atol=0.,rtol=0.)
    torch.testing.assert_close(actuator(moved).view(8,64,64),original.ctrl_curls.roll((4,4),(-2,-1))*(
                               original.dt*original.substeps),atol=0.,rtol=0.)
    meta=phase.metadata(env)
    g0,g4=first["arrays"][0],second["arrays"][4]
    torch.testing.assert_close(g0["coords"],coordinates(meta,"cosine_grid"))
    torch.testing.assert_close(g4["coords"],coordinates(meta,"sine_grid"))
    for name in ("response","known"):
        torch.testing.assert_close(g0[name],g4[name],rtol=0.,atol=0.)
        torch.testing.assert_close(g4[name],other["arrays"][4][name],rtol=0.,atol=0.)
    # Row convention c=cos(phi), s=sin(phi). Shift the actuator by +pi/2.
    truth=load_map(original)
    rotation=truth[[1,0,3,2]]*truth.new_tensor([1,-1,1,-1])[:,None]
    torch.testing.assert_close(second["full"],rotation,atol=2.e-6,rtol=1.e-5)
    torch.testing.assert_close(first["arrays"][4]["known"],-second["arrays"][0]["known"],
                               atol=2.e-6,rtol=1.e-5)


@pytest.mark.parametrize("env",phase.TASKS)
@pytest.mark.parametrize("g",phase.GRIDS)
def test_actual_forcing_measurement(env,g):
    m=phase.metadata(env)
    pde,ops,_=phase.operators(env,g)
    z,decoder=phase.harmonic_decoder(pde,m)
    c=phase.points(m,g)
    noise=2*m["noise_std"]**2
    solution=torch.linalg.solve(phase.VAR*(z@z.T)+noise*torch.eye(len(z),dtype=torch.double),phase.VAR*z)
    torch.testing.assert_close(solution,decoder)
    phi=torch.tensor([[0.37,2.72,.95],[1.62,4.07,1.28]],dtype=torch.double)
    expected=phase.coefficients(phi)@phase.measured_components(g).T@z.T
    # Independent evaluation of the analytic forcing at the exact sites.
    args=c.double()*(2*math.pi*pde.kf/64)
    observed=torch.cos(phi[:,None,:2]+args[None,:,:])
    observed=-pde.dt*pde.substeps*pde.kf*phi[:,2:3]*(observed[...,0]+.5*observed[...,1])
    torch.testing.assert_close(observed,expected,atol=2e-14,rtol=0.)
    # One action applied to the frame interval must leave no nominal residual.
    estimator=phase.SparseRule("inverse",g,ops)
    previous=torch.ones(2,8)*.12
    before=torch.zeros(len(previous),len(c))
    assert not estimator.act(0,before,previous)[0].any()
    y=observed.float()+previous@ops["arrays"][g]["response"]
    _,f=estimator.act(1,y,previous)
    torch.testing.assert_close(f,(observed@decoder).float()@ops["native"])
    raw=phase.SparseRule("raw",g,ops)
    raw.act(0,before,previous)
    torch.testing.assert_close(raw.act(1,y,previous)[1],y@ops["decode"]@ops["native"])


def test_no_access_to_forcing_and_common_zero():
    m=phase.metadata("jets")
    n,h=3,3
    torch.manual_seed(10413)
    x=phase.environment(m).sample_initial_state(n,torch.device("cpu"))
    fp=torch.randn(n,h,3)
    noise=torch.randn(n,h+1,m["num_sensors"])*.02
    net=LoadFilter(m["num_sensors"],8)
    net.weight.normal_()
    net.directions.normal_()
    alt=fp.clone()
    alt[:,1:,:]+=0.4
    def trace(jet,params):
        data,_=phase.simulate("jets",jet,1,x,params,noise,net,horizon=h)
        return {phase.key(*arm):{k:v[i*n:(i+1)*n] for k,v in data.items()}
                for i,arm in enumerate(phase.policies(jet))}
    first=trace(0,fp)
    second=trace(0,alt)
    shifted=trace(4,fp)
    assert len(first)==11 and not first["zero"]["action"].any()
    assert not net.response.any()
    for a in first:
        if a=="oracle":
            assert not torch.equal(first[a]["action"][:,1],second[a]["action"][:,1])
            continue
        assert not first[a]["action"][:,0].any()
        torch.testing.assert_close(first[a]["action"][:,:2],second[a]["action"][:,:2],atol=0.,rtol=0.)
        assert first[a]["action"].abs().max()<=1.20001
    torch.testing.assert_close(first["zero"]["cumulative"],shifted["zero"]["cumulative"],atol=0.,rtol=0.)


@pytest.mark.parametrize("name,count",[("pilot",8),("development",16)])
def test_experiment_identity(name,count):
    c=list(dispatch.recipe(name))
    assert count==len(c)==len({j["experiment_id"] for j in c})
    assert {j["ds"] for j in c}=={42,202709}
    assert all(j["horizon"]==500 for j in c)
    assert not (set(phase.BLOCKS)&{42,202709})
    with pytest.raises(ValueError):
        phase.inputs("jets",phase.BLOCKS[0],16,500,name)
    with pytest.raises(ValueError):
        phase.inputs("jets",42,256,500,"independent")
    with pytest.raises(ValueError):
        phase.inputs("turb",phase.BLOCKS[1],16,500,"independent")
    with pytest.raises(ValueError):
        phase.policies(7)
    with pytest.raises(ValueError):
        phase.metadata("ks")
