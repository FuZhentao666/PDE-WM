"""Training-free KS comparisons checked on synthetic fields only."""
import numpy as np
import pytest
import torch

from pde_wm import wave10_ks_analytic as a
from scripts import run_wave10_ks_analytic as plan


def synthetic(n=12,h=9):
    torch.manual_seed(32456)
    meta = dict(env="ks1d_burnin",spatial_dim=1,num_sensors=8)
    pde = a.cm.environment(meta)
    initial = pde.sample_initial_state(n,torch.device("cpu"))
    x = initial
    values = []
    for _ in range(h):
        x = pde.step(x,torch.zeros(n,8))
        values.append(a.bank.energy(x))
    return pde,dict(meta=meta,n=n,horizon=h,env="ks",initial=initial,mask=torch.ones(n,h,8),
                    dt=pde.dt,period=.2,substeps=pde.substeps,noise=.02*torch.randn(n,h,8),param=None,
                    forcing=None,schedule="stationary",zero=torch.stack(values,1),offset=0,
                    input_id="i",pair_id="p",zero_id="z",eval_seed=11)


def test_frozen_comparison():
    dev,test = (list(plan.tasks(p)) for p in plan.PHASES)
    assert len(dev)==2 and len(test)==32
    assert {c["ds"] for c in dev}.isdisjoint(c["ds"] for c in test)
    assert len({c["experiment_id"] for c in dev+test})==34
    assert all(c["n"]==256 and c["horizon"]==500 for c in test)


def test_modal_reconstruction_and_equilibrium():
    env,x = synthetic()
    idx = env.sensor_indices(x["initial"])
    ops,offset,feed,d = a.operators(env,idx)
    theta = 2.*torch.pi*torch.arange(128,dtype=torch.float64)/128
    basis = torch.stack([torch.ones_like(theta),*(2.**.5*f(m*theta) for m in (1,2,3) for f in (torch.cos,torch.sin))])
    torch.testing.assert_close(basis[:,idx] @ ops["fourier"].double(),-.5*basis @ a.maps(env)[0].double(),
                               atol=1.e-6,rtol=1.e-6)
    z,u = d["equilibrium"][:7],d["equilibrium"][7:]
    np.testing.assert_allclose(z,np.array(z)*d["growth"]+np.array(d["actuation"])@u+d["affine"],atol=1.e-11)
    np.testing.assert_allclose(u,feed.double().numpy()-np.array(d["lqr_gain"])@z,atol=1.e-6)
    assert d["mode_rank"]==7 and 0<d["radius"]<1 and 0<d["residual"]<1


def test_no_future_inputs_and_permutation():
    env,x = synthetic()
    m,v = a.simulate(x)
    assert torch.equal(v["field"][:12],x["zero"])
    acts = v["action"].view(len(a.ARMS),12,9,8)
    assert torch.equal(acts[3].roll(1,0),acts[-1])
    assert torch.equal(acts[1],acts[1,0,0].expand_as(acts[1]))
    assert acts.abs().max()<=.6
    x["noise"][:,5:] += 2.
    _,r = a.simulate(x)
    assert torch.equal(v["action"][:,:5],r["action"][:,:5])
    assert not torch.equal(v["action"][:,5:],r["action"][:,5:])
    x["mask"][0,0,2]=0
    with pytest.raises(ValueError):
        a.simulate(x)
