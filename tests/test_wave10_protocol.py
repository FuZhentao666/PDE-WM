"""Alignment and causality checks independent of the research datasets."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.wave10.bank import energy, effort, step
from pde_wm.wave10.calibration import solve_ridge
from pde_wm.wave10.common import environment
from pde_wm.wave10.experiment import simulate
from pde_wm.wave10.feedback import example_stream
from pde_wm.wave10.filters import kalman
from pde_wm.wave10.observer import Causal, Observer, losses
from pde_wm.wave10.physical import maps
from pde_wm.wave10.recipes import ENV, recipe
from pde_wm.wave10.sensing import sensor_moments
from pde_wm.wave10.teaching import layout
from pde_wm.wave10.telemetry import Spectrum, event_codes, signed_first, step_metrics
from pde_wm.wave10.work import WorkAudit


def _meta(env):
    return dict(env=ENV[env], spatial_dim=1 if env == "ks" else 2, num_sensors=8 if env=="ks" else 16,
                spatial_shape=[128] if env=="ks" else [64,64], noise_std=.02)


@pytest.mark.parametrize("env", ("ks", "jets", "turb"))
def test_period_sensors_and_energy(env):
    torch.manual_seed(101)
    meta = _meta(env)
    pde = environment(meta)
    x = pde.sample_initial_state(3, torch.device("cpu"))
    for factor in (1, 2, 4):
        e = environment(meta, factor)
        assert e.dt*e.substeps == pde.dt*pde.substeps
        assert e.dt == pde.dt/factor
        torch.testing.assert_close(Spectrum(e).measure(x)["spectrum"].sum(-1), energy(x), rtol=2e-5, atol=1.e-6)
    obs = lambda q:pde.observe_sparse(x, meta["num_sensors"], sensor_coords=q, noise_std=0.)[0]
    default = layout(meta)
    assert torch.equal(obs(None), obs(default))
    shifted = layout(meta, "shifted")
    assert not torch.equal(obs(default), obs(shifted))
    assert len(shifted.unique(dim=0)) == meta["num_sensors"]


@pytest.mark.parametrize("env", ("ks", "jets", "turb"))
def test_work_decomposition_and_independent_pde_difference(env):
    torch.manual_seed(14)
    e = environment(_meta(env))
    x = e.sample_initial_state(4, torch.device("cpu"))
    scale = [.25, .5, .75, 1.]
    audit = WorkAudit(e, scale, "cpu")
    proj, _ = maps(e)
    estimate = x.flatten(1) @ proj + torch.randn(4, e.action_dim)
    a = -torch.tensor(scale).unsqueeze(1)*estimate.clamp(-1.2, 1.2)
    f = e.sample_forcing_params(4, torch.device("cpu")) if hasattr(e, "sample_forcing_params") else None
    x1 = step(e, x, a, f)
    metrics = audit.record(e, x, estimate, a, x1, f, None)
    v = step(e, x, torch.zeros_like(a), f)
    torch.testing.assert_close(energy(v.double())-energy(x1.double())-effort(a.double()),
                               metrics["saving"], rtol=1e-9, atol=1.e-11)
    assert metrics["absolute_residual"].max() < 1.e-11
    assert metrics["clipping"].min() > -1.e-7


def test_recorded_action_and_cost_timestamps():
    torch.manual_seed(47)
    meta = _meta("ks")
    e = environment(meta)
    state = e.sample_initial_state(4, torch.device("cpu"))
    bank = dict(meta=meta, initial=state, n=4, horizon=7, forcing=None, refine=1, param=None)
    a = torch.randn(4, 7, 8).clamp(-1., 1.)
    t, _ = simulate(bank, actions=a)
    for k in range(7):
        torch.testing.assert_close(t["state_energy"][:, k], energy(state))
        state = step(e, state, a[:, k], None)
        assert torch.equal(t["cost"][:, k], energy(state)+effort(a[:, k]))
    torch.testing.assert_close(t["cost"].sum(1), t["cumulative"][:, -1])


def test_missing_sensor_never_influences_posterior():
    torch.manual_seed(39)
    c = torch.randn(4, 3)
    prior = torch.randn(5, 3)
    p = torch.eye(3).expand(5,-1,-1)
    r = torch.eye(4)*.1
    m = torch.zeros(5, 4)
    m[:, 1] = 1.
    y = torch.randn(5,4)
    k, p2, nu, _, _ = kalman(prior, p, y, m, c, r, torch.eye(3))
    alt = y.clone()
    alt[:, 0] += 10000.
    k1, p3, nu1, _, _ = kalman(prior, p, alt, m, c, r, torch.eye(3))
    assert torch.equal(k, k1) and torch.equal(p2, p3) and torch.equal(nu, nu1)
    torch.testing.assert_close(k[:,:,1], (c[1]/(c[1].square().sum()+.1)).expand(5,-1))
    assert torch.all(torch.linalg.eigvalsh(p2)>0.)


def test_full_sequence_equals_causal_steps_and_no_future():
    torch.manual_seed(37)
    net = Observer(5, 6, 3).eval()
    net.direction.copy_(torch.randn_like(net.direction))
    y, mask = torch.randn(3, 8, 5), (torch.rand(3, 8, 5) > .3).float()
    prev = torch.randn(3, 8, 3)
    prev[:,0] = 0.
    lag = lambda x:torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
    z, p, _ = net(y, lag(y), mask, lag(mask), prev)
    causal = Causal(net)
    for k in range(8):
        z0, p0 = causal.update(k,y[:,k],mask[:,k],prev[:,k])
        torch.testing.assert_close(z0,z[:,k])
        torch.testing.assert_close(p0,p[:,k])
    noact = Causal(net, no_action=True)
    plain = Causal(net)
    for k in range(8):
        a = noact.update(k, y[:,k],mask[:,k],prev[:,k])[0]
        b = plain.update(k, y[:,k],mask[:,k],torch.zeros_like(prev[:,k]))[0]
        assert torch.equal(a,b)


def test_distinguish_undefined_zero_invalid_cost_and_alarms():
    t = dict(cost=torch.tensor([[1.,2.],[2.,4.],[1.,torch.inf]]))
    t.update(cumulative=t["cost"].cumsum(1), physical_flag=~t["cost"].isfinite(),
             latent_flag=torch.zeros((3,2),dtype=torch.bool), field=t["cost"], effort=torch.zeros(3,2))
    zero = torch.tensor([[2.,2.],[3.,torch.nan],[4.,5.]])
    m = step_metrics(t,zero,2)
    assert m["n_zero_invalid"]==1 and m["physical_failures"]==1 and m["n_nonfinite"] == 2
    assert m["mean_gain"] is None and m["mean_cost"] is None and m["worst10"] is None
    assert m["conditional_finite_gain"] == 25.
    assert m["negative_or_nonfinite"] == pytest.approx(2/3)
    assert signed_first(t["physical_flag"]).tolist()==[-1,-1,2]
    json.dumps(m, allow_nan=False)


def test_ridge_recovers_feature_dependent_mix():
    torch.manual_seed(55)
    x = torch.randn(100,5)
    d = torch.randn(100,8)
    w = .1*torch.randn(5)
    target = (.5+x@w).unsqueeze(1)*d
    torch.testing.assert_close(solve_ridge(x,d,target,1.e-8),w)


def test_sensor_model_calibration_on_training_fields():
    torch.manual_seed(57)
    e = environment(_meta("ks"))
    u = torch.randn(3,4,1,128)
    q = torch.linalg.qr(torch.randn(128,12)).Q*math.sqrt(128)
    idx = layout(_meta("ks"), "shifted")
    c, r, var = sensor_moments(u, q, idx, e, .02)
    c2, r2, var2 = sensor_moments(u, q, idx, e, .5)
    torch.testing.assert_close(c, q[idx].double())
    assert torch.equal(c,c2)
    torch.testing.assert_close(r2-r, (.25-.0004)*torch.eye(len(c),dtype=torch.double))
    torch.testing.assert_close(var2-var, torch.full_like(var,.25-.0004))


def test_development_restriction_and_no_duplicate_panel_arms():
    for name in ("gate_pilot", "observer_train", "teach", "panel_dev", "noact", "mechanism", "development"):
        with pytest.raises(ValueError):
            list(recipe(name, datasets=[310017]))
    for cfg in recipe("panel_dev"):
        assert len(cfg["arms"])==len(set(map(tuple,cfg["arms"])))


def test_gradient_at_true_cost_finite_and_correct():
    torch.manual_seed(1001)
    e = environment(_meta("ks")).double()
    x = e.sample_initial_state(3, torch.device("cpu")).double()
    a = (.2*torch.randn(3,8,dtype=torch.double)).requires_grad_()
    d = torch.randn_like(a)
    obj = lambda act:(energy(step(e,x,act,None))+effort(act)).sum()
    grad = torch.autograd.grad(obj(a), a)[0]
    dx = 1.e-5
    torch.testing.assert_close((grad*d).sum(), (obj(a+dx*d)-obj(a-dx*d))/(2.*dx), atol=1.e-8, rtol=1.e-6)
