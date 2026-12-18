"""Checks for identification sensitivity and assignment boundaries."""
from types import SimpleNamespace

import pytest
import torch

from pde_wm import wave10_ridge as r
from pde_wm.wave10.planning import latent_cost, optimize
from scripts import run_wave10_ridge as plan


def test_exact_grid():
    sets = [list(plan.tasks(k)) for k in plan.PHASES]
    assert list(map(len, sets)) == [2, 182, 14]
    assert len({a["experiment_id"] for cells in sets for a in cells}) == 198
    for ds in plan.DATA:
        assert sum(c["mode"] == "adaptive" for c in plan.endpoints(ds)) == 1
        assert {a["source"] for a in sets[1] if a["ds"] == ds} == {
            c["experiment_id"] for c in plan.endpoints(ds)}
    assert {x["power"] for x in sets[1]} == set(range(-3, 4))
    assert {x["baseline"]["mode"] for x in sets[2]} == {"adaptive"}
    with pytest.raises(ValueError):
        plan.endpoints(513000)


def test_separate_planning():
    def net(response):
        def rollout(z, actions):
            return z[:, None]+response*actions.cumsum(1)
        return SimpleNamespace(pod_basis=torch.eye(3), dynamics=response, belief_filter=-response,
                               spatial_shape=(3,), rollout_latent=rollout)
    original, new = net(1.), net(-2.)
    model = r.PlanningOnly(original, new)
    assert model.dynamics == original.dynamics and model.belief_filter == original.belief_filter
    z = torch.ones(4, 3)
    action = torch.zeros_like(z)
    steps = dict(steps=3, length=6)
    p = optimize(model, z, action, **steps)[0]
    torch.testing.assert_close(p, optimize(new, z, action, **steps)[0])
    assert (p[:, 0] * optimize(original, z, action, **steps)[0][:, 0] < 0).all()
    torch.testing.assert_close(latent_cost(model, z, p)[0], latent_cost(new, z, p)[0])
    new.pod_basis = -torch.eye(3)
    with pytest.raises(ValueError):
        r.PlanningOnly(original, new)


def test_features_and_sensor_guard():
    split = dict(u=torch.arange(48).view(2, 6, 1, 4), a=torch.ones(2, 5, 3))
    x, y = r.design(split, 4.*torch.eye(4).double())
    torch.testing.assert_close(x[:, :4]+4., y)
    assert x.shape == (10, 8) and torch.all(x[:, 4:] == 1.)
    a = {k: torch.zeros(1) for k in r.COMMON}
    r.common(a, dict(a, a_lin=torch.ones(2)))
    with pytest.raises(ValueError):
        r.common(a, dict(a, c_site=torch.ones(1)))
