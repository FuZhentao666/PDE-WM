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


def test_balanced_statistics_and_missing_failures():
    from itertools import product
    import numpy as np
    from scripts import summarize_wave10_ridge as analysis
    design = {}
    for q, m, ds in product(plan.POWERS, analysis.METHODS, plan.DATA):
        for s in analysis.labels(m):
            offset = q+4.
            x = .1*np.arange(64)+(5.-.02*offset)
            z = np.full(64, 10.)
            cost = dict(raw_cost=x.tolist(), zero_cost=z.tolist(), state_cost=(x-.2).tolist(), action_cost=[.2]*64,
                        n_nonfinite=0, physical_failures=0, latent_failures=0)
            stats = {"by_horizon": {"500": cost}, **{k: 1. for k in (
                "rel_l2", "action_norm", "saturation", "predicted", "gradient_first", "gradient_last")}}
            stats.update(first_physical=[-1]*64, first_nonfinite=[-1]*64, first_latent=[-1]*64)
            design[q, m, ds, s] = stats
    omitted = design[3, "whole_contrast", 42, 102]
    omitted["by_horizon"]["500"]["n_nonfinite"] = 1
    omitted["by_horizon"]["500"]["raw_cost"][0] = None
    seeds, arms, pairs = analysis.summarize(design, 80)
    assert (len(seeds), len(arms), len(pairs)) == (224, 48, 95)
    for r0 in arms:
        assert r0["n_fits"] == (6 if r0["method"] in analysis.LEARNED else 2)
    assert sum(v["shared"] for v in seeds) == 2
    missing, = [v for v in arms if v["n_invalid"]]
    assert missing["n_failure"] == 1 and missing["gain_pct"] is None and missing["cvar10_pct"] is None
    for u in pairs:
        if u["delta_gain_pp"] is None:
            continue
        target = 0.2*(u["power"]+4) if u["contrast"] == "regularization" else 0.
        assert u["delta_gain_pp"] == pytest.approx(target)
