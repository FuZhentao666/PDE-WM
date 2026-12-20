"""Synthetic checks only. No outcome from a reserved panel is needed."""
from io import BytesIO
import os

import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_predict as risk


def data(n=128, dim=4):
    rng = np.random.default_rng(9501)
    x = rng.normal(size=(n, dim))
    u = rng.normal(size=(n, 1, 8))*np.linspace(0., 1., 5)[None, :, None]
    y = (u*(x @ rng.normal(size=(dim, 8)))[:, None, :]).sum(-1)
    y += .2*np.square(u).sum(-1)+.1*u[:, :, 0]*u[:, :, 1]
    return x, u, y


def test_zero_is_exact_and_analytic_cross_terms():
    x, a, d = data(1152)
    m = risk.fit_net(x[:1060], a[:1060], d[:1060], alpha=1.e-9)
    y = m.predict(x[1060:], a[1060:])
    assert np.array_equal(y[:, 0], np.zeros(len(y)))
    assert np.max(abs(y-d[1060:])) < 2.e-6
    assert np.count_nonzero(m.predict(x[1060:], np.zeros_like(a[1060:]))) == 0
    # A menu permutation cannot change the forecast of the original action.
    ix = [0, 4, 1, 3, 2]
    assert np.allclose(m.predict(x[1060:], a[1060:, ix]), y[:, ix])


def test_causal_prefix_and_no_inference_normalization():
    seq = np.arange(48.).reshape(2, 8, 3)
    lagged = risk.causal_stack(seq, 4)
    assert np.array_equal(lagged[0, 0], np.r_[np.zeros(9), seq[0, 0]])
    assert np.array_equal(lagged[1, 5], seq[1, 2:6].ravel())
    assert np.array_equal(lagged, risk.causal_stack(torch.tensor(seq), 4).numpy())
    seq[:, 5:] *= -1.e8
    assert np.array_equal(lagged[:, :5], risk.causal_stack(seq, 4)[:, :5])
    x, a, y = data(64, 40)
    m = risk.fit_net(x[:16], a[:16], y[:16], kind="nonlinear", components=6, seed=719)
    p = m.predict(x[16:18], a[16:18])
    x[18:] *= 1.e7
    assert np.allclose(m.predict(x[16:], a[16:])[:2], p)
    q = risk.fit_net(x[:16], a[:16], y[:16], kind="nonlinear", components=6, seed=719)
    for k, v in q.state_dict().items():
        assert np.array_equal(v, m.state_dict()[k])


def test_quadratic_terminal_and_autodiff():
    x, _, _ = data()
    cost = 45.+x[:, 1]+(x*x).sum(-1)-.3*x[:, 2]*x[:, 0]
    fit = risk.fit_value(x[:96], cost[:96], kind="quadratic", alpha=1.e-10)
    assert np.allclose(fit.predict(x[96:]), cost[96:], atol=1.e-7, rtol=0.)
    z = torch.tensor(x[96:], requires_grad=True)
    val = fit.to("cpu")(z)
    grad, = torch.autograd.grad(val.sum(), z)
    expected = x[96:]*2.
    expected[:, 0] -= .3*x[96:, 2]
    expected[:, 2] -= .3*x[96:, 0]
    expected[:, 1] += 1.
    assert np.allclose(grad.numpy(), expected, atol=1.e-7, rtol=0.)


def test_distinct_event_and_constant_data():
    x, _, _ = data()
    loss = .3+x[:, 1]
    # Reversal labels may impose additional local eligibility.
    event = x[:, 2] > 0.
    model = risk.fit_prefix(x, loss, event)
    out, p = model.predict(x)
    assert risk.metrics(loss, out, event, p)["auroc"] > .98
    assert np.mean(abs(loss-out)) < .01
    x = np.ones((12, 90))
    for a in (0., 1.):
        model = risk.fit_prefix(x, np.full(len(x), 2.), np.full(len(x), a), components=2)
        y, p = model.predict(x)
        assert (y == 2.).all() and (p == a).all()


@pytest.mark.parametrize("kind", ["ridge", "nonlinear"])
def test_frozen_roundtrip_and_tensor_equivalence(kind):
    x, a, y = data(128, 44)
    heads = ((risk.fit_prefix(x, y[:, 1], kind=kind), risk.load_prefix, (x,)),
             (risk.fit_net(x, a, y, kind=kind), risk.load_net, (x, a)),
             (risk.fit_value(x, y[:, 1], kind=kind), risk.load_value, (x,)))
    devices = ["cpu"]
    if "WAVE10_RISK_TEST_ACCELERATOR" in os.environ:
        devices.append(os.environ["WAVE10_RISK_TEST_ACCELERATOR"])
    for model, restore, args in heads:
        saved = BytesIO()
        np.savez(saved, **model.state_dict())
        saved.seek(0)
        with np.load(saved, allow_pickle=False) as state:
            loaded = restore(state)
        truth = model.predict(*args)
        assert np.array_equal(truth, loaded.predict(*args))
        for device in devices:
            tensor = loaded.to(device)
            got = tensor(*(torch.tensor(v, device=device) for v in args))
            if isinstance(got, tuple):
                for p, q in zip(got, truth, strict=True):
                    assert np.allclose(p.cpu().numpy(), q, atol=1.e-10, rtol=1.e-9)
            else:
                assert np.allclose(got.cpu().numpy(), truth, atol=1.e-10, rtol=1.e-9)
            if len(args) == 2:
                first = risk.select_action(got, .5).cpu().numpy()
                assert np.array_equal(first, risk.select_action(truth, .5))
        bad = loaded.state_dict()
        bad["mean"][0] = np.inf
        with pytest.raises(ValueError):
            restore(bad)
        assert np.array_equal(truth, loaded.predict(*args))


def test_group_maximum_and_exact_rank():
    # 9 starts, each given three decisions and four nonzero candidates.
    y = np.zeros((9, 3, 5))
    y[:, -1, 2] = np.arange(1., 10.)
    p = np.zeros_like(y)
    q = risk.calibrate(y, p, np.arange(9), alpha=.1)
    assert q["margin"] == q["rank"] == q["groups"] == 9
    assert np.isinf(risk.calibrate(y[:-1], p[:-1], np.arange(8))["margin"])
    flat = y.reshape(-1, 5)
    ids = np.repeat(np.arange(9), 3)
    q2 = risk.calibrate(flat, flat*0, ids, alpha=.2)
    assert q2 == risk.calibrate(y, p, np.arange(9), alpha=.2)
    assert q2["margin"] == 8
    cover = risk.coverage(y, p, np.arange(9), q2["margin"])
    assert cover["covered"] == 8 and cover["simultaneous"] == 8/9
    assert cover["pointwise"] == 107/108
    assert cover["selected_simultaneous"] == 1. and cover["accepted"] == 0


def test_scale_and_group_coverage_after_selection():
    y = np.array([[0., .5, 1.], [0., -2., -1.], [0., -1., 1.]])
    p = np.array([[0., -1., -2.], [0., -2., -2.], [0., -2., 0.]])
    s = np.array([0., .5, 1.])
    q = risk.calibrate(y, p, [2, 2, 9], scale=s, alpha=.5)
    assert q["margin"] == 3.
    got = risk.coverage(y, p, [2, 2, 9], scale=s, margin=1.)
    # Row 0 chooses the harmful third candidate. Start 2 fails jointly.
    assert got["accepted"] == 3 and got["unsafe"] == 1 and got["unsafe_rate"] == 1/3
    assert got["sum_violation"] == 2.5 and got["selected_simultaneous"] == 0.
    # Nonnegative margin and negative acceptance threshold imply this selected-menu bound.
    assert got["sum_violation"] >= got["rows"]*got["mean_selected"]


def test_fallback_and_missing_values():
    x = np.array([[0., 0., 0.], [0., -1., -1.], [0., -3., -3.], [0., np.nan, -10.]])
    for test in (x, torch.as_tensor(x)):
        i, valid = risk.select_action(test, 1., return_valid=True)
        assert np.array_equal(i, [0, 0, 1, 0])
        assert np.array_equal(valid, [True, True, True, False])
        assert np.array_equal(risk.select_action(test, np.inf), np.zeros(4))
    y = x*0.
    q = risk.calibrate(y, x, np.arange(4), alpha=.2)
    assert q["invalid"] == 1 and not q["finite"]
    c = risk.coverage(y, x, np.arange(4), margin=q["margin"])
    assert c["coverage"] == .75 and c["invalid"] == 1 and c["mean_selected"] is None
    assert c["sum_violation"] is None and c["unsafe_rate"] is None


def test_external_rates_auc_ties_and_calibration():
    event = np.array([0., 1., 0., 1.])
    p = np.array([0., .5, .5, 1.])
    y = event*2-1
    m = risk.metrics(y, np.array([-1., 0., 1., 2.]), event, p, bins=2)
    # 3 strict wins and one tie across the four positive-negative pairs.
    assert m["auroc"] == .875
    assert m["auprc"] == pytest.approx(.5+1/3)
    assert m["brier"] == .125 and m["base_rate"] == .5
    assert m["mae"] == 1. and m["sign_error"] == .5
    assert m["ece"] == 0. and [v["n"] for v in m["calibration"]] == [1, 3]
    assert risk.metrics(y, np.zeros_like(y))["auroc"] == .5
    assert risk.metrics(y, np.zeros_like(y))["auprc"] == .5
    assert risk.metrics(y, p)["brier"] is None
    no_event = risk.metrics(y, p, np.zeros_like(y), p)
    assert no_event["auroc"] is no_event["auprc"] is None
    assert no_event["base_rate"] == 0. and no_event["brier"] == .375
    y[0] = np.nan
    missing = risk.metrics(y, p, event, p)
    assert missing["mae"] is None and missing["invalid"] == 1 and missing["auroc"] == .875
    missing = risk.metrics(y, p)
    assert missing["auroc"] is missing["base_rate"] is None
    p[3] = np.nan
    missing = risk.metrics(y, p, event, p)
    assert missing["base_rate"] == .5 and missing["invalid"] == 2 and missing["brier"] is None


def test_quantile_holds_out_whole_groups_and_rounds_outward():
    y = np.zeros((10, 2, 3))
    y[:, 1, 2] = np.arange(1., 11.)
    p = np.zeros_like(y)
    covered = 0
    for i in range(10):
        ids = np.arange(10)
        keep = ids != i
        q = risk.calibrate(y[keep], p[keep], ids[keep])
        covered += risk.coverage(y[~keep], p[~keep], ids[~keep], q["margin"])["covered"]
    assert covered == 9
    # 0.7 - 0.2 rounds below 0.5 even when the normalized residual equals 1.
    a, b = [[0., .5]], [[0., -.2]]
    q = risk.calibrate(a, b, [9], alpha=.5, scale=.7)
    assert risk.coverage(a, b, [9], q["margin"], scale=.7)["covered"] == 1


def test_deployed_actions_bound_real_excess_on_actual_history():
    # The continuation takes zero even though feedback can propose a new command next.
    force = np.array([.4, -.2, .3, 0., -.9])
    menu = np.linspace(0., 1., 5)
    def total(k, state, command):
        x, cost = state, .1*command**2
        for step in range(k, len(force)):
            x = .8*x+force[step]+(command if step == k else 0.)
            cost += x*x
        return cost
    y, p = [], []
    state, paid = .4, 0.
    for k in range(len(force)):
        u = -np.sign(state)*menu
        truth = total(k, state, u)-total(k, state, 0.)
        forecast = truth-.3*menu
        j = int(risk.select_action(forecast, .05))
        state = .8*state+force[k]+u[j]
        paid += state*state+.1*u[j]**2
        y.append(truth)
        p.append(forecast)
    c = risk.coverage(y, p, np.zeros(len(force), dtype=int), margin=.05)
    assert c["accepted"] > 0 and c["groups"] == 1
    assert paid-total(0, .4, 0.) == pytest.approx(c["mean_selected"]*len(force))
    assert paid-total(0, .4, 0.) <= c["sum_violation"]+1.e-12


def test_corruption_is_rejected():
    x, a, y = data()
    with pytest.raises(ValueError, match="control|command"):
        risk.fit_net(x, a+.1, y)
    with pytest.raises(ValueError, match="zero-first"):
        risk.fit_net(x, a, y+1.)
    with pytest.raises(ValueError, match="group ID"):
        risk.calibrate(y, y, np.arange(len(y)-1))
    with pytest.raises(ValueError, match="Nonzero reference"):
        risk.coverage(y+1., y, np.arange(len(y)))
    with pytest.raises(ValueError, match="positive"):
        risk.calibrate(y, y, np.arange(len(y)), scale=-1.)
    with pytest.raises(ValueError, match="Unknown"):
        risk.fit_net(x, a, y, kind="unknown")
    with pytest.raises(ValueError, match="probability"):
        risk.metrics(y, y, prob=y)
    with pytest.raises(ValueError, match="alpha"):
        risk.fit_prefix(x, y[:, 1], alpha=-.1)
    with pytest.raises(ValueError, match="binary"):
        risk.fit_prefix(x, y[:, 1], np.full(len(y), .5))
    y[0, 1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        risk.fit_net(x, a, y)
