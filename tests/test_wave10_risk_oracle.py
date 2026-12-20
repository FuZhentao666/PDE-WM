"""No stored trajectories or trained checkpoints are read by these checks."""
import json

import pytest
import torch

from pde_wm import wave10_risk_oracle as q, wave10_risk_panels as panels


def job(suite="menu", **kwargs):
    c = next(c for c in q.config("otrial") if c["suite"] == suite)
    params = dict(n=2, horizon=3)
    params.update(kwargs)
    return dict(c, **params)


class Scalar:
    """One paid scalar and one effective component of eight; steer each start separately."""
    def __init__(self, c, device):
        self.n, self.h, self.g = c["n"], c["horizon"], 64
        self.op = self
        self.init = torch.tensor([.4, -.5], dtype=torch.float64).repeat((self.n+1)//2)[:self.n, None, None]
        self.initial = self.energy(self.init)[0]
        self.force = self.init.new_zeros((self.h, self.n, 1, 1))
        if self.h > 1:
            self.force[1, ::2] = -.75
            self.force[1, 1::2] = .65
        self.readout = torch.eye(1, 8)
        self.scales = self.init.new_tensor(q.SCALES)
        self.info = {}
        self.periods = 0

    def force_action(self, u):
        return u[..., 0].reshape(-1, 1, 1)

    def advance(self, w, force):
        self.periods += len(w)
        return .9*w+force

    def energy(self, w):
        return .5*w[..., 0, 0].square(), None

    def physical(self, w):
        return w


def simulate(monkeypatch, c, model=Scalar):
    p = model(c, "cpu")
    monkeypatch.setattr(q, "Panel", lambda *args: p)
    x, info = q.execute(c, "cpu")
    assert p.periods == info["period_steps"]
    assert all(torch.is_tensor(a) and a.device.type == "cpu" and not a.requires_grad for a in x.values())
    json.dumps(info, allow_nan=False)
    return x, info, p


def test_rosters_match_banks_and_budgets():
    with pytest.raises(ValueError):
        q.config("blind")
    for name, n, h in [("otrial", 16, 20), ("oracle", 8, 500)]:
        jobs = q.config(name)
        assert len({json.dumps(c, sort_keys=True) for c in jobs}) == len(jobs) == 4
        for env in ["turb", "jets"]:
            opt, menu = (c for c in jobs if c["env"] == env)
            assert opt["suite"] == "opt" and menu["suite"] == "menu"
            assert all(c["n"] == n and c["horizon"] == h and c["stage"] == "oracle" for c in (menu, opt))
            assert (opt["initial"], opt["noise"]) == (menu["initial"], menu["noise"])
            a, b = q.budget(opt), q.budget(menu)
            assert a["by_arm"]["pulse2"] == a["by_arm"]["joint2"]
            assert b["by_arm"]["menu2_zero"] == b["by_arm"]["menu2_feedback"]
            assert a["by_arm"]["pulse2"]["forecast_periods"] == 5*n*(2*h-1)
            assert b["by_arm"]["menu2_zero"]["forecast_periods"] == 5*n*(2*h-1)
            assert a["period_steps"] == 4*n*h + 10*n*(2*h-1)
            assert b["period_steps"] == 7*n*h + 10*n*(2*h-1)
            assert a["gradient_steps"] == 10*n*(2*h-1) and b["gradient_steps"] == 0


def test_distinct_choices_and_feedback_debits(monkeypatch):
    x, info, _ = simulate(monkeypatch, job(horizon=2))
    # The first load is zero and the next is -.75. Hand-enumerating the
    # three criteria gives a full pulse, zero and a quarter pulse.
    assert x["choice"][0, :, 0].tolist() == [4, 0, 1]
    assert info["arms"] == ("zero", "feedback", "menu1", "menu2_zero", "menu2_feedback")
    for i, fraction in enumerate(q.SCALES):
        a = float(torch.tensor(-.1))*fraction
        y = .9*.4 + a
        b = -.25*float(torch.tensor(y))
        first = .5*y*y + .01*a*a/8
        s = [first, first+.5*(.9*y-.75)**2, first+.5*(.9*y+b-.75)**2+.01*b*b/8]
        assert x["score"][0, :, i, 0].tolist() == pytest.approx(s, abs=1.e-13)
        assert x["tail_action"][0, i, 0, 0, 0] == b
    assert not x["tail_action"][-1].any()
    assert torch.equal(x["score"][-1], x["immediate"][-1])
    assert not torch.equal(x["executed"][1, 4], x["tail_action"][0, 1, :, 0])


@pytest.mark.parametrize("suite", ["menu", "opt"])
@pytest.mark.parametrize("m,h", [(2, 1), (4, 6), (2, 20)])
def test_closed_loop_replay_and_terminal_window(monkeypatch, suite, m, h):
    c = job(suite, horizon=h, window=m, n=16)
    x, info, p = simulate(monkeypatch, c)
    assert x["length"].tolist() == [min(m, h-t) for t in range(h)]
    w = p.init[:, 0, 0].expand(len(info["arms"]), -1)
    for t, u in enumerate(x["executed"]):
        # No trial state is available in this independent paid-state replay.
        w = .9*w + (p.force[t, :, 0, 0] + u[..., 0])
        torch.testing.assert_close(.5*w.square() + .01*u.square().mean(-1), x["cost"][t])
    if h == 1:
        # From the same start only one admissible command remains, in every planner.
        assert torch.equal(x["executed"][0, 2], x["executed"][0, -1])
    if suite == "opt":
        assert (x["objective"] <= x["start_cost"]).all()
        assert not x["iter_actions"][:, 0, :, :, 1:].any()
        assert (x["residual"] >= 0).all()
        if h > 1:
            assert x["best_plan"][0, 1, :, 1].abs().max() > 0
            assert not torch.equal(x["executed"][1, 3], x["best_plan"][0, 1, :, 1])


def test_pairing_across_suites_and_zero_tie(monkeypatch):
    class Tied(Scalar):
        def __init__(self, c, device):
            super().__init__(c, device)
            self.readout.zero_()

    menu, _, _ = simulate(monkeypatch, job(), Tied)
    opt, _, _ = simulate(monkeypatch, job("opt"), Tied)
    assert not menu["choice"].any()
    assert torch.equal(menu["cost"][:, :2], opt["cost"][:, :2])


def test_invalid_candidate_and_denominator_are_not_deleted(monkeypatch):
    class Fault(Scalar):
        def advance(self, w, force):
            out = super().advance(w, force)
            return torch.where((w == .4) & ((force+.05).abs() < 1.e-6), torch.nan, out)

    x, info, _ = simulate(monkeypatch, job(), Fault)
    assert x["decision_bad"][0, :, 0].all()
    assert not x["decision_bad"][:, :, 1].any()
    assert not x["executed"][0, 2:, 0].any()
    for name in info["arms"][2:]:
        report = info["statistics"][name]
        assert report["first_invalid"] == [1, -1]
        assert report["endpoints"]["3"]["valid"] == 1
        assert report["endpoints"]["3"]["gain"] is None

    class Null(Scalar):
        def __init__(self, c, device):
            super().__init__(c, device)
            self.init[0].zero_()
            self.initial[0] = 0.
            self.force[:, 0] = 0.

    _, null, _ = simulate(monkeypatch, job(), Null)
    end = null["statistics"]["menu1"]["endpoints"]["3"]
    assert end["invalid_den"] == 1 and end["gain"] is None


def test_failed_gradient_and_finite_alarm_are_distinct(monkeypatch):
    class Kink(Scalar):
        def advance(self, w, force):
            result = super().advance(w, force)
            return result + ((w-.4).abs() + force.square()).sqrt()

    data, info, _ = simulate(monkeypatch, job("opt"), Kink)
    assert (data["first_bad_eval"][0, :, 0] == 0).all()
    assert not data["executed"][0, 2:, 0].any()
    assert info["statistics"]["joint2"]["endpoints"]["3"]["gain"] is None

    class Loud(Scalar):
        def __init__(self, c, device):
            super().__init__(c, device)
            self.force[0, 0] = 120.

    data, info, _ = simulate(monkeypatch, job(), Loud)
    assert data["physical"][0, :, 0].all()
    assert data["latent"][1, 1:, 0].all()
    assert not data["bad"].any()
    assert info["statistics"]["feedback"]["endpoints"]["3"]["gain"] is not None


@pytest.mark.parametrize("suite,key", [("opt", "iter_cost"), ("menu", "tail_action"),
                                       ("opt", "fee"), ("menu", "immediate")])
def test_corrupt_receipts_fail_audit(monkeypatch, suite, key):
    c = job(suite)
    x, *_ = simulate(monkeypatch, c)
    x[key].view(-1)[0] += .125
    with pytest.raises(ValueError):
        q.audit(x, c)

def test_true_panel_fft_derivative_feedback_and_common_drives(monkeypatch):
    # Only the unused checkpoint loaders are stubbed. The input assignment, 64-grid
    # Galerkin operator, antennae, and all ten RK4 substeps use the real Jets path.
    monkeypatch.setattr(panels.v, "controllers", lambda *a: ({}, {}))
    monkeypatch.setattr(panels, "load", lambda *a: {"anchor": {"pod_basis": torch.zeros(4096, 1)}})
    c = job("opt", env="jets", n=1, horizon=2, steps=1, initial=916551091, noise=916951207)
    p = panels.Panel(c, "cpu")
    raw, alarm, bad = q._feedback(p, p.init)
    standard = p.observe(0, p.init, None, "oracle")
    for actual, expected in zip((raw, alarm, bad), standard[3:6], strict=True):
        torch.testing.assert_close(actual, expected)
    plan = torch.linspace(-.08, .07, 16, dtype=torch.float64).reshape(1, 2, 8).requires_grad_()
    cost, _ = q._roll(p, 0, p.init, plan)
    grad, = torch.autograd.grad(cost.sum(), plan)
    direction = torch.linspace(.5, -.2, 16, dtype=torch.float64).reshape_as(plan)
    with torch.no_grad():
        plus = q._roll(p, 0, p.init, plan + 1.e-5*direction)[0]
        minus = q._roll(p, 0, p.init, plan - 1.e-5*direction)[0]
    diff = float((plus-minus)/2.e-5)
    assert abs(diff) > 1.e-6
    assert float((grad*direction).sum()) == pytest.approx(diff, abs=2.e-8, rel=1.e-6)
    opt, info = q.execute(c, "cpu")
    menu, other = q.execute(dict(c, suite="menu"), "cpu")
    assert info["source"]["input_id"] == other["source"]["input_id"]
    torch.testing.assert_close(opt["cost"][:, :2], menu["cost"][:, :2], atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close(menu["executed"][0, 1], raw)
    assert not opt["bad"].any() and not menu["bad"].any()
    pair = q.check_pair((menu, other), (opt, info))
    assert all(d["first_difference"] == [-1] for d in pair.values())
    menu["cost"][1, 0] += .01
    pair = q.check_pair((menu, other), (opt, info))
    assert pair["zero"]["first_difference"] == [2]
    info["source"]["input_id"] = "corrupt"
    with pytest.raises(ValueError):
        q.check_pair((menu, other), (opt, info))


def test_long_clock_keeps_prefixes_and_final_decision(monkeypatch):
    for suite in ("menu", "opt"):
        c = job(suite, horizon=500, n=8)
        x, info, _ = simulate(monkeypatch, c)
        assert list(info["statistics"][q.arms(c)[-1]]["endpoints"]) == ["20", "50", "100", "200", "500"]
        assert x["length"].tolist() == [2]*499 + [1]
