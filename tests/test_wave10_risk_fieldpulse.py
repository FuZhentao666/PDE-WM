"""Continuous true-field contrasts, with isolated reader and solver faults."""
from __future__ import annotations

import pytest
import torch

from pde_wm import wave10_risk_control as ctrl
from pde_wm.wave10_risk_io import digest


ARMS = ("fieldjoint_zero_4", "fieldpulse_zero_4", "field_zero_4", "joint_zero_4", "pulse_zero_4")


def test_archived_rosters_are_unchanged():
    for group, expected in (
        ("planningtrial", "12a4b59eef2a31964f356c6de11fc9062d254ce3fe9f8f357075e16716c2954c"),
        ("planning", "9fee7e916afc7f3318e06a6e1137c9a31af04789da9e06ac42ab5c682302c3c7"),
    ):
        jobs = [dict(c, models=c["models"].replace(chr(92), "/")) for c in ctrl.config(group)]
        assert digest(jobs) == expected
        assert not any("fieldpulse_zero_4" in c["arms"] for c in jobs)


class Reader:
    def __init__(self, fault):
        self.fault = fault

    def update(self, t, y, mask, previous):
        z = y[:, :1].clone()
        d = (y[:, :1]+previous[:, :1]).repeat(1, 8)
        memory = previous.clone()
        if t == 1:
            if self.fault == "direction":
                d[::2, 0] = torch.nan
            if self.fault == "estimate":
                z[::2, 0] = torch.nan
            if self.fault == "memory":
                memory[::2, 0] = 101.
        self.memory = (memory,)
        return z, d


class Plant:
    def __init__(self, c, device):
        self.h, self.n, self.g = c["horizon"], c["n"], 64
        self.env, self.info, self.op = "jets", {}, self
        self.fault = c.get("fault")
        self.readers = {"contrast": Reader(self.fault)}
        self.basis = torch.ones(4096, 1)
        self.readout = torch.full((4096, 8), .01)
        self.anchor = dict(a_lin=torch.tensor([[.8]]), b_lin=torch.full((1, 8), .03),
                           f_lin=torch.tensor([.005]), pod_basis=self.basis)
        self.init = torch.tensor([.05, .1], dtype=torch.float64)[:, None, None].expand(2, 64, 64).clone()
        self.initial = self.energy(self.init)[0]
        self.noise = torch.zeros(self.h, self.n, 2)
        self.force = self.init.new_full((self.h, self.n, 64, 64), .005)
        self.scales = self.init.new_tensor(ctrl.panel.SCALES)
        self.sites = torch.tensor([[0, 0], [0, 1]])
        self.period = 0
        if self.fault == "sensor":
            self.noise[1, 0, 1] = torch.nan

    def physical(self, w):
        x = w.clone()
        if self.period == 1 and self.fault == "field":
            x[::2, 5, 5] = torch.nan  # The reader's sensors remain finite.
        return x

    def force_action(self, action):
        return .03*action.reshape(-1, 8).sum(-1)[:, None, None]

    def advance(self, w, f):
        self.period += 1
        return .8*w+f

    def energy(self, w):
        result = .5*w.square().mean((-2, -1))
        if getattr(self, "period", 0) == self.h and self.fault == "charge":
            result[self.n::2] = torch.nan
        return result, None


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setattr(ctrl.panel, "Panel", Plant)
    return dict(ctrl.config("planningtrial")[1], arms=list(ARMS), n=2, horizon=5, steps=8)


@pytest.mark.parametrize("fault", ["direction", "estimate", "memory", "sensor"])
def test_reader_fault_only_marks_continuous_field_bypass(job, fault):
    clean, _ = ctrl.execute(job, "cpu")
    raw, info = ctrl.execute(dict(job, fault=fault), "cpu")
    for key in ("action", "energy", "cost", "bad", "latent", "physical", "gap", "residual"):
        torch.testing.assert_close(raw[key][:, :2], clean[key][:, :2], rtol=0, atol=0)
    assert not raw["field_bad"].any()
    assert raw["bypass_latent"].sum() == 2 and raw["bypass_latent"][1, :2, 0].all()
    assert raw["latent"][1, 2:, 0].all()
    if fault == "memory":
        assert not raw["bypass_bad"].any() and not raw["bad"].any()
    else:
        assert raw["bypass_bad"].sum() == 2 and raw["bypass_bad"][1, :2, 0].all()
        assert raw["bad"][1, 2:, 0].all()
    assert not raw["bad"][:, :, 1].any()
    for arm in ARMS[:2]:
        assert info["results"][arm]["alarm"] == info["results"][arm]["invalid"] == 0
    assert info["results"][ARMS[2]]["alarm"] == 1
    raw["bad"][1, 0, 0] = True
    with pytest.raises(AssertionError):
        ctrl.audit(job, raw)


@pytest.mark.parametrize("fault", ["field", "charge"])
def test_used_field_and_nonfinite_successor_cannot_be_bypassed(job, fault):
    raw, info = ctrl.execute(dict(job, fault=fault), "cpu")
    assert not raw["bypass_bad"].any() and not raw["bypass_latent"].any()
    if fault == "field":
        assert raw["field_bad"][1, :3, 0].all() and raw["field_bad"].sum() == 3
        assert not raw["bad"][:, 3:].any()
        assert not raw["action"][1, :3, 0].any()
    else:
        assert raw["physical"][-1, :, 0].all() and not raw["field_bad"].any()
    for arm in ARMS[:3]:
        assert info["results"][arm]["invalid"] == 1
        assert info["results"][arm]["gain"] is None


def test_optimizer_failure_is_not_a_bypass(job, monkeypatch):
    original = ctrl.LQPlan.joint
    def invalid(self, *args, **kwargs):
        sol = original(self, *args, **kwargs)
        sol.valid[0] = False
        sol.first_bad[0] = 1
        return sol
    monkeypatch.setattr(ctrl.LQPlan, "joint", invalid)
    raw, _ = ctrl.execute(job, "cpu")
    assert not raw["field_bad"].any() and not raw["bypass_bad"].any()
    assert raw["solve_bad"][:, :2, 0].all() and raw["bad"][:, :2, 0].all()
    assert not raw["action"][:, :2, 0].any()
    assert not raw["bad"][:, :2, 1].any()


def test_continuous_pulse_matches_box_solve_and_terminal_clock(job):
    plant = Plant(job, "cpu")
    plan = ctrl.LQPlan.from_anchor(plant.anchor, "jets", 5, "cpu")
    field = torch.tensor([[.05], [.10]])
    # A broken estimate and candidate menu cannot influence either continuous solve.
    menu = torch.full((2, 5, 8), torch.nan)
    bad = torch.full_like(field, torch.nan)
    for left in (5, 4, 3, 2, 1):
        plans = []
        for name, pulse in zip(ARMS[:2], (False, True)):
            action, code, ok, _, sol = ctrl.plan_choice(name, plan, bad, field, menu, left, 8, None)
            ref = plan.joint(field, left, 4, "zero", steps=8, pulse=pulse)
            assert ok.all() and code is None and sol.steps == 8
            assert sol.actions.shape == (2, min(4, left), 8)
            torch.testing.assert_close(action, ref.actions[:, 0])
            torch.testing.assert_close(sol.cost, ref.cost)
            assert (action.abs() <= .3).all()
            plans.append(sol)
        joint, one = plans
        assert not one.actions[:, 1:].any()
        direct = plan.score(field, one.actions[:, :1], left, 4, "zero")
        torch.testing.assert_close(one.cost, direct[:, 0])
        if left == 1:
            torch.testing.assert_close(one.actions, joint.actions)
        else:
            assert joint.actions[:, 1:].abs().max() > 0.
            assert (joint.cost < one.cost).all()
    raw, info = ctrl.execute(job, "cpu")
    assert info["period_steps"] == 5*2*(1+len(ARMS))
    assert not torch.equal(raw["action"][0, 0], raw["action"][0, 1])
    assert not raw["bad"].any()
    assert (raw["code"][:, :2] == -1).all()
    assert (raw["action"][:, 1] != 0).any()
    old = {k: v for k, v in raw.items() if k not in ("field_bad", "bypass_bad", "bypass_latent")}
    assert ctrl.audit(job, old) == info["results"]
