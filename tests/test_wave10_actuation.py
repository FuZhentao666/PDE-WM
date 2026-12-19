"""Checks of time alignment, allowed inputs and accounting in the policy reconstruction."""
import math

import pytest
import torch

from pde_wm.wave10.fir import FIR
from pde_wm.wave10.observer import Causal, Observer
from pde_wm.wave10.teaching import layout
from pde_wm.wave10_policy_audit import (coordinates, delayed, differences, commands,
                                        sample, ARMS)
from scripts.replay_wave10_actuation import SHAPES, comparison, play


@pytest.mark.parametrize("task", tuple(SHAPES))
def test_independent_readings(task):
    width, n, dim = SHAPES[task]
    indices = coordinates(width, n, dim)
    meta = dict(spatial_shape=[width]*dim, spatial_dim=dim, num_sensors=n)
    assert torch.equal(indices, layout(meta))
    src = torch.arange(3*width**dim).reshape(3, 1, *([width]*dim)).float()
    noise = torch.arange(n).float().repeat(3, 1)/4
    observed = sample(src, indices, noise)
    for j, coord in enumerate(indices):
        key = (slice(None), 0, *coord.reshape(-1))
        assert torch.equal(observed[:, j], src[key]+noise[:, j])
        src[key] = 0
    assert torch.equal(sample(src, indices, noise), noise)


@pytest.mark.parametrize("args", [(5, 0, 2), (6, 5, 2), (16, 8, 3), (3, 5, 1)])
def test_bad_geometry(args):
    with pytest.raises(ValueError):
        coordinates(*args)


def model(arm, sensors):
    if arm == "fir":
        net = FIR(sensors)
        net.weight.normal_(0, .01)
        net.bias.uniform_(-.03, .03)
    else:
        net = Observer(sensors, 8 if arm == "direct" else 19, 8)
        net.increment.fill_(.13)
        net.target.fill_(.17)
        net.direction.normal_(0, .16)
    net.level.fill_(.29)
    return net.eval()


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("sensors,scale", [(8, .5), (16, .25), (36, .25)])
@torch.no_grad()
def test_native_and_gate_reconstruction(arm, sensors, scale):
    torch.manual_seed(1031)
    net = model(arm, sensors)
    reader = Causal(net)
    y = torch.randn(19, 7, sensors)
    u = torch.randn(19, 7, 8)
    past = torch.roll(u, 1, dims=0)
    past[0] = 0
    mask = torch.ones_like(y[0])
    actual = []
    for t in range(len(y)):
        _, direction = reader.update(t, y[t], mask, past[t])
        actual.append(-scale*direction.clamp(-1.2, 1.2))
    actual = torch.stack(actual)
    for wide in (False, True):
        got = commands(net.state_dict(), arm, y, delayed(u), scale, wide=wide)
        assert got.dtype == (torch.float64 if wide else torch.float32)
        if wide:
            torch.testing.assert_close(got.float(), actual, atol=2e-6, rtol=1e-6)
        else:
            assert torch.equal(got, actual)
        # Modify the future sensors and the actual command at the cutoff.
        # A one-step shift error would affect that very decision.
        changed_y, changed_u = y.clone(), u.clone()
        changed_y[6:] *= -2
        changed_u[5:] *= -2
        check = commands(net.state_dict(), arm, changed_y, delayed(changed_u), scale, wide=wide)
        assert torch.equal(got[:6], check[:6])
        assert not torch.equal(got[6:], check[6:])
    # The most recent frame must include the previous action and no later action.
    assert torch.equal(delayed(u)[1:], u[:-1]) and not delayed(u)[0].any()
    past[0, 0, 0] = 1.
    with pytest.raises(ValueError, match="Initial"):
        commands(net.state_dict(), arm, y, past, scale, wide=False)


def test_nonfinite_suffix_is_counted():
    logged = torch.zeros((5, 1, 8))
    logged[1, 0, 0] = torch.nan
    logged[2, 0, 1] = torch.inf
    logged[3, 0, 2] = -torch.inf
    computed = logged.double()
    computed[3, 0, 2] = torch.inf
    computed[3, 0, 5] = 2e-6
    computed[4, 0, :4] = .01
    x = differences(computed, logged)
    assert x["decisions"] == 5 and x["jointly_finite"] == 2 and x["finite_entries"] == 37
    assert (x["finite_equal"], x["finite_different"]) == (1, 1)
    assert (x["nonfinite_equal"], x["nonfinite_different"]) == (2, 1)
    assert x["class_changed"] == x["nan_pairs"] == x["inf_pairs"] == 1
    assert x["over_1e6"] == 2 and x["over_1e5"] == x["over_1e3"] == 1 and x["max_abs"] == .01
    assert math.isclose(x["abs_sum"], .040002)
    y = comparison(computed.float(), logged)
    assert y["different"] == 6 and y["class_changed"] == 1 and y["nonfinite"] == 3
    z = differences(torch.full_like(logged, torch.nan), torch.full_like(logged, torch.nan))
    assert z["max_abs"] is None and z["nonfinite_equal"] == 5 and z["finite_entries"] == 0


class Toy:
    def step(self, x, u, param_override, forcing_params):
        out = x+u[:, 0, None, None]
        if forcing_params is not None:
            out = out + forcing_params[:, 0, None, None]
        return out


@pytest.mark.parametrize("forced", (False, True))
def test_prior_observation_successor_charge_and_no_feedback(forced):
    start = torch.arange(16.).reshape(2, 1, 8)
    controls = torch.zeros(6, 4, 8)
    controls[2:4, 1:] = 1.
    controls[4:, :1] = -1.
    controls[4:, 3:] = 100.
    loads = torch.arange(8.).reshape(2, 4, 1) if forced else None
    noise = torch.arange(64.).reshape(2, 4, 8)/100
    y, trace = play(Toy(), start, controls, loads, noise, torch.arange(8), [1, 2])
    assert torch.equal(y[1][0], start[:, 0]+noise[:, 0])
    assert torch.equal(y[1][0], y[2][0])
    assert (y[1][1]-y[2][1]-1.).abs().max() < 1e-5
    x = start.repeat((3, 1, 1))
    total = torch.zeros(6)
    for k in range(4):
        for j in (1, 2):
            assert torch.equal(y[j][k], x[2*j:2*j+2, 0] + noise[:, k])
        x += controls[:, k, 0, None, None]
        if forced:
            x += loads[:, k, 0].repeat(3)[:, None, None]
        total += x.square().mean((1, 2)) + .01*controls[:, k].square().mean(1)
        assert torch.equal(trace["cumulative"][:, k], total)
    assert trace["physical_flag"][4, -1]


def test_terminal_noise_is_verified_but_never_used_by_the_policy():
    from scripts.replay_wave10_actuation import incoming_noise
    noise = torch.rand(2, 13, 6)
    noise[:, -1] = float("nan")
    y = incoming_noise(noise, 2, 12, 6)
    assert torch.equal(y, noise[:, :12]) and y.isfinite().all()
    for h in (11, 13):
        with pytest.raises(ValueError, match="terminal"):
            incoming_noise(noise, 2, h, 6)


def test_receipts_reject_dropped_decisions_and_broken_extrema():
    from scripts.summarize_wave10_actuation import check_counter, check_plant
    a = torch.arange(40.).reshape(5, 1, 8)
    b = a.clone()
    b[0] = torch.nan
    b[2] = torch.inf
    a[2] = torch.inf
    b[3] += .03
    controls = differences(b, a)
    check_counter(controls, 5)
    for delta in [dict(finite_entries=40), dict(class_changed=0), dict(jointly_finite=4),
                  dict(nonfinite_equal=0), dict(over_1e4=10), dict(max_abs=.0001),
                  dict(decisions=6), dict(abs_sum=float("nan"))]:
        with pytest.raises(ValueError):
            check_counter({**controls, **delta}, 5)
    charge = comparison(b, a)
    check_plant(charge, 40, False)
    for delta in [dict(different=0), dict(max_abs=0), dict(nan_pairs=10), dict(values=41)]:
        with pytest.raises(ValueError):
            check_plant({**charge, **delta}, 40, False)
    flag = comparison(a.isfinite(), b.isfinite())
    check_plant(flag, 40, True)
    with pytest.raises(ValueError):
        check_plant(charge, 40, True)


def test_no_joint_finite_positions_remain_undefined():
    from scripts.summarize_wave10_actuation import check_counter, check_plant
    x = torch.full((3, 1, 8), torch.nan)
    d = differences(x, x)
    check_counter(d, 3)
    p = comparison(x, x)
    check_plant(p, 24, False)
    assert p["max_abs"] is None and d["max_abs"] is None
    with pytest.raises(ValueError):
        check_counter({**d, "max_abs": 0}, 3)
    with pytest.raises(ValueError):
        check_plant({**p, "max_abs": 0}, 24, False)
