"""No development or confirmation samples are used in unit tests."""
import pytest
import torch

from pde_wm import wave10_risk_scan as s
from pde_wm.wave10 import common, fir, physical, teaching


def get_physics(env):
    _, _, _, count, sd = s.g.V.PHYSICS[env]
    meta = dict(env="ns2d_"+env+"_switch", spatial_dim=2, spatial_shape=(64,64),
                num_sensors=count, noise_std=sd)
    op = common.environment(meta)
    return meta, op, physical.maps(op)[0]


@pytest.mark.parametrize("env", ["jets", "turb"])
def test_schedules_and_shift(env):
    meta, _, q = get_physics(env)
    loc = s.sites(meta)
    a = s.geometry(loc, q)
    U, W, L = a["design"], a["weights"], a["task"]
    assert U.shape == (2 * meta["num_sensors"], 4)
    r = torch.Generator().manual_seed(1358)
    c = torch.randn(5, 3, 4, dtype=torch.float64, generator=r)
    v, target = c @ U.T, c @ L
    m = s.stale(v, target, W)
    J = torch.diag(c.new_tensor([1, -1, 1, -1]))
    expected = ((c[1:]-c[:-1]) @ J @ L).square().mean(-1)/4
    torch.testing.assert_close(m["penalty"][0], expected)
    assert m["penalty"][1].abs().max() < 1.e-24
    # Out-of-span variation can make the claimed ordering fail.
    flip = torch.where(s.partitions(v)[1], 1., -1.)
    alt = torch.stack([torch.zeros_like(v[0]), v[0]*flip])
    n = s.stale(alt, torch.zeros_like(target[:2]), W)
    assert (n["penalty"][1] > n["penalty"][0]).all()
    torch.testing.assert_close(n["penalty"][1, 0], .25*target[0].square().mean(-1))
    loc["mixed0"] = loc["sin"]
    with pytest.raises(AssertionError):
        s.geometry(loc, q)


def train_example():
    gen = torch.Generator().manual_seed(819)
    def x(*shape):
        return torch.randn(*shape, generator=gen)
    z = dict(clean=x(4, 18, 16), work=x(4, 18, 8), action=x(4, 17, 8),
             valid=torch.ones(4,18,dtype=torch.bool))
    z["valid"][1, 15:] = False
    z["clean"][1, 15:] = torch.nan
    return z, x(4, 18, 16)


def test_fit_and_validity():
    z, a = train_example()
    level = z["clean"][z["valid"]].square().mean().sqrt()
    a0, b0 = fir.fit(z, .02)
    h, q = s.alternate(z, z["clean"], .02, level)
    assert b0 == q
    for k, w in h.state_dict().items():
        assert torch.equal(w, a0.state_dict()[k])
    z["clean"][0, 3] = torch.nan
    with pytest.raises(FloatingPointError):
        s.alternate(z, a, .02, level)
    z["valid"][0, 3] = False
    with pytest.raises(AssertionError):
        s.alternate(z, a, .02, level)


def test_history():
    z, a = train_example()
    u, b = z["action"], z["clean"]
    x = s.lagged(b, a, u, torch.tensor(2.)).view(4, 18, 8, 25)
    for t in range(18):
        for j in range(8):
            frame, row = t-j, x[0, t, 7-j]
            if frame < 0:
                assert not row.any()
            else:
                reference = b if j%2 == 0 else a
                assert torch.equal(row[:16], reference[0, frame]/2) and row[16] == 1.
                assert torch.equal(row[17:], 3*u[0, frame-1].double() if frame else torch.zeros(8))
    for k, sites in s.SCAN.items():
        for t in range(10):
            h, m = s.policy(k, t)
            assert s.SCAN[h] == (sites[t%2], sites[(t+1)%2]) and m == sites[t%2]


def test_independent_clock():
    meta, pde, q = get_physics("jets")
    c = dict(env="jets", initial=330196010, noise=350196033, n=2, start=4, horizon=4,
             bank_n=64, bank_horizon=500, variant="base", arms=list(s.SCHEDULE))
    header = dict(sites=teaching.layout(meta), readout=q, curls=pde.ctrl_curls)
    coord = s.sites(meta)
    coord["task"] = header["sites"]
    model = dict(header=header, sites=coord)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(126)
        for k in s.SCHEDULE:
            net = fir.FIR(36)
            net.weight.normal_(0., .003)
            model[k] = net.state_dict()
    data = s.g.physical_inputs(c, header)
    op, w, force, maps, sites, eps, info = data
    out = s.simulate(c, model, data)
    assert s.audit(c, out)["periods"] == 80
    other = force.clone()
    other[1:] *= -1
    alt = s.simulate(c, model, (op, w, other, maps, sites, eps, info))
    assert torch.equal(out["executed"][:2], alt["executed"][:2])
    # Explicit lag vector from the same single trajectory, no use of the online memory routine.
    choice = c["arms"].index("interlace_rev")
    previous, z = torch.zeros(2, 8), torch.zeros(2, fir.TAPS, 80)
    for t in range(4):
        m = coord[("mixed1", "mixed0")[t%2]]
        y = op.physical(w).float()[:, m[:, 0], m[:, 1]] + eps[t]
        z = z.roll(-1, 1)
        z[:, -1] = torch.cat([y, torch.ones_like(y), 3*previous], 1)
        weight = model[("interlace_rev", "interlace")[t%2]]["weight"]
        previous = -.25 * (z.flatten(1) @ weight).clamp(-1.2, 1.2)
        torch.testing.assert_close(previous, out["executed"][t, choice].float())
        src = force[t] + s.g.S.linear_combination(previous.double(), maps, 64)
        w = s.g.advance(op, w, src, info["solver"]["substeps"])
        bill = op.energy(w)[0] + .01*previous.double().square().mean(-1)
        torch.testing.assert_close(bill, out["cost"][t, choice])
    out["executed"][1, 0, 0, 0] += .1
    with pytest.raises(AssertionError):
        s.audit(c, out)
