"""No external weights or study outcomes are needed for these trajectory checks."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_coverage as cov
from pde_wm import wave10_risk_control as control
from pde_wm import wave10_risk_panels as panel
from pde_wm import wave10_risk_predict as prediction


class _Reader:
    def update(self, t, y, mask, prev):
        self.memory = [y]
        return y, (.8*y+.2*prev[:, :1]).expand(-1, 8)


class _Op:
    weight = .5

    def physical(self, state):
        return state.real

    def energy(self, state):
        return .5*state.abs().square().sum((-2, -1)), None


class _Toy:
    def __init__(self, c, device):
        n, h = self.n, self.h = c["n"], c["horizon"]
        self.g, self.env, self.info = 64, c["env"], {}
        self.proof = {"starts": [f"held{i}" for i in range(n)]}
        self.op = _Op()
        self.init = torch.linspace(1., 1.12, n, dtype=torch.float64)[:, None, None].to(torch.complex128)
        self.initial = self.op.energy(self.init)[0]
        self.noise = torch.zeros(h, n, 1)
        self.sites = torch.tensor([[0, 0]])
        self.scales = torch.tensor(panel.SCALES, dtype=torch.float64)
        self.readers = {c["proposal"]: _Reader()}
        self.force = torch.full((h, n, 1, 1), .03, dtype=torch.complex128)
        if "change_at" in c:
            self.force[c["change_at"]:] = -.5

    def force_action(self, u):
        return u.reshape(-1, 8)[:, :1, None].to(torch.complex128)

    def advance(self, w, f):
        return .97*w+.2*f


def _setup(monkeypatch, q=.03, steep=False):
    def model(x, u):
        a = u[..., 0]
        return a.square()+(.2 if not steep else 20.)*a
    def load(*args, **kwargs):
        return {"ridge": model}, {"ridge_size": q}, {}
    monkeypatch.setattr(panel, "Panel", _Toy)
    monkeypatch.setattr(cov, "_get_models", load)
    monkeypatch.setattr(cov.heads, "restore", load)
    return dict(cov.config("covtrial")[0], max_batch=20)


def _independent(c, r):
    """Enumerate every pulse separately with a scalar recurrence and direct costs."""
    p = _Toy(c, "cpu")
    w = np.broadcast_to(p.init.real.numpy().ravel(), (3, c["n"])).copy()
    h = c["horizon"]
    f = p.force.real.numpy().reshape(h, c["n"])
    for t in range(h):
        menu = r["proposal"][t, ..., 0].numpy()[..., None]*np.array(panel.SCALES)
        trial = np.broadcast_to(w[..., None], menu.shape).copy()
        excess = .01*menu**2  # eight identical components
        for j in range(t, h):
            trial = .97*trial+.2*(f[j, :, None]+(menu if t == j else 0.))
            energy = .5*trial**2
            excess += energy-energy[..., :1]
            if j == t:
                np.testing.assert_allclose(excess, -r["S"][t].numpy(), atol=2.e-14)
                np.testing.assert_allclose(energy, r["local"][t].numpy(), atol=2.e-14)
        np.testing.assert_allclose(excess, r["D"][t].numpy(), atol=1.e-13)
        w = .97*w+.2*(f[t]+r["action"][t, ..., 0].numpy())


def test_assignments_are_paired_and_disjoint():
    trials, actual = map(cov.config, ("covtrial", "coverage"))
    assert len(trials) == 6 and len(actual) == 18
    assert not {x["initial"] for x in trials}.intersection(x["initial"] for x in actual)
    assert len({(x["env"], x["fit"], x["variant"], x["proposal"]) for x in actual}) == 18
    for j in range(3):
        group = [x for x in actual if x["fit"] == j and x["env"] == "turb"]
        assert len({(x["initial"], x["noise"]) for x in group}) == 1
    assert len({x["initial"] for x in actual}) == 6
    assert all(x["stage"] == "coverage" and x["arms"] == list(cov.ARMS) for x in trials+actual)
    with pytest.raises(ValueError):
        cov.config("calib")


def test_real_frozen_head_and_calibration_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "Panel", _Toy)
    rng = np.random.default_rng(570)
    x = rng.normal(size=(24, 45))
    u = rng.normal(size=(24, 1, 8))*.1*np.array(panel.SCALES)[None, :, None]
    fit = prediction.fit_net(x, u, u[..., 0], components=4)
    tag = "turb_contrast"
    path = tmp_path/(tag+"_ridge.npz")
    np.savez(path, **fit.state_dict())
    manifest = {tag: dict(weights=dict(ridge=cov.heads.sha(path)), starts=[f"train{i}" for i in range(192)])}
    model_path = tmp_path/"models.json"
    model_path.write_text(json.dumps(manifest))
    ids = np.tile(np.arange(192), 13)
    labels = np.zeros((len(ids), 5))
    cert = prediction.calibrate(labels, labels, ids, alpha=.1)
    info = {tag: dict(starts=[f"cal{i}" for i in range(192)], models=cov.heads.sha(model_path),
                      estimates=dict(ridge_size=cert))}
    calibration = tmp_path/"calibration.json"
    calibration.write_text(json.dumps(info))
    c = dict(cov.config("covtrial")[0], models=str(tmp_path))
    r, meta = cov.execute(c, device="cpu")
    assert meta["estimates"]["certificate"]["rank"] == 174
    assert torch.equal(r["gate_code"], r["bare_code"])
    assert torch.equal(r["upper"], r["pred"])
    menu = r["proposal"][:, :, :, None]*torch.tensor(panel.SCALES)[:, None]
    expected = fit.predict(r["x"].reshape(-1, 45), menu.reshape(-1, 5, 8))
    np.testing.assert_allclose(r["pred"].reshape(-1, 5).numpy(), expected, atol=2.e-12)
    info[tag]["starts"][0] = "held0"
    calibration.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Repeated"):
        cov.execute(c, device="cpu")


def test_independent_all_dates_and_original_loop(monkeypatch):
    c = _setup(monkeypatch)
    r, report = cov.execute(c, "cpu")
    _independent(c, r)
    json.dumps(report, allow_nan=False)
    assert report["period_steps"] == 5080 and report["dates"] == [1, 20]
    assert r["D"].shape == (20, 3, 2, 5)
    assert torch.equal(r["snapshots"]["D"], r["D"][[0, 19]])
    actual, _ = control.execute(c, "cpu")
    for k in ("code", "action", "proposal", "y", "fee", "energy", "cost", "zero", "bad"):
        torch.testing.assert_close(r[k], actual[k], atol=1.e-13, rtol=1.e-12)
    assert not torch.equal(r["code"][:, 1], r["code"][:, 2])
    assert not torch.allclose(r["pairs"]["offline_D"], r["pairs"]["closed_D"])
    torch.testing.assert_close(r["stats"]["signed"], r["stats"]["sum_D"])
    assert (r["stats"]["slack"] > -1.e-12).all()
    # A fresh group of four slots can itself straddle multiple integration chunks.
    second, _ = cov.execute(dict(c, max_batch=1024), "cpu")
    for k in ("D", "S", "T", "cost", "upper", "y"):
        torch.testing.assert_close(second[k], r[k], rtol=0., atol=0.)


def test_spectral_flow_matches_independent_explicit_pulses(monkeypatch):
    c = _setup(monkeypatch)
    c.update(max_batch=112, n=1)

    class _Flow(_Toy):
        def __init__(self, c, device):
            super().__init__(c, device)
            self.op = panel.r.Flow(dict(grid=64, cutoff=21, reynolds=200., dt=.004), device, "base")
            source = panel.s.forcing_basis()
            self.maps = panel.s.spatial_map(.1*source.repeat(2, 1, 1), 64, device)
            self.init = panel.s.embed(.08*source[:1], 64)
            self.initial = self.op.energy(self.init)[0]
            self.force = panel.s.embed(.03*source[:1], 64)[None].repeat(20, 1, 1, 1)

        def advance(self, w, f):
            return self.op.step(w, f)

        def force_action(self, u):
            return panel.s.linear_combination(u.reshape(-1, 8), self.maps, 64)

    monkeypatch.setattr(panel, "Panel", _Flow)
    r, _ = cov.execute(c, "cpu")
    original, _ = control.execute(c, "cpu")
    torch.testing.assert_close(original["action"], r["action"])
    torch.testing.assert_close(original["energy"], r["energy"], atol=1.e-11, rtol=1.e-10)
    # Independently replay all five first pulses with the original label code.
    p = _Flow(c, "cpu")
    current = p.init.repeat(5, 1, 1)
    u = r["proposal"][0, 0, 0]*p.scales[:, None]
    delta = torch.zeros(5, dtype=torch.float64)
    for t in range(20):
        f = p.force[t].repeat(5, 1, 1)
        if not t:
            f += p.force_action(u)
        current = p.advance(current, f)
        delta += panel.labels(p.op, current[None, :, None])[0, :, 0, :2].sum(-1)
    torch.testing.assert_close(delta+.01*u.square().mean(-1), r["D"][0, 0, 0], atol=1.e-11, rtol=1.e-10)


def test_future_changes_labels_never_scores(monkeypatch):
    c = _setup(monkeypatch)
    r, _ = cov.execute(c, "cpu")
    changed, _ = cov.execute(dict(c, change_at=12), "cpu")
    for k in ("y", "proposal", "action", "x", "pred", "upper", "S", "code"):
        torch.testing.assert_close(r[k][:12], changed[k][:12], atol=0., rtol=0.)
    assert not torch.equal(r["D"][:12], changed["D"][:12])


def test_h500_miss_outside_designated_dates(monkeypatch):
    c = _setup(monkeypatch, q=1.e6)
    c.update(n=1, horizon=500, max_batch=2048)
    r, report = cov.execute(c, "cpu")
    assert report["period_steps"] == 1503500 and report["dates"] == list(panel.DATES)
    assert r["stats"]["all_rejected"][2].all()
    assert r["coverage"]["full"]["simultaneous"].all()
    assert not r["T"][-1].any()
    # One counterfactual, unselected raw-history candidate at decision 7 fails.
    slot = (6, 0, 0, 1)
    r["D"][slot] = r["upper"][slot]+.5
    r["T"][slot] = r["D"][slot]+r["S"][slot]
    out = cov.audit(c, r)["arrays"]["coverage"]
    assert out["single"]["simultaneous"].all() and out["dates"]["simultaneous"].all()
    assert not out["full"]["simultaneous"][0, 0]
    assert out["full"]["first_miss"][0, 0] == 7 and out["full"]["selected"][0, 0]
    assert out["full"]["pointwise"][0, 0] == pytest.approx(1.-1./2500)
    assert out["full"]["nonzero_slots"][0, 0] == pytest.approx(1.-1./2000)


def test_unbounded_calibration_and_full_abstention(monkeypatch):
    c = _setup(monkeypatch, q=float("inf"))
    r, report = cov.execute(c, "cpu")
    json.dumps(report, allow_nan=False)
    assert not report["finite_margin"]
    assert not r["code"][:, 2].any() and not r["action"][:, 2].any()
    assert r["stats"]["all_rejected"][2].all() and r["coverage"]["full"]["simultaneous"].all()
    assert not r["stats"]["sum_violation"][2].any()
    torch.testing.assert_close(r["zero"], r["cost"][:, 2], rtol=0., atol=0.)


def test_violations_and_independent_grouped_metric(monkeypatch):
    c = _setup(monkeypatch, q=.001, steep=True)
    r, _ = cov.execute(c, "cpu")
    assert r["stats"]["sum_violation"][2].min() > 0.
    assert (r["stats"]["sum_upper"][2] < 0.).all()
    assert (r["stats"]["limit"][2] >= r["stats"]["signed"][2]-1.e-12).all()
    menu = r["proposal"][:, 2, :, None]*torch.tensor(panel.SCALES)[:, None]
    scale = cov.heads.size(menu, torch.arange(20, 0, -1)[:, None, None])
    metric = prediction.coverage(r["D"][:, 2].transpose(0, 1), r["pred"][:, 2].transpose(0, 1),
                                 np.arange(2), .001, scale=scale.transpose(0, 1))
    full = r["coverage"]["full"]
    assert metric["pointwise"] == pytest.approx(float(full["nonzero_slots"][2].mean()))
    assert metric["simultaneous"] == pytest.approx(float(full["simultaneous"][2].double().mean()))
    assert metric["sum_violation"] == pytest.approx(float(r["stats"]["sum_violation"][2].sum()))


@pytest.mark.parametrize("key,reason", [("code", "applied"), ("fee", "fee"), ("x", "frames"),
                                       ("upper", "scale"), ("positions", "snapshot"),
                                       ("local", "successor")])
def test_corrupted_records_fail(monkeypatch, key, reason):
    c = _setup(monkeypatch)
    r, _ = cov.execute(c, "cpu")
    r[key][0] += 1
    with pytest.raises(ValueError, match=reason):
        cov.audit(c, r)


def test_invalid_label_is_a_miss_and_suppresses_complete_sums(monkeypatch):
    c = _setup(monkeypatch, q=1.e6)
    r, _ = cov.execute(c, "cpu")
    r["T"][6, 2, 1, 4] = r["D"][6, 2, 1, 4] = torch.nan
    out = cov.audit(c, r)
    assert out["results"]["gate"]["invalid_labels"] == 1
    assert out["results"]["gate"]["sum_violation"] is None
    assert out["results"]["gate"]["gain"] == 0.
    assert out["arrays"]["coverage"]["full"]["simultaneous"][2].tolist() == [True, False]
    assert out["arrays"]["coverage"]["dates"]["simultaneous"].all()
    assert not out["arrays"]["pairs"]["valid"][1, 1]
