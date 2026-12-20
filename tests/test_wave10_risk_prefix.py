"""Synthetic-only tests of the projected prefix and grouped evaluation contract."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_prefix as f
from pde_wm import wave10_risk_forecast as old
from pde_wm import wave10_risk_phase as phase


def _training(fits=(0, 1)):
    return [c for c in f.config("factors") if c["env"] == "turb" and c["fit"] in fits]


def _panel(c, seed=31):
    rng = np.random.default_rng(seed)
    n = c["n"]
    count = 16 if c["env"] == "turb" else 36
    y = rng.normal(size=(500, n, count)).astype(np.float32)
    mag = rng.uniform(.4, 1.6, n)
    y[:50] *= mag[:, None]
    executed = rng.normal(0., .04, (500, n, 8)).astype(np.float32)
    accepted = rng.random((500, n)) < .72
    accepted[:, 0] = False
    executed *= accepted[..., None]
    free = np.full((500, n), 2.)
    proposed = free+np.where(accepted, -.01, .01)
    cost = np.where(accepted, proposed, free)
    prefix = np.where(np.arange(n) % 2, -.03, .03)
    excess = mag-1.+.2*rng.standard_normal(n)
    excess[:3] = [.4, -.3, .2]
    zero = cost.copy()
    zero[:50] -= prefix/50
    zero[50:] -= (excess-prefix)/450
    a = dict(y=y, executed=executed, zero=zero, cost=cost, initial_free=free,
             proposed=proposed, accepted=accepted)
    a.update({k: np.zeros_like(accepted) for k in ("bad", "latent", "physical", "reference")})
    return {k: torch.from_numpy(v) for k, v in a.items()}


def _held():
    c = dict(_training((2,))[0], n=8)
    return c, _panel(c, seed=88)


@pytest.fixture(scope="module")
def model():
    return f.fit([(c, _panel(c, seed=97+i)) for i, c in enumerate(_training())])


@pytest.mark.parametrize("p,side", [(20, 4), (50, 6)])
def test_additive_projection_and_work_identity(p, side):
    v = np.arange(side, dtype=float)
    spatial = (v[:, None]-2.*v[None, :]).reshape(1, 1, -1)
    t = np.arange(p)[:, None, None]
    y = t*spatial
    z = np.zeros((p, 1, 8))
    feature = f._causal(y, z)[-1][0]
    rms = np.sqrt((spatial**2).mean())
    np.testing.assert_allclose(feature[3:], [rms, rms, 1., (p-4)*.5*rms**2])
    # A variable amplitude with constant direction still has unit coherence.
    accelerating = f._causal(t*t*spatial, z)[-1][0]
    assert accelerating[5] == pytest.approx(1.) and accelerating[4] > accelerating[3]
    reversal = f._causal((t-.5*(p-1))**2*spatial, z)[-1][0]
    assert reversal[5] == pytest.approx(0.)
    assert not f._causal(0.*y, z)[-1].any()
    shifted = np.roll(y.reshape(p, 1, side, side), (1, -1), axis=(2, 3)).reshape(y.shape)
    np.testing.assert_allclose(f._causal(shifted, z)[-1][0], feature)
    w = v-v.mean()
    fluctuation = t**2*(w[:, None]*w[None, :]).reshape(spatial.shape)
    np.testing.assert_allclose(f._project(y+fluctuation), y, atol=1.e-12)
    direct = f._causal(y+fluctuation, z)
    np.testing.assert_allclose(direct[-1][0, 3:], feature[3:])
    assert not np.allclose(direct[-2][0, 3:], feature[3:])
    with pytest.raises(ValueError, match="square"):
        f._project(y[..., :-1])


def test_contract_and_raw_unit_interpretation(model, tmp_path):
    c, a = _held()
    r = f.evaluate(model, c, a)
    assert r["fit_blocks"] == 2 and r["fit_size"] == 768 and r["fit_starts"] == 128
    assert r["pred"].shape == r["prob"].shape == (4, 7, 8)
    assert r["metrics"].shape == r["conditional"].shape == (4, 7, len(f.METRICS))
    assert r["calibration"].shape == (4, 7, 10, 3)
    assert not r["fit_invalid"].any() and not r["fit_failed"].any()
    assert r["event"][0, :3].tolist() == [1, 0, 1]
    assert r["event"][2, :3].tolist() == [0, 0, 1]
    assert r["subset"][:, :3].tolist() == [[0., 1., 0.]]*4
    j = f.METHODS.index(f.PRIMARY)
    for i in range(4):
        x = np.column_stack((np.ones(c["n"]), r["features"][i % 2]))
        excess, logit = r["coefficients"][i] @ x.T
        np.testing.assert_allclose(excess, r["pred"][i, j], atol=1.e-12)
        np.testing.assert_allclose(1./(1.+np.exp(-logit)), r["prob"][i, j], atol=1.e-12)
    path = tmp_path/"results.npz"
    np.savez(path, **r)
    with np.load(path, allow_pickle=False) as data:
        for key, value in r.items():
            assert value.dtype.kind in "fiub"
            np.testing.assert_array_equal(data[key], value)


@pytest.mark.parametrize("p", [20, 50])
def test_future_perturbation_does_not_change_scores(model, p):
    c, a = _held()
    rows = [f.TASKS.index(k+str(p)) for k in ("loss", "reversal")]
    before = f.evaluate(model, c, a)
    for k in ("y", "executed"):
        a[k][p:] = torch.nan
    a["zero"][p:] *= 50
    a["bad"][p:] = True
    a["accepted"][p:] = ~a["accepted"][p:]
    a["physical"][p:] = True
    after = f.evaluate(model, c, a)
    for k in ("pred", "prob"):
        np.testing.assert_array_equal(before[k][rows], after[k][rows])
    assert not after["valid"].any()
    assert np.isnan(after["metrics"][rows, :, f.METRICS.index("brier")]).all()
    a["executed"][p-1] += .15
    used = f.evaluate(model, c, a)
    assert not np.array_equal(used["features"][f.DATES.index(p)],
                              after["features"][f.DATES.index(p)])


def test_no_scenario_privilege_or_test_batch_leakage(model):
    c, a = _held()
    before = f.evaluate(model, c, a)
    for k in ("action", "direction", "branch", "energy", "force", "estimate"):
        a[k] = torch.tensor(float("nan"))
    a["zero"][:50] *= 2
    a["accepted"][:] = False
    a["latent"][:] = True
    a["proposed"][:] += 1.
    shifted = f.evaluate(model, dict(c, variant="phase_hold", viscosity=4., shift=[17, 19]), a)
    for k in ("pred", "prob"):
        np.testing.assert_array_equal(before[k][:, :-1], shifted[k][:, :-1])
    assert not np.array_equal(before["pred"][:, -1], shifted["pred"][:, -1])
    a["y"][:, 1:] += 5.
    a["executed"][:, 1:] *= 3.
    elsewhere = f.evaluate(model, c, a)
    for k in ("pred", "prob"):
        np.testing.assert_array_equal(shifted[k][:, :, 0], elsewhere[k][:, :, 0])


def test_grouped_split_and_refit_ids(model):
    train = _training((0,))
    with pytest.raises(ValueError, match="all six"):
        f.fit([(c, {}) for c in train[:-1]])
    with pytest.raises(ValueError, match="Duplicate"):
        f.fit([(train[0], {})]*2)
    with pytest.raises(ValueError, match="factors"):
        f.fit([(phase.config("transportfit")[0], {})])
    c, a = _held()
    with pytest.raises(ValueError, match="overlap"):
        f.evaluate(model, dict(c, noise=train[0]["noise"]), a)
    with pytest.raises(ValueError, match="entire"):
        f.evaluate(model, dict(c, refit=list(f.v.SOURCES[0])), a)
    c2 = dict(phase.config("transportfit")[0], n=c["n"])
    result = f.evaluate(model, c2, a)
    np.testing.assert_array_equal(result["pred"], f.evaluate(model, c, a)["pred"])


def test_original_label_and_conditional_convention(model):
    c, a = _held()
    r = f.evaluate(model, c, a)
    arrays = {k: np.asarray(x) for k, x in a.items()}
    arrays["action"] = np.zeros((500, c["n"], 8))
    arrays["branch"] = np.zeros((3, 500, 5, c["n"], 3))
    truth = old._truth(c, arrays)
    for key in ("loss", "event", "subset"):
        np.testing.assert_array_equal(r[key], truth[key][3:7])
    a["zero"][:] = a["cost"]
    empty = f.evaluate(model, c, a)
    assert (empty["conditional"][..., 0] == 0).all()
    assert np.isnan(empty["metrics"][..., f.METRICS.index("auprc")]).all()
    assert np.isfinite(empty["metrics"][..., f.METRICS.index("brier")]).all()


def test_separate_environments_and_one_class_training():
    cases = []
    for i, c in enumerate(f.config("factors")):
        if c["fit"] == 0:
            a = _panel(c, seed=1100+i)
            if c["env"] == "jets":
                a["zero"][:] = a["cost"]+.01
            cases.append((c, a))
    model = f.fit(reversed(cases))
    c = dict(next(x for x in f.config("factors") if x["env"] == "jets" and x["fit"] == 1), n=6)
    scored = f.evaluate(model, c, _panel(c))
    assert (scored["constant_prob"] == 0).all()
    assert not scored["prob"].any() and np.isnan(scored["coefficients"][:, 1]).all()
    assert np.isfinite(scored["metrics"][..., f.METRICS.index("brier")]).all()
    other = f.evaluate(model, *_held())
    assert (other["constant_prob"] < 0.).all()
    assert other["fit_size"] == scored["fit_size"] == 384


def test_no_partial_fit_after_invalid_inputs():
    train = [(c, _panel(c, seed=930+i)) for i, c in enumerate(_training((0,)))]
    train[1][1]["y"][49, 7, 1] = torch.nan
    result = f.evaluate(f.fit(train), *_held())
    primary = f.METHODS.index(f.PRIMARY)
    assert result["fit_invalid"][:, primary].tolist() == [0, 1, 0, 1]
    assert np.isnan(result["prob"][1, primary]).all()
    assert np.isfinite(result["prob"][1, 0]).all()
    assert result["metrics"][1, primary, f.METRICS.index("invalid")] == 8
