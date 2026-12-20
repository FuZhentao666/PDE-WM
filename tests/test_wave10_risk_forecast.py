"""Synthetic panels only. Neither fitting nor testing needs study outcomes."""
import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_forecast as f


def _panel(group="factors", seed=972, n=8):
    c = f.config(group)[0].copy()
    c["periods"] = list(c["periods"])  # JSON representation
    if group == "factors":
        c["n"] = n
    n, h = c["n"], c["horizon"]
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(h, n, 5))
    direction = rng.normal(size=(h, n, 8))
    u = np.clip(-.25*direction, -.3, .3)
    take = np.ones((h, n), bool)
    if c["policy"] == "veto":
        take[:, 0] = False
        take[10::7, 3] = False
    executed = u*take[..., None]
    energy = 3.+rng.uniform(0., .01, size=(h, n))
    fee = .01*np.mean(executed**2, axis=2)
    cost = energy+fee
    sign = np.where(np.arange(n) % 2, -1., 1.)
    zero = cost-.2*sign/h
    free = cost+.01*take
    proposed = cost+.02*(~take)
    positions = np.array(c["periods"])-1
    branch = np.zeros((len(positions), h, 5, n, 3))
    for k, i in enumerate(positions):
        b = branch[k, i:]
        b[..., 2] = 1.
        b[0, 0, :, 2] = free[i]
        b[0, -1, :, 2] = proposed[i]-.01*np.mean(u[i]**2, axis=1)
        if i+1 < h:
            b[-1, -1, :, 2] += .08*sign
        b[:, -1, :, 1] = .001
        b[..., 0] = b[..., 2]-b[:, :1, :, 2]-b[..., 1]
    flags = np.zeros((h, n), bool)
    data = dict(y=y, estimate=y*2., direction=direction, action=u, executed=executed,
                target=direction+rng.normal(size=u.shape), cost=cost, zero=zero,
                energy=energy, initial_free=free, proposed=proposed, accepted=take, fee=fee,
                positions=positions, branch=branch, bad=flags.copy(), latent=flags.copy(),
                physical=flags.copy(), reference=flags.copy())
    data["latent"][100, 1] = True
    return c, {k: torch.from_numpy(v) for k, v in data.items()}


@pytest.fixture(scope="module")
def model():
    return f.fit([_panel("labels", 14), _panel("valuelabels", 22)])


def _compare(a, b, indices, methods=slice(None)):
    for k in ("pred", "prob"):
        np.testing.assert_array_equal(a[k][indices, methods], b[k][indices, methods])


def test_npz_contract_and_ledger(tmp_path, model):
    c, y = _panel()
    r = f.evaluate(model, c, y)
    t, m = len(f.TASKS), len(f.METHODS)
    assert r["loss"].shape == r["event"].shape == r["subset"].shape == (t, 8)
    assert r["pred"].shape == r["prob"].shape == (t, m, 8)
    assert r["conditional"].shape == r["metrics"].shape == (t, m, len(f.METRICS))
    assert r["calibration"].shape == (t, m, 10, 3)
    assert np.isfinite(r["pred"]).all() and np.isfinite(r["prob"]).all()
    assert not r["fit_invalid"].any() and not r["fit_failed"].any()
    assert r["fit_size"] == 64 and r["fit_veto"] and not r["transfer"]
    assert not y["executed"][19, 0].any() and y["action"][19, 0].any()
    # Full candidate includes its own fee once even when vetoed. Only the
    # terminal successor contributes the .08 tail, at the final time.
    np.testing.assert_allclose(r["loss"][:3, :3], [[.10, -.09, .07]]*3, atol=1.e-12)
    np.testing.assert_allclose(r["loss"][3:, :3], [[.2, -.2, .2]]*6, atol=1.e-12)
    assert r["event"][3, :3].tolist() == [1, 0, 1]
    assert r["event"][5, :3].tolist() == [0, 0, 1]  # no strict local benefit for start zero
    assert r["event"][7, :3].tolist() == [0, 1, 0]
    assert r["valid"].all() and r["alarm"].sum() == 1
    assert r["conditional"][0, 0, 0] == 7 and r["conditional"][3, 0, 0] == 4
    assert r["metrics"][3, 0, f.METRICS.index("brier")] == pytest.approx(.25)
    assert r["metrics"][3, 0, f.METRICS.index("auroc")] == pytest.approx(.5)
    assert r["calibration"][3, 0, :, 0].sum() == 8
    path = tmp_path/"f.npz"
    np.savez(path, **r)
    with np.load(path, allow_pickle=False) as fz:
        for k, v in r.items():
            assert isinstance(v, np.ndarray) and v.dtype.kind in "fiub"
            np.testing.assert_array_equal(fz[k], v)


@pytest.mark.parametrize("t", [20, 50, 250])
def test_no_postdecision_information_on_full_candidate(model, t):
    c, y = _panel()
    before = f.evaluate(model, c, y)
    i, row = t-1, f.TASKS.index(f"d{t}")
    for k in ("y", "estimate", "direction", "action", "target"):
        y[k][t:] *= 13
    for k in ("executed", "energy", "cost", "zero", "proposed", "initial_free"):
        y[k][i:] *= 17
    for k in ("accepted", "physical", "reference", "bad", "latent"):
        y[k][i:] = ~y[k][i:]
    y["branch"].fill_(np.nan)
    y["x"] = torch.full((500, c["n"], 2), float("nan"))
    after = f.evaluate(model, c, y)
    _compare(before, after, row)
    assert np.isnan(after["loss"][row]).all()


@pytest.mark.parametrize("t", [20, 50])
def test_no_future_or_terminal_denominator_in_prefix(model, t):
    c, y = _panel()
    before = f.evaluate(model, c, y)
    rows = [f.TASKS.index(f"{s}{t}") for s in ("loss", "reversal", "failure")]
    for k in ("y", "estimate", "direction", "action", "target", "executed", "energy",
              "initial_free", "proposed", "cost", "zero"):
        y[k][t:] *= 2.
    y["zero"][t:] += 3.
    y["physical"][t:] = True
    y["branch"].fill_(np.nan)
    after = f.evaluate(model, c, y)
    _compare(before, after, rows)
    assert not after["event"][rows[:2]].any() and after["event"][rows[-1]].all()
    assert np.all(before["denominator"] != after["denominator"])


def test_scoped_input_permissions_and_order(model):
    c, y = _panel()
    base = f.evaluate(model, c, y)
    y["executed"][19] = .3
    paid = f.evaluate(model, c, y)
    _compare(base, paid, 0)
    assert not np.array_equal(base["pred"][3, 2], paid["pred"][3, 2])
    y["y"][16] -= 20
    lagged = f.evaluate(model, c, y)
    _compare(paid, lagged, 0, slice(4))
    assert not np.array_equal(paid["pred"][0, 4], lagged["pred"][0, 4])
    for k in ("cost", "energy", "target", "initial_free", "zero"):
        y[k][:20] += 3. if k != "cost" else 5.
    privileged = f.evaluate(model, c, y)
    _compare(lagged, privileged, slice(None), ~np.array(f.PRIVILEGED))
    assert not np.array_equal(lagged["pred"][0, 5:], privileged["pred"][0, 5:])


def test_invariant_to_internal_coordinates_and_training_order():
    a, b = _panel("labels", 11), _panel("labels", 33)
    b = (f.config("labels")[4], b[1])
    c, y = _panel()
    baseline = f.evaluate(f.fit([a, b]), c, y)
    assert baseline["fit_size"] == 128 and baseline["transfer"]
    a[1]["estimate"] = torch.randn(500, 64, 7, generator=torch.Generator().manual_seed(0))
    y["estimate"] *= -2.
    y["x"] = torch.randn(500, 8, 123, generator=torch.Generator().manual_seed(0))
    changed = f.evaluate(f.fit([b, a]), dict(c, refit=[17, 19], variant="layout"), y)
    _compare(baseline, changed, slice(None))


def test_disjoint_assigned_training_paths_only(model):
    c, y = _panel()
    with pytest.raises(ValueError, match="labels"):
        f.fit([(c, y)])
    with pytest.raises(ValueError, match="labels"):
        f.fit([(f.config("calib")[0], y)])
    with pytest.raises(ValueError, match="Duplicate"):
        f.fit([(f.config("labels")[0], y)]*2)
    with pytest.raises(ValueError, match="labels"):
        f.fit([(dict(f.config("labels")[0], variant="layout"), y)])
    with pytest.raises(ValueError, match="overlap"):
        f.evaluate(model, dict(c, noise=f.config("labels")[0]["noise"]), y)
    with pytest.raises(ValueError, match="Wrong environment"):
        f.evaluate(model, dict(c, env="jets"), y)
    y["positions"][0] += 1
    with pytest.raises(ValueError, match="Misaligned"):
        f.evaluate(model, c, y)


def test_fit_nonfinite_disables_whole_head_without_deleting_starts():
    c, y = _panel("labels")
    y["branch"][1, -1, -1, 3, 0] = np.nan
    y["cost"][-1, 5] = np.nan
    y["y"][49, 7, 0] = np.nan
    model = f.fit([(c, y)])
    r = f.evaluate(model, *_panel())
    assert r["transfer"] and not r["fit_veto"] and r["fit_size"] == 64
    assert (r["fit_invalid"][0] == 1).all() and np.isnan(r["pred"][0]).all()
    assert np.isnan(r["prob"][0]).all() and np.isnan(r["pred"][3:]).all()
    assert r["fit_invalid"][1, 1] == 1 and r["fit_invalid"][1, 0] == 0
    assert np.isfinite(r["pred"][1, 0]).all() and np.isnan(r["pred"][1, 1]).all()
    assert r["fit_invalid_loss"][7, 0] == 1 and r["fit_invalid_event"][7, 0] == 0
    assert np.isfinite(r["prob"][7, 0]).all() and np.isfinite(r["metrics"][7, 0, -1])
    assert r["metrics"][0, 0, 1] == 8 and np.isnan(r["metrics"][0, 0, 4])


def test_nonfinite_evaluation_no_survivor_mean(model):
    c, y = _panel()
    y["y"][19, 2] = np.nan
    y["branch"][0, 350, -1, 6, 0] += .01
    y["cost"][-1, 3] = np.nan
    y["zero"][:, 4] = 0.
    r = f.evaluate(model, c, y)
    assert r["pulse_mismatch"][0, 6] and np.isnan(r["loss"][0, 6])
    assert r["metrics"][0, 1, 1] == 2 and np.isnan(r["metrics"][0, 1, 4])
    assert r["metrics"][0, 0, 1] == 1 and r["metrics"][1, 0, 1] == 0
    assert r["valid"].sum() == 6 and r["denominator"][4] == 0
    assert r["metrics"][3, 0, 1] == 2 and np.isnan(r["metrics"][3, 0, 4])
    assert r["event"][7, 3] == r["event"][7, 4] == 1
    assert np.isfinite(r["metrics"][7, 0, -1])
    assert r["subset_unknown"][3] == 1 and np.isnan(r["conditional"][3]).all()


def test_rejection_exactly_zero_and_strict_reversal(model):
    c, y = _panel()
    # Start 3 has many rejections and favorable accepted commands.
    y["zero"][:, 3] = y["cost"][:, 3]-.1/500
    assert not y["accepted"][10, 3]
    y["cost"][10, 3] += 1.e-13
    # A single genuine local loss defeats reversal even with net local savings.
    y["initial_free"][10, 2] = y["cost"][10, 2]-.01
    r = f.evaluate(model, c, y)
    assert r["event"][5, 3] == 1 and r["valid"][3]
    assert r["event"][5, 2] == 0 and r["event"][3, 2] == 1 and r["local_total"][2] > 0
    y["cost"][10, 3] += .01
    corrupt = f.evaluate(model, c, y)
    assert corrupt["feedback_mismatch"][3] and np.isnan(corrupt["event"][5, 3])


def test_empty_stratum_and_no_positive_event(model):
    c, y = _panel()
    y["zero"][:] = y["cost"]
    y["latent"][:] = False
    r = f.evaluate(model, c, y)
    assert r["conditional"][3, 0, 0] == 0
    assert np.isnan(r["conditional"][3, 0, 4])
    for key in ("auroc", "auprc"):
        assert np.isnan(r["metrics"][3:, :, f.METRICS.index(key)]).all()
    assert (r["metrics"][3:, :, f.METRICS.index("base_rate")] == 0).all()
    assert np.isfinite(r["metrics"][3:, :, f.METRICS.index("brier")]).all()
