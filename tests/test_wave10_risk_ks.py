"""KS bridge checks. Synthetic policies never substitute for the archived fits."""
import json

import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_ks as ks
from scripts import analyze_wave10_risk_ks as ana


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_roster_and_noise_match_shard_concatenation():
    a, b = ks.config("kstrial"), ks.config("ksdev")
    assert len(a) == 2 and len(b) == 54
    assert not {x["initial"] for x in a}.intersection(x["initial"] for x in b)
    assert all(x["horizon"] == 20 and x["stage"] == "ks" for x in a)
    assert len(set(x["noise"] for x in b)) == 12
    for env in ks.TASKS:
        for fit in range(3):
            for role in ("train", "dev"):
                rows = [x for x in b if (x["env"], x["fit"], x["role"]) == (env, fit, role)]
                first = rows[0]
                assert sum(x["n"] for x in rows) == 64
                assert first["periods"] == ([20, 50, 250] if env == "ks" else [20, 50])
                assert first["horizon"] == (500 if env == "ks" else 100)
                assert first["clock"] == ("post" if env == "ks" else "pre")
                assert first["backend"] == ("cuda" if env == "ks" else "cpu")
                if env == "cg_ks":
                    assert 428440 < first["initial"] and first["noise"] < 2**32
                whole = ks._noise(dict(first, n=64), 10, .5)
                assert torch.equal(whole, torch.cat([ks._noise(r, 10, .5) for r in rows]))
    with pytest.raises(ValueError):
        ks.config("unknown")


class Scalar:
    """Use eight independent copies. Explicitly different clocks and fees."""
    def __init__(self, native=False):
        self.native = native

    def fork(self):
        return self

    def select(self, other, take):
        pass

    def step(self, x, u, alive, k):
        y = .9*x+u.double()+(-1)**k/10
        if self.native:
            cost = x.square().sum(1) + u.double().square().sum(1)
        else:
            cost = y.square().mean(1) + .01*u.double().square().mean(1)
        return y, cost, torch.zeros_like(alive)


def _proposal(k, y, prev):
    u = -.5*((-1)**k*y[:, :8]+.2*prev).clamp(-1.2, 1.2)
    good = torch.zeros(len(y), dtype=torch.bool)
    return u, good, good


def _sample(native, checked, n=5, h=5, dates=(1, 4, 5), offset=0):
    x = torch.linspace(.1, 1., n*8, dtype=torch.float64).reshape(n, 8)+offset
    noise = torch.zeros(n, h, 8)
    result = ks.rollout(Scalar(native), x, noise, lambda z: z.float(), _proposal, checked, dates)
    return x, result


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("checked", [False, True])
def test_direct_replay_on_reached_states(native, checked):
    dates = [1, 4, 5]
    x, r = _sample(native, checked)
    ks.check(r, dates, native, checked)
    x = x.numpy()
    previous = np.zeros(x.shape, dtype=np.float32)
    for k in range(5):
        candidate = -.5*np.clip((-1)**k*x.astype(np.float32)+.2*previous, -1.2, 1.2)
        np.testing.assert_allclose(r["proposal"][:, k], candidate, rtol=0, atol=2.e-7)
        if k+1 in dates:
            comparison = []
            for a in (r["proposal"][:, k].double().numpy(), np.zeros_like(x)):
                state = x.copy()
                charges = []
                for j in range(k, 5):
                    u = a if j == k else 0*a
                    new = .9*state+u+(-1)**j/10
                    charge = ((state**2).sum(1)+(u**2).sum(1) if native else
                              (new**2).mean(1)+.01*(u**2).mean(1))
                    charges.append(charge)
                    state = new
                comparison.append(np.stack(charges))
            delta = comparison[0]-comparison[1]
            idx = dates.index(k+1)
            for label, truth in (("D", delta.sum(0)), ("S", -delta[:1+int(native)].sum(0)),
                                 ("T", delta[1+int(native):].sum(0))):
                np.testing.assert_allclose(r[label][:, idx], truth, rtol=0, atol=2.e-13)
        previous = r["action"][:, k].numpy()
        x = .9*x + previous.astype(np.float64)+(-1)**k/10
    if native:
        assert not r["T"][:, -2:].any()
        if checked:
            assert not r["take"][:, -1].any()
    assert not r["T"][:, -1].any()
    assert (r["take"][:, 1] == (not checked)).all()
    with pytest.raises(ValueError, match="clock"):
        ks.check(r, dates, not native, checked)
    r["D"][0, 0] += 1
    with pytest.raises(ValueError, match="net"):
        ks.check(r, dates, native, checked)


def test_failed_label_does_not_change_unchecked_controller():
    class Fails(Scalar):
        def step(self, x, u, alive, k):
            y, cost, bad = super().step(x, u, alive, k)
            if k == 0 and not u[0].any():
                bad[0] = True
                cost[0] = torch.nan
                y[0] = torch.nan
            return y, cost, bad

    initial, baseline = _sample(False, False)
    noise = torch.zeros(len(initial), 5, 8)
    for checked in (False, True):
        result = ks.rollout(Fails(), initial, noise, lambda x: x.float(), _proposal,
                            checked, [1, 4, 5])
        ks.check(result, [1, 4, 5], False, checked)
        assert result["branch_failure"][0, 0] == 1
        assert torch.isnan(result["D"][0, 0])
        if checked:
            assert result["first_bad"][0] == 1 and not result["available"][0].any()
            assert result["module"][0, 0] == 7
            data = ks.endpoint(result, baseline, checked, 5)
            assert data["invalid"] == 1 and data["gain"] is None and data["worst_tenth"] is None
        else:
            assert torch.equal(result["action"], baseline["action"])
    assert ks._tail_mean(torch.arange(15, dtype=torch.float64)) == pytest.approx(1/3)


def test_internal_solver_and_observation_clock():
    c = ks.config("kstrial")[0]
    before = torch.random.get_rng_state()
    sim, bank, observe, info = ks.internal_inputs(c, "cpu")
    assert torch.equal(before, torch.random.get_rng_state())
    x = bank["initial"]
    assert x.shape == (8, 128) and x.dtype == torch.float64
    assert info["period"] == .2 and info["burnin"] == 40
    y, mask = sim.pde.observe_sparse(x.float()[:, None], num_sensors=8, noise_std=0,
                                     noise_override=bank["noise"][:, 0])
    assert torch.equal(y, observe(x)+bank["noise"][:, 0]) and mask.all()
    trace = ks.rollout(sim, x, bank["noise"][:, :-1], observe, _proposal, True, c["periods"])
    ks.check(trace, c["periods"], False, True)
    # Restart all histories with their selected commands and use the unwrapped solver.
    for k in range(c["horizon"]):
        x = sim.pde.step(x[:, None], trace["action"][:, k].double())[:, 0]
        assert torch.equal(x.square().mean(1), trace["post"][:, k])


def test_official_controlgym_step_and_replay():
    pytest.importorskip("controlgym")
    from pde_wm.wave10 import external as cg
    from pde_wm import wave10_cg_veto as old
    c = dict(ks.config("kstrial")[1], n=1, horizon=3, periods=[1, 3])
    sim, bank, observe, info = ks.external_inputs(c)
    assert (info["substeps"], info["dt"], info["period"]) == (99, .005, .5)
    old_inputs, obs = old.generate("cg_ks", c["initial"], n=2, h=3)
    assert obs == c["noise"]
    for name in ("reset_seeds", "initial", "noise"):
        assert torch.equal(bank[name], old_inputs[name][:1])
    trace = ks.rollout(sim.fork(), bank["initial"], bank["noise"][:, :-1], observe,
                       _proposal, True, c["periods"])
    ks.check(trace, c["periods"], True, True)
    seed = int(bank["reset_seeds"][0])
    assert ks._replay_native(seed, trace) == 3
    assert sim.episodes[0].step_count == 0
    np.testing.assert_array_equal(bank["initial"][0], sim.episodes[0].state)
    paths = []
    for command in (trace["proposal"][0, 0].double().numpy(), np.zeros(8)):
        ctrl = cg.native("cg_ks", seed)
        ctrl.reset(seed=seed)
        costs = []
        for j in range(3):
            _, reward, done, truncated, _ = ctrl.step(command if j == 0 else np.zeros(8))
            assert not (done or truncated)
            costs.append(-reward)
        paths.append(np.array(costs))
    difference = paths[0]-paths[1]
    assert float(trace["S"][0, 0]) == pytest.approx(-sum(difference[:2]), abs=1.e-10)
    assert float(trace["T"][0, 0]) == pytest.approx(difference[2], abs=1.e-10)
    assert float(trace["D"][0, 0]) == pytest.approx(sum(difference), abs=1.e-10)
    assert float(trace["D"][0, 1]) == pytest.approx(float(trace["proposal"][0, -1].double().square().sum()))


@pytest.mark.parametrize("pulse", [False, True])
def test_future_and_privileged_channels_are_excluded(pulse):
    _, a = _sample(False, True)
    _, z = _sample(False, False)
    old = ana.features(a, z, 4, pulse)
    for key in ("action", "proposal", "sensor"):
        a[key][:, 4:] = float("nan")
    if pulse:
        a["action"][:, 3] = float("nan")
    for key in ("D", "T", "S", "cost", "pre", "post", "local"):
        a[key][:] = torch.nan
    changed = ana.features(a, z, 4, pulse)
    for key in ("sensor_norm", "sensor_history"):
        np.testing.assert_array_equal(old[key], changed[key])
        assert np.isfinite(changed[key]).all()
    assert not np.isfinite(changed["privileged_state"]).any()


def test_disjoint_prediction_blocks_and_undefined_metrics():
    blocks = {}
    dates = [20, 50]
    for fit in range(3):
        for j, role in enumerate(("train", "dev")):
            offset = fit/10+j/100
            x, a = _sample(False, False, n=16, h=60, dates=dates, offset=offset)
            _, b = _sample(False, True, n=16, h=60, dates=dates, offset=offset)
            zero = ks.rollout(Scalar(), x, torch.zeros(16, 60, 8), lambda v: v.float(),
                              None, False, dates)
            arms = dict(zero=zero, contrast_raw=a, contrast_checked=b, fir_raw=a, fir_checked=b)
            blocks["ks", fit, role] = (60, dates, arms)
    summary, predictions = ana.analyze(blocks, [], [], "dev")
    assert len(summary["by_fit"]) == 3 and len(predictions) == 3*4*4
    for row in predictions:
        assert row["fit"] not in row["train"] and len(row["train"]) == 2
    json.dumps([summary, predictions], allow_nan=False)
    task = ana.task(blocks["ks", 0, "train"], "fir_checked", "prefix", 20)
    empty = task[0], -np.ones(16), np.zeros(16)
    report, _ = ana.forecasts([empty], empty)
    assert report["constant"]["auroc"] is report["constant"]["auprc"] is None
    assert report["sensor_history"]["brier"] == 0.
    empty[1][0] = np.nan
    report, _ = ana.forecasts([empty], task)
    assert report["sensor_history"]["mae"] is None
    assert report["sensor_history"]["invalid"] == 16
    with pytest.raises(ValueError, match="endpoint"):
        ana.task(blocks["ks", 0, "train"], "fir_checked", "prefix", 60)


def test_two_complete_receipt_groups_before_any_forecast(monkeypatch):
    from pathlib import Path
    cfg = ks.config("kstrial")
    mock = {}

    def register(c):
        n, h, dates = c["n"], c["horizon"], c["periods"]
        native = c["env"] == "cg_ks"
        x, a = _sample(native, False, n=n, h=h, dates=dates)
        _, b = _sample(native, True, n=n, h=h, dates=dates)
        z = ks.rollout(Scalar(native), x, torch.zeros(n, h, 8),
                       lambda v: v.float(), None, False, dates)
        pack = dict(initial=x, noise=ks._noise(c, 8, .1), start_index=torch.arange(n))
        if native:
            pack["reset_seeds"] = c["initial"]*10000+8000+pack["start_index"]
        for name, row in zip(ks.ARMS, (z, a, b, a, b), strict=True):
            pack.update({name+"."+key: v for key, v in row.items()})
        archive = dict(config_id=ks.cm.ident(c), output=ks.cm.ident(ks.cm.hashes(pack)),
                       inputs=ks.cm.hashes(pack), history=dict(fields=ks.fingerprints(x), overlaps={}),
                       code="test", solver="test", weights=dict(test=True),
                       arms={k: dict(seconds=0) for k in ks.ARMS})
        mock[Path(c["env"])/"attempt_000"] = (archive, pack)
    for c in cfg:
        register(c)
    monkeypatch.setattr(ana.io, "entries", lambda path: [(cfg[0], Path("ks")/"attempt_000", [{}])]
                        if path.name == "kstrial" else [])
    monkeypatch.setattr(ana.io, "records", lambda _: pytest.fail("Incomplete release reached payload"))
    with pytest.raises(ValueError, match="assignment"):
        ana.collect(Path("phase"), "trial")

    def group(path):
        c = cfg[int(path.name == "cgtrial")]
        return [(c, Path(c["env"])/"attempt_000", [{}])]
    monkeypatch.setattr(ana.io, "entries", group)
    monkeypatch.setattr(ana.io, "records", lambda path: mock[path][1])
    monkeypatch.setattr(ana.io, "read", lambda path: mock[path.parent][0])
    release = ana.collect(Path("phase"), "trial")
    report, forecasts = ana.analyze(*release, "trial")
    assert len(report["by_fit"]) == 2 and not forecasts and not report["collisions"]
    json.dumps(report, allow_nan=False)
    mock[Path("ks")/"attempt_000"][1]["zero.cost"][0, 0] += 1.
    with pytest.raises(ValueError, match="digest"):
        ana.collect(Path("phase"), "trial")
