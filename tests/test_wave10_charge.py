"""Exercise the trial selector and time axis without reading assigned outcomes."""
from copy import deepcopy

import pytest
import torch

from pde_wm import wave10_charge as study
from scripts import run_wave10_charge as jobs


class Reader:
    def __init__(self):
        self.past = []

    def update(self, t, y, mask, previous):
        assert len(self.past) == t and mask.eq(1).all()
        self.past.append(previous.clone())
        self.memory = torch.zeros_like(previous)[None]
        return y, y[:, :8]


@pytest.fixture(scope="module")
def fixture():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        bank, _ = study.source.inputs("jets", 820701, 841021, 2, 6)
        r = Reader()
        x = study.simulate(bank, "jets", "low", r, "cpu", False)
        yield bank, r.past, x
    finally:
        torch.set_num_threads(before)


def test_locked_units():
    plan = list(jobs.tasks())
    assert jobs.pins()["jobs"] == len(plan) == 192
    assert {x["block"] for x in plan[:6]} == {0}
    assert len({(x["scheme"], x["env"], x["block"]) for x in plan}) == 192
    assert len({x["ds"] for x in plan}) == len({x["evaluation"] for x in plan}) == 32
    for c in plan:
        i = c["block"]
        assert (c["ds"], c["evaluation"]) == (211615303+509*i, 221619811+509*i)
        assert c["fractions"] == [0, .25, .5, .75, 1.] and c["n"] == 16
        assert c["preview"] == [2, 2, 4, 4]*2 and c["horizon"] == 500
        assert (c["train_ds"], c["seed"]) == study.source.SOURCES[i]
    assert study.offsets(500, "cpu").sum() == 11972


def select(example, k=4, gap=0., bad=False):
    charges = torch.tensor(example, dtype=torch.float64)
    charges[:, k:] = 0.
    penalties = torch.zeros_like(charges[:, 0])
    return study.choices(charges, penalties+gap, penalties, torch.tensor(bad), torch.arange(4) < k)


def test_disjoint_selection_cases():
    # Option 1 wins on the sum even though its second charge is worse.
    # Option 3 has a bad prefix. Option 4 only ties on offset one.
    ex = [[1, 1, 1, 1], [.2, 1.1, .1, .1], [.8, .9, .9, .9],
          [.9, 1.11, .0, .0], [.1, 1., .9, .9]]
    assert [int(q) for q in select(ex)[:2]] == [1, 2]
    assert [int(q) for q in select(ex, 2)[:2]] == [4, 2]
    assert [int(q) for q in select(ex, 1)[:2]] == [4, 4]
    assert [int(q) for q in select(ex, gap=.96)[:2]] == [0, 0]
    ex[1][1] = 1.81
    assert select(ex)[0] == 4
    ex[4][1] = float("nan")
    a, b, bad, _ = select(ex)
    assert a == b == 0 and bad
    assert not select(ex, 1)[2]


def test_smallest_fraction_and_tolerance():
    q = [[1]*4]+[[.75]*4]*4
    assert select(q)[0] == select(q)[1] == 1
    assert select(q, gap=.25-1.e-10)[0] == 0
    near = [[1]*4]+[[.6, 1-1.e-10, .5, .5]]*4
    assert select(near)[0] == 1 and select(near)[1] == 0
    assert select(q, bad=True)[2]


def test_executed_and_independent_recalculation(fixture):
    bank, history, x = fixture
    info = study.audit(x, (1, 2, 4, 6))
    assert info["periods"] == 9*2*6 and info["solver_branches"] == 1172
    for t, lagged in enumerate(history):
        if t == 0:
            assert lagged.eq(0).all()
        else:
            assert torch.equal(lagged, x["executed"][:4, :, t-1].float().reshape(-1, 8))
    for i, name in enumerate(study.ARMS):
        for n in range(2):
            selected = []
            for t in range(6):
                m = min(6-t, study.LENGTHS[i])
                z = x["field"][i, n, t, :, :m].tolist()
                price = .01*sum(u*u for u in x["trial"][i, n, t].tolist())/8
                eligible = {0: sum(z[0])}
                for k in range(1, 5):
                    effort = price*(k/4)**2
                    z[k][0] += effort
                    savings = [a-b for a, b in zip(z[0], z[k], strict=True)]
                    if savings[0] <= float(x["distance"][i, n, t, k])+effort+1e-9*max(1, z[0][0], z[k][0]):
                        continue
                    if any(sum(savings[:j]) <= 1e-9*max(1, sum(z[0][:j]), sum(z[k][:j]))
                           for j in range(2, m+1)):
                        continue
                    if i % 2 and any(savings[j] <= 1e-9*max(1, z[0][j], z[k][j]) for j in range(1, m)):
                        continue
                    eligible[k] = sum(z[k])
                best = min(eligible, key=eligible.get)
                assert best == x["choice"][i, n, t]
                selected.append([a-b for a, b in zip(z[0], z[best], strict=True)])
            for end in (1, 2, 4, 6):
                row = info["rows"][name]["by_horizon"][str(end)]
                expected = sum(sum(v[:end-t]) for t, v in enumerate(selected[:end]))
                assert row["preview"][n] == pytest.approx(expected, abs=1e-12)
                assert row["prefix_bad"][n] == 0
                if i % 2:
                    assert row["individual_bad"][n] == 0


def test_actual_pulse_and_following_zero_actions(fixture):
    bank, _, trace = fixture
    spec = study.source.settings("jets", "low")
    spectral = study.spectral
    op = spectral.FourierFlow(64, 21, spec["reynolds"], spec["dt"], "cpu")
    drives = spectral.spatial_map(spectral.forcing_basis(), 64, "cpu")
    antennas = spectral.spatial_map(bank["jets"], 64, "cpu")
    for i in (2, 7):
        for k in (0, 3):
            x = spectral.embed(bank["initial"], 64)
            for t in range(4):
                f = spectral.linear_combination(bank["drive"][:, t], drives, 64)
                if t == 0:
                    f += spectral.linear_combination(trace["trial"][i, :, 0].double()*(k/4), antennas, 64)
                x = study.ray.advance(op, x, f, spec["substeps"])
                torch.testing.assert_close(op.energy(x)[0], trace["field"][i, :, 0, k, t],
                                           atol=1.e-12, rtol=1.e-11)


@pytest.mark.parametrize("key", ("choice", "executed", "trial", "field", "zero", "invalid"))
def test_corrupt_record(fixture, key):
    x = deepcopy(fixture[2])
    if key == "choice":
        x[key][0, 0, 2] = (x[key][0, 0, 2]+1) % 5
    elif key == "field":
        x[key][1, 0, -1, 2, 1] = 1.
    elif key == "invalid":
        x[key][0, 0, 0] = True
    else:
        x[key].view(-1)[0] += 2.
    with pytest.raises(ValueError):
        study.audit(x, (1, 6))


def test_unusable_counterfactual(fixture):
    x = deepcopy(fixture[2])
    x["field"][2, 0, 2, 3, 3] = torch.nan
    x["choice"][2, 0, 2] = 0
    x["executed"][2, 0, 2] = 0.
    result = study.audit(x, (2, 6))
    assert result["rows"][study.ARMS[2]]["numerical"] == [3, -1]
