"""Counterfactuals on matched assignments, including failure and singleton cases."""
from copy import deepcopy

import numpy as np
import pytest

from pde_wm.wave10.statistics import _replicates
from scripts import summarize_wave10_feedback_pair as s


def start(c=1.):
    return dict(cost=[[c]*s.f.N for _ in s.HORIZONS], first_physical=[-1]*s.f.N)


def test_costs_distinguish_alarm_missing_and_denominator():
    z = start()
    c = start(.8)
    c["first_physical"][:2] = [499, 28]
    c["cost"][-1][0] = None
    z["first_physical"][2] = 480
    z["cost"][-1][2] = None
    z["cost"][-1][3] = 0.
    c["cost"][-1][4] = 1.01
    x = s.paths(c, z)
    y = s.endpoints({}, x)
    assert y[0]["gain_pct"] == pytest.approx(20.) and y[0]["adverse"] == 0.
    assert y[1]["physical_count"] == 1 and y[1]["adverse"] == 0.
    assert y[-1]["cost"] is None and y[-1]["gain_pct"] is None
    assert y[-1]["physical_count"] == 2 and y[-1]["invalid_cost_count"] == 1
    assert y[-1]["adverse_count"] == 4 and y[-1]["undefined_gain"] == 3
    c["first_physical"][0] = -1
    with pytest.raises(ValueError):
        s.paths(c, z)


def test_sample_once_per_distinct_start_in_union():
    a = np.array([False, True, True, False])
    b = np.array([True, True, False, False])
    counts = s.split(a, b)
    assert counts == dict(both=1, reference_only=1, online_only=1, neither=1)
    x = {k: {flag: np.tile(a if k == "fir" else b, (5, len(s.labels(k)), 5, 1))
             for flag in s.CHECKS} for k in s.ARMS}
    total = s.union(x)
    assert total["physical"].shape == (5, 5, 4)
    assert total["physical"][0, -1].tolist() == [True, True, True, False]
    assert s.labels("zero") == (0,) and s.labels("fir") == (42,)
    assert len(s.labels("direct")) == 8
    assert s.subset(x["direct"], True)["physical"].shape == (1, 1, 5, 4)


@pytest.mark.parametrize("ntrain", [1, 8])
def test_differences_match_crossed_replicates(ntrain):
    n = 41
    rng = np.random.default_rng(12)
    shape = (5, ntrain, 5, 17)
    x = {k: rng.random(shape) for k in s.MEASURES}
    y = {k: v.copy() for k, v in x.items()}
    y["physical"][:, :, -1] += 1.
    y["gain_pct"] += rng.normal(size=shape)
    y["gain_pct"][0, 0, 0, 0] = np.nan
    result = {(r["horizon"], r["metric"]): r for r in s.differences({}, x, y, n)}
    assert len(result) == 25
    bad = result[20, "gain_pct"]
    assert bad["undefined"] == 1 and bad["delta"] is None and bad["low"] is None and bad["high"] is None
    assert result[500, "physical"]["delta"] == pytest.approx(1.)
    d = y["gain_pct"][:, :, -1]-x["gain_pct"][:, :, -1]
    dist = _replicates(d[..., None], [], n, 20261217)[:, 0]
    ok = result[500, "gain_pct"]
    assert ok["delta"] == pytest.approx(d.mean())
    np.testing.assert_allclose([ok["low"], ok["high"]], np.quantile(dist, [.025, .975]))
    assert result[500, "adverse"]["low"] == 0


def fixture():
    parent = []
    archive = {m: {} for m in s.f.MODES}
    for e in s.TASKS:
        for d in s.DATASETS:
            for label in (42, *s.TRAIN):
                task = f"{e}_{d}_{label}"
                group = ("fir",) if label == 42 else s.ARMS[:3]
                spec = dict(task=task, env=e, dataset=d, seed=label, input_id=0, pair_id=0, zero_id=0)
                rows = {arm: {"id": arm} for arm in ("zero", *group)}
                parent.append((None, spec, rows))
                for m in s.f.MODES:
                    archive[m][task] = dict(data=deepcopy(rows))
    return parent, archive


def test_deduplicate_across_all_repeated_zero_references():
    source, archive = fixture()
    bank = s.bank(source, archive)
    assert len(bank) == 1170 and sum(k[3] == "zero" for k in bank) == 45
    k = "jets_310049_239"
    archive["online"][k]["data"]["zero"]["id"] = 4
    with pytest.raises(ValueError, match="untreated host"):
        s.bank(source, archive)
    archive["fixed"][k]["data"]["zero"]["id"] = 4
    with pytest.raises(ValueError, match="changed untreated"):
        s.bank(source, archive)


def test_early_subset_cannot_be_counted_as_independent():
    one = dict(environment="turb", horizon=500, scope="pilot", reference="fixed", paths=256)
    expected = dict(contrast=(28, 28), state=(55, 53), direct=(22, 22), fir=(33, 31), zero=(0, 0),
                    any_control=(117, 113))
    rows = [dict(**one, arm=k, event=t, reference_only=j-1 if j else 0, both=int(bool(j)))
            for k, v in expected.items() for t, j in zip(s.CHECKS, v)]
    s.check_motivating(rows)
    rows[-1]["reference_only"] -= 1
    with pytest.raises(ValueError, match="event counts"):
        s.check_motivating(rows)

def test_reporting_checks_every_margin(tmp_path):
    import json
    from scripts.wave10_report_followups import feedback_pair
    path = tmp_path/"feedback_pair"
    path.mkdir()
    source, archive = fixture()
    same = start()
    same["action"] = "0"*64
    bank = {k: same for k in s.bank(source, archive)}
    row = deepcopy(same)
    row["cost"][-1][66] = None
    row["first_physical"][66] = 499
    bank["turb", 310017, 211, "direct", "fixed"] = row
    data = s.tables(bank, 4)
    for name, rows in data.items():
        s.write_csv(path/(name+".csv"), rows)
    meta = dict(panels=135, recomputations=270, bootstrap=20000, seed=20261217,
                distinct_starts_per_task=1280, pilot_included_in_all=True)
    (path/"audit.json").write_text(json.dumps(meta), encoding="ascii")
    text = feedback_pair(tmp_path)
    assert "10240" in text and "四臂并集" in text
    t = data["transitions"]
    clean = next(r for r in t if r["paths"] == 256)
    clean["ok_to_ok"] -= 1
    clean["ok_to_loss"] += 1
    s.write_csv(path/"transitions.csv", t)
    with pytest.raises(ValueError, match="Changed seed totals"):
        feedback_pair(tmp_path)
    clean["ok_to_ok"] += 1
    clean["ok_to_loss"] -= 1
    s.write_csv(path/"transitions.csv", t)
    bad = data["discordance"]
    bad[73]["reference_only"] += 1
    s.write_csv(path/"discordance.csv", bad)
    with pytest.raises(ValueError, match="Pair counts"):
        feedback_pair(tmp_path)
