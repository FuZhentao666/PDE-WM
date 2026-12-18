"""Cross-check the independent ControlGym analysis with artificial trajectories."""
import numpy as np
import pytest

from pde_wm.wave10.study import write_csv
from scripts import check_wave10_cg_signs as separate
from scripts import export_wave10_cg_blocks as export
from scripts import summarize_wave10_cg_blocks as study


def data(x=.8, n=9):
    a = np.linspace(.95, 1.05, n)
    d = dict(raw_cost=(x*a).tolist(), zero_cost=a.tolist(), native_cost=(2*x*a).tolist(),
             zero_native=(2*a).tolist(), effort_cost=[0.]*n, field_cost=(x*a).tolist(),
             gain_pct=[100*(1.-x)]*n, saturation=[0.]*n, first_module=["ok"]*n)
    for k in ("physical_failure", "latent_failure", "truncated", "zero_truncated", "zero_failure"):
        d[k] = [False]*n
    for k in ("first_invalid", "first_latent", "first_physical"):
        d[k] = [-1]*n
    return d


def panel(d, name):
    return study.result({"by_horizon": {"100": d}}, 100, "project", name)


def test_new_configuration_binds_all_jobs():
    groups, proof = export.registry()
    assert set(groups) == set(separate.ENVS)
    assert {len(v) for v in groups.values()} == {704}
    assert proof["config_sha256"] == separate.ASSIGNMENT
    assert set(separate.PAIRS) == set(study.PAIRS) and len(separate.ACTIVE) == 12


def test_mismatched_origin_rejected():
    x, y = data(), data(.95)
    y["zero_cost"][0] = 0.
    with pytest.raises(ValueError, match="Zero mismatch"):
        separate.score(x, y)
    with pytest.raises(ValueError, match="Unpaired"):
        study.comparison(panel(x, "ph"), panel(y, "linear"))


def test_missingness_and_output_flags():
    x, y = data(), data(.98)
    x["first_latent"][0] = 12
    x["latent_failure"][0] = True
    r = panel(x, "half.fir")
    assert r["metrics"]["output"] == 1/9 and r["metrics"]["latent"] is None
    assert not r["common"].any() and r["failure"].sum() == 1
    gain, bad, all_bad = separate.score(x, y)
    assert gain == pytest.approx(18) and bad == 0 and all_bad == 1
    x["raw_cost"][1] = x["gain_pct"][1] = None
    x["first_invalid"][1] = 74
    x["first_module"][1] = "solver"
    assert separate.score(x, y) == (None, 1, 2)
    r = panel(x, "half.fir")
    assert r["metrics"]["gain"] is None and r["metrics"]["cvar10"] is None
    assert r["metrics"]["adverse"] == 1/9 and r["metrics"]["common"] == 1/9


def test_both_directions_and_ties():
    base = {name:data() for name in separate.ACTIVE}
    base["ph"]["first_physical"][1] = 2
    base["ph"]["physical_failure"][1] = True
    label = next(iter(separate.LABELS.items()))
    ds, t = label
    bank = {a:panel(r, a) for a, r in base.items()}
    bank["zero"] = panel(base["linear"], "zero")
    events = list(study.events("cg_ac", ds, t, bank))
    assert len(events) == 18 and sum(r["win"] for r in events) == 1
    wanted = separate.event_table("cg_ac", {ds:base})
    for r in events:
        actual = tuple(r[k] for k in ("gain_pp", "alarms", "expanded_alarms", "win", "expanded_win"))
        assert actual == wanted["cg_ac", ds, r["first"], r["second"]]


def test_boundary_and_independent_exact_recount(tmp_path):
    votes, shadow = [], {}
    for e in separate.ENVS:
        for i, (d, t) in enumerate(separate.LABELS.items()):
            base = {a:data() for a in separate.ACTIVE}
            base["ph"] = data(.7 if i < 26 else .9)
            base["half.direct"] = data(.95 if i < 25 else 1.01)
            base["half.fir"] = data(.5)
            bank = {a:panel(r, a) for a, r in base.items()}
            bank["zero"] = panel(base["linear"], "zero")
            votes.extend(study.events(e, d, t, bank))
            shadow.update(separate.event_table(e, {d:base}))
    rows = list(study.decisions(votes))
    assert len(rows) == 54 and len(votes) == 1728
    assert {r["wins"] for r in rows if r["passes"]} == {26, 32}
    assert all(r["adjusted"] > .05 for r in rows if r["wins"] == 25)
    write_csv(tmp_path/"events.csv", votes)
    write_csv(tmp_path/"sign_tests.csv", rows)
    assert separate.verify_tables(tmp_path, shadow)["passed"] == sum(r["passes"] for r in rows)
    rows[1]["adjusted"] += .0001
    write_csv(tmp_path/"sign_tests.csv", rows)
    with pytest.raises(ValueError, match="decision"):
        separate.verify_tables(tmp_path, shadow)
    with pytest.raises(ValueError, match="Missing"):
        list(study.decisions(votes[1:]))
