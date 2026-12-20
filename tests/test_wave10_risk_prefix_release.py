"""Synthetic receipts, folds and paired scores. No remote or study data."""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import reduce_wave10_risk_prefix as d


def _exit(root, name, text="0 timestamp", revision="9"*40):
    version, group = d.SOURCE[name]
    base = root/"logs"/(version+"_"+group)
    base.parent.mkdir(exist_ok=True)
    base.with_suffix(".exit").write_text(text)
    if name == "lofo":
        revision = d.summary.TRAIN_REVISION
    base.with_suffix(".args").write_text(f"{revision} /x/run.py --version {version} --group {group}")
    plan = root/version/group/"plan.json"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text("{}")


@pytest.mark.parametrize("name", ["phase", "transportfit"])
def test_exit_guard_precedes_plans_and_records(tmp_path, monkeypatch, name):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "entries", lambda *a: pytest.fail("Read unreleased outcomes"))
    _exit(tmp_path, "lofo")
    # Even the training launch receipt must not be opened while a required group is running.
    (tmp_path/"logs/v2b_factors.args").unlink()
    with pytest.raises(ValueError, match="Pending"):
        d.main(name, tmp_path/"out")
    _exit(tmp_path, name, "1 failed")
    with pytest.raises(ValueError, match="Unsuccessful"):
        d.main(name, tmp_path/"out")
    assert not (tmp_path/"out").exists()
    _exit(tmp_path, "lofo")
    _exit(tmp_path, name)
    assert d._released(name)[name]["revision"] == "9"*40
    version, group = d.SOURCE[name]
    (tmp_path/"logs"/f"{version}_{group}.args").write_text("9"*40+" cmd --version v5 --group another")
    with pytest.raises(ValueError, match="receipt"):
        d._released(name)


def _roster(name):
    roster = d.prefix.config("factors") if name == "lofo" else d.phase.config(name)
    proof, inputs = [], []
    for c in roster:
        token = str((c["env"], c["initial"]))
        proof.append(dict(config=c, inputs=token, fit=d.prefix._observer(c),
                          starts=token, projected=token, weights={"contrast": token},
                          hashes={"noise": token}))
        inputs.append(dict(starts={token}, projected={token}, noise=token))
    return [], proof, inputs


def test_phase_only_uses_the_other_two_observers():
    train, phase = _roster("lofo"), _roster("phase")
    folds = d._split(train, phase, "phase")
    assert len(folds) == 6
    for fold in folds:
        assert len(fold["training"]) == 12 and len(fold["testing"]) == 2
        assert not any(train[1][i]["fit"] == fold["fit"] for i in fold["training"])
    old = d._split(train, train, "lofo")
    assert len(old) == 6 and all(len(k["testing"]) == 6 for k in old)
    phase[1][0]["inputs"] = "wrong"
    with pytest.raises(ValueError, match="Unmatched"):
        d._split(train, phase, "phase")


def test_new_observer_gets_three_fit_training_and_disjoint_streams():
    train, held = _roster("lofo"), _roster("transportfit")
    folds = d._split(train, held, "transportfit")
    assert len(folds) == 2
    assert all(len(k["testing"]) == 5 and len(k["training"]) == 18 for k in folds)
    held[2][0]["projected"] = train[2][0]["projected"]
    with pytest.raises(ValueError, match="Overlapping"):
        d._split(train, held, "transportfit")


def _scores(jobs):
    n, m, t = 8, len(d.prefix.METHODS), len(d.prefix.TASKS)
    y = np.tile(np.arange(n) % 2, (len(jobs), t, 1)).astype(float)
    p = np.full((len(jobs), t, m, n), .5)
    # Equal and opposite errors across two paired conditions.
    for i, job in enumerate(jobs):
        left = job["config"]["variant"] == "phase_hold"
        p[i, :, d.PRIMARY] = float(left)
    a = dict(event=y, loss=2*y-1, prob=p, pred=2*p-1,
             metrics=np.zeros((*p.shape[:-1], len(d.prefix.METRICS))),
             features=np.ones((len(jobs), 2, n, len(d.prefix.FEATURES))))
    for k, (task, metric) in enumerate(d.ENDPOINTS):
        j = d.prefix.TASKS.index(task)
        s = (p[:, j]-y[:, j, None])**2 if metric == "brier" else abs(2*(p[:, j]-y[:, j, None]))
        a["metrics"][:, j, :, d.prefix.METRICS.index(metric)] = s.mean(-1)
    return a


def test_pairs_and_observers_never_become_independent_conditions():
    _, jobs, _ = _roster("phase")
    data = _scores(jobs)
    result = d.analyze(data, jobs, repeats=200)
    assert result == d.analyze(data, jobs, repeats=200)
    for env in ("turb", "jets"):
        report = result[env]
        assert report["score"][1][0] == .25 and report["score"][1][d.PRIMARY] == .5
        assert report["delta"][1][0] == -.25 and report["improvement_pct"][1][0] == -100.
        assert report["conditional_delta95"][1][0] == [-.25, -.25]
        assert report["whole_fold_delta95"][1][0] == [-.25, -.25]
        details = report["diagnostics"]
        assert details["centered_brier"][1][d.PRIMARY] == .25
        assert details["rate_error_squared"][1][d.PRIMARY] == .25
        assert details["event_variance"][0] == .25
    data["metrics"][:, 2, :, d.prefix.METRICS.index("brier")] += .02
    with pytest.raises(AssertionError):
        d.analyze(data, jobs, repeats=200)


def test_no_fit_interval_with_one_observer_and_no_survivor_bootstrap():
    loss = np.ones((1, 9, 4, 7))
    loss[..., 0] = 0.
    loss[0, 1, 2, 1] = np.nan
    report = d._json(d._summarize(loss, seed=123, repeats=100))
    assert report["whole_fold_delta95"] is None
    assert report["improvement_pct"][0][0] is None
    assert report["score"][2][1] is None
    assert report["conditional_delta95"][2][1] == [None, None]
    json.dumps(report, allow_nan=False)


def test_seal_payload_and_overwrite_guard(tmp_path, monkeypatch):
    train, test = _roster("lofo"), _roster("transportfit")
    monkeypatch.setattr(d, "_released", lambda group: {"lofo": "lofo", group: group})
    monkeypatch.setattr(d, "_jobs", lambda q: q)
    monkeypatch.setattr(d, "_read_jobs", lambda q: train if q == "lofo" else test)
    monkeypatch.setattr(d, "_evaluate", lambda *args: _scores(test[1]))
    root = tmp_path/"out"
    d.main("transportfit", root)
    manifest = d.read(root/"manifest.json")
    assert manifest["data_sha256"] == d.sha(root/"starts.npz")
    assert manifest["resamples"] == 20000
    assert manifest["analysis"]["turb"]["whole_fold_delta95"] is None
    with np.load(root/"starts.npz", allow_pickle=False) as z:
        assert z["prob"].shape == (10, 4, 7, 8)
    with pytest.raises(FileExistsError):
        d.main("transportfit", root)
