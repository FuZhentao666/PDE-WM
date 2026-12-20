"""Fresh CPU inputs only. No filesystem access to historical outcomes."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_riccheck as q


def test_roster_pairs_every_fit_at_fixed_physical_and_decision_clocks():
    jobs = q.config("riccheck")
    assert len(jobs) == 12 == len({q.digest(c) for c in jobs})
    assert len(q.config("rictrial")) == 4
    assert all(len(s) == 64 for pair in q.PINS for s in pair)
    for c in jobs + q.config("rictrial"):
        src = q._parents()[c["fit"]]
        assert c["env"] == "jets" and c["stage"] == "riccheck"
        assert c["source_id"] == q.digest(src)
        for k in ("fit", "initial", "noise", "random", "steps", "variant", "proposal"):
            assert c[k] == src[k]
        assert tuple(c["arms"]) == q.ARMS and c["clock"] == 500
        assert (c["n"], c["horizon"]) == ((64, 500) if c in jobs else (16, 20))
        spec = q.settings(c["scheme"])
        assert spec["period"] == .05 == spec["substeps"]*spec["dt"]
        assert spec["grid"] in (64, 128) and spec["substeps"] in (20, 40)
        assert 3*spec["cutoff"] < spec["grid"]
    with pytest.raises(ValueError):
        q.config("other")
    with pytest.raises(ValueError, match="Unregistered"):
        q.execute(dict(jobs[0], noise=161803), "cpu")


def test_lift_preserves_bands_sites_energy_and_command():
    g = torch.Generator().manual_seed(149811)
    x = torch.randn(8, 64, 64, generator=g, dtype=torch.float64)
    box = q.panel.s.project(x)
    low = q.panel.s.embed(box, 64)
    high = q.lift(low, 128)
    assert torch.equal(q.panel.s.embed(box, 128), high)
    fa, fb = [q.panel.r.Flow(q.settings(k), "cpu", "base") for k in ("g64s20", "g128s20")]
    torch.testing.assert_close(fa.physical(low), fb.physical(high)[:, ::2, ::2])
    torch.testing.assert_close(fa.energy(low)[0], fb.energy(high)[0])
    assert not fb.energy(high)[1].any()
    a = torch.randn(5, 8, generator=g, dtype=torch.float64)
    cmd = lambda n: q.panel.s.linear_combination(a, q.panel.s.spatial_map(box, n, "cpu"), n)
    torch.testing.assert_close(q.lift(cmd(64), 128), cmd(128))


class Reader:
    def update(self, t, y, mask, previous):
        z = .01*y[:, :2] + previous[:, :2]*.03
        self.memory = (z,)
        return z, y[:, :8]


def synthetic(monkeypatch, n=2, h=4):
    """Use actual Galerkin solver, with a fresh small anchor and sensor-only reader."""
    anchor = dict(a_lin=.75*torch.eye(2), b_lin=torch.eye(2, 8)*.1, f_lin=torch.tensor([.01, -.01]),
                  pod_basis=64*torch.eye(4096, 2))
    monkeypatch.setattr(q.panel, "load", lambda path: {"anchor": anchor})
    monkeypatch.setattr(q.panel.v, "controllers", lambda *a: (dict(contrast=Reader()), dict(contrast={"state_id": "x"})))
    monkeypatch.setattr(q.control.heads, "restore", lambda *a: ({}, {}, {}))
    src = dict(q._parents()[0], n=n, horizon=h, initial=880023163, noise=880028153, arms=list(reversed(q.ARMS)))
    raw, meta = q.control.execute(src, "cpu")
    return src, raw, meta


def test_stop_distinguishes_finite_alarm_paid_failure_and_bad_decision(monkeypatch):
    src, raw, _ = synthetic(monkeypatch, n=3)
    old = q.extract(src, src, raw)
    old["physical"][1, 0, 0] = True
    old["bad"][2, 0, 0] = True
    old["cost"][2, 0, 0] = torch.nan
    old["solve_bad"][3, 0, 0] = True
    old["y"][3, 0, 0, 0] = torch.nan
    old["y"][1, 1, 1, 0] = torch.inf
    old["solve_bad"][0, 2, 2] = True
    active, strict = q.masks(old)
    assert active[:, 0, 0].tolist() == [1, 1, 1, 0]
    assert strict[:, 0, 0].tolist() == [1, 1, 0, 0]
    assert active[:, 1, 1].tolist() == [1, 0, 0, 0]
    assert not active[:, 2, 2].any()
    assert active[:, 0, 2].all()

def test_compaction_per_start_preserves_command_identity_and_fees(monkeypatch):
    src, raw, meta = synthetic(monkeypatch)
    c = dict(src, scheme="g64s20", arms=list(q.ARMS), clock=500)
    old = q.extract(c, src, raw)
    p = q.Refined(c, src, old, meta, "cpu")
    old["y"][0, 0, 0, 0] = torch.nan
    old["solve_bad"][1, 1, 1] = True
    old["bad"][2, 0, 1] = True
    old["cost"][2, 0, 1] = torch.nan
    rep = q.replay(p, old, q.control.Timings("cpu"))
    q.audit_replay(old, rep, p.initial)
    assert rep["active"].sum(0).tolist() == [[0, 3], [4, 1], [4, 4]]
    for j, k in ((0, 1), (1, 1), (2, 1)):
        w = p.init[k:k+1]
        for t in range(int(rep["active"][:, j, k].sum())):
            a = old["action"][t, j, k:k+1]
            w = p.advance(w, p.source.force[t, k:k+1]+p.source.force_action(a))
            torch.testing.assert_close(rep["energy"][t, j, k], p.op.energy(w)[0][0])
    rep["action"][0, 2, 1, 1] += .1
    with pytest.raises(ValueError, match="command"):
        q.audit_replay(old, rep, p.initial)
    rep["action"][0, 2, 1] = old["action"][0, 2, 1]
    rep["cost"][0, 0, 0] = 0.
    with pytest.raises(ValueError, match="continuation"):
        q.audit_replay(old, rep, p.initial)


def test_input_rejection_before_run(monkeypatch):
    src, raw, meta = synthetic(monkeypatch, n=1, h=1)
    c = dict(src, scheme="g128s40", arms=list(q.ARMS), clock=500)
    old = q.extract(c, src, raw)
    with pytest.raises(ValueError, match="hashes"):
        q.Refined(c, src, old, dict(meta, hashes={}), "cpu")
    with pytest.raises(ValueError, match="weights"):
        q.Refined(c, src, old, dict(meta, weights={}), "cpu")
    old["y"][0] += .01
    with pytest.raises(ValueError, match="observation"):
        q.Refined(c, src, old, meta, "cpu")


def test_high_grid_prefix_without_terminal_shortening(monkeypatch):
    src, raw, meta = synthetic(monkeypatch, n=2, h=3)
    c = dict(src, n=1, horizon=2, scheme="g128s20", arms=list(q.ARMS), clock=500)
    old = q.extract(c, src, raw)
    p = q.Refined(c, src, old, meta, "cpu")
    times = q.control.Timings("cpu")
    seen = []
    original = q.control.plan_choice
    def track(name, plan, z, field, menu, left, steps, terminal):
        seen.append(left)
        return original(name, plan, z, field, menu, left, steps, terminal)
    monkeypatch.setattr(q.control, "plan_choice", track)
    rep = q.replay(p, old, times)
    new, _ = q.feedback(p, c, times)
    assert seen == [500]*3+[499]*3
    assert new["remaining"].tolist() == [500, 499]
    assert (new["high"] > 0).all()
    assert torch.equal(rep["action"], old["action"])
    torch.testing.assert_close(p.source.init[:1], q.panel.s.embed(q.panel.s.project(
        p.op.physical(p.init)), 64))
    assert torch.allclose(rep["y"][0], new["y"][0])
    assert (new["transport"] > 0).all()


def small_execute(monkeypatch):
    src, job, meta = synthetic(monkeypatch, n=1, h=20)
    c = dict(src, stage="riccheck", scheme="g64s20", arms=list(q.ARMS), clock=20, source_records="r")
    old = q.extract(c, src, job)
    receipt = dict(commands=q.tensor_id(old["action"]), attempts=[{"records": "r"}])
    monkeypatch.setattr(q, "config", lambda group: [c])
    monkeypatch.setattr(q, "released", lambda _: (src, old, meta, receipt))
    return c, q.execute(c, device="cpu")


def test_complete_artifact_and_paired_aggregation(monkeypatch):
    c, (raw, meta) = small_execute(monkeypatch)
    json.dumps(meta, allow_nan=False)
    assert meta["period_steps"] == 7*20 and meta["rk4_steps"] == 7*20*20
    assert meta["solver"] == q.settings("g64s20")
    assert not raw["bad"].any()
    assert not raw["high"].any()
    assert not raw["replay_high"].any()
    assert torch.equal(raw["action"][0], raw["original_action"][0])
    torch.testing.assert_close(raw["replay_fee"], raw["original_fee"], rtol=1.e-12, atol=1.e-15)
    p = q.paired(raw)
    for j in range(3):
        assert p["both_valid"][-1, j, 0]
    monkeypatch.setattr(q, "GRIDS", {"g64s20": (64, 20)})
    monkeypatch.setattr(q, "entries", lambda f, revision: [(c, Path("fake/attempt_000"), [])])
    monkeypatch.setattr(q, "read", lambda path: meta)
    monkeypatch.setattr(q, "records", lambda path: raw)
    arrays, info = q.collect(Path("rictrial"), "unit")
    assert arrays["gain"].shape == (1, 1, 1, 3, 1)
    assert arrays["replay_steps"].shape == (1, 1, 3, 1)
    assert info["paired"]["g64s20"] == meta["paired"]
    json.dumps(info, allow_nan=False)
    raw["remaining"][0] = 19
    with pytest.raises(ValueError, match="terminal"):
        q.audit(c, raw)

def test_no_survivor_gain_paired_signs_and_first_failures():
    h, b, n = 20, 3, 4
    paid = torch.full((h, b, n), .8, dtype=torch.float64)
    base = torch.ones(h, n, dtype=torch.float64)
    clear = torch.zeros(h, b, n, dtype=torch.bool)
    def path():
        return dict(cost=paid.clone(), energy=paid.clone(), action=torch.zeros(h, b, n, 8),
                    y=torch.ones(h, b, n, 36), zero=base.clone(), physical=clear.clone(),
                    latent=clear.clone(), solve_bad=clear.clone(), bad=clear.clone(),
                    reference=torch.zeros(h, n, dtype=torch.bool))
    old, new = path(), path()
    old["physical"][8, 0, :2] = True
    old["cost"][11, 0, :2] = torch.nan
    old["bad"][11, 0, :2] = True
    old["solve_bad"][12, 0, :2] = True
    old["y"][12, 0, :2, 0] = torch.nan
    new["cost"][16, 0, 1:3] = torch.nan
    new["bad"][16, 0, 1:3] = True
    new["cost"][:, 0, 3] = 1.2
    active, strict = q.masks(old)
    re = dict(active=active, strict=strict, physical=clear.clone(), invalid=clear.clone(), cost=paid)
    re.update({k: torch.zeros_like(paid) for k in ("energy", "high", "transport", "energy_error", "y_error")})
    re["physical"][8, 0, 0] = True
    re["invalid"][11, 0, 0] = True
    raw = dict(new, **{"original_"+k: v for k, v in old.items()}, **{"replay_"+k: v for k, v in re.items()})
    data = q.paired(raw)
    assert data["original_first_paid"][0].tolist() == [12, 12, -1, -1]
    assert data["original_first_observation"][0].tolist() == [13, 13, -1, -1]
    assert data["original_first_solve"][0].tolist() == [13, 13, -1, -1]
    assert data["replay_at_paid_present"][0].tolist() == [True, True, False, False]
    assert not data["replay_at_paid_invalid"][0, 1]
    assert data["first_replay_invalid"][0, 0] == 12 and data["first_strict_invalid"][0, 0] == -1
    row = q.describe(data)[q.ARMS[0]]
    assert row["mean_gain"] is None and row["original_mean_gain"] is None
    assert all(row[k] == 1 for k in ("recovered", "newly_invalid", "both_invalid", "both_valid", "sign_flip"))
    assert row["negative"] == 1 and row["adverse"] == 3 and row["replay_at_paid_invalid"] == 1
    stacked = q.describe({k: np.stack([v]*3) for k, v in data.items()})[q.ARMS[0]]
    assert stacked["starts"] == 12 and stacked["recovered"] == 3 and stacked["sign_flip"] == 3
    json.dumps(stacked, allow_nan=False)


def test_changed_receipts_and_roster_are_rejected(monkeypatch):
    c = q.config("riccheck")[0]
    fake = [(src, Path("nominal"), [dict(records="wrong", summary="wrong")])
            for src in q._parents() + [dict(env="turb")]*3]
    monkeypatch.setattr(q, "entries", lambda *_: fake)
    with pytest.raises(ValueError, match="source receipt"):
        q.released(c)
    fake[0][0]["noise"] += 1
    with pytest.raises(ValueError, match="roster"):
        q.released(c)
