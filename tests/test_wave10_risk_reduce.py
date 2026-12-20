"""Synthetic accounting, corruption and receipt tests without study outcomes."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch

from paper.wave10.review import risk_check as ck
from paper.wave10.review import risk_impulse as cpu
from pde_wm import wave10_risk_tree as tree
from pde_wm.wave10.common import sha, tensor_id
from scripts import reduce_wave10_risk_tree as reduce


def _example(h=50, n=2, policy="veto"):
    c = dict(stage="tree", n=n, horizon=h, policy=policy, env="turb", proposal="contrast",
             variant="base", noise=81, initial=31, fit=0, scheme="low")
    proposal = np.zeros((h, n, 8))
    proposal[[0, 5, -1], :, 0] = -.1
    proposal[7, :, 0] = .1
    take = proposal[..., 0] < 0 if policy == "veto" else np.full((h, n), policy == "raw")
    command = np.where(take[..., None], proposal, 0.)
    fee = .01*np.mean(command**2, axis=-1)
    pair = np.zeros((h, h, n, 7))
    initial = (1.7+.1*np.arange(n))**2
    offer = np.empty((h, n))
    for t in range(h):
        z = np.sqrt(initial)+.2*np.sin(t)
        for j in range(t+1):
            dx = command[j, :, 0]*(.2 if j == t else -.5)
            if j == t:
                offer[t] = (z+.2*proposal[j, :, 0])**2+.01*np.mean(proposal[j]**2, axis=-1)
            q, a = dx**2, 2*z*dx
            pair[t, j] = np.stack([z**2, (z+dx)**2, a, q, .5*a, .5*q, .3*dx], axis=1)
            z += dx
    t = np.arange(h)
    raw = dict(policy=policy, proposal=proposal, executed=command, take=take, fee=fee,
               energy=pair[t, t, :, 1].copy(), zero=pair[:, 0, :, 0].copy(),
               untreated_local=pair[t, t, :, 0].copy(), proposed=offer, initial=initial, paired=pair)
    for name in ("bad", "alarm", "latent", "physical", "baseline_alarm"):
        raw[name] = np.zeros((h, n), dtype=bool)
    return c, raw


def test_every_deadline_fee_and_frequency_split():
    c, raw = _example()
    starts, intervals, pack = ck.reduce_tree(c, raw)
    assert len(starts) == 2*2*6 and len(intervals) == 2*len(starts)
    assert pack["S"].shape == (2, 2, 6, 50)
    for j, h in enumerate((20, 50)):
        for k, m in enumerate((1, 2, 4, 8, 16, h)):
            for t in range(h):
                row = raw["paired"][t:h, t]
                gap = row[:, :, 1]-row[:, :, 0]
                expected = -(gap[:m].sum(0)+raw["fee"][t])
                np.testing.assert_allclose(pack["S"][:, j, k, t], expected, atol=1.e-14)
                np.testing.assert_allclose(pack["T"][:, j, k, t], gap[m:].sum(0), atol=1.e-14)
                np.testing.assert_allclose(pack["D"][:, j, k, t], gap.sum(0)+raw["fee"][t], atol=1.e-14)
            for prefix in ("win_", "tail_"):
                for key in ("align", "square"):
                    np.testing.assert_allclose(pack[prefix+key][:, j, k, :h],
                                               pack[prefix+"slow_"+key][:, j, k, :h]
                                               +pack[prefix+"fast_"+key][:, j, k, :h])
            assert not pack["T"][:, j, k, h-m:h].any()
            assert np.isnan(pack["D"][:, j, k, h:]).all()
    assert np.isclose(pack["amplification"][0, 0, 1, 0], 2.5)
    assert np.isnan(pack["amplification"][0, 0, 1, 1])
    assert all(x["strict_reversal"] for x in starts if x["window"] == 1)
    assert all(x["covered"] == x["eligible"] and x["wrong"] == 0 for x in intervals)
    assert all(x["decision_rate"] is None for x in intervals if x["horizon"] == x["window"])


def test_h500_and_causal_prefix_isolation():
    c, raw = _example(h=500, n=1)
    _, _, r = ck.reduce_tree(c, raw)
    assert r["horizons"].tolist() == [20, 50, 100, 200, 500]
    assert r["windows"][:, -1].tolist() == r["horizons"].tolist()
    assert (r["T"][0, -1, -1] == 0.).all()
    assert np.isclose(r["D"][0, -1, 0].sum(), r["signed"][0, -1])
    raw["paired"][200, 0, 0, 6] = np.nan
    raw["latent"][321] = raw["alarm"][321] = True
    starts, intervals, changed = ck.reduce_tree(c, raw)
    for key in (*ck.BY_PULSE, *ck.BY_START):
        np.testing.assert_array_equal(r[key][:, :-1], changed[key][:, :-1])
    assert changed["tree_valid"][0].tolist() == [True]*4+[False]
    assert changed["gain_valid"].all()
    assert np.isnan(changed["S"][0, -1]).all()
    assert all(x["alarm"] and x["identity_error"] is None for x in starts if x["horizon"] == 500)
    assert all(x["covered"] is None for x in intervals if x["horizon"] == 500)


def test_zero_action_no_distance_ratio_or_conditional_rate():
    c, raw = _example(20, policy="zero")
    starts, intervals, r = ck.reduce_tree(c, raw)
    for k in ("S", "T", "D", "command_norm", "fee"):
        assert not r[k].any()
    assert np.isnan(r["amplification"]).all()
    assert all(x["nonzero"] == 0 and x["amp_mean"] is None for x in starts)
    assert all(x["coverage"] is None and x["error_rate"] is None for x in intervals)


@pytest.mark.parametrize("key,index,why", [
    ("fee", (0, 0), "one-time price"),
    ("energy", (2, 0), "off clock"),
    ("zero", (1, 0), "off clock"),
    ("paired", (0, 1, 0, 0), "before its decision"),
    ("paired", (3, 1, 0, 0), "adjacent history"),
    ("paired", (3, 0, 0, 2), "charge identity"),
    ("paired", (3, 0, 0, 5), "band energy"),
    ("proposal", (0, 0, 0), "Executed proposal"),
    ("proposed", (0, 0), "selector decision"),
])
def test_finite_corruption_fails_closed(key, index, why):
    c, raw = _example(20)
    raw[key][index] += .5
    with pytest.raises(ValueError, match=why):
        ck.reduce_tree(c, raw)


def test_pre_clock_and_swapped_time_axes_are_rejected():
    c, raw = _example(20)
    with pytest.raises(ValueError, match="clock"):
        ck.reduce_tree(dict(c, clock="pre"), raw)
    raw["paired"] = raw["paired"].swapaxes(0, 1)
    with pytest.raises(ValueError, match="before its decision"):
        ck.reduce_tree(c, raw)


def test_production_writer_on_synthetic_cpu_flow(monkeypatch):
    c = dict(_example(20, 1, "raw")[0], proposal="oracle")
    rng = torch.Generator().manual_seed(909)
    forcing = tree.s.forcing_basis()
    bank = dict(initial=.03*forcing[:1], jets=.2*forcing.repeat(2, 1, 1),
                original_readout=torch.randn(4096, 8, generator=rng)*.01,
                sites=torch.tensor([[2, 3], [8, 21]]), noise=torch.zeros(1, 20, 2),
                drive=torch.randn(1, 20, 4, dtype=torch.float64, generator=rng)*.05)
    spec = dict(tree.v.settings("turb", "low"), substeps=1, dt=.003, period=.003)
    monkeypatch.setattr(tree.v, "inputs", lambda *args: (bank, {}))
    monkeypatch.setattr(tree.v, "controllers", lambda *args: ({}, {}))
    monkeypatch.setattr(tree.v, "settings", lambda *args: spec)
    raw, original = tree.execute(c, "cpu")
    starts, _, result = ck.reduce_tree(c, raw)
    assert original["accepted"] == 20 and result["tree_valid"].all()
    assert all(x["gain"] == pytest.approx(original["gain"], abs=1.e-10) for x in starts)
    assert max(abs(x["identity_error"]) for x in starts) < 1.e-10


def _save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf8")


def _cpu_case(case, c, raw):
    rng = np.random.default_rng(514)
    x = np.fft.rfft2(.2*rng.normal(size=(9, 16, 16)), norm="forward")
    w = np.concatenate((x[:, :6, :6], x[:, -5:, :6]), axis=1)
    w[:, 0, 0] = 0.
    command = raw["executed"][:1, 0].copy()
    drive = .2*rng.normal(size=(1, 16, 4))
    args = dict(grid=16, cutoff=5, reynolds=1000., dt=.05, transport=1., substeps=2)
    f = cpu.Flux(16, 5, 1000., .05, 1.)
    initial, *jets = cpu.unpack(w, 16, 5)
    _, _, a = cpu.trial(f, 2, initial, np.stack(jets), drive[0], command[0], 1.e-4)
    input_path = case.with_suffix(".npz")
    np.savez(input_path, initial=w[:1], jets=w[1:], controls=command, drive=drive,
             reference=a["pair"][None], **args)
    cpu.run(input_path, case)
    # Only decision one acts. Extend charges synthetically to H20 to expose a
    # difference between the supplied CPU tail and the complete tree tail.
    raw["initial"][0] = .5*f.inner(initial, initial)
    raw["paired"].fill(0.)
    raw["executed"][1:] = raw["proposal"][1:] = raw["fee"][1:] = 0.
    for t in range(c["horizon"]):
        pair = a["pair"][min(t, 15)]
        raw["paired"][t, 0, 0] = pair
        raw["paired"][t, 1:t+1, 0, :2] = pair[1]
        raw["energy"][t, 0] = pair[1]
        raw["zero"][t, 0] = pair[0]
        raw["untreated_local"][t, 0] = pair[1] if t else pair[0]
        raw["proposed"][t, 0] = pair[1]+raw["fee"][t, 0]
    inputs = {"initial": tensor_id(torch.from_numpy(w[:1])), "jets": tensor_id(torch.from_numpy(w[1:]))}
    return inputs, dict(args, period=.1)


def _archive(root, group):
    c, raw = _example(20, 1, policy="raw")
    folder = root/"v1"/group
    job = f"{group}_0000_{reduce.digest(c)[:10]}"
    attempt = folder/job/"attempt_000"
    attempt.mkdir(parents=True)
    _save(folder/"plan.json", dict(group=group, jobs=[c], git=reduce.REVISION))
    _save(attempt.parent/"config.json", c)
    _save(attempt/"launch.json", dict(git=reduce.REVISION, pid=120, gpu=4))
    inputs, solver = {}, dict(dt=.05, substeps=2, period=.1)
    if group == "exact":
        folder = root/"checks/imp125"
        folder.mkdir(parents=True)
        inputs, solver = _cpu_case(folder/job, c, raw)
    result = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in raw.items()}
    torch.save(result, attempt/"records.pt")
    meta = dict(**tree.check(result), metrics=ck.PAIR, solver=solver, period_steps=230,
                source=dict(inputs=inputs, input_id=reduce.digest(inputs), seed=c["noise"],
                            starts=["start"], projected=["projected"]), weights={"k": "abc"}, input_hash="xyz")
    _save(attempt/"summary.json", meta)
    _save(attempt/"status.json", dict(git=reduce.REVISION, pid=120, card=4, state="complete", job=job,
                                      configuration=reduce.digest(c), attempt=attempt.name,
                                      error="redacted/host/path", records=sha(attempt/"records.pt"),
                                      summary=sha(attempt/"summary.json")))
    return job, c


def test_complete_numeric_archive_and_cpu_tampering(tmp_path, monkeypatch):
    job, c = _archive(tmp_path, "exact")
    _archive(tmp_path, "smoke")
    monkeypatch.setattr(reduce, "ROOT", tmp_path)
    monkeypatch.setattr(reduce, "tree_jobs", lambda group: [c])
    out = tmp_path/"compact"
    report = reduce.main(out)
    text = (out/"ledger.json").read_text(encoding="utf8")
    assert "redacted" not in text and str(tmp_path) not in text
    assert report == json.loads(text)
    assert report["tables"]["work"]["count"] == 16 and report["tables"]["derivatives"]["count"] == 5
    assert report["tables"]["intervals"]["fields"][:9] == [
        "group", "job", "env", "variant", "proposal", "policy", "start", "horizon", "window"]
    with np.load(out/"exact.npz", allow_pickle=False) as npz:
        assert npz["job"].tolist() == [job]
        assert npz["D"].shape == (1, 1, 6, 20)
        assert not any(npz[k].dtype.hasobject for k in npz.files)
    with (out/"derivatives.csv").open() as f:
        last = list(csv.DictReader(f))[-1]
        assert float(last["supplied_tail"]) == 0 and float(last["tree_tail_H"]) != 0
    with pytest.raises(FileExistsError):
        reduce.main(out)
    case = tmp_path/"checks/imp125"/job
    data = case/"windows.csv"
    data.write_text(data.read_text().replace("0,1,16,", "0,2,16,", 1), encoding="ascii")
    with pytest.raises(ValueError, match="Changed CPU output"):
        reduce.main(tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
    status = reduce.read(case/"summary.json")
    status["sha256"]["windows.csv"] = sha(data)
    _save(case/"summary.json", status)
    with pytest.raises(ValueError, match="row order"):
        reduce.main(tmp_path/"bad")
