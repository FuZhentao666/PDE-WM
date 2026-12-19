"""Use synthetic states and a four-step development example only."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from pde_wm import wave10_crossing as cr, wave10_veto as s
from pde_wm.wave10_galerkin import FourierFlow, embed, project
from scripts.export_wave10_veto import verify_local


class Read:
    def update(self, k, y, mask, previous):
        self.memory = torch.zeros_like(previous)[None]
        return y, 12*y[:, :8]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def example():
    bank, _ = s.inputs("jets", 910027, 260017, 3, 4)
    readers = {name: Read() for name in s.RULES if name != "oracle"}
    trace = s.simulate(bank, "jets", "low", readers, "cpu", False)
    checks = verify_local(trace)
    return FourierFlow(64, 21, 100., .005), bank, trace, checks, 10


@pytest.fixture(scope="module")
def tiny():
    f = FourierFlow(16, 5, 20., .01)
    gen = torch.Generator().manual_seed(7781)
    box = project(torch.randn(4, 4, 16, 16, generator=gen, dtype=torch.float64), 5)
    y = embed(box, 16)
    return f, y


def test_dates_and_invalid():
    checks = {name: dict(order=dict(first=[-1, 7, 9, -1], valid=[True, True, True, False]))
              for name in cr.POLICIES}
    res = cr.targets(checks)
    assert res.tolist() == [[[-1, 7, 9, -1], [50, 50, 50, -1]]]*2
    checks["oracle_veto"]["order"]["first"][-1] = 19
    with pytest.raises(ValueError):
        cr.targets(checks)


def test_reference_indices_and_unmodified_actions(example):
    f, bank, tr, checks, steps = example
    record, box, failed = cr.evaluate(*example, fixed=4)
    assert not failed and record["ok"].all() and len(record["ok"]) >= 6
    assert np.array_equal(cr.gate(record["costs"][:, cr.BASE]), record["accepted"])
    assert (record["prefix"][:, :2] == 0.).all()
    assert box.shape == (len(record["ok"]), 4, 43, 22)
    for i, ((arm, timing, n), t) in enumerate(zip(record["index"], record["period"])):
        q = cr.ARM[arm]
        assert t == (4 if timing else checks[cr.POLICIES[arm]]["order"]["first"][n])
        np.testing.assert_array_equal(record["proposal"][i], tr["trial"][q, n, t-1])
        assert record["reference"][i, 2] == tr["energy"][0, n, t-1].item()
    assert (~tr["selected"][list(cr.ARM), :, :3]).any()
    masked = deepcopy(tr)
    masked["selected"][list(cr.ARM)] = True
    wrong, _ = cr.run_once(f, bank, masked, checks, steps, fixed=4)
    assert not wrong["ok"].all()


def test_same_batch_and_single_cutoff(example):
    rec, box = cr.run_once(*example, fixed=4)
    ref, exact = cr.run_once(*example, padded=True, fixed=4)
    np.testing.assert_array_equal(box, exact)
    for k in rec:
        np.testing.assert_allclose(rec[k], ref[k], atol=2.e-13, rtol=2.e-13)
    first, _ = cr.run_once(*example, fixed=1)
    assert np.all(first["prefix"][first["period"] == 1] == 0)
    assert np.all(first["ok"])


def test_no_available_witness(example):
    f, b, tr, checks, steps = example
    blank = {k: dict(order=dict(first=[-1]*3, valid=[False]*3)) for k in cr.POLICIES}
    rec, box = cr.run_once(f, b, tr, blank, steps, fixed=2)
    assert not len(box) and rec["costs"].shape == (0, 20, 3)


def test_faults_fail_closed(example):
    rec, _ = cr.run_once(*example, fixed=3)
    assert cr.validate(rec).all()
    for name, idx in (("costs", (0, cr.BASE, 0)), ("incoming", (0, 1)), ("prefix", (0, 1))):
        bad = deepcopy(rec)
        bad[name][idx] += 1.5
        assert not cr.validate(bad)[0]
    bad = deepcopy(rec)
    bad["accepted"][-1] = not bad["accepted"][-1]
    assert not cr.validate(bad)[-1]


@pytest.mark.parametrize("law", ["none", "F", "V", "VF"])
def test_exact_linear_and_halfstep(law, tiny):
    flow, fields = tiny
    fee = np.arange(4)*.01
    native, fine, exact = (cr.costs(flow, fields, fee, 20, law, clock)
                           for clock in ("native", "half", "exact"))
    err = np.max(np.abs(native-exact))
    if "V" in law:
        assert 1.e-16 < err < 1.e-8
        assert np.max(np.abs(fine-exact)) < err/12
    else:
        assert err < 1.e-13
        direct = fields[:, :2]+(.2*fields[:, 2:3] if "F" in law else 0.)
        np.testing.assert_allclose(exact[:, :2], flow.energy(direct)[0], atol=1.e-15, rtol=1.e-15)
    y = torch.zeros_like(fields)
    y[:, 2:, 1, 0] = 1.
    y[:, 2:, -1, 0] = 1.
    got = cr.costs(flow, y, fee, 20, law, "exact")
    scale = -np.expm1(-.01)/.05 if "V" in law else .2
    inc = int("F" in law)
    np.testing.assert_allclose(got[:, 0], (scale*inc)**2, atol=2.e-15)
    np.testing.assert_allclose(got[:, 2]-fee, (scale*(1+inc))**2, atol=2.e-15)


def test_uncharged_advection_and_viscosity(tiny):
    flow, fields = tiny
    expected = flow.energy(fields[:, :2])[0].numpy()
    fee = np.zeros(len(fields))
    adv = cr.costs(flow, fields, fee, 8, "A", "half")
    vis = cr.costs(flow, fields, fee, 8, "AV", "half")
    np.testing.assert_allclose(adv[:, :2], expected, rtol=1.e-10, atol=1.e-12)
    assert (vis[:, :2] < expected).all()
    assert np.max(np.abs(cr.costs(flow, fields, fee, 8, "VF", "exact")
                         - cr.costs(flow, fields, fee, 8, "AVF", "native"))) > 1.e-6


def test_gate_and_retained_modes(tiny):
    f, y = tiny
    restored = embed(cr.compact(f, y), f.n)
    assert torch.equal(restored, y)
    assert cr.gate(np.array([[0, 2, 1], [1, 1, 1-1.e-11], [1, np.nan, 0.]])).tolist() == [True, False, False]
    with pytest.raises(ValueError):
        cr.integrate(f, y, y, 4, "A", "exact")


def test_assignment_and_no_missing_jobs(tmp_path):
    from scripts import replay_wave10_crossing as replay
    assert len(replay.version()) == 64
    for cards in [1, 3, 8]:
        shards = [[i for i in range(192) if replay.assigned(i, j, cards)] for j in range(cards)]
        assert sorted(sum(shards, [])) == list(range(192))
        if cards == 8:
            assert all([sum(i % 2 for i in v) == 12 and len(v) == 24 for v in shards])
    with pytest.raises(ValueError):
        replay.collect([{}], tmp_path, tmp_path/"out", replay.version())


def test_untrusted_cost_snapshot(example, tmp_path):
    from scripts import replay_wave10_crossing as replay
    rec, fields = cr.run_once(*example, fixed=3)
    synthetic = dict(checks=example[3])
    rec["field_sha256"] = np.array([replay.payload_hash(v) for v in fields], dtype="S64")
    replay.validate_record(rec, synthetic, fixed=3)
    path = tmp_path/"costs.npz"
    replay.save_npz(path, **rec)
    with np.load(path, allow_pickle=False) as file:
        replay.validate_record(dict(file), synthetic, fixed=3)
    bad = deepcopy(rec)
    bad["period"][0] += 1
    with pytest.raises(ValueError):
        replay.validate_record(bad, synthetic, fixed=3)
    bad = deepcopy(rec)
    bad["costs"][0, cr.BASE, 0] *= 1.01
    with pytest.raises(ValueError):
        replay.validate_record(bad, synthetic, fixed=3)


def test_sign_changes_and_robustness():
    from scripts import summarize_wave10_crossing as summary
    # Original free and paid excesses are positive. Counterfactuals differ in
    # survival, numerical stability, missingness, ties, and veto decisions.
    ref = np.array([1., 1.25, 1.125])
    q = np.broadcast_to(ref, (7, 20, 3)).copy()
    a, b = [cr.CASES.index(("AV", clock)) for clock in ("native", "half")]
    q[0, [a, b]] = [1., 1.1, .99]
    q[1, [a, b]] = [1., .9, 1.]
    q[2, [a, b]] = [1., 1., 1.2]
    q[3, a] = [1., .99, 1.]
    q[4, b] = [1., np.nan, 1.]
    q[5, a] = [1., .99, np.nan]
    group = dict(ok=np.ones(7, dtype=bool), eligible=np.ones(7, dtype=bool),
                 costs=q, reference=np.ones((7, 5)), strict=np.arange(7) < 2)
    parts = summary.endpoints(group, "first")
    def get(label):
        return next((r, f) for r, f in parts if r["law"] == "AV" and r["endpoint"] == label)
    cost, fees = get("paid")
    _, free = get("free")
    assert fees["removed"].sum() == 4 and free["removed"].sum() == 3
    assert fees["clear_reversed"].sum() == 2 and free["clear_reversed"].sum() == 1
    assert fees["clear_removed"].sum() == 3
    assert fees["clock_disagrees"].sum() == 1
    assert fees["near"].sum() == 1
    assert fees["invalid"].sum() == 1 and fees["invalid_pair"].sum() == 2
    assert fees["new_veto"].sum() == 3
    assert cost["mean_change"] is None
    parts = summary.endpoints(group, "strict")
    cost, fees = get("paid")
    assert fees["eligible"].sum() == 2 and fees["clear_reversed"].sum() == 2
    assert cost["full_mean"] == .125


def test_clustering_matches_parent():
    from scripts import summarize_wave10_crossing as summary
    from pde_wm.wave10_batch_stats import estimate
    p = np.arange(32)
    events = (np.arange(64) < p[:, None]).ravel()
    parts = [({"group": 1}, {"event": events}), ({"group": 2}, {"event": ~events})]
    a, b = summary.interval_rows(parts)
    other = estimate(p/64)
    assert a["event"] == sum(p) and b["event"] == 2048-sum(p)
    assert a["event_lo"] == other["ci_low"] and a["event_hi"] == other["ci_high"]
    assert a["event_hi"] == pytest.approx(1-b["event_lo"])
    with pytest.raises(ValueError):
        summary.interval_rows([({}, {"event": events[:-1]})])


def test_alternate_grid_and_flux_reader(tiny):
    from paper.wave10.review import crossing as reader
    f, y = tiny
    box = cr.compact(f, y).numpy()
    transfer = cr.compact(f, f.nonlinear(y[:, 0]))
    np.testing.assert_allclose(reader.nonlinear(box[:, 0], 23), transfer, atol=1.e-15, rtol=1.e-13)
    assert np.max(np.abs(transfer.numpy())) > 1.e-5
    fee = np.full(len(y), .002)
    targets = np.stack([cr.costs(f, y, fee, 6, *case) for case in cr.CASES], axis=1)
    assert reader.CASES == list(cr.CASES)
    init, alt = reader.physical_replay(box[0], fee[0], 1/20, .06, 6)
    np.testing.assert_allclose(init, f.energy(y[0, :2])[0], atol=1.e-15)
    np.testing.assert_allclose(alt, targets[0], atol=2.e-15, rtol=1.e-14)
    with pytest.raises(ValueError):
        reader.nonlinear(box[0], 15)


def test_independent_reader_events_and_missingness():
    from scripts import summarize_wave10_crossing as summary
    from paper.wave10.review import crossing as reader
    rng = np.random.default_rng(2797)
    n = summary.TOTAL
    q = rng.uniform(.1, 4., size=(n, 20, 3))
    q[:80, :, 1:] = q[:80, :, :1] + 1.e-13
    q[120:343, 2, 0] = np.nan
    q[400:456, 9, 1] = np.nan
    q[569, 15, 2] = np.nan
    group = dict(eligible=rng.random(n) > .25, ok=rng.random(n) > .15, reference=q[:, 0], costs=q)
    group["strict"] = group["eligible"] & (rng.random(n) > .5)
    for tag in ("50", "strict"):
        key = "strict" if tag == "strict" else "eligible"
        ordered = group["reference"][:, 0] >= group["reference"][:, 1]
        data = []
        for b in range(32):
            i = np.arange(b*64, b*64+64)
            i = i[group[key][i]]
            data.append((group["ok"][i], q[i], ordered[i]))
        for row, masks in summary.endpoints(group, tag):
            bins, means = reader.events(data, row["law"], row["endpoint"])
            assert set(bins) == set(masks)
            for event, mask in masks.items():
                np.testing.assert_array_equal(bins[event], mask.reshape(32, 64).sum(-1))
            assert means == {k: row[k] for k in means}


def test_reader_empty_stratum():
    from paper.wave10.review import crossing as reader
    empty = np.empty(0, dtype=bool)
    data = [(empty, np.empty((0, 20, 3)), empty)]*32
    bins, means = reader.events(data, "AV", "free")
    assert all(v.shape == (32,) and not v.any() for v in bins.values())
    assert all(v is None for v in means.values())


def test_anonymous_reader_source():
    from scripts.build_wave10_crossing_packet import SOURCE, clean_text
    for name in ("crossing.py", "CROSSING.md"):
        assert clean_text(name, (SOURCE/name).read_bytes())


def test_published_contrasts_when_available():
    from pathlib import Path
    from scripts import plot_wave10_crossing as graph
    from scripts import wave10_report_followups as sections
    archive = Path(__file__).resolve().parents[1]/"results/wave10_archive"
    if not (archive/"crossing/summary.json").is_file():
        pytest.skip("Requires the complete crossing release")
    data = graph.read(archive/"crossing")
    for law, free, paid in (("AV", 1337, 1375), ("VF", 49, 132), ("AF", 42, 86)):
        for field, number in (("free", free), ("paid", paid)):
            record = data["turb","fine","contrast_veto","strict",law,field]
            assert int(record["eligible"]) == 1413
            assert int(record["clear_removed"]) == number == int(record["clear_reversed"])
    assert all(r["clock_disagrees"] == r["choice_disagrees"] == "0" for r in data.values())
    assert all(r["clear_removed"] == r["clear_reversed"] for r in data.values())
    section = sections.crossing(archive)
    for text in ("1,375、132、86", "1,337", "896", "414", "另有 15"):
        assert text in section
