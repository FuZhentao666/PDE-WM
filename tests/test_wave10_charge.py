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


def test_portable_recomputation(fixture):
    from scripts import export_wave10_charge as exp
    tr = deepcopy(fixture[2])
    horizons = (1, 3, 4, 6)
    data = study.audit(tr, horizons)
    result = exp.independent(tr, data, horizons)
    assert result == dict(commands=96, fractions=480, continuations=680)
    changed = deepcopy(data)
    changed["rows"][study.ARMS[5]]["by_horizon"]["3"]["preview"][1] += .01
    with pytest.raises(ValueError, match="accounting"):
        exp.independent(tr, changed, horizons)
    tr["choice"][5, 1, 0] = (tr["choice"][5, 1, 0]+1) % 5
    with pytest.raises(ValueError, match="decision"):
        exp.independent(tr, data, horizons)


def test_deployed_protocol():
    from scripts import export_wave10_charge as exp
    if not jobs.PIN.exists():
        pytest.skip("Research checkout before the assignment receipt")
    lock = jobs.runner.read(jobs.PIN)
    assert all(len(group) == 32 for group in exp.plan(lock).values())
    for key in ("source_sha256", "git_commit", "veto_sha256", "return_sha256",
                "protocol_sha256", "config_sha256"):
        with pytest.raises(ValueError):
            exp.plan(dict(lock, **{key: "f"*64}))


def test_matched_endpoints_and_diagnostics(fixture):
    import numpy as np
    from scripts import summarize_wave10_charge as calc
    ends = (1, 2, 4, 6)
    audit = study.audit(fixture[2], ends)
    summaries = {k: [] for k in calc.GROUPS}
    cross = {}
    for task in [r for r in list(jobs.tasks())[:6] if r["env"] == "jets"]:
        calc.process({"configuration": task, "metrics": audit}, summaries, cross, ends)
    assert len(cross) == 32 and len(summaries["paired"]) == 240
    for rec in summaries["preview"]:
        assert rec["preview_pp"]+rec["remaining_pp"] == pytest.approx(
            next(a["gain"] for a in summaries["policy"]
                 if all(a[k] == rec[k] for k in ("arm", "scheme", "horizon"))))
        if "each" in rec["arm"]:
            assert rec["individual_bad"] == 0 and rec["count"] == rec["each_count"]
        assert rec["prefix_bad"] == 0 and rec["trial_gap"] >= 0
    for parts in cross.values():
        assert calc.agreement(parts)["valid_all"] == 2
    key = ("jets", calc.DATA[0], 6, "contrast_sum2")
    with pytest.raises(ValueError):
        calc.agreement({"low": cross[key]["low"]})
    path = dict(gain=np.array([-1., -1., 4., np.nan]), zero=np.full(4, 2.),
                valid=np.array([True, True, True, False]), cost=np.array([2.02, 2.02, 1.92, 0.]))
    row = {k: [1.]*4 for k in ("instant", "preview", "slack", "trial_gap", "nonzero", "changed")}
    row.update(individual_min=[0, -1, 0, 0], prefix_min=[0]*4, individual_bad=[0, 1, 0, 0], prefix_bad=[0]*4)
    result = calc.preview(path, row, 20)
    assert result["reversal"] == .5 and result["separate"] == .25
    assert result["missing"] == 1 and result["instant_pp"] is None and result["nonzero"] is None
    assert calc.agreement(dict.fromkeys(("low", "wide", "fine"), path))["majority"] == 0


def test_start_overlap_and_proposal_guard(monkeypatch):
    from pde_wm.wave10.common import ident
    pin = {"jobs": 192}
    monkeypatch.setattr(jobs.runner, "read", lambda _: pin)
    prior = {k: dict(sha256=k, earlier={"jets": [], "turb": []}, banks={}) for k in ("return", "veto")}
    proof = dict(publication=pin, parents={"return": "return", "veto": "veto"}, banks={})
    for index, (_, _, ds, seed) in enumerate(study.BLOCKS):
        for env in ("jets", "turb"):
            old = f"{env}_{study.source.BLOCKS[index][2]}"
            prior["return"]["banks"][old] = dict(starts=[f"r{index}"])
            prior["veto"]["banks"][old] = dict(starts=[f"v{index}"], projected=[f"x{index}"],
                                               sources=dict(contrast=index), inputs={"test": ""})
            inputs = {"test": str(index)}
            proof["banks"][f"{env}_{ds}"] = dict(
                starts=[f"{index}s{j}" for j in range(16)], projected=[f"{index}p{j}" for j in range(16)],
                inputs=inputs, input_id=ident(inputs), sources={"contrast": index}, seed=seed)
    jobs.validate(proof, prior)
    for field, value in (("projected", "x5"), ("starts", "r23"), ("starts", "v31"), ("starts", "6s14")):
        duplicate = deepcopy(proof)
        duplicate["banks"]["jets_211615303"][field][3] = value
        with pytest.raises(ValueError, match="overlap"):
            jobs.validate(duplicate, prior)
    proof["banks"]["turb_211615303"]["sources"]["contrast"] = 31
    with pytest.raises(ValueError, match="Frozen proposal"):
        jobs.validate(proof, prior)


def test_unmodified_historical_roster_and_portable_index(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import json
    import shutil
    from scripts import index_wave10_release as index, replay_wave10_supplements as replay
    from scripts import export_wave10_charge as exp
    from pde_wm.wave10.common import ident
    assert (exp.VERSION, exp.BANK) == (replay.CHARGE, replay.CHARGE_INPUT)
    batch = dict(series="charge", device="cuda", jobs=list(jobs.tasks()))
    ref = dict(series="veto", jobs=list(jobs.parent.tasks()))
    replay.validate_charge(batch, ref)
    for key, item in (("train_ds", 1), ("n", 8), ("ds", 0), ("preview", [1]*8), ("block", 9)):
        corrupt = deepcopy(batch)
        corrupt["jobs"][1][key] = item
        with pytest.raises(ValueError):
            replay.validate_charge(corrupt, ref)

    a = tmp_path/"wave10_archive"
    for group in ("planning", "veto", "return", "charge"):
        (a/group).mkdir(parents=True)
    for path in (jobs.PIN, jobs.parent.PIN, jobs.feedback.PIN_FILE):
        shutil.copyfile(path, a/"planning"/path.name)
    pin = exp.read(jobs.PIN)
    parents, banks = {}, {}
    (a/"veto/manifest.json").write_text('{"input_certificate":"v"}')
    (a/"return/manifest.json").write_text('{"certificate":"r"}')
    for p in ref["jobs"]:
        group = f"{p['env']}_{p['ds']}"
        fit = dict(path=group, state_id=ident(group))
        parents[p["experiment_id"]] = p, group, fit
        ds = 211615303+509*((p["ds"]-151081003)//487)
        bank = f"{p['env']}_{ds}"
        names = [bank+f"_{i}" for i in range(16)]
        banks[bank] = dict(starts=names, projected=[ident(v) for v in names], input_id=ident(bank),
                           sources={"contrast": fit})
    proof = dict(banks=banks, parents={"veto": "v", "return": "r"}, publication=pin)
    certificate = ident(proof)
    with gzip.open(a/"charge/preflight.json.gz", "wb") as f:
        f.write(index.canonical(dict(**proof, sha256=certificate)))
    manifest = dict(jobs=192, input_certificate=certificate, lock=pin, shards={})
    for group, configs in exp.plan(pin).items():
        content = []
        for c in configs:
            name = f"{c['env']}_{c['ds']}"
            bank = banks[name]
            r = dict.fromkeys(index.KEYS, "test")
            r.update(device="cuda", status="complete", git_commit=pin["git_commit"], exit_code=0,
                     checkpoint=bank["sources"]["contrast"]["path"], experiment_id=c["experiment_id"],
                     configuration=c, failure_reason=None, runtime=10., source_sha256=pin["source_sha256"],
                     earlier_attempts=[], starts=bank["starts"], projected=bank["projected"],
                     metrics=dict(input_id=bank["input_id"], sources=bank["sources"], trace=ident(c)))
            content.append(index.canonical(r))
        data = b"".join(content)
        with gzip.open(a/"charge"/(group+".jsonl.gz"), "wb") as f:
            f.write(data)
        manifest["shards"][group] = dict(jobs=len(configs), sha256=hashlib.sha256(data).hexdigest())
    (a/"charge/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="input certificate"):
        index.charge_follow_up(tmp_path, set(), parents)
    monkeypatch.setattr(replay, "CHARGE_INPUT", certificate)
    info = index.charge_follow_up(tmp_path, set(), parents)
    assert info["jobs"] == 192 and info["fresh_starts"] == 1024
    assert info["directional_tests"] == 0 and info["primary_fits"] == 64
    with pytest.raises(ValueError):
        index.charge_follow_up(tmp_path, {batch["jobs"][0]["experiment_id"]}, parents)
