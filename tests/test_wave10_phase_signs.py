"""Synthetic public evidence only. No simulator, checkpoint or study data."""
import csv
import gzip
import hashlib
import json
import math
import sys

import numpy as np
import pytest

from pde_wm.wave10.public_arrays import pack
from scripts import check_wave10_phase_signs as audit


def test_exact_binomial_and_lower_limits():
    assert audit.sign_test(0)["lower_simultaneous"] == 0.
    assert audit.sign_test(32)["lower_simultaneous"] == pytest.approx((.05/32)**(1/32))
    assert audit.sign_test(25)["exact_p"] == 4514873/2**32
    assert audit.sign_test(25)["lower_simultaneous"] == pytest.approx(.5108231918179394, abs=1e-14)
    for wins in range(33):
        row = audit.sign_test(wins)
        assert row["passes"] == (wins >= 25)
        assert (row["sensitivity_85"] <= .05) == (wins >= 26)
        assert (row["lower_simultaneous"] > .5) == row["passes"]


def margins(jet):
    if jet is None:
        return dict(zero=0, nominal=4, supervised=2, match_nominal=3, match_supervised=3,
                    threehalf_supervised=3, diagonal=2, isotropic=2, unadjusted=2,
                    yoke_nominal=3, yoke_supervised=2)
    gains = dict(zero=0, fixed_cross=2, corrected_pi=2, reverse=-4, oracle=5, half=1, opposed=-2,
                 lag0=1, lag2=1, lag3=-1, lag4=-1, lag8=-1)
    labels = (0, 4, 2, 3, 8, 16) if jet == 0 else (4, 0, 6, 7, 12, 20)
    gains.update({f"g{g}": m for g, m in zip(labels, (4, 2, 1, -1, -2, 1))})
    return gains


def panels():
    result = {}
    for j in (None, 4, 0):
        g = {k: np.full(256, v, dtype=float) for k, v in margins(j).items()}
        f = {k: np.zeros(256, dtype=bool) for k in g}
        result[j] = audit.Panel(g, f, str(j is None), {"500": [512 if j is None else 256]*256})
    return result


@pytest.mark.parametrize("jet,arm,tie,lost", [
    (0, "g4", 4, {1}), (4, "fixed_cross", 4, {2}),
    (4, "g12", 0, {3}), (0, "corrected_pi", 0, {3}), (4, "g20", 0, {3}),
    (4, "reverse", 0, {4}), (0, "g2", 0, {5}), (4, "g7", 0, {5}),
    (4, "lag2", 0, {6}), (0, "lag3", 0, {6}),
    (0, "lag0", 0, {7}), (4, "lag4", 0, {7}),
    (None, "nominal", 0, {8, 9, 10, 12, 13, 14, 15}),
    (None, "supervised", 4, {9, 11}), (None, "match_supervised", 4, {10}),
    (None, "match_nominal", 2, {11}), (None, "threehalf_supervised", 4, {12}),
    (None, "diagonal", 4, {13}), (None, "isotropic", 4, {14}),
    (None, "unadjusted", 4, {15}), (None, "yoke_supervised", 3, {16}),
])
def test_all_conjunctions_and_ties(jet, arm, tie, lost):
    p = panels()
    p[jet].gains[arm][:] = tie
    assert {k for k, (win, _) in audit.score(p).items() if not win} == lost


def test_whole_block_and_indices_are_not_votes_or_alarm_counts():
    p = panels()
    p[None].gains["nominal"][:255] = -1.
    p[None].gains["nominal"][255] = 256.
    p[0].failures["g0"][[1, 2]] = True
    p[0].failures["g4"][1] = True
    p[4].failures["g0"][[2, 3]] = True
    p[4].failures["zero"][4] = True
    p[0].failures["oracle"][:] = True
    out = audit.score(p)
    assert out[8] == (True, 0)
    assert out[1] == (False, 4) and out[4] == (False, 3)
    assert out[3] == (False, 1) and out[16] == (True, 0)
    p[None].failures["zero"][3] = True
    assert all(audit.score(p)[k] == (False, 1) for k in range(8, 17))
    p[4].denominators["500"][7] += 1
    with pytest.raises(ValueError, match="untreated"):
        audit.score(p)


def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def inputs(env, ds):
    data = dict(initial=digest((env, ds)), noise=digest((env, ds, "noise")), forcing=digest(ds))
    return dict(starts=[digest((ds, i)) for i in range(256)], inputs=data,
                input_id=audit.ident(data), seed=audit.SEEDS[ds])


def design(env, jet):
    j = jet or 0
    desc = dict(env=env, jet=j, precision="float32", arrays={}, fixed_response=digest(0),
                nominal_design=digest("basis"), inverse=digest("inverse"), native=digest("native"),
                projector=digest("projector"), load=digest(("load", j)), actuator=digest(("actuator", j)))
    starts = [(0, 0), (0, 8), (8, 32), (8, 24), (0, 16), (0, 56), (8, 16), (8, 40), (0, 48)]
    for g in (audit.offsets(j) if jet is not None else (0, 4)):
        coords = [(y+g+16*i, x+g-16*i) for y, x in starts for i in range(4)]
        a = np.array(coords[:audit.SPEC[env][2]], dtype="<i8") % 64
        desc["arrays"][str(g)] = dict(points=a.tolist(), ids=audit.tensor_id(a), response=digest(g-j),
                                      displacement=g-j, phase_rad=math.pi*(g-j)/8)
    return desc


def calibration(env, jet):
    sigma = audit.SPEC[env][3]
    if jet is not None:
        return dict(env=env, ds=42, seed=42, state_id=audit.FROZEN[env], objective="load_filter",
                    coverage="forcing", sensors="cosine_grid", taps=6, rank=2, noise_std=sigma,
                    n=2048, horizon=192, stream_id=digest(env), rows=101)
    d = dict(training_data=42, frozen_id=audit.FROZEN[env], stream=digest(env), windows=101,
             sigma=sigma, moments=digest("moments"), weights={k: digest(k) for k in margins(None)},
             inputs={k: digest(k) for k in ("clean", "executed", "valid")},
             expected_norm=dict(supervised=1., nominal=2.), ratio=.5)
    d["id"] = audit.ident(d)
    return d


def synthetic(env, jet, ds):
    bank = inputs(env, ds)
    dt, steps, _, _ = audit.SPEC[env]
    common = dict(env=env, ds=ds, n=256, horizon=500, dt=dt, substeps=steps, period=dt*steps,
                  device="cuda", input_id=bank["input_id"], zero=digest((env, ds, jet is None)))
    m = dict(inputs=bank["inputs"], starts=bank["starts"], evaluation_seed=bank["seed"],
             device_name="BW1000_H", common=common, source=calibration(env, jet),
             design=design(env, jet), rows={})
    if jet is not None:
        m["source"]["sensor_id"] = m["design"]["arrays"]["0"]["ids"]
    base = 512. if jet is None else 256.
    zero_action, zero_effort = audit.zero_hashes()
    for arm, margin in margins(jet).items():
        fee = 0. if arm == "zero" else .125
        groups = {}
        for t in (20, 50, 100, 200, 500):
            groups[str(t)] = dict(n=256, raw_cost=[base-margin]*256, zero_cost=[base]*256,
                                  state_cost=[base-margin-fee]*256, action_cost=[fee]*256,
                                  gain=[100.*margin/base]*256, physical_failures=0,
                                  n_nonfinite=0, n_zero_invalid=0)
        row = dict(n=256, horizon=500, offset=0, period=dt*steps, pde_dt=dt, pde_substeps=steps,
                   input_id=bank["input_id"], evaluation_seed=bank["seed"], pair_id=audit.ident(common),
                   first_module=[0]*256, module_counts={"ok": 256}, first_latent=None,
                   first_nonfinite=[-1]*256, first_readout=[-1]*256, first_physical=[-1]*256,
                   readout_l2=[.1]*256, mean_norm=[fee]*256, by_horizon=groups,
                   privileged=arm.startswith(("lag", "yoke")) or arm in {"oracle", "reverse"},
                   action_sha256=zero_action if arm == "zero" else digest(arm),
                   effort_sha256=zero_effort if arm == "zero" else digest(fee))
        if jet is not None:
            row["nominal_saving"] = [fee]*256
        m["rows"][arm] = row
    if jet is None:
        m["yoke"] = dict(pairs=128000, unevaluable=0, max_finite_abs_error=0.,
                         max_excess_by_start=[-5e-9]*256, unevaluable_by_start=[0]*256)
    else:
        m["replay"] = dict(negated_source=digest("reverse"), exact_effort=digest(.125))
    return m


def test_yoke_receipt_and_path_failures():
    ds = next(iter(audit.SEEDS))
    m = synthetic("jets", None, ds)
    receipt = m["yoke"]
    receipt["unevaluable"] = receipt["unevaluable_by_start"][0] = 3
    m["rows"]["yoke_nominal"]["readout_l2"][0] = None
    m["rows"]["yoke_supervised"]["first_readout"][2] = 500
    p = panels()
    p[None] = audit.panel(m, dict(ds=ds, env="jets"), inputs("jets", ds))
    assert audit.score(p)[16] == (False, 2)
    assert audit.score(p)[9] == (True, 0)
    receipt["max_excess_by_start"][0] = 1e-24
    with pytest.raises(ValueError, match="excess"):
        audit.check_yoke(receipt)
    receipt["max_excess_by_start"][0] = None
    with pytest.raises(ValueError, match="excess"):
        audit.check_yoke(receipt)
    receipt["unevaluable_by_start"][0] = receipt["unevaluable"] = 500
    assert audit.check_yoke(receipt).sum() == 1
    receipt["unevaluable"] = 499
    with pytest.raises(ValueError, match="counts"):
        audit.check_yoke(receipt)


def test_inconsistent_effort_totals_and_calibration():
    ds = next(iter(audit.SEEDS))
    m = synthetic("jets", None, ds)
    group = m["rows"]["yoke_nominal"]["by_horizon"]["500"]
    group["action_cost"][7] += .25
    group["state_cost"][7] -= .25
    with pytest.raises(ValueError, match="coupled effort totals"):
        audit.panel(m, dict(ds=ds, env="jets"), inputs("jets", ds))
    m["source"]["weights"]["nominal"] = digest("substitution")
    with pytest.raises(ValueError, match="Moment calibration"):
        audit.check_calibration(m["source"], "jets", None)
    m["design"]["arrays"]["4"]["points"].reverse()
    with pytest.raises(ValueError, match="Sensor order"):
        audit.check_design(m["design"], "jets", None)


def test_replay_and_inputs_require_evidence():
    ds = next(iter(audit.SEEDS))
    m = synthetic("turb", 4, ds)
    cfg = dict(env="turb", ds=ds, jet=4)
    for obj, name, change in [
        (m["replay"], "negated_source", digest("wrong")),
        (m["rows"]["g4"], "effort_sha256", digest("wrong")),
        (m["rows"]["reverse"], "action_sha256", digest("wrong")),
        (m["rows"]["g4"]["by_horizon"]["50"], "action_cost", [0.]*256),
        (m["rows"]["zero"], "action_sha256", digest("wrong")),
        (m["rows"]["g0"]["by_horizon"]["500"], "zero_cost", [257.]*256),
        (m["rows"]["g7"], "first_readout", [-1]*255),
        (m, "starts", list(reversed(m["starts"]))),
    ]:
        saved = obj[name]
        obj[name] = change
        with pytest.raises(ValueError):
            audit.panel(m, cfg, inputs("turb", ds))
        obj[name] = saved


def test_alarms_and_gain_recomputation():
    ds = next(iter(audit.SEEDS))
    m = synthetic("turb", 4, ds)
    a = m["rows"]["g4"]
    a["first_physical"][0] = 499
    a["first_module"][2], a["first_nonfinite"][2] = 1, 13
    a["module_counts"] = dict(ok=255, observation=1)
    a["mean_norm"][5] = None
    a["nominal_saving"][5] = None
    g = a["by_horizon"]["500"]
    g["physical_failures"] = 1
    g["state_cost"][7] = None
    g["gain"][11] = g["raw_cost"][11] = None
    g["n_nonfinite"] = 1
    # Rounding at storage precision masks the gain difference at index 12.
    for r in m["rows"].values():
        r["by_horizon"]["500"]["zero_cost"][12] = 2.**40
    untreated = m["rows"]["zero"]["by_horizon"]["500"]
    untreated["raw_cost"][12] = untreated["state_cost"][12] = 2.**40
    g["gain"][12] = 100.
    p = audit.panel(m, dict(ds=ds, env="turb", jet=4), inputs("turb", ds))
    assert np.flatnonzero(p.failures["g4"]).tolist() == [0, 2, 5, 7, 11]
    assert np.isfinite(p.gains["g4"][0]) and np.isnan(p.gains["g4"][11])
    assert p.gains["g4"][12] == 100.*(2.**40-252)/2.**40 < 100.


def test_invalid_denominator_loses_the_coupled_and_uncoupled_events():
    ds = next(iter(audit.SEEDS))
    m = synthetic("jets", None, ds)
    for row in m["rows"].values():
        g = row["by_horizon"]["500"]
        g["gain"][0] = None
        g["zero_cost"][0] = 0.
        g["n_nonfinite"] = g["n_zero_invalid"] = 1
    zero = m["rows"]["zero"]["by_horizon"]["500"]
    zero["raw_cost"][0] = zero["state_cost"][0] = 0.
    p = panels()
    p[None] = audit.panel(m, dict(ds=ds, env="jets"), inputs("jets", ds))
    out = audit.score(p)
    assert all(out[k] == (True, 0) for k in range(1, 8))
    assert all(out[k] == (False, 1) for k in range(8, 17))


def test_no_changed_assignment_or_numerical_replacement():
    c = next(audit.registered(digest("protocol")))
    lock = dict(git_commit="a"*40, source_sha256=digest("source"))
    job = dict(**lock, experiment_id=c["experiment_id"], configuration=c, device="cuda")
    previous = dict(**job, status="failed", failure_reason="oom")
    success = dict(**job, earlier_attempts=[previous], runtime=10., exit_code=0, status="complete",
                   failure_reason=None, card=0, node="fake", metrics=dict(device_name="BW1000_H"))
    audit.check_attempts(success, c, lock)
    for change in [dict(configuration=dict(c, n=64)), dict(git_commit="b"*40),
                   dict(status="complete"), dict(failure_reason="numerical")]:
        success["earlier_attempts"] = [dict(previous, **change)]
        with pytest.raises(ValueError):
            audit.check_attempts(success, c, lock)


def make_gate(phase):
    protocol = (audit.ROOT / "docs/WAVE10_PHASE_PREREGISTRATION.md").read_bytes().replace(b"\r\n", b"\n")
    lock = dict(protocol_sha256=hashlib.sha256(protocol).hexdigest(),
                git_commit="a"*40, source_sha256=digest("synthetic"))
    jobs = list(audit.registered(lock["protocol_sha256"]))
    lock["config_sha256"] = hashlib.sha256(b"".join(audit.canonical(c)+b"\n" for c in jobs)).hexdigest()
    (phase.parent / "planning").mkdir()
    (phase.parent / "planning/phase_lock.json").write_bytes(audit.canonical(lock))
    gate = dict(publication=lock, earlier={}, development={}, banks={})
    for env, total, dev_count in [("turb", 46896, 1312), ("jets", 40032, 960)]:
        old = [f"{k:064x}" for k in range(total)]
        gate["development"][env] = old[:dev_count]
        gate["earlier"][env] = dict(starts=old, count=len(old), ident=audit.ident(old))
        for ds in audit.SEEDS:
            gate["banks"][f"{env}_{ds}"] = inputs(env, ds)
    gate["sha256"] = audit.ident(gate)
    with gzip.open(phase / "preflight.json.gz", "wb", compresslevel=1) as f:
        f.write(audit.canonical(gate))
    return jobs, gate


def ledger(jobs, gate):
    templates = {}
    for i, c in enumerate(jobs):
        ds, env, jet = c["ds"], c["env"], c.get("jet")
        if (env, jet) not in templates:
            raw = dict(metrics=synthetic(env, jet, ds))
            templates[env, jet] = pack(raw)
        # Each yield is serialized before the template is updated. The first
        # row stays raw and all subsequent rows use shuffled byte planes.
        r = templates[env, jet] if i else raw
        bank = gate["banks"][f"{env}_{ds}"]
        m = r["metrics"]
        m.update(starts=bank["starts"], inputs=bank["inputs"], evaluation_seed=bank["seed"])
        m["common"].update(ds=ds, input_id=bank["input_id"], zero=digest((env, ds, jet is None)))
        for row in m["rows"].values():
            row.update(input_id=bank["input_id"], evaluation_seed=bank["seed"], pair_id=audit.ident(m["common"]))
        index = list(audit.SEEDS).index(ds)
        if jet == 0:
            m["rows"]["reverse"]["first_readout"][9] = 500 if index >= 25 else -1
        if jet is None:
            m["rows"]["yoke_nominal"]["first_physical"][3] = 500 if index >= 24 else -1
            m["rows"]["yoke_nominal"]["by_horizon"]["500"]["physical_failures"] = int(index >= 24)
        job = dict(configuration=c, experiment_id=c["experiment_id"], device="cuda",
                   source_sha256=gate["publication"]["source_sha256"], git_commit="a"*40)
        prior = [dict(**job, status="failed", failure_reason="oom")] if i == 0 else []
        r.update(**job, status="complete", exit_code=0, failure_reason=None, node="mock",
                 card=0, runtime=1., earlier_attempts=prior)
        yield r


def tables(phase):
    # Fixed reference values from the beta quantile and fair binomial tail.
    refs = {24: (.0035001833457499743, .4769563406398422), 25: (.0010512007866054773, .5108231918179394),
            32: (2.**-32, .8171595786328871)}
    expected = {}
    with (phase / "batch_events.csv").open("w", newline="") as f, (phase / "sign_tests.csv").open("w", newline="") as g:
        batches, tests = csv.writer(f), csv.writer(g)
        batches.writerow(["environment", "event", "dataset", "win", "failed_starts", "other"])
        tests.writerow(["environment", "event", "wins", "n", "exact_p", "bonferroni_p", "sensitivity_85",
                        "lower_simultaneous", "passes"])
        for env in ("jets", "turb"):
            for event in range(1, 17):
                wins = {4: 25, 16: 24}.get(event, 32)
                p, lower = refs[wins]
                tests.writerow([env, event, wins, 32, p, 32*p, 85*p, lower, wins > 24])
                for i, ds in enumerate(audit.SEEDS):
                    expected[env, event, ds] = i < wins, int(i >= wins)
                    batches.writerow([env, event, ds, int(i < wins), int(i >= wins), "ignored"])
    return expected


def test_packed_and_raw_complete_synthetic_archive(tmp_path, monkeypatch, capsys):
    phase = tmp_path / "wave10_archive/phase"
    (phase / "records").mkdir(parents=True)
    jobs, gate = make_gate(phase)
    shard = "records/synthetic_independent.jsonl.gz"
    digest_lines = hashlib.sha256()
    with gzip.open(phase / shard, "wb", compresslevel=1) as f:
        for record in ledger(jobs, gate):
            line = audit.canonical(record)+b"\n"
            digest_lines.update(line)
            f.write(line)
    meta = {shard: dict(records=192, uncompressed_sha256=digest_lines.hexdigest()),
            "records/development.jsonl.gz": {}}
    (phase / "manifest.json").write_text(json.dumps(dict(files=meta)))
    tables(phase)
    monkeypatch.setattr(sys, "argv", ["check_wave10_phase_signs.py", "--results", str(tmp_path)])
    audit.main()
    assert json.loads(capsys.readouterr().out) == dict(jobs=192, earlier_attempts=1, starts_per_flow=8192,
                                                     blocks_per_flow=32, batch_events=1024, sign_tests=32, passes=30)
    # A valid checksum alone cannot excuse reusing an old start.
    gate["banks"]["turb_7100399"]["starts"][0] = gate["earlier"]["turb"]["starts"][0]
    del gate["sha256"]
    gate["sha256"] = audit.ident(gate)
    with gzip.open(phase / "preflight.json.gz", "wb", compresslevel=1) as f:
        f.write(audit.canonical(gate))
    with pytest.raises(ValueError, match="preflight identities"):
        audit.eligibility(phase, gate["publication"])


def test_corrupt_or_incomplete_evidence(tmp_path):
    expected = tables(tmp_path)
    path = tmp_path / "sign_tests.csv"
    original = path.read_text()
    for change in [original.replace("0.5108231918179394", "0.51081"), original.replace("True", "False"),
                   original+original.splitlines()[1]+"\n", "\n".join(original.splitlines()[:-1])]:
        path.write_text(change)
        with pytest.raises(ValueError):
            audit.check_tables(tmp_path, expected)
    path.write_text(original)
    expected["turb", 16, 7100399] = True, 1
    with pytest.raises(ValueError, match="batch event"):
        audit.check_tables(tmp_path, expected)
    (tmp_path / "records").mkdir()
    name = "records/independent.jsonl.gz"
    (tmp_path / name).write_bytes(gzip.compress(b"{}\n"))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(files={name: dict(records=1, uncompressed_sha256="")})))
    with pytest.raises(ValueError, match="Corrupt shard"):
        list(audit.records(tmp_path))
    with pytest.raises(ValueError, match="Duplicate JSON"):
        audit.parse('{"key":0,"key":1}')
    with pytest.raises(ValueError, match="Nonfinite"):
        audit.parse('{"cost":1e444}')
