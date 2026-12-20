"""Audit receipts and fresh synthetic input draws. Never open a panel or fitted model."""
import gzip
import json

import pytest
import torch

from scripts import check_wave10_risk_overlap as q


def evaluation(name="eval", env="turb", initial=900001, noise=930002):
    tag = lambda label: q.digest([name, label])
    inputs = {k: tag(k) for k in ("initial", "raw_initial", "noise", "forcing", "drive")}
    proof = dict(inputs=inputs, input_id=q.digest(inputs), starts=[tag("r0"), tag("r1")],
                 projected=[tag("c0"), tag("c1")], seed=noise)
    return dict(id=name, env=env, role="evaluation", initial=initial, noise=noise, proof=proof,
                noise_rows=[tag("n0"), tag("n1")], drive_rows=[tag("d0"), tag("d1")])


def training(name="fit", env="turb", ds=710001, seed=218):
    tag = lambda label: q.digest([name, label])
    fp = dict(sizes={k: 1 for k in q.SPLITS}, starts={k: [tag(k)] for k in q.SPLITS},
              hashes={k: tag("payload_"+k) for k in q.SPLITS}, dataset_env=f"ns2d_{env}_switch")
    teach = [dict(training_seed=5_000_000+100*ds+j, input_id=tag(["teacher", j]), stream_id=tag(["stream", j]))
             for j in range(8)]
    return dict(id=name, env=env, role="training", ds=ds, seed=seed, fingerprint=fp, teaching=teach)


def history(*rows):
    hist = dict(schema=q.SCHEMA, rows=list(map(q._assignment, rows)), gaps=[], ranges=[], replay_failures=[])
    hist["coverage"] = q._coverage(hist)
    return hist


def test_no_match_is_scope_limited_and_missing_evidence_visible():
    current = training()
    del current["teaching"]
    other = evaluation()
    del other["drive_rows"]
    h = history(evaluation("old", "jets", 12345, 67891))
    result = q.audit([current, other], h)
    assert result["status"] == "no_match_in_checked_inputs" and "independent" not in result
    assert result["assignment_gaps"] == {"fit": ["training_projected", "teaching"], "eval": ["drive_rows"]}
    assert not result["matches"] and not result["seed_matches"]
    json.dumps(result, allow_nan=False)


def test_cross_split_cross_task_and_projected_matches():
    old = training("old", env="jets")
    a = evaluation("a")
    a["proof"]["starts"][1] = old["fingerprint"]["starts"]["train_100"][0]
    b = evaluation("b", initial=91, noise=111)
    b["proof"]["projected"][0] = a["proof"]["projected"][1]
    b["drive_rows"][0] = b["drive_rows"][1]
    result = q.audit([a, b], history(old))
    assert result["status"] == "review_collisions"
    assert result["counts"]["raw"]["shared_with_history"] == 1
    assert result["counts"]["projected"]["repeated_in_new"] == 1
    assert result["counts"]["drive_rows"]["repeated_in_new"] == 1
    raw = next(m for m in result["matches"] if m["field"] == "raw")
    assert raw["history"] == [["old", "jets", "raw:train_100", 0]]
    assert raw["new"] == [["a", "turb", "raw", 1]]


def test_training_input_stream_and_evaluation_noise_can_collide_separately():
    old = training("prior", ds=1, seed=991)
    train = training()
    train["teaching"][7]["stream_id"] = old["teaching"][1]["stream_id"]
    train["teaching"][4]["input_id"] = old["teaching"][5]["input_id"]
    target = evaluation("pair", initial=12, noise=890008)
    current = evaluation()
    current["noise_rows"][1] = target["noise_rows"][0]
    result = q.audit([train, current], history(old, target))
    assert {m["field"] for m in result["matches"]} == {"teacher_input", "teacher_stream", "noise_rows"}
    assert not result["seed_matches"]


def test_intersections_include_offsets_update_endpoints_and_low32():
    past = training("old", ds=80, seed=992)
    hist = history(past)
    hist["ranges"] = [["legacy_interval", 8_000_000+2180000+798, 8_000_000+2180000+802]]
    current = training()
    start = 5_000_000 + 100*80 + 17 + 2**32
    test = evaluation(initial=start, noise=current["teaching"][2]["training_seed"]-17)
    hits = q.audit([current, test], hist)["seed_matches"]
    assert hits == q.check_seed_plan([current, test], hist)
    assert any(r["match"] == "low32" and r["first"] == start and r["scope"] == "history" for r in hits)
    assert any(r["other"] == "legacy_interval" and r["count"] == 2 for r in hits)
    assert any(r["scope"] == "new" and r["first"] == test["noise"]+17 for r in hits)
    assert not any(r["scope"] == "new" and r["other"] == r["new"] for r in hits)


@pytest.mark.parametrize("damage", ["seed", "id", "hash", "length", "teacher", "task", "split"])
def test_wrong_receipts_rejected(damage):
    a, b = training(), evaluation()
    if damage == "seed":
        b["noise"] += 1
    elif damage == "id":
        b["id"] = a["id"]
    elif damage == "hash":
        b["proof"]["inputs"]["initial"] = q.digest("changed")
    elif damage == "length":
        b["noise_rows"].pop()
    elif damage == "teacher":
        a["teaching"][1]["training_seed"] += 1
    elif damage == "task":
        a["env"] = "jets"
    else:
        a["fingerprint"]["hashes"].pop("train_100")
    with pytest.raises(ValueError):
        q.audit([a, b], history(evaluation("past")))


def test_cli_roundtrip_and_corrupt_index(tmp_path):
    past = evaluation("past")
    path = tmp_path/"index.json.gz"
    q.save(path, history(past))
    with pytest.raises(FileExistsError):
        q.save(path, history(past))
    target = tmp_path/"new.json"
    target.write_text(json.dumps([past]))
    report = tmp_path/"report.json"
    assert q.main(["--index", str(path), "--assignments", str(target), "--out-report", str(report)]) == 2
    assert json.loads(report.read_bytes())["status"] == "review_collisions"
    invalid = tmp_path/"corrupt.json.gz"
    body = q._read_json(path)
    body["history"]["rows"][0]["parts"]["raw"].pop()
    with gzip.open(invalid, "wt") as f:
        json.dump(body, f)
    with pytest.raises(ValueError):
        q.load_history(invalid)


@pytest.mark.parametrize("env", q.ENVS)
def test_long_replay_matches_true_generator_and_rejects_changed_noise(env):
    from pde_wm import wave10_veto as v
    from pde_wm.wave10.common import tensor_id
    spec = dict(initial=902770112, noise=902990113, n=3, horizon=12)
    bank, proof = v.inputs(env, spec["initial"], spec["noise"], spec["n"], spec["horizon"])
    before = torch.random.get_rng_state()
    raw, noise, fp, drive = q._long_inputs(env, spec)
    assert torch.equal(before, torch.random.get_rng_state())
    assert q._project(raw)[0] == proof["projected"]
    assert [tensor_id(x) for x in raw] == proof["starts"]
    assert torch.equal(noise, bank["noise"]) and torch.equal(drive, bank["drive"])
    assert tensor_id(fp) == proof["inputs"]["forcing"]
    assigned = dict(id="self", env=env, role="dev", proof=proof, **spec,
                    noise_rows=[tensor_id(x) for x in noise], drive_rows=[tensor_id(x) for x in drive])
    assert q.HEX.fullmatch(q.verify_evaluation(assigned, spec["horizon"]))
    with pytest.raises(ValueError):
        q.verify_evaluation(dict(assigned, initial=spec["initial"]+1), spec["horizon"])
    row = q._row("demo", env, "example")
    q._proof(row, spec["initial"], spec["noise"], proof)
    row["replay"] = spec
    row["parts"]["noise_bank"] = [q.digest("corrupt")]
    h = dict(rows=[row], gaps=[], replay_failures=[])
    q._supplement(h, (), True)
    assert "noise_rows" not in row["parts"] and len(row["parts"]["drive_rows"]) == 3
    assert [r["field"] for r in h["replay_failures"]] == ["noise_bank"]


def test_replay_rng_matches_short_generator_without_a_simulation(monkeypatch):
    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.wave10.common import SPECS
    from scripts import generate_datasets as gen
    # No PDE step affects this check. The actual draw order, actions,
    # perturbations, paired sensor masks and decorrelated goals are retained.
    monkeypatch.setitem(SPECS, "jets", (34, 16, 36, .02, 3))
    ds = 49811209
    n, h = 4, 16
    cpu = torch.device("cpu")
    before = torch.random.get_rng_state()
    derived = q._short_starts("jets", ds, n)
    assert torch.equal(before, torch.random.get_rng_state())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ds)
        env = build_env("ns2d_jets_switch", resolution=64)
        monkeypatch.setattr(env, "step", lambda x, *a, **kw: x)
        monkeypatch.setattr(env, "compute_functionals", lambda x: x[:, 0, 0, 0])
        monkeypatch.setattr(env, "directional_action_perturbation", lambda x, *a, **kw: (x, x, x))
        for split, size in zip(q.SPLITS, (34, 3, n, n, n), strict=True):
            full = gen.collect_trajectories(env, size, h, cpu, num_sensors=36, noise_std=.02,
                                            include_eval_masks=split.startswith("test"),
                                            forcing_mode="drift" if split == "test_drift" else "jump")
            assert torch.equal(full["u"][:,0], derived[split])
            if split == "train_100":
                pairs = round(34*h*.05)//2
                k = (34*h-2*pairs)//h
                gen.collect_rademacher_perturbations(env, full["u"][:k], full["a"][:k], pairs, cpu,
                                                     forcing_params_pool=full["forcing_params"][:k])


def test_project_new_training_checks_native_rows(tmp_path):
    from pde_wm.wave10.common import tensor_id
    row = training()
    root = tmp_path/f"d{row['ds']}"
    root.mkdir()
    pack = {}
    for i, k in enumerate(q.SPLITS):
        x = torch.zeros(1, 1, 1, 64, 64)
        x[0, 0, 0, 0, i] = 1.
        pack[k] = dict(u=x)
        row["fingerprint"]["starts"][k] = [tensor_id(x[0,0])]
    torch.save(pack, root/"ns2d_turb_switch_dataset.pt")
    result = q.project_training(row, [tmp_path])
    assert set(result["projected_splits"]) == set(q.SPLITS)
    assert "training_projected" not in q._assignment(result)["gaps"]
    row["fingerprint"]["starts"]["test_ood"][0] = q.digest("bad")
    with pytest.raises(ValueError):
        q.project_training(row, [tmp_path])


@pytest.mark.skipif(not (q.ARCHIVE/"veto/preflight.json.gz").is_file(), reason="Full historical receipts absent")
def test_public_archive_coverage_and_review_packet():
    result = q.build_history()
    assert result["input_assignments"] == 394
    assert result["review_matches"] in (0, 74, 394)
    for env, count, streams in (("turb", 74032, 312), ("jets", 414408, 2872)):
        summary = result["coverage"][env]["distinct"]
        assert summary["raw"] == count and summary["projected"] == 2560
        assert summary["teacher_stream"] == streams and summary["teacher_input"] == streams
        assert env+":noise_rows_partial" in result["gaps"]
