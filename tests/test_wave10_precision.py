"""The precision study must use new draws, paired arms and a separate execution root."""
import hashlib
import json

import pytest

from pde_wm import wave10_precision as s
from scripts import run_wave10_precision as runner


def test_design():
    from pde_wm.wave10 import internal_study as original
    cpu, gpu = map(runner.roster, s.ROLES)
    assert len({x["experiment_id"] for x in cpu+gpu}) == 640
    assert s.streams() == 320*820
    for i, (c, g) in enumerate(zip(cpu, gpu, strict=True)):
        assert c["ds"] == g["ds"] == 17150033+1103*i
        assert c["seed"] == g["seed"] == 130019+37*i
        assert c["block"] == g["block"] == i
        assert c["device"] == "cpu" and g["device"] == "cuda"
        assert g["ds"] not in original.RESERVED and g["evaluation"] == g["ds"]+740000
        assert g["arms"] == [original.law(k, original.MAIN["jets"]) for k in s.ARMS[1:]]
        assert g["n"] == 256 and g["horizon"] == 500
    assert s.ARMS == ("zero", "contrast", "state", "direct", "fir")
    assert sum(s.SIZES.values())*len(s.BLOCKS) == 337920
    assert 20*99**298 >= 100**298 and 20*99**299 < 100**299
    lock = runner.pins()
    assert lock["config_sha256"] == runner.ident(cpu+gpu)
    if runner.LOCK.is_file():
        frozen = json.loads(runner.LOCK.read_bytes())
        assert {**lock, "git_commit": frozen["git_commit"]} == frozen


def test_guard_shared_random_state():
    with pytest.raises(ValueError):
        s.streams([(41003, 711), (41020, 713)])
    with pytest.raises(ValueError):
        s.streams([(51300, 234), (51400, 234)])
    with pytest.raises(ValueError):
        s.streams([(51113, 20301)])


def test_refuse_reused_start():
    initial = {k: [hashlib.sha256(f"{k}{i}".encode()).hexdigest() for i in range(n)]
               for k, n in s.SIZES.items()}
    seen = set()
    s.unique(initial, seen)
    assert len(seen) == 1056
    with pytest.raises(ValueError, match="overlap"):
        s.unique(initial, seen)
    initial["test_id"][0] = initial["train_100"][-1]
    with pytest.raises(ValueError):
        s.unique(initial, set())


def test_failed_fit_and_incomplete_job(tmp_path):
    c = runner.roster("prepare")[0]
    v = s.numerical(dict(runtime_seconds={}), "prepare", FloatingPointError("invalid"))
    assert v["numerical_abort"]["phase"] == "prepare"
    patch = {"source_sha256": "x", "git_commit": "rev"}
    folder = tmp_path/c["experiment_id"]
    home = folder/"attempt_1"
    home.mkdir(parents=True)
    status = dict(**patch, device="cpu", status="complete", exit_code=0, failure_reason=None,
                  metrics=v, configuration=c, artifact_path=str(home))
    for file, obj in [(folder/"config.json", c), (folder/"status.json", status),
                      (home/"metrics.json", v), (home/"run.json", status)]:
        runner.runner.dump(file, obj)
    assert runner.completed(c, patch, tmp_path) == status
    runner.runner.dump(home/"metrics.json", {})
    with pytest.raises(ValueError):
        runner.completed(c, patch, tmp_path)


def test_separate_roots(monkeypatch, tmp_path):
    from pde_wm.wave10 import common
    monkeypatch.setattr(s, "FOLDER", tmp_path)
    with pytest.raises(ValueError):
        s.verify_paths()
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", tmp_path/"data")
    s.verify_paths()


def test_fixed_and_neural_can_share_a_batch():
    import torch
    from pde_wm.wave10 import observer, fir
    readers = [observer.Causal(x) for x in (
        observer.Observer(36, 48, 8), observer.Observer(36, 48, 8), observer.Observer(36, 8, 8), fir.FIR(36))]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        for k in range(2):
            v = [x.update(k, torch.randn(8,36), torch.ones(8,36), torch.zeros(8,8)) for x in readers]
            hidden = torch.cat([x.memory[0].abs().amax(1, keepdim=True) for x in readers])
            assert hidden.shape == (32,1) and torch.isfinite(hidden).all()
            assert torch.cat([y for _, y in v]).shape == (32,8)
