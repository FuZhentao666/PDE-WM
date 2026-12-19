"""A separate history check precedes both pilot evaluations on the matched Jets replay."""
from copy import deepcopy
import json

import pytest
from scripts import run_wave10_precision as registered
from scripts import replay_wave10_supplements as replay
from scripts import reproduce_wave10 as reproduce


def fixture():
    return [dict(series="jets_precision", args=["--stage", stage], device=dev,
                 source=dict(git_commit=replay.JETS_PRECISION[0], source_sha256=replay.JETS_PRECISION[1]),
                 entry="scripts/run_wave10_precision.py", folder="outputs/wave10_precision/jobs",
                 jobs=registered.roster(stage))
            for stage, dev in (("prepare", "cpu"), ("evaluate", "cuda"))]


def test_precision_groups():
    batches = fixture()
    replay.validate_precision(batches)
    assert "jets_precision" in reproduce.SUITES
    assert len({replay.launch_record(g) for g in batches}) == 2
    with pytest.raises(ValueError):
        replay.validate_precision(batches[::-1])
    for field in ("block", "seed", "noise", "schedule", "teacher_shards"):
        bad = deepcopy(batches)
        bad[1]["jobs"][33][field] = 1234
        with pytest.raises(ValueError):
            replay.validate_precision(bad)


def test_launch_sequence(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    if root.is_relative_to(replay.ROOT):
        pytest.skip("The replay refuses scratch space in the source tree")
    (root/"groups.jsonl").write_text(json.dumps(dict(group=0, status="complete", jobs=32642)))
    history = root/"earlier"
    history.mkdir()
    batches = fixture()
    monkeypatch.setattr(replay, "devices", lambda *a: None)
    monkeypatch.setattr(replay, "serialize", lambda groups: b"fixed")
    monkeypatch.setattr(replay, "verify_jobs", lambda *a: None)
    commands = []
    def run(cmd, **kwargs):
        assert kwargs["env"]["WAVE10_PRECISION"] == "outputs/wave10_precision"
        commands.append(cmd)
    monkeypatch.setattr(replay.subprocess, "run", run)
    replay.execute(root, [], {}, 4, [0, 1], False, batches, history)
    assert len(commands) == 5
    assert commands[0] == [*commands[1], "--pilot"] and commands[3] == [*commands[4], "--pilot"]
    assert commands[1][-2:] == ["--slots", "4"] and "prepare" in commands[1]
    assert commands[2][-3:] == ["--clear", "--history", str(history)]
    assert commands[4][-3:] == ["--cards", "0", "1"] and "evaluate" in commands[4]
    assert all("--preflight" not in command for command in commands)
    for g in batches:
        assert json.loads((root/replay.launch_record(g)).read_bytes()) == g
    with pytest.raises(ValueError, match="certificates"):
        replay.execute(root, [], {}, 4, [0, 1], True, batches)
    (root/replay.launch_record(batches[0])).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Different diagnostic"):
        replay.execute(root, [], {}, 4, [0, 1], True, batches, history)
