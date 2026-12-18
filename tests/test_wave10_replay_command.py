"""Exercise the replay interface with configurations and scratch fixtures only."""
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from pde_wm.wave10 import external_confirm as cg, internal_study as study
from scripts import replay_wave10_simulations as replay


def generator(env="ks1d_burnin", ds=42):
    n, h, m, sigma, val = {"ks1d_burnin": (400, 20, 8, .02, 32), "ns2d_jets_switch": (256, 16, 36, .02, 32),
                            "ns2d_turb_switch": (400, 16, 16, .03, 64)}[env]
    cmd = (f"scripts/generate_datasets.py --env {env} --out-dir data/wave10/d{ds} --total-trajs {n} "
           f"--horizon {h} --num-sensors {m} --noise-std {sigma} --val-trajs {val} "
           f"--test-trajs 64 --seed {ds} --device cpu")
    return replay.Job(replay.BASE, None, f"data_{env}_{ds}",
                      dict(kind="generation", env=env, ds=ds, method=None, seed=None, schedule=None, command=cmd))


def test_frozen_matrix_with_synthetic_assignments(monkeypatch):
    rows = [generator(env, ds) for env in ("ks1d_burnin", "ns2d_jets_switch", "ns2d_turb_switch")
            for ds in (42, 202709)]
    monkeypatch.setitem(replay.PINS, "cli", replay.fingerprint(rows))
    for rev, digest, source, phases in (
        (replay.STUDY, "c605cc07341aa9b4049ce90cd17429eb053e6b1306609ad19282f543d8bdf2cd",
         study, study.ALL_PHASES),
        (replay.CG, "50fbe6822bcffad80ae68a21795f413b7c076d8ec28dca81a45a1bf855d14d66",
         cg, cg.PHASES),
    ):
        for phase in phases:
            for c in source.recipes(phase):
                rows.append(replay.Job(rev, digest, c["experiment_id"], c))
    counts = Counter()
    for batch, expected in (("external-confirm", cg.PHASES), ("internal", ("generation", *study.PHASES)),
                            ("replica", ("generation", "internal_generate", *study.replication.PHASES))):
        groups = replay.plan(reversed(rows), batch)
        assert tuple(k[0] for k in groups) == expected
        for (phase, rev, device), tasks in groups.items():
            if phase == "generation":
                assert len(tasks) == 6 and rev == replay.BASE
            elif batch == "external-confirm":
                assert rev == replay.CG
                counts["cg"] += len(tasks)
            elif batch == "replica" and phase == "internal_generate":
                assert len(tasks) == 15
            else:
                assert rev == replay.STUDY
                counts[device] += len(tasks)
    assert counts == {"cg": 720, "cuda": 6179, "cpu": 19528}
    rows[-1].configuration["seed"] += 1
    with pytest.raises(ValueError, match="altered"):
        replay.plan(rows, "external-confirm")


def test_untrusted_commands_and_dependencies(monkeypatch):
    job = generator()
    for cmd in ("bash -c echo", job.configuration["command"] + " --out-dir /tmp",
                job.configuration["command"].replace(" 42 ", " 1 "), "x && " + job.configuration["command"]):
        with pytest.raises(ValueError):
            replay.initial_args(job._replace(configuration=dict(job.configuration, command=cmd)))
    with pytest.raises(ValueError):
        replay.initial_args(job._replace(experiment_id="../../x"))
    with pytest.raises(ValueError):
        replay.initial_args(job._replace(git_commit="HEAD"))
    jobs = [replay.Job("a"*40, "b"*64, name, cfg) for name, cfg in (
        ("switch1", dict(kind="switch", source="panel1")), ("panel1", dict(kind="panel")),
        ("grid", dict(kind="teach", collect_grid=True)), ("teacher", dict(kind="teach")),
        ("refine", dict(kind="withdrawal_refine", source="switch1")))]
    monkeypatch.setitem(replay.PINS, "cli", replay.fingerprint([]))
    monkeypatch.setitem(replay.PINS, "development", replay.fingerprint(jobs))
    assert [k[0] for k in replay.plan(jobs, "development")] == [
        "teach", "remeasure", "panel", "switch", "withdrawal_refine"]
    jobs[0].configuration["source"] = "unknown"
    monkeypatch.setitem(replay.PINS, "development", replay.fingerprint(jobs))
    with pytest.raises(ValueError, match="prior trajectory"):
        replay.plan(jobs, "development")


def test_manifest_plan_is_read_only_and_checked(tmp_path, monkeypatch, capsys):
    job = generator()
    monkeypatch.setitem(replay.PINS, "cli", replay.fingerprint([job]))
    monkeypatch.setattr(replay, "verify_sources", lambda _: {})
    name = "wave10_archive/records/procedures.jsonl.gz"
    shard = tmp_path / name
    shard.parent.mkdir(parents=True)
    line = replay.canonical(job._asdict())
    shard.write_bytes(gzip.compress(line))
    stamp = dict(records=1, uncompressed_sha256=hashlib.sha256(line).hexdigest())
    manifest = tmp_path / "wave10_manifest.json"
    manifest.write_bytes(replay.canonical(dict(base=replay.BASE, files={name: stamp})))
    root = tmp_path / "unused"
    args = ["--results", str(tmp_path), "--batch", "generation", "--run-root", str(root)]
    replay.main(args)
    assert not root.exists() and json.loads(capsys.readouterr().out)["jobs"] == 1
    shard.write_bytes(gzip.compress(line.replace(b'"kind":', b'"kind" : ')))
    with pytest.raises(ValueError, match="Corrupted shard"):
        replay.main(args)
    manifest.write_bytes(replay.canonical(dict(base=replay.BASE, files={"../unexpected.jsonl.gz": stamp})))
    with pytest.raises(ValueError, match="manifest path"):
        replay.main(args)
    for options in (["--execute"], ["--resume"], ["--slots", "0"], ["--cards", "1", "1"]):
        with pytest.raises(SystemExit):
            replay.main(options)


def test_private_cli_subprocess_and_restart(tmp_path, monkeypatch):
    job = generator()
    groups = {(job.phase, job.revision, "cpu"): [job]}
    # A tiny stand-in records invocation once and refuses to overwrite a file.
    script = b"""
import os, pathlib, sys
assert os.environ['WAVE10_DATA'] == 'data/wave10'
assert os.environ['WAVE10_OUTPUT'] == 'outputs/wave10'
assert os.environ['HIP_VISIBLE_DEVICES'] == '-1'
path = pathlib.Path(sys.argv[sys.argv.index('--out-dir') + 1])
path.mkdir(parents=True)
(path / 'ks1d_burnin_dataset.pt').write_bytes(b'fixture')
"""
    sources = {job.revision: {"scripts/generate_datasets.py": script}}
    root = tmp_path / "new run"
    monkeypatch.setenv("WAVE10_OUTPUT", str(tmp_path / "forbidden"))
    monkeypatch.setenv("WAVE10_DATA", str(tmp_path / "forbidden"))
    replay.execute(root, groups, sources, 1, [], False)
    prefix = root / replay.OUTPUT / "initial" / job.experiment_id
    assert prefix.with_suffix(".args").read_text().split(" ", 3)[-1].strip() == job.configuration["command"]
    assert prefix.with_suffix(".exit").read_text().startswith("0 ")
    from scripts.export_wave10 import original
    with monkeypatch.context() as m:
        m.chdir(root)
        record = original(prefix.with_suffix(".args"))
        assert record["configuration"] == job.configuration and record["status"] == "complete"
    replay.execute(root, groups, sources, 1, [], True)
    assert not (tmp_path / "forbidden").exists()
    with pytest.raises(FileExistsError):
        replay.execute(root, groups, sources, 1, [], False)
    with pytest.raises(ValueError, match="same private"):
        replay.execute(root, {}, sources, 1, [], True)
    (root / replay.initial_args(job)[1]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed historical"):
        replay.execute(root, groups, sources, 1, [], True)
    (root / "sources" / job.revision / "scripts/generate_datasets.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed replay source"):
        replay.execute(root, groups, sources, 1, [], True)


def test_development_dispatch_and_original_registered_entrypoint(tmp_path):
    # Both branches use a fresh interpreter. No simulator, data or trained state.
    script = b"""
import json, os, sys, pathlib
def source():
    return dict(git_commit=os.environ['WAVE10_COMMIT'], source_sha256='d'*64)
def record(cfg, mode):
    path = pathlib.Path(os.environ['WAVE10_OUTPUT']) / 'jobs' / cfg['experiment_id']
    path.mkdir(parents=True)
    (path / 'status.json').write_text(json.dumps(dict(**source(), status='complete', configuration=cfg)))
    (path / mode).touch()
def recipe(phase):
    yield dict(kind='generate', experiment_id='frozen', preregistration=dict(phase=phase))
def main():
    assert sys.argv[1:] == ['--phase', 'internal_generate', '--slots', '4']
    record(next(recipe('internal_generate')), 'original')
def dispatch(rows, opts):
    assert opts.cards == [2, 5] and opts.slots == 2
    for cfg in rows:
        record(cfg, 'dispatcher')
"""
    root = tmp_path / "private"
    source = "e" * 40
    test = replay.Job(source, "d"*64, "dev", dict(kind="panel", experiment_id="dev", device="cuda"))
    frozen = replay.Job(source, "d"*64, "frozen", dict(kind="generate", experiment_id="frozen",
                                                    preregistration=dict(phase="internal_generate")))
    groups = {(test.phase, source, "cuda"): [test], (frozen.phase, source, "cpu"): [frozen]}
    replay.prepare_root(root, groups, {source: {replay.ORCHESTRATOR: script}}, False)
    for key, rows in groups.items():
        replay.dispatch(root, key, rows, 4, [2, 5])
    assert (root / replay.OUTPUT / "jobs/dev/dispatcher").exists()
    assert (root / replay.OUTPUT / "jobs/frozen/original").exists()
    altered = frozen._replace(configuration={**frozen.configuration, "seed": 4})
    with pytest.raises(subprocess.CalledProcessError):
        replay.dispatch(root, (frozen.phase, source, "cpu"), [altered], 4, [])


def test_resume_keeps_live_worker_and_records_dead_attempt(tmp_path, monkeypatch):
    job = replay.Job("f"*40, "a"*64, "test_run", dict(kind="prepare"))
    groups = {(job.phase, job.revision, "cpu"): [job]}
    folder = tmp_path / replay.OUTPUT / "jobs" / job.experiment_id
    attempt = folder / "attempt_42"
    attempt.mkdir(parents=True)
    (folder / "active").mkdir()
    state = dict(**job._asdict(), node=replay.socket.gethostname(), pid=123, status="running",
                 artifact_path=str(attempt))
    (folder / "status.json").write_bytes(replay.canonical(state))
    alive = True
    def check(pid, signal):
        assert (pid, signal) == (123, 0)
        if not alive:
            raise ProcessLookupError
    monkeypatch.setattr(replay, "os", SimpleNamespace(name="posix", kill=check))
    with pytest.raises(RuntimeError, match="Verify"):
        replay.recover_interrupted(tmp_path, groups)
    assert (folder / "active").exists()
    alive = False
    replay.recover_interrupted(tmp_path, groups)
    assert not (folder / "active").exists()
    assert json.loads((attempt / "interrupted.json").read_bytes())["status"] == "interrupted"


def test_card_preflight_precedes_data_generation(tmp_path, monkeypatch):
    root = tmp_path / "unused"
    groups = {("panel", "a"*40, "cuda"): []}
    with pytest.raises(ValueError, match="--cards"):
        replay.execute(root, groups, {}, 2, [], False)
    cards = []
    def unavailable(command, *, env, check):
        assert check and "CUDA_VISIBLE_DEVICES" not in env and "ROCR_VISIBLE_DEVICES" not in env
        compile(command[-1], "<probe>", "exec")
        cards.append(env["HIP_VISIBLE_DEVICES"])
        if cards[-1] == "7":
            raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(replay.subprocess, "run", unavailable)
    with pytest.raises(subprocess.CalledProcessError):
        replay.execute(root, groups, {}, 2, [4, 7], False)
    assert cards == ["-1", "4", "7"] and not root.exists()


def test_archive_matches_recorded_content_and_ignores_outer_git(tmp_path):
    rev = "77d1f93836aa91974edc6ed9a2efbc4bbe0addbf"
    digest = "2a7150a5bc87e8bd17529e27fa759f28b7ccd40507e6ccbba9f59b56710ee7f3"
    job = replay.Job(rev, digest, "not_launched", dict(kind="bank"))
    assert job.revision.startswith("f622e14")
    if not (replay.REPO / ".git").exists() or rev not in replay.git("rev-list", "HEAD").decode().splitlines():
        pytest.skip("Historical-source test needs a full Git clone")
    root = tmp_path / "scratch"
    groups = {(job.phase, job.revision, "cpu"): [job]}
    sources = replay.verify_sources(groups)
    replay.prepare_root(root, groups, sources, False)
    # Deliberately place the sources below a different Git repository.
    (tmp_path / ".git/objects").mkdir(parents=True)
    (tmp_path / ".git/refs").mkdir()
    (tmp_path / ".git/HEAD").write_text(rev + "\n")
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip() == rev
    cmd = [sys.executable, "-I", "-B", "-c",
           'import runpy, sys, json; print(json.dumps(runpy.run_path(sys.argv[1])["source"]()))',
           str(root / "sources" / job.revision / replay.ORCHESTRATOR)]
    reported = json.loads(subprocess.check_output(cmd, cwd=root, env=replay.environment(root, job.revision)))
    assert reported == {"git_commit": job.revision, "source_sha256": digest}
    with pytest.raises(ValueError, match="ancestor"):
        replay.verify_sources({"fake": [job._replace(git_commit="0"*40)]})
    with pytest.raises(ValueError, match="content mismatch"):
        replay.verify_sources({"fake": [job._replace(source_sha256="1"*64)]})
