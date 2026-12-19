"""Validate immutable CG epoch intervention and restart safeguards."""
from collections import Counter
from types import SimpleNamespace

import pytest

from pde_wm import wave10_cg_blocks as ex
from scripts import replay_wave10_cg_epochs as correction
from scripts import check_wave10_streams as protocol,wave10_stream_jobs as jobs


def test_tasks_retain_all_affected_parents():
    tasks=correction.plan(ex)
    assert len(tasks)==216
    assert Counter(s["configuration"]["stage"] for s in tasks)=={"train":96,"eval":120}
    parents=set()
    for r in tasks:
        c=r["configuration"]
        label=c["seed"]
        assert label in protocol.LABELS and r["id"].endswith(c["experiment_id"])
        assert r["epoch_seeds"][-1]==110000+label
        assert len(set(r["epoch_seeds"]))==60
        if c["stage"]=="train":
            parents.add(r["id"])
        assert r["fit"] in parents
    assert len(parents)==96


def test_epoch_routing_handles_resumed_training(tmp_path):
    seen=[]
    log=tmp_path/"epoch-log.jsonl"
    hook=correction.Schedule(SimpleNamespace(manual_seed=seen.append,other=42),1211,log)
    assert hook.other==42
    hook.manual_seed(1211)
    for i in range(1,34):
        hook.manual_seed(protocol.epoch(1211,i))
    with pytest.raises(ValueError,match="Unmatched"):
        correction.log_check(log,1211)
    for i in range(31,61):
        hook.manual_seed(protocol.epoch(1211,i))
    assert len(correction.log_check(log,1211))==63
    assert seen[:2]==[1211,201211001] and seen[-1]==111211
    with pytest.raises(ValueError,match="seed call"):
        hook.manual_seed(422)


def test_job_paths_are_immutable(tmp_path):
    p=tmp_path/"config.json"
    jobs.bind(p,dict(val="a"))
    jobs.bind(p,dict(val="a"))
    with pytest.raises(ValueError):
        jobs.bind(p,dict(val="b"))
    with pytest.raises(FileExistsError):
        jobs.put(p,{"val":"z"})
    assert jobs.read(p)=={"val":"a"}
    with jobs.lease(tmp_path,"test"):
        with pytest.raises(FileExistsError):
            with jobs.lease(tmp_path,"test"):
                pass
    with jobs.lease(tmp_path,"test"):
        assert p.exists()
