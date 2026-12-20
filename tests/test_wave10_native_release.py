"""Native follow-up dependency order, fresh fit linkage, published job accounting and resume checks."""
from copy import deepcopy
import json
import shutil

import pytest
from scripts import index_wave10_release as release
from scripts import replay_wave10_supplements as replay
from scripts import reproduce_wave10 as reproduce
from scripts import export_wave10_cg_veto as ledger


def group():
    return dict(series="cg_veto",args=[],device="cpu",entry="scripts/run_wave10_cg_overlap.py",
                source=dict(git_commit=replay.CG_VETO[0],source_sha256=replay.CG_VETO[1]),
                folder="outputs/wave10_cg_veto/jobs",jobs=list(ledger.ex.recipes()))


def test_external_plan():
    batch=group()
    replay.validate_native(batch)
    assert "cg_veto" in reproduce.SUITES and replay.launch_record(batch)=="cg_veto.jsonl"
    for field in ("method","evaluation_seed","seed","ds","bank","n"):
        bad=deepcopy(batch)
        bad["jobs"][20][field]=674
        with pytest.raises(ValueError,match="plan"):
            replay.validate_native(bad)
    batch["jobs"][7]=batch["jobs"][0]
    with pytest.raises(ValueError,match="plan"):
        replay.validate_native(batch)


def test_native_execution_order(tmp_path,monkeypatch):
    root = tmp_path.resolve()
    if root.is_relative_to(replay.ROOT):
        pytest.skip("Use scratch space outside the source tree")
    (root/"groups.jsonl").write_text(json.dumps(dict(group=0,status="complete",jobs=32642)))
    batch=group()
    monkeypatch.setattr(replay,"devices",lambda *a:None)
    monkeypatch.setattr(replay,"serialize",lambda groups:b"fixed")
    monkeypatch.setattr(replay,"verify_jobs",lambda *a:None)
    commands=[]
    def run(cmd,**kwargs):
        assert kwargs["env"]["WAVE10_COMMIT"]==replay.CG_VETO[0]
        assert kwargs["env"]["HIP_VISIBLE_DEVICES"]=="-1"
        commands.append(cmd)
    monkeypatch.setattr(replay.subprocess,"run",run)
    replay.execute(root,[],{},4,[0],False,[batch])
    assert len(commands)==5
    assert any(str(s).endswith("export_wave10_cg_blocks.py") for s in commands[0])
    assert [c[-1] for c in commands[1:4]]==["--smoke","--preflight","--pilot"]
    assert commands[3]==[*commands[4],"--pilot"] and commands[4][-2:]==["--slots","4"]
    assert "--cards" not in commands[-1]
    folder=root/"outputs/wave10_cg_blocks/publicFinal"
    folder.mkdir(parents=True)
    (folder/"manifest.json").write_text("{}")
    replay.execute(root,[],{},4,[0],True,[batch])
    assert commands[5][-1]=="--verify"
    (root/replay.launch_record(batch)).write_text("{}")
    with pytest.raises(ValueError,match="Different diagnostic"):
        replay.execute(root,[],{},4,[0],True,[batch])


def test_all_external_headers(tmp_path,monkeypatch):
    # Test only the release index. The numerical export tests use native steps separately.
    archive=tmp_path/"wave10_archive"
    if not (ledger.DEST/"preflight.json.gz").is_file():
        pytest.skip("Requires the public input archive")
    for name in ("cg_veto/preflight.json.gz","cg_blocks/manifest.json","planning/cg_veto_overlap_lock.json",
                 "planning/cg_veto_lock.json"):
        (archive/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ledger.DEST.parent/name,archive/name)
    slots=ledger.read_gz(archive/"cg_veto/preflight.json.gz")["study"]["roster"]
    groups,pin=ledger.registry()
    (archive/"cg_veto/manifest.json").write_text(json.dumps(dict(lock=pin,jobs=576,
        shards={k:dict(jobs=192,sha256="test") for k in groups},preflight_sha256=ledger.BANK)))
    change={}
    def entries(folder,name,check):
        for c in groups[name.split(".")[0]]:
            e,d,m=c["env"],c["ds"],c["method"]
            grant=slots[f"{e}_{d}"]
            model=grant["models"][m]
            data=dict(zero={"mock":d})
            row=dict(experiment_id=c["experiment_id"],configuration=c,device="cpu",runtime=1,
                     node="test",artifact_path="test",pid=1,exit_code=0,git_commit=replay.CG_VETO[0],
                     source_sha256=replay.CG_VETO[1],status="complete",failure_reason=None,earlier_attempts=[],
                     hypothesis=c["hypothesis"],environment=e,dataset_seed=d,training_seed=c["seed"],
                     evaluation_seed=c["evaluation_seed"],test_seed=c["bank"],outcomes=data,
                     endpoints_id=ledger.ident(data),checkpoint=model["observer_id"] or model["dynamics_id"]
                     or model["anchor_id"],metrics=dict(models=model,inputs=ledger.ident(grant["inputs"]),
                                                        replays=4,preflight=ledger.BANK))
            row.update(change)
            yield row
    monkeypatch.setattr(release,"entries",entries)
    info=release.native_follow_up(tmp_path,set())
    assert info["jobs"]==576 and info["process_hours"]==.16 and info["prior_f32_matches"]==2
    change.update(checkpoint="wrong fit")
    with pytest.raises(ValueError,match="assignment"):
        release.native_follow_up(tmp_path,set())
