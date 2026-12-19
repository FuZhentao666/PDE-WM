"""Check the split between execution recipes and the evidence files."""
from collections import Counter
from copy import deepcopy
import json

import pytest
from scripts import replay_wave10_supplements as replay


def read():
    return replay.recorded(replay.ROOT/"results/wave10_archive/planning/supplements.jsonl.gz")


def test_plan_and_device_counts():
    groups=read()
    assert replay.check_assignment(groups)==replay.EXPECTED
    assert set(g["series"] for g in groups)==set(replay.VERSIONS)==set(replay.SERIES)
    count=Counter()
    for group in groups:
        source=group["source"]
        assert (source["git_commit"],source["source_sha256"])==replay.VERSIONS[group["series"]]
        assert {r["device"] for r in group["jobs"]}=={group["device"]}
        count[group["folder"].split("/")[1]]+=len(group["jobs"])
    assert count==dict(wave10_phase=236,wave10_poles=16,wave10_return=392,
                       wave10_step=152,wave10_substeps=180,wave10_flux=172,wave10_cg_blocks=2112,
                       wave10_crossflow=136,wave10_kernel=194,wave10_ridge=198,wave10_ks_blocks=3296,wave10_ks_analytic=34,wave10_signed_replay=64,
                       wave10_persistence=96,wave10_resolution=192)
    with pytest.raises(ValueError):
        replay.check_assignment(groups[:-1])
    with pytest.raises(ValueError):
        replay.check_assignment(groups+groups[:1])
    damaged=deepcopy(groups)
    damaged[0]["jobs"][1]["horizon"]=100
    with pytest.raises(ValueError):
        replay.check_assignment(damaged)


def test_source_change_and_attempt_guard(tmp_path):
    src={"scripts/example.py":b"x=1\n"}
    target=replay.put(tmp_path.resolve(),"test",src)
    (target/"scripts/example.py").write_bytes(b"x=2\n")
    with pytest.raises(ValueError):
        replay.put(tmp_path.resolve(),"test",src)
    g=read()[0]
    g["jobs"]=g["jobs"][:1]
    c=g["jobs"][0]
    folder=tmp_path/g["folder"]/c["experiment_id"]
    folder.mkdir(parents=True)
    row=dict(g["source"],configuration=c,status="complete",failure_reason=None)
    (folder/"status.json").write_text(json.dumps(row))
    replay.verify_jobs(tmp_path,g)
    (folder/"active").mkdir()
    with pytest.raises(ValueError,match="Missing"):
        replay.verify_jobs(tmp_path,g)


def test_frozen_fit_bindings():
    from scripts.index_wave10_release import check_transfer
    c=next(g for g in read() if g["series"]=="persistence")["jobs"][0]
    specs={}
    fits={}
    for k in c["arms"][1:]:
        t=42 if k in ("fir","load_filter") else c["seed"]
        row=dict(env="jets",objective=k,ds=c["train_ds"],seed=t,sensors="default",
                 state_id=k,anchor_id="a",stream_id="s",path=k,coverage="extended",protocol=1)
        specs[k]=row
        fits[c["train_ds"],k,t]=row.copy()
    check_transfer(c,specs,fits)
    check_transfer(c,specs,{},partial=True)
    with pytest.raises(ValueError,match="primary fit"):
        check_transfer(c,specs,{})
    specs["direct"]["anchor_id"]="wrong"
    with pytest.raises(ValueError,match="primary fit"):
        check_transfer(c,specs,fits,partial=True)
    with pytest.raises(ValueError,match="source"):
        check_transfer(dict(c,seed=43),specs,fits,partial=True)
