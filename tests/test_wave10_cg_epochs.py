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


def test_repaired_votes_cannot_move_other_directions():
    from scripts.summarize_wave10_cg_epochs import vote_pairs
    row=dict(env="a",dataset=1,label=1211,first="C",second="S",alarms=0,expanded_alarms=0,
             win=0,expanded_win=0,gain_pp=-1.)
    def pair(first,**kw):
        before=dict(row,first=first)
        ref={("a",1,first,"S"):before.copy()}
        return vote_pairs([before],[dict(before,**kw)],ref)[0]
    assert pair("C")["exposed"]==0
    assert pair("ph",win=1)["exposed"]==1
    with pytest.raises(ValueError,match="outside scope"):
        pair("C",win=1)
    with pytest.raises(ValueError,match="Unpaired"):
        pair("ph",label=1223)


def test_unchanged_missing_blocks_are_never_filled():
    from scripts.summarize_wave10_cg_epochs import FIELDS,aggregate
    rows=[]
    for _,t in ex.BLOCKS:
        r=dict(env="a",arm="ph",horizon=100,objective="project",label=t)
        for key in FIELDS:
            r.update({"original_"+key:3.,"revised_"+key:4.,"change_"+key:1.})
        rows.append(r)
    rows[0]["original_cost"]=rows[0]["change_cost"]=None
    pair=aggregate(rows,draws=100)
    cost=next(r for r in pair if r["metric"]=="cost" and r["scope"]=="all")
    assert cost["original"] is None and cost["change"] is None and cost["revised"]==4
    assert cost["change_missing"]==1
    assert all(r["change_low"]==1 for r in pair if r["metric"]=="gain")
    with pytest.raises(ValueError,match="Repeated"):
        aggregate(rows+rows[:1],draws=100)
    with pytest.raises(ValueError,match="Incomplete"):
        aggregate(rows[:-1],draws=100)


def test_directions_recover_threshold_and_respect_bounds():
    from scripts.summarize_wave10_cg_epochs import decisions
    limits=[]
    votes=[]
    for i in range(54):
        direction=dict(env="test",first=str(i),second="zero")
        limits.append(dict(direction,scope="any",original=25,low=24,high=26))
        for j,(d,t) in enumerate(ex.BLOCKS):
            votes.append(dict(direction,dataset=d,label=t,original_win=int(j<25),revised_win=int(j<26),
                              original_expanded_win=0,revised_expanded_win=0))
    assert all(r["gained"]==r["threshold_changed"]==1 and r["lost"]==0 for r in decisions(votes,limits))
    limits[0]["high"]=25
    with pytest.raises(ValueError,match="Incompatible"):
        decisions(votes,limits)


def test_same_data_validation_choice_and_relative_change():
    from scripts.summarize_wave10_cg_epochs import fit_pair
    c=dict(env="cg_ks",ds=11,seed=3,method="ph")
    a=dict(env="ks",method="ph",seed=3,dataset_seed=11,epochs=60,batch_size=32,precision="float32",
           anchor_id="abc",split_id="def",best_epoch=60,best_val_loss=.005)
    b=dict(a,best_epoch=55,best_val_loss=.004)
    compared=fit_pair(c,a,b)
    assert compared["relative_change"]==pytest.approx(-20.)
    assert compared["revised_epoch"]==55
    for change in (dict(split_id="other"),dict(anchor_id="alt"),dict(best_epoch=42),
                   dict(best_val_loss=0.),dict(best_val_loss=float("nan"))):
        with pytest.raises(ValueError):
            fit_pair(c,a,dict(b,**change))
