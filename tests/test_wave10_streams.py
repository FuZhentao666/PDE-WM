"""Check deterministic reuse and the predeclared remedies without running a fit."""
import copy

import pytest

from scripts import check_wave10_streams as s


def test_known_aliases_and_span():
    got=s.generator_states()
    assert [v["distinct_state_count"] for v in got]==[49,64,64]
    assert got[0]["conflicts"]==[dict(seed=s.BASE+17+j,forcing_batch=j,sample_batch=j+17) for j in range(15)]
    old=[s.seeds("original",j) for j in range(32)]
    for rule in ("sample","drive"):
        restored=[s.seeds(rule,j) for j in range(32)]
        assert sum(a!=b for x,y in zip(old,restored) for a,b in zip(x,y))==15
        seen=[v for key in restored for v in key]
        assert len(set(seen))==64
    for name,i in (("unknown",1),("drive",-1),("sample",32)):
        with pytest.raises(ValueError):
            s.seeds(name,i)


def test_inventory_identity_and_bad_override():
    source=s.ranges()
    new=s.ranges(True)
    old=s.inventory(source,True)
    assert old["prior_overlaps"]==472 and old["distinct"]==dict(torch=90083,numpy_reset=47040)
    assert old["common_integers_across_engines"]==210
    assert s.inventory(new)["distinct"]==dict(torch=90555,numpy_reset=47040)
    with pytest.raises(ValueError,match="Duplicate generator"):
        s.inventory(source)
    with pytest.raises(ValueError,match="Duplicate generator"):
        s.inventory([*source,copy.copy(source[1])],True)
    with pytest.raises(ValueError,match="Missing known"):
        s.inventory(new,True)


def test_only_intersecting_epochs_change():
    for t in range(1201,1264,2):
        for k in range(1,61):
            before=s.epoch(t,k)
            if t in s.LABELS and k<60:
                assert before==s.epoch(t-1000,k+1)
                assert s.epoch(t,k,True)==200000000+t*1000+k
            else:
                assert s.epoch(t,k,True)==before
    with pytest.raises(ValueError):
        s.epoch(1211,0)


def test_exposed_votes_cannot_change_unexposed_decisions():
    from scripts.replay_wave10_actuation import csv_rows
    path=s.ROOT/"results/wave10_archive/cg_blocks"
    events=csv_rows(path/"events.csv")
    signs=csv_rows(path/"sign_tests.csv")
    rows=s.intervals(events,signs)
    assert len(rows)==108
    assert sum(v["possible_change"] for v in rows if v["scope"]=="external")==2
    assert sum(v["possible_change"] for v in rows if v["scope"]=="any")==4
    for r in rows:
        assert r["low"]<=r["original"]<=r["high"]<=32
        assert r["high"]-r["low"]==r["exposed"]
    with pytest.raises(ValueError):
        s.intervals(events[:-1],signs)
