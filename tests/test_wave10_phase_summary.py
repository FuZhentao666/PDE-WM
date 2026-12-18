"""Blockwise event semantics in the predeclared phase experiment."""
import numpy as np
import pytest

from scripts import summarize_wave10_phase as summary


def panel():
    def item(g):
        return dict(cost=np.full(256,100.-g),zero=np.full(256,100.),failure=np.zeros(256,dtype=bool))
    p={}
    for j in (0,4):
        p[j]={name:item(g) for name,g in [
            ("zero",0),(f"g{j}",2),(f"g{4-j}",-1),("fixed_cross",1),(f"g{j+8}",-4),
            ("corrected_pi",1),(f"g{j+16}",1),("reverse",-2),(f"g{j+2}",1),(f"g{j+3}",-1),
            ("lag2",1),("lag3",-1),("lag0",2),("lag4",-2)]}
    p["moments"]={k:item(int(k in ("nominal","match_nominal","yoke_nominal")))
                  for pair in summary.MOMENT_PAIRS for k in pair}
    return p


def test_both_actuator_settings_and_alarm_on_one_path():
    p=panel()
    assert all(x["win"]==1 for x in summary.event_scores("jets",42,p))
    p[4]["g7"]["cost"][:]=100.
    p[0]["g0"]["failure"][12]=True
    p["moments"]["supervised"]["failure"][2]=True
    p["moments"]["yoke_nominal"]["cost"][11]=np.nan
    rows=summary.event_scores("jets",42,p)
    assert [x["event"] for x in rows if not x["win"]]==[1,2,4,5,9,11,16]
    assert rows[0]["failed_starts"]==1 and rows[0]["min_margin_pp"]>0
    assert rows[4]["min_margin_pp"]==0 and rows[15]["min_margin_pp"] is None


def test_all_members_including_the_untreated_reference():
    p=panel()
    p[4]["zero"]["failure"][80]=True
    rows=summary.event_scores("jets",42,p)
    assert [x["win"] for x in rows]==[0]*7+[1]*9
    p[0]["zero"]["cost"][1]+=1
    with pytest.raises(ValueError):
        summary.event_scores("jets",42,p)


def test_whole_batch_signs_and_family_size():
    events=[dict(environment=env,event=j,dataset=d,win=int(i<23+j),failed_starts=0)
            for env in summary.ph.TASKS for j in range(1,17) for i,d in enumerate(summary.ph.BLOCKS)]
    tests=summary.sign_tests(events)
    assert len(tests)==32
    assert [r["passes"] for r in tests[:3]]==[0,1,1]
    assert tests[1]["sensitivity_85"]>.05>tests[2]["sensitivity_85"]
    assert tests[0]["lower_simultaneous"]<.5<tests[1]["lower_simultaneous"]
    with pytest.raises(ValueError):
        summary.sign_tests(events[:-1])
    with pytest.raises(ValueError):
        summary.sign_tests([events[1],*events[1:]])
