from copy import deepcopy
import numpy as np
import pytest

from scripts import summarize_wave10_host as study


def block():
    rows = {}
    for arm in ["zero",*study.ARMS]:
        rows[arm]=dict(first_nonfinite=[-1]*256, first_physical=[-1]*256,
                       first_latent=None if arm=="zero" else [-1]*256,
                       cost=[10. if arm=="zero" else 11. if arm=="contrast" else 12.]*256,
                       saving=[1.]*256 if arm=="contrast" else None, action=arm)
    return dict(rows=rows)


def ask(data, left="contrast", right="state"):
    return study.contrast(study.endpoints(data),left,right)[0]


def test_block_and_reversal():
    b=block()
    assert ask(b)["win"]==1 and ask(b,right="zero")["win"]==0
    assert ask(b,"reversal","majority")["win"]==1
    b["rows"]["contrast"]["saving"][:128]=[0.]*128
    assert ask(b,"reversal","majority")["margin"]==0
    assert ask(b,"reversal","majority")["win"]==0
    b["rows"]["contrast"]["saving"][1]=None
    assert ask(b,"reversal","majority")["invalid"]==1
    assert ask(b)["win"]==1


@pytest.mark.parametrize("arm,flag",[("zero","first_nonfinite"),("state","first_latent"),
                                      ("contrast","first_physical"),("contrast","first_nonfinite")])
def test_one_alarm_costs_whole_vote(arm,flag):
    b=block()
    b["rows"][arm][flag][78]=500
    row = ask(b)
    assert row["win"]==0 and row["failure"]==1 and row["estimate"]>0
    assert ask(b,"reversal","majority")["win"]==int(arm=="state")


def test_invalidity_and_disagreement():
    b=block()
    b["rows"]["zero"]["cost"][:2]=[None,0.]
    b["rows"]["state"]["cost"][2]=None
    assert ask(b)==dict(estimate=None,margin=None,failure=3,invalid=3,win=0)
    assert ask(b,"reversal","majority")["failure"]==2
    a=np.array([1.,0.,-2.,np.nan,-1.,np.nan])
    c=np.array([0.,2.,1.,0.,np.nan,np.nan])
    assert study.disagree(a,c)==dict(compared=3,different=3,sign_changed=3,positive_lost=1,positive_gained=2,
                                      undefined_gpu=2,undefined_cpu=2)


def test_later_alarm_and_invalid_mask():
    b=block()
    a=b["rows"]["direct"]
    a["first_latent"][:2]=[1,20]
    c=deepcopy(b)
    c["rows"]["direct"]["first_latent"][:3]=[-1,30,3]
    c["rows"]["direct"]["first_physical"][0]=400
    m=study.arm_comparison(study.endpoints(b)["direct"],study.endpoints(c)["direct"])
    assert (m["first_latent_changed"],m["first_latent_new"],m["first_latent_lost"])==(3,1,1)
    assert m["new_bad"]==1 and m["lost_bad"]==0
    a["first_latent"][1]=501
    with pytest.raises(ValueError): study.endpoints(b)


def test_paired_percentiles_and_publication():
    index=np.array([[0,0],[0,1],[1,1]])
    a=study.paired([3.,7.],[4.,8.],index)
    assert a["delta"]==a["delta_low"]==a["delta_high"]==1.
    b=study.paired([3.,7.],[None,8.],index)
    assert b["delta"] is None and b["gpu_mean"]==5. and b["cpu_mean"] is None
    result=ask(block())
    pub=dict(win=1,failed_starts=0,first=result["estimate"])
    study.check_original(result,pub)
    pub["failed_starts"]=1
    with pytest.raises(ValueError): study.check_original(result,pub)


def test_shift_across_cutoff(tmp_path):
    changes, arms = [], []
    for e in study.TASKS:
        for i,(d,k) in enumerate(study.BLOCKS):
            b=block()
            x=study.endpoints(b)
            key=dict(environment=e,dataset=d,training_label=k)
            for r in ["zero",*study.ARMS]:
                arms.append(dict(**key,arm=r,**study.arm_comparison(x[r],x[r])))
            for l,r in study.QUESTIONS:
                v=study.disagree(x["direct"]["gain"],x["direct"]["gain"])
                changes.append(dict(**key, left=l,right=r,**v,gpu_win=int(i<26),cpu_win=int(i<25),
                                     gpu_failure=0,cpu_failure=0,gpu_estimate=i,cpu_estimate=i+1,
                                     new_bad=0,lost_bad=0))
    table, flags = study.summaries(changes,arms)
    assert len(table)==len(flags)==15 and all(r["threshold_changed"]==1 and
             r["gpu_only"]==1 and r["cpu_only"]==0 and r["delta_low"]==1 for r in table)
    from scripts.wave10_report_followups import host_feedback
    import json
    folder=tmp_path/"host_feedback"
    folder.mkdir()
    study.write_csv(folder/"paired.csv",table)
    study.write_csv(folder/"alarms.csv",flags)
    meta=dict(jobs=192,starts=24576,paired_decisions=480,primary_decisions=384,original_threshold=26,
              bootstrap_blocks=32,bootstrap_repeats=20000,seed=20261217,rule_changes=15,wins_gained=0,wins_lost=15)
    (folder/"audit.json").write_text(json.dumps(meta),encoding="ascii")
    assert "15 项跨越门槛" in host_feedback(tmp_path)
