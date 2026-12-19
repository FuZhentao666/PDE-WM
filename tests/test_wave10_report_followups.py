"""Check both sides of the publication gates with constructed block votes."""
from pathlib import Path

import pytest

from pde_wm.wave10.study import write_csv,write_gz
from scripts import wave10_report_followups as f
from scripts import summarize_wave10_return as rt


def test_unreleased(tmp_path):
    panel=tmp_path/"return"
    panel.mkdir()
    (panel/"manifest.json").write_bytes(b'{"jobs":8}')
    for produce in (f.veto,f.feedback,f.margin,f.charge,f.separation,f.actuation,f.platform,f.host_feedback,f.feedback_pair,f.crossing):
        assert produce(tmp_path)==""


def test_feedback_report(tmp_path):
    panel=tmp_path/"return"
    panel.mkdir()
    (panel/"manifest.json").write_bytes(b'{"jobs":392}')
    assert tuple(x for x,_ in f.FEEDBACK)==rt.EVENTS
    v=dict(seed=20261217,B=20000,batches=64,groups=610,contrasts=1180,tests=16,phase="independent")
    write_gz(panel/"summary.json.gz",dict(validation=v))
    votes=[dict(env=e,train_ds=j,**{k:int(j<i+20) for i,k in enumerate(rt.EVENTS)})
           for e in f.FLOWS for j in range(32)]
    write_csv(panel/"tests.csv",rt.tests(votes))
    write_csv(panel/"events.csv",votes)
    group=f.rows(Path(__file__).resolve().parents[1]/"results/wave10_archive/return/groups.csv")
    for r in group:
        r.update(batches=32,starts=8192)
    write_csv(panel/"groups.csv",group)
    text=f.feedback(tmp_path)
    assert "6/16" in text and "4/16" in text and "0.9g⋆" in text
    votes[0][rt.EVENTS[0]]=0
    write_csv(panel/"events.csv",votes)
    with pytest.raises(ValueError,match="Vote"):
        f.feedback(tmp_path)


def test_missing_and_counts():
    assert f.count(dict(mean="0.0625",missing_blocks="0"),32)==2
    for x,n in (("0.0626",0),("0",3),("1.0625",0)):
        with pytest.raises(ValueError,match="Invalid assigned count"):
            f.count(dict(mean=x,missing_blocks=n),32)
    f.equal_sum(dict(mean=""),dict(mean="1"))
    with pytest.raises(ValueError,match="cost identity"):
        f.equal_sum(dict(mean="1.1"),dict(mean=".5"),dict(mean=".4"))


def test_report_crossing(tmp_path,monkeypatch):
    import json
    import numpy as np
    from scripts import summarize_wave10_crossing as s
    folder=tmp_path/"crossing"
    folder.mkdir()
    n=s.TOTAL
    k=np.arange(n)
    on=k%9!=0
    q=np.random.default_rng(1223).uniform(.1,2.,(n,20,3))
    group=dict(costs=q,reference=q[:,0],strict=on&(k%5==0),ok=on&(k%2==0),eligible=on)
    monkeypatch.setattr(s,"BOOTSTRAP",11)
    cells=[r for time in ("first","strict","50") for r in s.interval_rows(s.endpoints(group,time))]
    grid=[dict(env=e,scheme=mode,policy=p) for e in f.FLOWS for mode in f.SCHEMES for p in s.cr.POLICIES]
    checks=[dict(**tags,timing=t,selected=int(on.sum()),passed=int(group["ok"].sum()),
                 native_linear_max=1.e-6,native_inviscid_max=1.e-8) for tags in grid for t in s.cr.TIMES]
    meta=dict(blocks=32,starts_per_block=64,paths=24576,trials_per_period=20,branches_per_trial=3,
              interval_denominator=n,bootstrap=20000,seed=20261217,events=576,groups=len(checks),
              periods=sum(r["selected"] for r in checks),passed=sum(r["passed"] for r in checks))
    (folder/"summary.json").write_text(json.dumps(meta),encoding="ascii")
    write_csv(folder/"checks.csv",checks)
    write_csv(folder/"interventions.csv",[dict(**tags,**r) for tags in grid for r in cells])
    assert "24,576" in f.crossing(tmp_path)


def test_report_actuation(tmp_path):
    import json
    import numpy as np
    from scripts import summarize_wave10_actuation as ac, summarize_wave10_platform as masks
    folder=tmp_path/"actuation"
    folder.mkdir()
    obs={}
    actions=[]
    costs=[]
    for kind,panels,fits,charges in ((ac.MAIN,327,759,159232000),(ac.PILOT,6,12,3072000)):
        obs[kind]=dict(jobs=panels,policies=fits,charges=charges,decisions=fits*128000)
        for i,e in enumerate(f.INTERNAL):
            for arm in ac.ARMS:
                num=(37 if arm=="fir" else 72) if kind==ac.MAIN else 1
                for mode in (("native","wide","host") if kind==ac.MAIN else ("native","wide")):
                    actions.append(dict(plant=kind,env=e,arm=arm,precision=mode,decisions=128000*num,
                                        fits=num,equal_digests=num if mode=="native" else None,
                                        finite_equal=128000*num,finite_different=0,nonfinite_equal=0,
                                        nonfinite_different=0,max_abs=0.,over_1e6=0))
            for q in ac.PANEL_FIELDS:
                n=(charges//3)+(i<charges%3)
                costs.append(dict(plant=kind,env=e,quantity=q,values=n,different=0,
                                  nonfinite=0,class_changed=0,max_abs=0.))
    write_csv(folder/"plant.csv",costs)
    write_csv(folder/"commands.csv",actions)
    (folder/"audit.json").write_text(json.dumps(dict(observations=obs)),encoding="ascii")
    assert "97,152,000" in f.actuation(tmp_path)
    blank=masks.events(np.zeros((256,500),bool))
    union={e:{k:blank for k in ("field_1pct","alarm_changed","invalid_changed")} for e in f.INTERNAL}
    (folder/"platform.json").write_text(json.dumps(union),encoding="ascii")
    assert "256" in f.platform(tmp_path)
