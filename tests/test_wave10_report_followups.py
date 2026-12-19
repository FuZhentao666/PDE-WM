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
    for produce in (f.veto,f.feedback,f.margin,f.separation):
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
