"""Distinguish valid savings, failed candidates and missing reference costs."""
import csv

import numpy as np
import pytest

from paper.wave10.review import field_check as audit
from scripts import run_wave10_field_case as plan
from scripts import summarize_wave10_field_case as public


def traces(n,h):
    rng=np.random.default_rng(2345)
    t={k:np.zeros((n,h,*sz),np.int8 if k=="choice" else np.float64) for k,sz in audit.SIZES.items()}
    t["initial"]=np.ones(n)
    t["zero"][:]=1.
    t["readout"][:]=rng.normal(size=(n,h,8))
    t["choice"][:]=3
    t["action"][:]=np.clip(-t["readout"]*.25,-.3,.3)*.75
    fields=t["field"]
    fields[:]=np.array([1.,.95,.9,.8,.7])[None,None,:,None]
    fields[:,1:,:,0]+=.4
    fields[:,:,4,0]+=1.
    for j in range(1,min(h,4)):
        fields[:,-j,:,j:]=0.
    return t


def cross(x,ends):
    n,h=x["zero"].shape
    job=dict(next(plan.jobs()),starts=list(range(n)) if n==16 else [15],periods=h)
    formal=list(public.summarize_trace(x,job,ends=ends))
    check=list(audit.rows(x,"flux",0,n,h=h,ends=ends))
    for r,s in zip(formal,check,strict=True):
        assert r.keys()==s.keys()
        for key,v in r.items():
            if isinstance(v,float):
                assert s[key]==pytest.approx(v,abs=1.e-9)
            else:
                assert v==s[key]
    return check


def test_short_prefix_excludes_unscored_future():
    data=traces(16,6)
    a,b,c=cross(data,(1,4,6))[::16]
    assert a["preview_pp"]==a["immediate_pp"] and not a["reversal"]
    assert b["reversal"]==c["reversal"]==1
    expect=(4*.2+.2*(3+2+1)-b["effort"])/4*100
    assert b["preview_pp"]==pytest.approx(expect)


def test_missing_reference_and_candidate():
    x=traces(16,6)
    x["zero"][2,3]=np.nan
    x["field"][1,2,1,1]=np.nan
    x["choice"][1,2]=0
    x["action"][1,2]=0
    x["field"][3,-1,:,0]+=200
    x["readout"][4,3]=101
    x["action"][4,3]=-.3*.75
    out=cross(x,(1,6))
    assert sum(v["valid"] for v in out)==30
    assert out[17]["cost"] is None and out[18]["cost"] is not None
    assert all(out[i]["gain"] is None and out[i]["adverse"] and not out[i]["reversal"] for i in (17,18))
    assert out[19]["physical"] and out[20]["readout_alarm"] and out[18]["untreated_alarm"]


@pytest.mark.parametrize("name",("distance","choice","field","action","zero"))
def test_trace_corruption(name):
    x=traces(1,6)
    if name=="distance":
        x[name][0,2,3]=.3
    elif name=="field":
        x[name][0,5,2,2]=1.
    else:
        x[name].flat[0]=0
    with pytest.raises(ValueError):
        audit.verify(x,1,6)


def test_all_ten_assignments_and_table_join(tmp_path):
    panel=traces(130,500)
    got=audit.result(panel)
    ref=[]
    offset=0
    for job in plan.jobs():
        n=len(job["starts"])
        ref.extend(public.summarize_trace({k:x[offset:offset+n] for k,x in panel.items()},job))
        offset+=n
    dest=tmp_path/"endpoints.csv"
    public.write_csv(dest,ref)
    with dest.open(encoding="ascii") as f:
        expected=list(csv.DictReader(f))
    audit.compare(expected,got)
    assert len(got)==650 and sum(r["slot"]==15 for r in got)==50
    expected[-1]["slot"]="14"
    with pytest.raises(ValueError,match="count or label"):
        audit.compare(expected,got)

def test_report_must_use_the_full_intersection(tmp_path):
    from scripts import wave10_report_followups as report
    src=tmp_path/"charge"
    dst=tmp_path/"field_case"
    src.mkdir()
    dst.mkdir()
    parent=[dict(env="turb",dataset=211621411,proposal=v,start=15,
                 sum2_joint=1,sum4_joint=1,each2_joint=1,each4_joint=1) for v in ("contrast","oracle")]
    public.write_csv(src/"matching.csv",parent)
    plan.save(dst/"validation.json",dict(selected_after_outcomes=True,accelerator=8,cpu=2,decisions=65000,
             candidates=325000,policy="oracle_each4",new_starts=0,added_tests=0,slot=15,
             parent_dataset=211621411,estimates=650))
    rows=audit.result(traces(130,500))
    public.write_csv(dst/"endpoints.csv",rows)
    text=report.field_case(tmp_path)
    assert text.count("16/16")==8 and text.count("1/1")==2
    rows[-4]["gain"]=101.
    public.write_csv(dst/"endpoints.csv",rows)
    with pytest.raises(ValueError,match="charges"):
        report.field_case(tmp_path)
    parent[0]["each4_joint"]=0
    public.write_csv(src/"matching.csv",parent)
    with pytest.raises(ValueError,match="selection"):
        report.field_case(tmp_path)
