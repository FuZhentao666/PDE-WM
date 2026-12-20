"""Cross-check private and independent arithmetic with 320 synthetic Jet panels."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import build_wave10_precision_packet as packet
from scripts import export_wave10_width as w, summarize_wave10_width as stats
from paper.wave10.review import refits as audit
from tests.test_wave10_precision_packet import simulated


def synthetic(parent):
    for i in range(320):
        z=w.ref.content({k:parent[k] for k in w.ref.PLAN},i)
        aborted=bool(z["aborted"])
        data={k:z[k][[j for _,j in w.SLOTS]] for k in ("first","code","costs")}
        t=np.full((16,256,5),-2 if aborted else -1,dtype="<i2")
        marks=[] if aborted else [["b"*64 for _ in range(5)] for _ in range(18)]
        if i==2:
            # A change in F's own zero alters the gains of its other three policies.
            cost=data["costs"]
            cost[14,-1,34,:2]+=np.float32(.25)
            zero=cost[14,-1,34,0]
            cost[14:,-1,34,3]=(zero-cost[14:,-1,34,0])/zero*100
            for col in (1,3):
                t[[9,13],34,col]=490
                marks[14][col]="3"*64
            marks[14][4]="7"*64
            t[[9,13],34,4]=495
            data["first"][14,34,0]=495
            # A latent change on N's direct policy and a byte-only discrepancy on R.
            marks[13][4]="c"*64
            data["first"][13,14,1]=21
            t[8,14,4]=21
            marks[9][0]="1"*64
        r=dict(metrics=dict(aborted=aborted,periods=0 if aborted else 1664000),
               configuration=dict(block=i),parent_arrays=w.array_hash(z),earlier_attempts=[],fingerprints=marks)
        w.validate_values(z,w.encode(data,t),marks)
        yield r,data,t


def test_anonymous_grouping_reader(monkeypatch,tmp_path):
    data=simulated()
    for k,v in w.ref.blank(True).items():
        data[k][199]=v
    monkeypatch.setattr(w,"records",lambda folder,history:synthetic(data))
    archive=tmp_path/"panel_width"
    archive.mkdir()
    stats.summarize(archive)
    packed,expected=packet.grouping(archive,None,data)
    original=tmp_path/"jets_precision"
    original.mkdir()
    (original/"validation.json").write_text('{"numerical_aborts":1}',encoding="ascii")
    w0=[dict(horizon=v["horizon"],arm="union",failure=v["P"],failure_blocks=v["P_blocks"])
        for v in expected["risk"]]
    stats.write_csv(original/"counts.csv",w0)
    from scripts.wave10_report_followups import width
    assert "81,920" in width(tmp_path) and "N→F" in width(tmp_path)
    w0[0]["failure"]="0"
    stats.write_csv(original/"counts.csv",w0)
    with pytest.raises(ValueError,match="Different parent union"):
        width(tmp_path)
    verified=audit.verify_width(data,packed,expected)
    assert verified["risk"][-1]["added_R_NF"]==2
    assert verified["risk"][-1]["zero_disagree"]==1
    assert verified["risk"][-1]["NF"]==273
    assert all(x["missing"]==256 for x in verified["trace"])
    assert sum(x["changed"]for x in verified["trace"])==7
    assert [q["changed"] for q in verified["prefix"] if
            q["right"]=="F" and q["metric"]=="gain" and q["horizon"]==500]==[0,1,1,1,0,1,1]
    tamper=deepcopy(expected)
    tamper["prefix"][0]["changed"]="3"
    with pytest.raises(ValueError,match="Grouping count"):
        audit.verify_width(data,packed,tamper)
    # Both the reordering and the attached evidence are mandatory.
    packed["when"][2,13,34,1]=489
    with pytest.raises(ValueError,match="triangle"):
        audit.verify_width(data,packed,expected)
    packed["when"][2,13,34,1]=490
    packed["first"][199,0,0,3]=1
    with pytest.raises(ValueError,match="aborted"):
        audit.verify_width(data,packed,expected)
    packed["first"][199,0,0,3]=0
    packet.write_arrays(tmp_path/"width.npz",packed)
    (tmp_path/"width.json").write_text(json.dumps(expected),encoding="utf8")
    out=tmp_path/"checked"
    out.mkdir()
    audit.width_packet(tmp_path,data,out)
    assert verified==json.loads((out/"width.json").read_bytes())
