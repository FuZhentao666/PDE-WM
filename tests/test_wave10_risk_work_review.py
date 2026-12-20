"""Accounting for pre-launch aborts, successful reruns and dormant devices."""
from pathlib import Path
import pytest

from paper.wave10.review import risk_work as w


def synthetic():
    c={"k":1}
    h=w.rr.digest(c)
    name="a_0000_"+h[:10]
    first=dict(configuration=h,job=name,attempt="attempt_000",pid=42,start="2026-12-20T02:00:00+00:00",
                end="2026-12-20T02:01:00+00:00",seconds=59.9,device="cpu",card="-2",git="source",
                abnormal={"code":1},type="RuntimeError",diagnostic_sha256="1"*64,state="failed")
    last=dict(first,attempt="attempt_001",pid=43,start=first["end"],end="2026-12-20T02:02:00+00:00",
              state="complete",records="0"*64,summary="a"*64)
    del last["abnormal"]
    return dict(job=name,config=c,attempts=[first,last],periods=None,rk4=None,output_bytes=17)


def test_preserve_failed_attempt_in_cost():
    j=synthetic()
    w.check_attempt(j,"source")
    out=w.cost([j])
    assert out["attempts"]==2 and out["completed"]==1 and out["failures"]==1
    assert out["periods"]=="" and out["seconds"]==119.8


def test_attempt_errors():
    for attr,value in (("start","2026-12-20T01:00:00+00:00"),("card","0"),("state","failed"),
                       ("attempt","attempt_002"),("git","wrong"),("pid",0)):
        j=synthetic()
        j["attempts"][-1][attr]=value
        with pytest.raises(ValueError):
            w.check_attempt(j,"source")


def test_artifacts_if_present():
    root=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"
    if not (root/"work"/"receipts.json.gz").is_file():
        pytest.skip("Optional work archive absent")
    rows=w.verify(root)
    assert len(rows)==9 and rows[-1]["device"]=="cpu"
    assert sum(q["completed"] for q in rows if q["device"]=="BW1000_H")==385
