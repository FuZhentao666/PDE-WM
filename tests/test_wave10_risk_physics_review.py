"""Validate the offline physical-factor reader without the simulators."""
from pathlib import Path
import csv

import numpy as np
import pytest
from paper.wave10.review import risk_physics as p


def make():
    scales=np.array(p.SCALES)[None,None,:,None]
    fee=scales**2*.01
    total=scales+fee
    x=dict(fee=fee,net=total,valid_branch=np.ones_like(total,bool),square=scales**2,
           alignment=scales-scales**2,amplification=scales+1.,
           proposed=np.ones((1,1,1,8)),accepted=np.ones((1,1,1),bool),
           S1=scales*.1,T1=total+scales*.1)
    return x


def read(x):
    return p.rich_summary({},x,np.array([0]),[50],[1])[0]


def test_fee_is_charged_once_even_if_two_other_identities_pass():
    x=make()
    assert read(x)["both"]==1
    x["net"]+=x["fee"]
    x["T1"]+=x["fee"]
    x["fee"]*=2.
    with pytest.raises(AssertionError):
        read(x)


def test_quarter_candidate_cannot_be_corrupted():
    x=make()
    x["T1"][0,0,1,0]+=.5
    with pytest.raises(AssertionError):
        read(x)


def test_invalid_pulse():
    x=make()
    x["net"][0,0,-1,0]=np.nan
    with pytest.raises(ValueError):
        read(x)
    x["valid_branch"][0,0,-1,0]=False
    a=read(x)
    assert a["both"]==a["long_loss"]==0 and a["invalid"]==1 and a["net"] is None


def bank():
    control=dict(input_ids=["a","b","c"],fit_ids=["f1","f2","f3"],gain=np.zeros((3,4)),
                 cost=np.ones((3,4)),zero=np.ones((3,4)))
    alt=dict(control,gain=np.ones((3,4)),cost=np.full((3,4),.99))
    return {("main","turb","base","low"):control,("main","turb","weaker","low"):alt},alt


def test_assignment_pairing_and_invalid():
    b,alt=bank()
    out=list(p.compare(b))[0]
    assert out["blocks"]==3 and out["n"]==12 and out["higher"]==12 and out["average"]==1.
    alt["gain"][0,0]=np.nan
    out=list(p.compare(b))[0]
    assert out["higher"]==11 and out["invalid"]==1 and out["fit_0"] is None
    assert out["average"] is None and out["cost_difference"] is None
    assert out["zero_difference"]==0 and out["fit_1"]==1.
    alt["input_ids"]=["b","a","c"]
    with pytest.raises(ValueError,match="unpaired factor"):
        list(p.compare(b))


def test_archived_factors_if_present(tmp_path):
    root=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"
    if not all((root/k/"manifest.json").exists() for k in p.GROUPS):
        pytest.skip("Optional development data absent")
    p.run(root,tmp_path)
    for stem,n in (("physics",400),("branches",750),("factors",66)):
        with (tmp_path/(stem+".csv")).open(encoding="utf8") as f:
            assert len(list(csv.DictReader(f)))==n
