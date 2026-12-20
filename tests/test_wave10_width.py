"""Schedule and identity checks for the GPU panel-width comparison."""
from collections import Counter
from copy import deepcopy

import pytest

from scripts import replay_wave10_width as r


def test_complete_roster():
    a,b=r.roster(),r.parent.roster("evaluate")
    assert len(a)==len({c["experiment_id"] for c in a})==len(b)==320
    assert Counter(c["order"] for c in a)==dict(RNF=54,RFN=54,NRF=53,NFR=53,FRN=53,FNR=53)
    assert r.PERIODS==1664000
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        assert x["block"]==i and x["parent"]==y["experiment_id"]
        assert x["calls"]["R"]==y["arms"]
        assert x["calls"]["N"]==y["arms"][:3]
        assert x["calls"]["F"]==[y["arms"][-1],*y["arms"][:2]]
        for k in ("evaluation","device","n","horizon","ds","seed","schedule","env"):
            assert x[k]==y[k]
    assert r.parent.source()["source_sha256"]==r.PREV["source_sha256"]
    assert r.pins()["config_sha256"]==r.ident(a)


def fake(label):
    fits={name:dict(value=j) for j,name in enumerate(r.s.ARMS[1:])}
    source=dict(input_id="in",coordinate_id="xyz",fits=fits,numerical_abort=None)
    obs={"_".join(map(str,a)):fits[a[0]] for a in r.CALLS[label]}
    return source,dict(input_id="in",coordinate_id="xyz",observer=obs,
                       rows=dict.fromkeys(["zero",*obs]),evaluation_seed=99)


@pytest.mark.parametrize("label",r.INDEX)
@pytest.mark.parametrize("change",["fit","inputs","coordinate","extra","permuted","seed"])
def test_panel_identity(label,change):
    source,report=fake(label)
    r.verify_call(label,report,source,99)
    out=deepcopy(report)
    if change=="fit":
        out["observer"][next(iter(out["observer"]))]["value"]=17
    elif change=="inputs":
        out["input_id"]="different"
    elif change=="coordinate":
        out["coordinate_id"]="other"
    elif change=="extra":
        out["rows"]["more"]=None
    elif change=="permuted":
        out["rows"]=dict(reversed(list(out["rows"].items())))
    else:
        out["evaluation_seed"]=77
    with pytest.raises(ValueError,match="Mismatched"):
        r.verify_call(label,out,source,99)


def test_parent_gate(monkeypatch):
    left,right=r.parent.roster("prepare"),r.parent.roster("evaluate")
    fake={c["experiment_id"]:dict(metrics=dict(test=i)) for i,c in enumerate(left)}
    keys=[r.ident(fake[c["experiment_id"]]["metrics"]) for c in left]
    fake.update({t["experiment_id"]:dict(metrics=dict(prepare_id=keys[i])) for i,t in enumerate(right)})
    monkeypatch.setattr(r.parent,"clearance",lambda lock:keys)
    monkeypatch.setattr(r.parent,"completed",lambda c,lock:fake[c["experiment_id"]])
    r.settled()
    fake[right[-1]["experiment_id"]]["metrics"]["prepare_id"]=keys[0]
    with pytest.raises(ValueError,match="Unlinked"):
        r.settled()


@pytest.mark.parametrize("change",["order","n","device","seconds","hash","aborted","missing","origin"])
def test_no_empty_or_relabelled_call(change):
    task=r.roster()[5]
    source,_=fake("R")
    record=dict(origin=r.ident(source),order="FNR",aborted=False,periods=r.PERIODS,
                panels={k:dict(device="gpu",trace="0"*64,scores="1"*64,seconds=1.) for k in "FNR"})
    r.verify_receipt(record,task,source)
    if change=="order":
        record["panels"]=dict(reversed(list(record["panels"].items())))
    elif change=="n":
        record["periods"]-=1
    elif change=="device":
        record["panels"]["N"]["device"]=None
    elif change=="seconds":
        record["panels"]["R"]["seconds"]=float("inf")
    elif change=="hash":
        record["panels"]["R"]["scores"]="x"*64
    elif change=="aborted":
        record["aborted"]=True
    elif change=="missing":
        del record["panels"]["F"]
    else:
        record["origin"]="1"*64
    with pytest.raises(ValueError):
        r.verify_receipt(record,task,source)


def test_parent_abort_is_unavailable():
    task=r.roster()[0]
    source=dict(numerical_abort=dict(phase="direct",error="FloatingPointError"))
    rec=dict(origin=r.ident(source),order="RNF",aborted=True,periods=0,panels={})
    r.verify_receipt(rec,task,source)
    with pytest.raises(ValueError):
        r.verify_receipt(dict(rec,periods=1),task,source)
