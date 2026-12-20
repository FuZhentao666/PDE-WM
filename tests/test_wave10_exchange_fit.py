"""Tests of fixed streams and development-only supply isolation."""
from pathlib import Path

import pytest
import torch

from pde_wm import wave10_exchange_fit as f


def test_input_claims_are_complete():
    p=Path("results/wave10_risk/exchange_registration/physical.json")
    if not p.exists():
        pytest.skip("input claims bundled separately")
    m=f.read(p)
    assert f.cm.sha(p)==f.AUDIT and m["allowed"]
    assert m["registration"]==f.s.LOCK and set(m["claims"])==set(m["supply"])
    jobs=[f.design(r,v,m["supply"][r["id"]]) for r in f.plan.schedule() for v in f.VARS]
    assert len({f.digest(c) for c in jobs})==192
    assert all(c["proof"]["revision"]==f.proof.SUPPLY for c in jobs)
    assert not any("noise" in c or "initial" in c or "claims" in c for c in jobs)
    err=m["audit"]
    assert err["assignment_gaps"]=={"fit_"+q["id"]:["teaching"] for q in f.plan.schedule()}
    for key,size in (("raw",52736),("projected",52736),("drive_rows",16384),("noise_rows",16384)):
        assert err["counts"][key]==dict(occurrences=size,distinct=size,shared_with_history=0,repeated_in_new=0)


def test_layout_reuses_the_same_fields():
    def chunk(j):
        data={name:torch.full((1,2,3),j) for name in ("clean","work","action","z")}
        data["valid"]=torch.ones((1,2),dtype=torch.bool)
        return dict(data=dict(data,translated=data["clean"]+10),header={},
                    stamp=dict(operators="x",noise=.03,shard=j,variant="base",configuration="a"))
    pieces=[chunk(j) for j in range(8)]
    base,_,_=f.materialize(pieces,"base")
    layout,_,_=f.materialize(pieces,"layout")
    assert torch.equal(layout["old"],base["clean"]) and torch.equal(layout["clean"],base["clean"]+10)
    for key in ("work","action","z","valid"):
        assert torch.equal(layout[key],base[key])
    with pytest.raises(AssertionError):
        f.materialize(pieces,"single")
    pieces[3]["stamp"]["shard"]=2
    with pytest.raises(AssertionError):
        f.materialize(pieces,"layout")


def test_resume_requires_valid_data(monkeypatch,tmp_path):
    record=dict(variant="base",shard=2,configuration="xyz")
    monkeypatch.setattr(f,"streams",lambda *a:(record,()))
    def generate():
        return dict(header={"x":torch.ones(1)},data={"clean":torch.zeros(3)}),dict(noise=.1)
    monkeypatch.setattr(f.tr,"generate",generate)
    _,m=f.shard(tmp_path,{},2,[])
    _,q=f.shard(tmp_path,{},2,[])
    assert q["sha"]==m["sha"] and not m["resumed"] and q["resumed"]
    del _  # Close the memory map before injecting test corruption on Windows.
    path=tmp_path/"teacher_2.pt"
    raw=torch.load(path,weights_only=True)
    raw["data"]["clean"][0]=7
    torch.save(raw,path)
    with pytest.raises(AssertionError):
        f.shard(tmp_path,{},2,[])
