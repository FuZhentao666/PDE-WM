import copy
import pytest
from scripts import register_wave10_risk as r


def test_claim():
    parent=dict(input_id="id",inputs=dict(initial="hash"),starts=["a","b"],projected=["aa","bb"])
    claim=dict(proof=parent,weights=dict(a=5))
    c=dict(n=1,horizon=20,refit=[6,7])
    meta=dict(source=dict(parent,starts=["a"],projected=["aa"],subset=[0,1,20],parent_shape=[256,500]),
              weights=dict(a=5),fit=(6,7))
    r.validate_claim(c,meta,claim)
    for key in ("input_id","inputs","starts","projected","subset","parent_shape"):
        corrupt=copy.deepcopy(meta)
        corrupt["source"][key]=0
        with pytest.raises(ValueError):
            r.validate_claim(c,corrupt,claim)
    for key in ("weights","fit"):
        with pytest.raises(ValueError):
            r.validate_claim(c,dict(meta,**{key:[]}),claim)


def test_exclusive(tmp_path):
    p=tmp_path/"seal"/"a.json"
    r.create(p,{"a":1})
    with pytest.raises(FileExistsError):
        r.create(p,{"a":2})
    assert r.read(p)=={"a":1}
    with pytest.raises(ValueError):
        r.create(tmp_path/"bad",{"a":float("nan")})


def test_closed_and_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"ROOT",tmp_path)
    monkeypatch.setattr(r,"BASE",tmp_path)
    monkeypatch.setattr(r,"REG",tmp_path)
    monkeypatch.setattr(r,"RELEASE",tmp_path/"release")
    monkeypatch.setattr(r,"LOCK",tmp_path/"lock")
    monkeypatch.setattr(r,"INPUT",tmp_path/"inputs")
    with pytest.raises(ValueError):
        r.proof("examine","a")
    jobs=[dict(k=1)]
    file=tmp_path/"examine.json"
    r.create(file,dict(jobs=jobs))
    lock=dict(assignments={"examine":{"sha":r.sha(file)}},history="history")
    monkeypatch.setattr(r,"validate",lambda _:lock)
    r.create(r.LOCK,lock)
    r.create(r.INPUT,{"lock":r.sha(r.LOCK),"history":"history","pass":True})
    r.guard(tmp_path/"examine","examine",jobs)
    with pytest.raises(ValueError):
        r.guard(tmp_path/"examine","examine",[dict(k=2)])
    with pytest.raises(ValueError):
        r.guard(tmp_path/"other","examine",jobs)
    r.create(r.RELEASE,{})
    with pytest.raises(ValueError):
        r.guard(tmp_path/"examine","examine",jobs)
