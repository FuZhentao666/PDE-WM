from collections import Counter
from pathlib import Path
import pytest
import torch
from pde_wm.wave10_risk_io import digest,read
from pde_wm.wave10_risk_assignment import (TASKS,BLOCKS,VARIANTS,UNSEEN,config,schedule,N,H)
from pde_wm.wave10_risk_panels import input_bank


def test_shape():
    d=config("deposit")
    t=config("retrain")
    assert len(t)==len(d)==len(TASKS)*BLOCKS
    assert all(a==dict(b,phase="prepare",backend="cpu") for a,b in zip(d,t))
    assert len({a["ds"] for a in d})==len({a["seed"] for a in d})==64
    if Path("results/wave10_risk/reservations/planned.json").exists():
        note=read(Path("results/wave10_risk/reservations/planned.json"))
        assert note==dict(rows=schedule(),sha=digest(schedule()),links=[])
    all_jobs=config("examine")
    assert len(set(map(digest,all_jobs)))==len(all_jobs)==24*64
    assert len(set(c["initial"] for c in all_jobs))==64
    for p in t:
        rows=[c for c in all_jobs if c["refit"]==[p["ds"],p["seed"]]]
        assert len(rows)==24
        assert len({(c["initial"],c["noise"]) for c in rows})==1
        assert all(c["role"]=="confirmation" and c["bank_horizon"]==H and c["bank_n"]==N
                   and c["training"]==p["training"] and c["env"]==p["env"] for c in rows)
        assert Counter(c["stage"] for c in rows)==dict(jump=2,labels=11,control=11)
        for mode in ("control","labels"):
            assert {c["variant"] for c in rows if c["stage"]==mode and c["n"]==N}==set(VARIANTS)
        assert all((c.get("shift")==[11,13])==(c["variant"] in UNSEEN) for c in rows)
    trial=config("banktrial")
    assert len(trial)==14 and all(c["role"]=="development" for c in trial)
    assert not {c["initial"] for c in trial}.intersection(c["initial"] for c in all_jobs)
    assert not set(UNSEEN).intersection(c["variant"] for c in trial)
    load=config("bankload")
    assert len(load)==4 and all(c["role"]=="development" and c["horizon"]==H for c in load)
    assert not set(UNSEEN).intersection(c["variant"] for c in load)


def test_slice():
    c=dict(env="jets",n=8,horizon=50,initial=8597,noise=723459)
    full,proof=input_bank(c)
    for a,b in ((4,20),(8,20),(4,50)):
        bank,q=input_bank(dict(c,n=a,horizon=b,bank_n=8,bank_horizon=50))
        assert q["parent_input_id"]==proof["input_id"]==q["input_id"]
        for k in ("noise","drive"):
            assert torch.equal(full[k][:a,:b],bank[k])
        assert torch.equal(full["initial"][:a],bank["initial"])
        assert q["starts"]==proof["starts"][:a] and q["projected"]==proof["projected"][:a]
        for k in ("sites","jets","original_readout"):
            assert torch.equal(full[k],bank[k])
    with pytest.raises(AssertionError):
        input_bank(dict(c,bank_n=3))
    with pytest.raises(AssertionError):
        input_bank(dict(c,bank_horizon=3))
