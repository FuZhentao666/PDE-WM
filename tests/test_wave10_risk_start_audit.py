from pathlib import Path
import gzip
import json
import zipfile
import numpy as np
import pytest
from paper.wave10.review import risk_start_audit as sa


def costs():
    width=12
    ones=np.ones((5,width))
    invalid=ones.astype(bool)&False
    invalid[-1,0]=True
    cost=ones.copy()
    cost[-1,0]=np.nan
    cost[-2,5]*=1.01
    gain=100*(ones-cost)
    x=dict(valid=~invalid,cost=cost,zero=ones,gain=gain,negative=gain<0,adverse=(gain<0)|invalid,
           invalid_numerator=invalid,invalid_reference=ones<0,physical_alarm=invalid,alarm=invalid,
           reference_alarm=ones<0,latent_alarm=ones<0,nonzero=ones*8,effort=ones*.05)
    for k in ("alarm","physical","latent","reference","invalid","invalid_reference"):
        x["first_"+k]=np.full(width,-1)
    for k in ("alarm","physical","invalid"):
        x["first_"+k][0]=240
    return x


def test_invalid_numerator_and_alarm_clock():
    x=costs()
    sa.clocks(x)
    q=sa.aggregate(x,4,None)
    assert q["cost"] is q["gain"] is q["negative"] is q["tail"] is None
    assert q["invalid"]==1 and q["adverse"]==1/12 and q["physical"]==1/12
    z=sa.aggregate(x,3,None)
    assert z["valid"]==12 and z["negative"]==1/12
    assert np.isclose(z["tail"],-1/1.2)
    x["first_physical"][0]=200
    with pytest.raises(ValueError):
        sa.clocks(x)


def test_identical_cost_different_labels():
    x=costs()
    x["invalid_numerator"][:]=False
    with pytest.raises(ValueError):
        sa.aggregate(x,4,None)
    x=costs()
    x["effort"][2,2]=9.
    with pytest.raises(ValueError):
        sa.clocks(x)


def test_reader_file_binding(tmp_path):
    q=tmp_path/"job_0000_7777777777.npz"
    np.savez_compressed(q,a=np.arange(64))
    r=dict(job=q.stem,sha=sa.rt.sha(q))
    dest=tmp_path/"data.zip"
    with zipfile.ZipFile(dest,"x") as z:
        z.write(q,"starts/"+q.name)
    with zipfile.ZipFile(dest) as outer:
        v=sa.archive(outer,r)
    np.testing.assert_equal(v["a"],sa.archive(tmp_path,r)["a"])
    with q.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError):
        sa.archive(tmp_path,r)


def test_pair_missing_kept():
    sa.compare_array(dict(a=np.array([1.,np.nan,3.])),dict(a=[1.,None,3.]))
    with pytest.raises(AssertionError):
        sa.compare_array(dict(a=np.array([1.,np.nan,3.])),dict(a=[1.,3.]))


def test_jump_instant_and_later():
    root=Path("results/wave10_risk")
    if not (root/"jump/manifest.json").exists():
        pytest.skip("optional development jump archive")
    _,u=sa.rt.panel(root,"jump",label="switching")
    for i in range(len(u["certificate"])):
        x={k:v[i].copy() for k,v in u.items()}
        assert x["valid"].all()
        x["prior_valid"]=x["valid"].copy()
        for key in ("wrong","unknown","outside"):
            x[key]=np.zeros_like(x["valid"])
        x["future_valid"]=np.ones_like(x["next_excess"],bool)
        r=sa.jump(x)
        assert r["match1"]+r["missing1"]+r["wrong1"]==r["certified"]
        x["upper"][0]+=.01
        with pytest.raises(AssertionError):
            sa.jump(x)


def test_development_only(tmp_path):
    root=Path("results/wave10_risk")
    fixture=Path(".tmp/bench145")
    with pytest.raises((ValueError,FileNotFoundError)):
        sa.run(root,tmp_path,tmp_path,True)
    if not (fixture/"blocks.jsonl.gz").exists():
        pytest.skip("optional development benchmark")
    sa.run(root,fixture,tmp_path,True)
    with gzip.open(fixture/"blocks.jsonl.gz") as f:
        r=json.loads(next(f))
    x=sa.archive(fixture/"starts",r)
    x["T16"][0,2,0]+=.01
    with pytest.raises(AssertionError):
        sa.pulse(x,r)
