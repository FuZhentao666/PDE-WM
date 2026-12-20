"""Independent release arithmetic with synthetic invalids and optional archived evidence."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from paper.wave10.review import risk_development as dev
from paper.wave10.review import risk_grids as grids
from paper.wave10.review import risk_tables as tables


def fixture():
    f=np.array([False,False,False])
    base=np.array([5.,6.,7.])
    z=dict(cost=np.array([4.,8.,7.]),zero=base,invalid_numerator=f.copy(),invalid_reference=f.copy(),
           physical_alarm=f.copy(),reference_alarm=f.copy(),latent_alarm=f.copy(),alarm=f.copy(),
           valid=~f,negative=np.array([False,True,False]),adverse=np.array([False,True,False]),
           effort=np.ones(3),nonzero=np.array([1,2,3]))
    z["gain"]=100*(base-z["cost"])/base
    return z


def test_empirical_tail_fractional_atom():
    assert tables.lower_tenth(np.arange(192))==pytest.approx((sum(range(19))+.2*19)/19.2)
    assert tables.lower_tenth([.4,.2,.3])==pytest.approx(.2)
    assert np.isnan(tables.lower_tenth([np.nan,2.,3.]))
    with pytest.raises(ValueError):
        tables.lower_tenth([])


def test_average_of_ratios_not_ratio_of_sums():
    z=fixture()
    q=tables.evaluate(z.get,20)
    assert q["gain"]==pytest.approx((20-100/3)/3)
    assert q["gain"]!=pytest.approx(100*(q["zero"]-q["paid"])/q["zero"])
    assert (q["n"],q["losses"],q["invalid"])==(3,1,0)
    assert q["nonzero"]==pytest.approx(.1)


@pytest.mark.parametrize("side",["cost","zero","both","solver"])
def test_invalid_does_not_vanish(side):
    z=fixture()
    if side in ("cost","both","solver"):
        z["invalid_numerator"][0]=True
        if side!="solver":
            z["cost"][0]=np.inf
    if side in ("both","zero"):
        z["zero"][0]=0
        z["invalid_reference"][0]=True
    z["valid"][0]=False
    z["adverse"][0]=True
    z["gain"][0]=np.nan
    q=tables.evaluate(z.get,500)
    assert q["adverse"]==2 and q["losses"]==1 and q["invalid"]==1
    assert q["invalid_num"]+q["invalid_zero"]==(2 if side=="both" else 1)
    assert all(q[k] is None for k in ("gain","tail","gap","worst","loss_rate"))


@pytest.mark.parametrize("field",["gain","valid","invalid_reference","negative","alarm","nonzero"])
def test_reject_inconsistent_receipt(field):
    z=fixture()
    z[field][0]=21 if field in ("gain","nonzero") else not z[field][0]
    with pytest.raises((ValueError,AssertionError)):
        tables.evaluate(z.get,20)


def test_invalid_pairs_and_ties():
    flag=np.array([0,1,1,0,1,1],bool)
    also=np.array([1,0,1,0,1,1],bool)
    x=np.array([np.nan,2.,0.,np.nan,-3.,2.])
    y=np.array([1.,np.nan,2.,np.nan,3.,0.])
    out=grids.pair_valid(flag,also,x,y)
    assert [a.sum() for a in out.values()]==[1,1,1,3,1]
    assert not out["sign_flip"][[0,1,2,3,5]].any()


def test_npz_and_field_integrity(tmp_path):
    folder=tmp_path/"pilot"
    folder.mkdir()
    file=folder/"starts.npz"
    np.savez(file,idx=np.zeros(2,np.int64))
    m=dict(data_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
           fields=dict(idx=dict(shape=[2],dtype="int64")))
    path=folder/"manifest.json"
    path.write_text(json.dumps(m))
    assert tables.panel(tmp_path,"pilot")[1]["idx"].shape==(2,)
    m["fields"]["idx"]["shape"]=[3]
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="invalid array"):
        tables.panel(tmp_path,"pilot")
    file.write_bytes(file.read_bytes()+b"X")
    with pytest.raises(ValueError,match="hash"):
        tables.panel(tmp_path,"pilot")


def test_block_pairing_and_no_aliasing():
    w=tables.weights(3,1234)
    assert w.shape==(20000,3)
    np.testing.assert_allclose(w.sum(1),1.)
    assert tables.interval([0.,np.nan,1.],w)==(None,None,None)
    assert tables.interval([1.,2.,3.],w)==(2.,1.,3.)
    with pytest.raises(ValueError):
        tables.interval(np.ones(192),w)
    pairs=list(dev.contrasts())
    assert len(set(pairs))==len(pairs) and all(a!=b for a,b in pairs)


def test_archives_if_installed(tmp_path):
    root=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"
    if not all((root/name/"manifest.json").exists() for name in (*dev.SUITES,"riccheck")):
        pytest.skip("Compact development evidence absent")
    dev.run(root,tmp_path)
    grids.run(root,tmp_path)
    def data(k):
        with (tmp_path/(k+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    assert [len(data(k)) for k in ("methods","costs","paired","grids","replay")]==[880,176,130,60,12]
    nominal=[r for r in data("methods") if r["env"]=="jets" and r["h"]=="500"
             and r["arm"] in grids.ARMS and r["panel"]=="planning"]
    assert sorted(int(r["invalid_num"]) for r in nominal)==[0,13,19]
    assert all(not r["gain"] for r in nominal if int(r["invalid_num"]))
    assert all(r["gain"] for r in data("grids") if r["scheme"].endswith("s40"))
    assert all(int(r["old_paid"])==int(r["old_alarm_first"]) for r in data("replay"))
