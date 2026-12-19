import csv
from itertools import product
import numpy as np
import pytest

from paper.wave10.review import audit,ballots as b


def arrays():
    data={k:np.zeros((32,256,n)) for k,n in b.schema()}
    for x in data.values():
        x[...,0]=1.
    return data


def test_inventory_and_missing_cost():
    x=arrays()
    b.validate(x)
    assert len(x)==195
    name="rep_turb_norm"
    v=x[name]
    v[0,0,0]=np.nan
    with pytest.raises(ValueError,match="Unmarked"):
        b.validate(x)
    v[0,0,1]=1.
    b.validate(x)
    x[name]=v[:,:-1]
    with pytest.raises(ValueError,match="Wrong data"):
        b.validate(x)
    del x[name]
    with pytest.raises(ValueError,match="arm"):
        b.validate(x)


def test_control_expanded_veto_and_direction():
    data=arrays()
    key="control_cg_ac_half.direct"
    d=data[key]
    d[...,0]=.8
    d[0,4,2]=1.
    d[1,4,1:]=1.
    normal,alarm={},{}
    b.external(normal,data)
    b.external(alarm,data,True)
    name=("cg_blocks","cg_ac","half.direct","zero")
    for t,n in ((normal,31),(alarm,30)):
        assert t[name][0].sum()==n
        assert t[name][1].sum()==32-n
        assert not t[(*name[:2],name[-1],name[-2])][0].any()


def test_ks_history_uses_both_errors():
    data=arrays()
    other=data[b.key(("ph","state","carry",-4,-4))]
    other[...,0]=.8
    other[...,2:]=1.
    other[0,:,3]=0.
    other[1,:,2]=0.
    other[2,3,1]=1.
    out={}
    b.histories(out,data)
    wins,failed=out["ks_blocks","ks","reversal/ph/state/carry",""]
    assert not wins[:3].any() and wins[3:].all() and failed.sum()==1


def test_strict_majority_and_withdrawal():
    p,paths={},{}
    x=arrays()
    for env in b.TASKS:
        for arm in b.NAMES:
            a=np.zeros((32,1,256,4))
            a[...,0]=1.
            if arm=="contrast":
                a[:,:,:,0]=1.
                a[:,:,:129,0]=1.25
                a[0,:,128,0]=1.
            p[f"block_{env}_{arm}"]=a
        for s in b.CUTS:
            a=np.ones((32,256,4))
            a[...,2]=501.
            if s==50:
                a[...,0]=.9
                a[...,1]=1.1
            if s==250:
                a[...,1]=1.3
                a[0,9,2]=300.
            if s==500:
                a[...,1]=p[f"block_{env}_contrast"][:,0,:,0]
            paths[f"cut_{env}_{s}"]=a
    out={}
    b.replication(out,x,p,paths)
    assert out["replication","jets","reversal","majority"][0].sum()==31
    assert out["replication","ks","withdrawal","early"][0].sum()==32
    assert out["replication","turb","withdrawal","middle"][0].sum()==31
    paths["cut_jets_0"][0,0,1]=1.1
    with pytest.raises(ValueError,match="Unpaired"):
        b.replication({},x,p,paths)


def test_signed_uses_both_signs_solvers_and_thirteen_starts():
    paths={}
    for env,s,policy in product(b.FLOWS,(2,4),("zero","own_plus","own_minus","swap_plus","swap_minus")):
        v=np.ones((32,256,8))
        v[...,5:]=0.
        if policy!="zero":
            v[:,:13,4]=.98
        if policy=="own_minus" and s==4:
            v[0,0,4]=.99
            v[1,220,5]=1.
        paths[f"sign_{env}_{s}_{policy}"]=v
    out={}
    b.signed(out,paths)
    for env in b.FLOWS:
        assert out["signed_replay",env,"own",""][0].sum()==30
        assert out["signed_replay",env,"swap",""][0].sum()==32


def test_phase_requires_both_locations():
    data=arrays()
    for j in (0,4):
        data[f"phase_jets_{j}_g{j}"][...,0]=.5
    data["phase_jets_4_g0"][0,:,0]=.49
    data["phase_jets_4_zero"][1,0,1]=1.
    t={}
    b.phase(t,data)
    assert t["phase","jets","orientation",""][0].sum()==30


def test_reference_order_and_sensitivity(tmp_path):
    data=arrays()
    normal,expanded={},{}
    b.external(normal,data)
    b.external(expanded,data,True)
    file=tmp_path/"assigned.csv"
    def write(rows):
        with file.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow((*b.KEY,"dataset","win","failed","expanded_win","expanded_alarms"))
            w.writerows(rows)
    rows=[(*k,416701+257*i,0,0,0,0) for i in range(32) for k in normal]
    write(reversed(rows))
    b.crosscheck(normal,file,expanded)
    write(rows+rows[:1])
    with pytest.raises(ValueError,match="Repeated"):
        b.crosscheck(normal,file,expanded)
    rows[0]=(*rows[0][:-2],1,0)
    write(rows)
    with pytest.raises(ValueError,match="sensitivity"):
        b.crosscheck(normal,file,expanded)


def test_link_preserves_original_block_order(tmp_path):
    out=tmp_path
    table={("phase","jets",str(i),""):(np.arange(32)%2,None) for i in range(175)}
    b.dump(table,out/"ballots.csv")
    for f in ("feedback","multiplicity"):
        (out/f).mkdir()
    with (out/"feedback/signs.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("env","event",*range(32)))
        for i in range(16):
            w.writerow(("turb",i,*(np.arange(32)%2)))
            table["return","turb",str(i),""]=(np.arange(32)%2,None)
    target=out/"multiplicity/votes.csv"
    b.dump(table,target)
    assert audit.link(out)==6112
    target.unlink()
    v=table["return","turb","5",""][0]
    v[0],v[1]=1,0
    b.dump(table,target)
    with pytest.raises(ValueError,match="Inconsistent"):
        audit.link(out)


def test_serialized_error_uses_rounded_products():
    from fractions import Fraction
    from scripts.build_wave10_ballots import squared_error
    # The rounded differences are squared with ordinary binary64
    # multiplication before a single accurate sum.
    x=[.02*i for i in range(48)]
    y=[.015*(i+1) for i in range(48)]
    expected=float(sum(Fraction((a-b)*(a-b)) for a,b in zip(x,y)))
    assert squared_error(x,y)==expected
    assert squared_error([None],[.2]) is None
    with pytest.raises(ValueError):
        squared_error(x,y[:-1])
