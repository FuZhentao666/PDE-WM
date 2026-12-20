"""Exercise exact timing, inversion of the public deltas and prefix consistency."""
from copy import deepcopy

import numpy as np
import pytest

from scripts import export_wave10_width as w


def equal():
    original=w.ref.blank(False)
    original["costs"][...,:2]=np.arange(1,6,dtype="<f4")[None,:,None,None]
    original["costs"][...,2:]=0.
    data={k:v[[i for _,i in w.SLOTS]] for k,v in original.items() if k!="aborted"}
    marks=[["0"*64]*5 for _ in w.SLOTS]
    return original,data,np.full(w.PLAN["when"][0],-1,dtype="<i2"),marks


def test_schedule_and_lanes():
    assert len(w.roster())==320
    assert len(set(w.PAIRS))==16
    assert set(w.PAIRS)=={*(zip(range(5),range(5,10))),*(zip(range(5,9),range(10,14))),
                         (5,14),(9,15),(6,16),(7,17),(10,14),(11,16),(12,17)}
    assert [len(x) for x in w.LANES.values()]==[5,5,4,4]


def test_numerical_equality():
    a=np.zeros((6,7,8),dtype=np.float32)
    a[2,0,0]=a[3,4,6]=a[4,1,2]=np.nan
    a[5,2,3]=np.inf
    b=a.copy()
    b[0,0,0]=-0.
    b[1,6,2]=.1
    b[2,0,0]=0.
    b[3,4,6]=np.nan
    b[4,2,4]=1.
    b[5,2,3]=-np.inf
    np.testing.assert_array_equal(w.different(a,b),[-1,7,1,-1,3,3])
    with pytest.raises(ValueError):
        w.different(a,b[:,:-1])


def test_round_trip_preserves_all_bits():
    original,data,when,marks=equal()
    data["costs"][6,3,98,2]=-0.
    packed=w.encode(data,when)
    result=w.validate_values(original,packed,marks)
    assert np.signbit(result["costs"][6,3,98,2])
    for k,x in result.items():
        assert data[k].tobytes()==x.tobytes()
    with pytest.raises(ValueError):
        w.validate_values(original,{**packed,"extra":None},marks)


@pytest.mark.parametrize("feature",["physical","action","time","value","shape","reference","receipt"])
def test_contradiction(feature):
    orig,data,when,marks=equal()
    if feature=="physical":
        data["first"][15,42,0]=34
    elif feature=="time":
        when[0,1,0]=501
    elif feature=="action":
        when[12,1,0]=1
    elif feature=="value":
        data["costs"][6,4,0]=[4.,4.,0.,20.]
    elif feature=="shape":
        when=when[:,:-1]
    elif feature=="reference":
        data["costs"][10,:,0,3]=10.
    else:
        marks[7][2]=""
    with pytest.raises(ValueError):
        w.validate_values(orig,w.encode(data,when),marks)


def test_aborted_is_unavailable():
    orig=w.ref.blank(True)
    packed={k:np.zeros(shape,dtype=dt) for k,(shape,dt) in w.PLAN.items()}
    packed["when"].fill(-2)
    result=w.validate_values(orig,packed,[])
    assert np.isnan(result["costs"]).all() and (result["first"][...,3]==1).all()
    packed["when"][0,0,0]=-1
    with pytest.raises(ValueError):
        w.validate_values(orig,packed,[])


def test_matches_overlapping_fir_and_neural_pairs():
    a={k:np.zeros((2,7,4),dtype=np.float32) for k in w.NAMES}
    tracks=[deepcopy(a) for _ in range(18)]
    tracks[17]["action"][1,5,3]=1.0
    tracks[17]["alarm"][0,2,0]=1
    tracks[10]["field"][1,0,0]=1.
    when=w.pairwise(tracks)
    assert when.shape==(16,2,5)
    assert all(when[i,1,0]==6 and when[i,0,4]==3 for i in (12,15))
    assert when[5,1,1]==when[13,1,1]==1
    assert (when>0).sum()==6


@pytest.mark.parametrize("mode",["R","N","F"])
def test_real_prefix_reconstruction_in_policy_order(mode,monkeypatch):
    import torch
    from tests.test_wave10_precision_export import fake
    n,h=9,50
    t,m=fake(n,h)
    original=w.ref.paid_arrays(t,m,np.ones(n,np.float32),n=n,ends=(20,50))
    order=list(w.study.INDEX[mode])
    names=[t["labels"][j] for j in order]
    reorder=torch.tensor([n*j+i for j in order for i in range(n)])
    t.update(labels=names,trace={k:v.index_select(0,reorder) for k,v in t["trace"].items()})
    m.update(rows={k:m["rows"][k] for k in names})
    actual=w.ref.paid_arrays(t,m,np.ones(n,np.float32),n=n,ends=(20,50),
                             policies=w.study.CALLS[mode])
    monkeypatch.setattr(w.s,"N",n)
    rows,marks=w.traces(t)
    assert len(rows)==len(marks)==len(order)
    for i,j in enumerate(order):
        assert tuple(rows[i])==w.NAMES and len(marks[i])==5
        for key in ("costs","first","code"):
            np.testing.assert_array_equal(actual[key][i],original[key][j])
        assert rows[i]["alarm"][0,5,3]
    if mode!="R":
        with pytest.raises(ValueError,match="Panel changed"):
            w.ref.paid_arrays(t,m,np.ones(n,np.float32),n=n,ends=(20,50))


def test_parent_hash_survives_per_block_iteration():
    orig,data,when,marks=equal()
    orig["costs"][3,4,1,1]=np.nan
    stacked={k:np.stack((v,v)) for k,v in orig.items()}
    assert w.array_hash(orig)==w.array_hash(w.ref.content(stacked,1))
    orig["costs"][3,4,1,2]=-0.
    assert w.array_hash(orig)!=w.array_hash(w.ref.content(stacked,1))


def test_export_from_full_disk_traces(tmp_path,monkeypatch):
    """Use real ordered telemetry, digests, alarms and FP32 arithmetic without any study outcome."""
    import torch
    from tests.test_wave10_precision_export import fake
    from pde_wm.wave10.common import atomic, sha, tensor_id
    n,h=w.s.N,w.s.H
    block=4
    c=w.roster()[block]
    pair=w.ref.roster()[block]
    root=tmp_path/"width"
    monkeypatch.setattr(w.s,"FOLDER",tmp_path/"precision")
    monkeypatch.setattr(w.study,"JOBS",root)
    bank=torch.zeros(n,1,1)
    atomic(w.s.FOLDER/"banks"/f"jets_{c['ds']}_multi_jump_confirm_r1_x1.pt",dict(initial=bank))
    parent=tmp_path/"parent"
    dest=root/c['experiment_id']/"attempt_001"
    cpu=dict(metrics=dict(initial_id=dict(test_id=tensor_id(bank))))
    metrics=dict(numerical_abort=None,input_id="in",coordinate_id="coord",
                 fits={name:{"name":name} for name in w.s.ARMS[1:]})
    gpu=dict(experiment_id=c["parent"],metrics=metrics)
    prev=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        t,m=fake(n,h)
        panels={}
        for label in "P"+c["order"]:
            ids=w.LANES[label]
            folder=parent if label=="P" else dest/label
            keys=[t["labels"][i] for i in ids]
            ix=torch.cat([torch.arange(i*n,(i+1)*n) for i in ids])
            remap={k:v.index_select(0,ix) for k,v in t["trace"].items()}
            panel=dict(t,labels=keys,trace=remap)
            observers={k:metrics["fits"][w.s.ARMS[i]] for k,i in zip(keys[1:],ids[1:],strict=True)}
            summary=dict(m,rows={k:m["rows"][k] for k in keys},observer=observers,
                         coordinate_id="coord",evaluation_seed=c["evaluation"])
            atomic(folder/"panel.pt",panel)
            atomic(folder/"panel.json",summary)
            a,b=sha(folder/"panel.pt"),sha(folder/"panel.json")
            if label=="P":
                metrics.update(trace_sha256=a,scores_sha256=b)
            else:
                panels[label]=dict(trace=a,scores=b,seconds=10.,device="fixture")
        x=dict(origin=w.ident(metrics),order=c["order"],aborted=False,panels=panels,periods=w.study.PERIODS)
        r=dict(configuration=c,experiment_id=c["experiment_id"],device="cuda",card=1,pid=23,node="fixture",
               status="complete",exit_code=0,runtime=38.,failure_reason=None,git_commit=w.VERSION[0],
               source_sha256=w.VERSION[1],artifact_path=str(dest),metrics=x)
        monkeypatch.setattr(w.ref,"record",lambda task:(cpu if task==pair[0] else gpu,parent))
        monkeypatch.setattr(w.ref,"validate_pair",lambda *args:None)
        monkeypatch.setattr(w.study,"completed",lambda *_:deepcopy(r))
        result,packed=w.extract((block,c,pair,[]))
        assert list(result["metrics"]["panels"])==list("FRN")
        assert (packed["when"]==-1).all()
        assert all(not packed[k].any() for k in ("costs","first","code"))
        assert len(result["fingerprints"])==18
        (dest/"N"/"panel.json").write_bytes(b"{}")
        with pytest.raises(ValueError,match="Different archived panel"):
            w.extract((block,c,pair,[]))
    finally:
        torch.set_num_threads(prev)
