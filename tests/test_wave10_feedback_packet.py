"""Independent history reconstruction, registered conjunctions and failure conventions."""
import json

import numpy as np
import pytest
import torch

from paper.wave10.review import feedback as audit
from pde_wm import wave10_return_study as study
from scripts import summarize_wave10_return as full
from scripts import build_wave10_feedback_packet as pack


@pytest.mark.parametrize("stage",audit.STAGES)
def test_arms(stage):
    assert audit.names(stage)==tuple(study.keys(stage))
    assert set(audit.compare(stage))<=set(full.pairs(stage))


def test_fixed_sensor_poles_and_effort_rounding():
    # Nonsymmetric positive real spectrum in a randomly rotated action plane.
    rng=np.random.default_rng(13)
    plane,_=np.linalg.qr(rng.normal(size=(8,2)))
    P=np.asarray(plane@plane.T,"<f4")
    R=np.eye(8,16,dtype="<f4")
    taps=rng.normal(scale=.02,size=(16,6,8)).astype("<f4")
    goal=plane@np.array([[.87,.25],[0.,.35]])@plane.T
    taps[:8,-1]+=goal-taps[:8].sum(axis=1)
    W=taps.reshape(-1,8)
    data=audit.modes(R,P,W)
    for stage in audit.STAGES:
        _,ref=study.interventions(stage,{k:torch.tensor(W) for k in audit.TAGS},torch.tensor(R),torch.tensor(P))
        for label,item in ref["W"]["cases"].items():
            assert data[label[2:]]==pytest.approx((ref["W"]["threshold"],item["rho"],item["determinant"],
                                                   item["dc_max_real"]),abs=1.e-10,rel=2.e-8)
    assert data["lead"][-1]==pytest.approx(.8,abs=1.e-6)
    assert data["perp"][-1]==pytest.approx(1.2,abs=1.e-6)
    assert data["lead"][2]>0>data["perp"][2]
    with pytest.raises(ValueError,match="Ambiguous"):
        audit.modes(R,P,W*0)


def clean(stage,b=1,n=256):
    arms=audit.names(stage)
    x=np.zeros((b,len(arms),n,3),dtype="<f4")
    x[:,0,:,:2]=10.
    x[:,1:,:,:2]=8.
    f=np.full((*x.shape[:3],7),-1,dtype="<i2")
    f[...,6]=0
    for j,name in enumerate(arms):
        if name=="W_g90":
            x[:,j,:,:2]=7.
        if stage!="utility" and name[2:] in ("low_out_high_return","g120","perp"):
            f[:,j,:n//2+1,4:6]=[9,8]
    return x,f


def panel(changes=()):
    out={}
    for stage in audit.STAGES:
        x,f=clean(stage)
        for s,k,count,col,value in changes:
            if s==stage:
                (f if col>=0 else x)[0,audit.names(s).index(k),:count,col if col>=0 else 0]=value
        out[stage]=audit.arrays("turb",stage,x,f,b=1)
    return out


def test_exact_binomial_tail():
    assert [i for i in range(33) if audit.exact(i)[2]]==list(range(25,33))
    for i in range(33):
        p=min(1.,16*full.binom_tail(i,32))
        assert audit.exact(i)==(full.binom_tail(i,32),p,int(p<=.05))


@pytest.mark.parametrize(("change","fails"),[
    ([],set()),
    ([("stress","W_perp",1,4,-1)],{1}),
    ([("refine","E_g101",12,1,1)],set()),
    ([("refine","E_g101",13,2,1)],{2}),
    ([("refine","E_g120",1,5,9)],{2}),
    ([("stress","W_low_out_high_return",1,4,-1)],{0}),
    ([("refine","zero",1,0,1)],{0,1,2}),
    ([("utility","E_g90",256,-1,7.)],{5}),
    ([("utility","W_onehalf",1,6,1)],{4}),
    ([("utility","L_50",1,3,40)],{6}),
    ([("utility","C_history_25",1,0,100)],{7}),
    ([("utility","W_g90",1,4,5)],{3,4,5,6,7}),
    ([("utility","zero",1,-1,0.)],{3,4,5,6,7})
])
def test_events(change,fails):
    data=panel(change)
    outcome=audit.events(data)
    assert {i for i,k in enumerate(audit.EVENTS) if not outcome[k][0]}==fails


def test_invalid_tail_and_finite_alarm():
    x,f=clean("utility")
    x[0,1,0,0]=np.nan
    f[0,2,0,0]=210
    v=audit.arrays("jets","utility",x,f,b=1)
    for key in ("gain","worst10","cvar10"):
        assert np.isnan(v["W_base"]["summary"][key][0])
        assert v["W_g80"]["summary"][key][0]==pytest.approx(20.)
    assert not v["W_g80"]["clean"][0]
    assert v["W_base"]["summary"]["adverse"][0]==1./256
    f[0,2,0,5]=3
    with pytest.raises(ValueError,match="four-command"):
        audit.arrays("jets","utility",x,f,b=1)


def test_no_missing_seed_adjustment():
    x=np.linspace(-2,7,32)
    w=audit.weights()
    idx=np.random.default_rng(20261217).integers(32,size=(20000,32))
    assert audit.estimate(x,w)==pytest.approx([x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])])
    x[2]=np.nan
    assert audit.estimate(x,w)==(None,)*3


def test_reference_mismatch(tmp_path):
    path=tmp_path/"test.csv"
    row={("jets","case"):(25.,.002,.032,1)}
    audit.write(path,audit.PVALUES,row)
    audit.compare_csv(path,row,audit.PVALUES,2,0,0)
    with pytest.raises(ValueError,match="expected"):
        audit.compare_csv(path,{("jets","case"):(24.,.002,.032,1)},audit.PVALUES,2,0,0)


def test_full_shape_roundtrip(tmp_path):
    # Only synthetic costs and geometry. Each block gets a tilted leading axis.
    import hashlib,subprocess,sys
    rng=np.random.default_rng(712)
    data={}
    for task in audit.TASKS:
        m=audit.SENSORS[task]
        vectors=np.linalg.qr(rng.normal(size=(8,2)))[0]
        data[task+"_projector"]=(vectors@vectors.T).astype("<f4")
        data[task+"_response"]=np.eye(8,m,dtype="<f4")
        taps=np.zeros((32,2,6*m,8),dtype="<f4")
        for p in range(32):
            for q in range(2):
                taps[p,q,5:48:6,:]=vectors@np.array([[.87,.12+.001*p],[0.,.33-.01*q]])@vectors.T
        data[task+"_coefficients"]=taps
        for stage in audit.STAGES:
            v,f=clean(stage,32)
            key=task+"_"+stage
            data[key+"_events"]=f
            data[key+"_charges"]=v
    pack.write_arrays(tmp_path/"feedback.npz",data)
    tables,poles,ballots=audit.process(data)
    assert (len(tables),len(poles),len(ballots))==(2578,2816,16)
    assert all(np.all(x==1) for x in ballots.values())
    for name,h,rows in (("costs",audit.COLUMNS,tables),("poles",audit.MODES,poles),
                        ("signs",audit.VOTES,ballots),("tests",audit.PVALUES,
                        {k:(32,*audit.exact(32)) for k in ballots})):
        audit.write(tmp_path/(name+".csv"),h,rows)
    inventory=dict(sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()})
    (tmp_path/"inventory.json").write_text(json.dumps(inventory),encoding="utf8")
    (tmp_path/"feedback.py").write_bytes(pack.SOURCE.joinpath("feedback.py").read_bytes())
    run=subprocess.run([sys.executable,"-I","feedback.py","--out","audit"],
                       capture_output=True,check=True,text=True,cwd=tmp_path)
    assert "512 events" in run.stdout
    audit.compare_csv(tmp_path/"audit/signs.csv",ballots,audit.VOTES,2,0,0)
    (tmp_path/"signs.csv").write_text("changed",encoding="utf8")
    with pytest.raises(ValueError,match="Changed"):
        audit.main(tmp_path,None)
