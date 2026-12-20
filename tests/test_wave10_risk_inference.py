import copy
import json
import numpy as np
import pytest
from paper.wave10.review import risk_inference as ri
from scripts import release_wave10_risk as release
from pde_wm.wave10_risk_assignment import config
from pde_wm.wave10_risk_summary import endpoints


def test_thresholds_and_invalid():
    assert ri.critical()==24 and ri.exact(23)>.05/8>ri.exact(24)
    w=ri.sample_weights()
    assert w.shape==(20000,32)
    np.testing.assert_allclose(w.sum(1),1.)
    u=np.ones(32)
    u[:8]=0.
    v=ri.primary(dict(a=u,b=np.ones(32)),w)
    assert v["wins"]==24 and v["reject"]
    u[-1]=np.nan
    v=ri.primary(dict(a=u,b=np.ones(32)),w)
    assert v["wins"]==23 and not v["reject"] and v["unusable"]==1
    assert v["margins"]["a"]["mean"] is None
    assert ri.primary(dict(a=np.ones(32),b=-np.ones(32)),w)["wins"]==0


def test_different_denominators_and_tail_mass():
    assert release.tail(np.arange(16))==6/16
    assert release.tail(np.arange(64))==(10*15+4*6)/64
    a=np.ones((500,5))
    z=2*a
    a[50,0]=np.nan
    z[50,1]=np.nan
    u=np.zeros((*a.shape,8))
    f=np.zeros_like(a,dtype=bool)
    r=endpoints(a,z,u,f,f,f,f)
    assert release.summarize(r,1,50)["gain"]==50.
    s=ri.clean(release.summarize(r,-1,500))
    assert s["gain"] is None and s["tail"] is None and s["cost"] is s["zero"] is None
    assert s["invalid"]==2 and s["invalid_numerator"]==s["invalid_zero"]==1
    assert s["adverse"]==.4


def synthetic():
    rows=[]
    methods=(*ri.SIMPLE,"increments","projected","true_gap","temporal")
    mat={m:dict(brier=.1 if m=="projected" else .3,mae=2 if m=="temporal" else 8,
                 variance=.1,bias=0.,centered=.05) for m in methods}
    for c in config("examine"):
        j=c["fit"]
        e=c["env"]
        v=c["variant"]
        r=dict(env=e,block=j,condition=v,n=c["n"],inputs=e+"_"+str(j),fit_id=e+"_id"+str(j))
        if c["stage"]=="jump":
            r.update(kind="jump_"+c["scheme"],switch={k:0 for k in
                     ("cert_rate","wrong","retained1","retained8","width","invalid","unknown","outside")})
        else:
            if c["stage"]=="control":
                kind="raw" if c["n"]==256 else c["proposal"]
                names=c["arms"]
            else:
                kind="checked" if c["scheme"]=="low" else c["scheme"]
                names=[kind]
            plus=(v=="weaker") if e=="turb" else (v!="phase_hold")
            q=dict(gain=15 if plus else -15,cost=1.,zero=1.,gap=0.,adverse=0.,invalid=0.,
                   alarm=0.,tail=10.,frequency=.5,effort=.01)
            r.update(kind=kind,first_four=q,prefix=dict(loss50=mat,reversal50=mat),
                     pulse=dict(d50=mat),arms={k:{"500":dict(q,gain=40 if k=="fieldjoint_zero_4"
                     else q["gain"])} for k in names})
        rows.append(r)
    return rows


def test_family():
    rows=synthetic()
    q=ri.inference(rows)
    assert tuple(q["primary"])==ri.FAMILY
    assert all(t["wins"]==32 for t in q["primary"].values())
    assert q["estimates"]["turb/checked/weaker/delta/gain"]["mean"]==30
    assert q["estimates"]["jets/checked/phase_hold/delta/gain"]["mean"]==-30
    with pytest.raises(ValueError):
        ri.index(rows+[rows[0]])
    rows[0]["inputs"]="alien"
    with pytest.raises(ValueError):
        ri.index(rows)


def test_holdout_is_required():
    rows=synthetic()
    for r in rows:
        if r["kind"]=="checked" and r["condition"] in ri.HELD:
            r["prefix"]=copy.deepcopy(r["prefix"])
            r["prefix"]["reversal50"]["sensor_norm"]["brier"]=.08
    q=ri.inference(rows)
    assert q["primary"]["turb_checked_prediction"]["wins"]==0
    assert q["primary"]["jets_checked_prediction"]["wins"]==0
    assert q["primary"]["jets_raw_prediction"]["wins"]==32
    json.dumps(q,allow_nan=False)


def jump():
    return dict(sign=np.ones(2),pre_invalid=np.zeros(2,bool),invalid=np.zeros(2,bool),
           initial=np.array([[1.,0.,1.,0.]]*2),post_force=np.array([[-1.,0.,-1.,0.]]*2),
           component=np.array([[-1.,0.,0.,0.]]*2),actual=np.ones(2)*2.,rate=np.zeros((4,2)),
           lower=np.ones(2),upper=np.ones(2)*3.,switch=np.ones(2)*7.,energy=np.zeros((8,4,2,2)),
           mean=np.ones(2)*1.05*(1.+np.sin(.4*np.pi)/(.4*np.pi)),nominal_mean=np.zeros(2),
           alarm=np.zeros(2,bool),pre_cost=np.zeros(2),local=np.zeros(2),rotation=np.zeros((2,2)),
           along=np.zeros((2,2)),normal=np.zeros((2,2)),prior_delta=np.zeros(2),action=np.zeros((2,8)))


def test_future_failure_does_not_deselect_earlier_predictions():
    x=jump()
    x["energy"][-1,0,0,0]=np.nan
    x["invalid"][0]=True
    r=release.jump_check(x)
    assert r["certificate"].all() and r["valid"].all()
    assert r["future_valid"][:-1].all() and not r["future_valid"][-1,0,0]
    assert r["future_valid"][-1,1,0]
    x["sign"][1]=-1
    x["lower"][1]=-3.
    x["upper"][1]=-1.
    r=release.jump_check(x)
    assert r["wrong"].sum()==r["outside"].sum()==1
    x["rate"][0,0]=np.nan
    r=release.jump_check(x)
    assert r["certificate"].sum()==2 and r["unknown"].sum()==1


def test_exact_binomial_extremes():
    lo,hi=ri.clopper_pearson(32)
    assert hi==1. and abs(lo-.025**(1/32))<1.e-12
    np.testing.assert_allclose(ri.clopper_pearson(0),[0.,1-lo])
    assert ri.clopper_pearson(32,alpha=.05/8)[0]<lo
