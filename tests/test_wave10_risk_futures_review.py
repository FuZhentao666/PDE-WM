from itertools import combinations
import numpy as np
import pytest
from paper.wave10.review import risk_futures as rf


def test_heterogeneous_origins():
    y=np.array([[0.,1.,1.,1.],[1.,1.,1.,1.]])
    d=np.array([[-4.,2.,5.,3.],[2.,2.,2.,2.]])
    f=rf.floors(d,y,simultaneous=True)
    assert f["n"]==2 and f["pairs"]==12 and f["discordant"]==3 and f["different"]==1
    assert f["mixed"]==1 and f["constant_pos"]==1 and f["constant_neg"]==0
    assert f["brier_floor"]==.125 and f["empirical_sign"]==.125 and f["event_lower"]==0.
    a=np.array([u-v for s in d for u,v in combinations(s,2)])
    assert np.isclose(f["mse_floor"],(a**2).mean()/2.)
    assert np.isclose(f["mae_floor"],np.abs(a).mean()/2.)
    stats=rf.risks(d,y,np.array([[2.,.75],[2.,1.]]),f)
    assert np.isclose(stats["brier"],.09375) and np.isclose(stats["brier_gap"],-.03125)
    assert stats["event_error"]==.125 and stats["sign"]==.125


def test_exact_event_and_magnitude_identities():
    # A check over the entire finite product space of two independent continuations.
    for k in range(1,6):
        support=np.arange(k,dtype=float)-1.
        d=np.array([(x,y) for x in support for y in support])
        y=(d>0).astype(float)
        f=rf.floors(d,y)
        assert np.isclose(f["mse_floor"],support.var())
        p=(support>0).mean()
        assert np.isclose(f["brier_floor"],p*(1-p))
        assert f["mae_floor"]<=np.abs(support-np.median(support)).mean()+1.e-12
        assert np.isnan(f["event_lower"])


def test_one_invalid_in_a_paired_forecast():
    d=np.tile([-2.,3.,0.,1.],(96,8))
    y=(d>0).astype(float)
    y[0,0]=np.nan
    f=rf.floors(d,y,simultaneous=True)
    assert f["invalid"]==1 and f["pairs_bad"]==31 and f["disjoint_bad"]==1
    assert f["disjoint"]==1536 and f["different"]==1535
    assert .47<f["event_lower"]<.5
    assert np.isnan(f["mse_floor"]) and np.isnan(f["mae_floor"]) and np.isnan(f["brier_floor"])
    pred=np.zeros((96,2))
    z=rf.risks(d,y,pred,f)
    assert np.isnan(z["mae"]) and np.isnan(z["event_error"])
    with pytest.raises(ValueError):
        rf.floors(d,y[:,:31])
    with pytest.raises(ValueError):
        rf.floors(d+np.nan,(d>0).astype(float))


def test_damaged_fee_or_wrong_label():
    d=np.ones((2,3,5))
    y=d.astype(bool)
    data=dict(command=np.ones((2,8)),fee=.01*d,pulse=d,pulse_valid=y,pulse_event=d.copy(),square=d*.25,
              alignment=d*.74,path=d.copy(),path_valid=y,path_event=d.copy(),favorable=y,local_savings=d,
              zero=d.copy(),path_scores=np.ones((2,2,7)),pulse_scores=np.ones((2,2,9)))
    rf.check(data,2,4)
    for key in ("fee","alignment","square","path_event","pulse_event","zero"):
        u=data[key][1,0,2]
        data[key][1,0,2]=0.
        with pytest.raises((ValueError,AssertionError)):
            rf.check(data,2,4)
        data[key][1,0,2]=u


def test_future_and_current_intervention_isolation():
    from scripts.reduce_wave10_risk_futures import features
    rng=np.random.default_rng(780)
    s=(100,4)
    y={k:rng.normal(size=(*s,8)) for k in ("executed","action","direction","target")}
    y.update({k:rng.normal(size=s) for k in ("cost","initial_free","zero")})
    y.update(y=rng.normal(size=(*s,16)),energy=rng.uniform(size=s))
    u,w=features(y)
    for v in y.values():
        v[50:]=np.nan
    a,b=features(y)
    for x1,x2 in zip((*u,*w),(*a,*b)):
        np.testing.assert_array_equal(x1,x2)
    for key in ("executed","cost","initial_free","zero","energy"):
        y[key][49]=np.nan
    a,b=features(y)
    for x1,x2 in zip(u,a):
        np.testing.assert_array_equal(x1,x2)
    assert not np.isfinite(b[-1]).any()


def test_probes():
    from pathlib import Path
    root=Path("results/wave10_risk")
    if not (root/"future_probe/manifest.json").exists():
        pytest.skip("optional pilot records")
    ref,old=rf.rt.panel(root,"factors")
    probe,z=rf.rt.panel(root,"future_probe",label="probe")
    assert probe["training"]["pulse"]==ref["training"]
    index={(j["config"]["env"],j["config"]["fit"],j["config"]["variant"]):i for i,j in enumerate(ref["jobs"])}
    assert len(probe["jobs"])==2 and probe["branch_h"]==[100]
    for k,m in enumerate(probe["jobs"]):
        rf.work.check_attempt(m,rf.REV)
        e=m["config"]["env"]
        j=index[e,0,"base"]
        assert m["inputs"]==ref["jobs"][j]["inputs"] and m["weights"]==ref["jobs"][j]["weights"]
        assert m["drive"]==m["schedules"][0] and m["config"]["origin"]==63 and m["fields"]==1400
        assert len(set(m["schedules"]))==5 and z["disagree"][k]==0
        np.testing.assert_allclose(z["prior_pulse"][k,2],old["net"][j,1,-1,63],atol=2.e-8,rtol=2.e-10)
        np.testing.assert_allclose(z["prior_path"][k],old["cost"][j,2:,63]-old["zero"][j,2:,63],
                                   atol=2.e-8,rtol=2.e-10)
    np.testing.assert_allclose(z["pulse"],z["alignment"]+z["square"]+z["fee"],rtol=1.e-10,atol=1.e-9)
    assert np.array_equal(z["path"]>0,z["path_event"]==1)
    assert np.array_equal(z["pulse"]>0,z["pulse_event"]==1)
    assert np.isfinite(z["pulse_scores"]).all() and np.isfinite(z["path_scores"]).all()
