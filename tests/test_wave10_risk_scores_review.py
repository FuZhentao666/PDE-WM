"""Tests for the independent forecast reconstruction, including ties and missing classes."""
from pathlib import Path
import numpy as np
import pytest

from paper.wave10.review import risk_scorecheck as s
from paper.wave10.review import risk_forecast_review as review


def test_rank_tie_threshold():
    y=np.array([0.,1.,0.,1.])
    p=np.array([.1,.3,.3,.5])
    q,b=s.scores(y,p,y,p)
    assert q["auroc"]==.875 and q["auprc"]==pytest.approx((1+2/3)/2)
    np.testing.assert_allclose(b[3],[2.,.3,.5])
    assert q["brier"]==pytest.approx(np.mean((y-p)**2))
    assert q["ece"]==pytest.approx((.1+.4+.5)/4)
    assert q["sign_error"]==.5


def test_boundary_pairs_and_missing():
    y=np.array([-2.,0.,1.])
    a=np.ones_like(y)
    p=np.array([0.,.9,1.])
    q,b=s.scores(y,y,a,p)
    assert np.isnan(q["auroc"]) and q["auprc"]==1 and b[9,0]==2
    q,b=s.scores(y,y,1.-a,p)
    assert np.isnan(q["auroc"]) and np.isnan(q["auprc"])
    q,b=s.scores(y,y,a,p,1.-a)
    assert q["n"]==0 and q["positives"]==0 and np.isnan(q["mae"])
    q,b=s.scores(y,y,a,p,[1.,np.nan,0.])
    assert np.isnan(q["n"]) and np.isnan(b).all()
    with pytest.raises(ValueError,match="probability"):
        s.scores(y,y,a,p+.01)


def test_unusable_cost_does_not_remove_valid_events():
    q,b=s.scores([-1.,np.nan],[0.,1.],[1.,1.],[1.,0.])
    assert q["n"]==2 and q["invalid_loss"]==1 and q["brier"]==.5 and np.isnan(q["mae"])
    q,b=s.scores([-1.,0.],[0.,1.],[1.,1.],[1.,np.nan])
    assert q["invalid_event"]==1 and q["mae"]==1 and np.isnan(q["brier"])
    assert q["positives"]==2 and np.isnan(b).all()


def test_pooled_auc_does_not_imply_within_stratum_ranking():
    groups=[]
    for a,p in (([1.,1.],[.8,.8]),([0.,0.],[.2,.2])):
        q,_=s.scores(a,p,a,p)
        groups.append(q)
    a=np.array([1.,1.,0.,0.])
    assert s.rank(a,a)[0]==1.
    summary=review.selection_rates(groups)
    assert summary["two_class"]==0 and np.isnan(summary["conditional_auc"])
    assert summary["conditional_bias"]==pytest.approx(.04)
    assert summary["conditional_centered"]==0


def test_eligible_pairs_weight():
    y=np.array([0.,1.,0.,0.])
    u=s.scores(y,y,y,y)[0]
    v=s.scores(y[:2],y[:2],y[:2],1.-y[:2])[0]
    d=review.selection_rates([u,v])
    assert d["conditional_auc"]==.75


def test_historical_projection_if_present():
    root=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"
    if not (root/"pre_lofo"/"manifest.json").exists():
        pytest.skip("Optional prefix archive not present")
    m,a=review.release(root,"pre_lofo")
    ref=review.held(m["jobs"],m["jobs"][0])
    target=s.columns(a,"",0)
    coef=s.refit_projected(a,ref)
    s.check_refit(coef,target)
    rows=s.verify(target,review.TASKS,s.PREFIX)
    assert len(rows)==56
    target["features"][1,0,0]+=1.
    with pytest.raises((ValueError,AssertionError)):
        s.check_refit(coef,target)


def test_temperature_corruption_and_one_class():
    rng=np.random.default_rng(42)
    a={"features":rng.normal(size=(2,2,8,7)), "loss":rng.normal(size=(2,4,8)),
       "event":np.ones((2,4,8))}
    a["features"][:,:,:,3]=0
    models=s.refit_projected(a,[0,1])
    t={"features":a["features"][0],"pred":np.zeros((4,7,8)),"prob":np.ones((4,7,8))}
    for i,(mu,inv,coef,_,_) in enumerate(models):
        z=(t["features"][i%2]-mu)*inv
        t["pred"][i,5]=coef[0]+z@coef[1:]
    s.check_refit(models,t)
    t["prob"][3,5,5]=.99
    with pytest.raises(ValueError):
        s.check_refit(models,t)
