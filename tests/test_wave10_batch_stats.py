import numpy as np
import pytest

from pde_wm.wave10_batch_stats import aggregate,counts,estimate,paired_metrics,path_metrics,tails


def test_batch_weights_and_intervals_are_clustered():
    x=np.array([-1.,9.,3.,-4.,12.,2.,2.,5.,18.,1.,7.,12.,.5])
    B=2000
    sample=np.random.default_rng(20261217).choice(x,size=(B,len(x)),replace=True).mean(1)
    q=estimate(x,B)
    np.testing.assert_allclose([q["ci_low"],q["ci_high"]],np.quantile(sample,[.025,.975]))
    assert q["mean"]==np.mean(x)
    assert q["leave_one_low"]==np.delete(x,8).mean()
    assert q["leave_one_high"]==np.delete(x,3).mean()
    assert np.all(counts(len(x),B).sum(1)==len(x))
    assert not counts(len(x),B).flags.writeable
    y=x.copy()
    y[0]=np.nan
    assert estimate(y,B)["missing_blocks"]==1
    assert estimate(y,B)["mean"] is None
    with pytest.raises(ValueError):
        estimate([1.])
    with pytest.raises(ValueError):
        estimate(x[:,None])


def test_empirical_bank_tail_and_pathwise_pairing():
    w,v=tails(np.arange(256)[::-1])
    assert w==12.5
    assert v==pytest.approx((sum(range(25))+.6*25)/25.6)
    assert tails([3.,2.])==(2.,2.)
    assert tails([4.,np.nan])==(None,None)
    x=path_metrics([1,3,2],[2,1,8],physical=[False,True,False])
    y=path_metrics([3,2,2],[2,1,8],physical=[False,False,False])
    p=paired_metrics(x,y)
    assert p["gain_pp"]==0.
    assert p["savings"]==pytest.approx(1./3)
    assert p["win"]==pytest.approx(1./3)
    assert p["worst10_change"]==-100. and p["worst10_delta"]==-100.
    assert p["alarm_union"]==pytest.approx(1./3)
    assert x["metrics"]["latent"] is None
    with pytest.raises(ValueError):
        paired_metrics(x,path_metrics([1,3,2],[2,1,9]))
    with pytest.raises(ValueError):
        path_metrics([1,2],[2,2],physical=[False])
    with pytest.raises(ValueError):
        path_metrics([1,2],[2,2],numerical=[0,np.nan])


def test_failure_denominators_and_tail_difference():
    x=path_metrics([1,2,None,10],[2,1,8,0],physical=[True,False,False,True])
    y=path_metrics([3,2,2,4],[2,1,8,0])
    p=paired_metrics(x,y)
    assert x["metrics"]["invalid"]==.5 and x["metrics"]["adverse"]==.75
    assert x["metrics"]["failure"]==.75 and x["metrics"]["gain"] is None
    assert p["win"] is None and p["strict_win_all"]==.25 and p["savings"] is None
    assert p["gain_pp"] is None and p["cvar10_delta"] is None
    d=paired_metrics(path_metrics([2,1],[1,1]),path_metrics([1,2],[1,1]))
    assert d["cvar10_change"]==0. and d["cvar10_delta"]==-100.


def test_unique_replicates():
    rows=[dict(env="turb",dataset=d,value=x) for d,x in ((301,1.),(302,5.))]
    def effect(raw):
        return aggregate(raw,["env"],[301,302],["value"],B=100)
    assert effect(rows)==effect(rows[::-1])
    assert effect(rows)[0]["mean"]==3.
    for bad in (rows[:1],rows+rows,rows+[dict(rows[0],dataset=42)]):
        with pytest.raises(ValueError):
            effect(bad)
