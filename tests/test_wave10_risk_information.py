import itertools
import numpy as np
import pytest

from paper.wave10.review import risk_information as inf


def test_discordant_pair_and_sign_vs_cost():
    d=np.array([[1.,1.,1.,-6.],[0.,0.,0.,0.]])
    y=d>0.
    z,good=inf.values(d,y,4,True)
    assert good.all()
    assert z["regret"][0]==.75 and z["binary"][0]==.25 and z["mae"][0]==1.75
    assert z["binary_upper"][0]==.75 and z["brier_upper"][0]==.25
    assert z["brier"][1]==z["regret"][1]==0.
    heads=np.zeros((2,2,len(inf.fr.METHODS["pulse"])))
    heads[:,0]=d.mean(1,keepdims=True)
    heads[:,1]=y.mean(1,keepdims=True)
    rows=inf.regret_decisions(d,np.array([True,False]),heads)
    q={r["rule"]:r for r in rows}
    assert q["within_mean"]["regret"]==q["temporal_value"]["regret"]==.375
    assert q["temporal_event"]["regret"]==.75 and q["leave_one_out"]["regret"]>.375
    assert q["temporal_event"]["wrong"]<q["temporal_value"]["wrong"]
    z,ok=inf.values(d,y,2,True)
    np.testing.assert_allclose(z["regret"],[0,.5,0,0])


def test_single_scale_product_exact_root():
    z=np.array([.2,.2,.2,3.1,9.,2.,1.,4.])
    for lam in (.01,.1,1.,7.,20.):
        actual=inf.lower([z],alpha=.05,scales=[lam])
        expect=max(0.,((np.prod(1.+lam*z)*.05)**(1/len(z))-1.)/lam)
        assert np.isclose(actual,expect,atol=1.e-11,rtol=1.e-11)
    with pytest.raises(ValueError):
        inf.lower([np.array([-1.])])


def test_heterogeneous_means_do_not_require_iid_groups():
    p=np.array([.03,.52,.2,.97])
    size=np.array([.2,5.,1.,2.])
    target=np.mean(size*p)
    expect=prob=0.
    alpha=.1
    for bits in itertools.product((0,1),repeat=len(p)):
        b=np.array(bits)
        w=np.prod(np.where(b,p,1.-p))
        sample=b*size
        bag=[sample,sample.reshape(2,2).mean(1)]
        stat=inf.statistic(inf.components(bag),target)
        expect+=w*np.exp(stat)
        prob+=w*(inf.lower(bag,alpha=alpha)>target)
    assert 0<expect<=1.+1.e-12 and prob<=alpha


def test_unbiased_variance_and_one_sided_optima():
    d=np.array([-6.,1.])
    p=np.array([.25,.75])
    for k in (2,4,8):
        idx=np.array(list(itertools.product([0,1],repeat=k)))
        w=np.prod(p[idx],axis=1)
        z,good=inf.values(d[idx],d[idx]>0.,k,True)
        q={a:w@x for a,x in z.items()}
        assert good.all() and np.isclose(q["brier"],.1875) and np.isclose(q["mse"],9.1875)
        assert q["regret"]<=.75 and q["mae"]<=1.75
        assert q["binary"]<=.25<=1.-q["binary_upper"]+.000001


def test_unavailable_group_keeps_denominator():
    d=np.array([[1.,-1.,np.nan,1.],[7.,-8.,3.,-2.]])
    z,ok=inf.values(d,d>0.,2,True)
    assert ok.tolist()==[True,False,True,True]
    assert all(q[1]==0. for q in z.values())
    lim,stats=inf.bounds(d,d>0.,True,widths=(2,4))
    assert all(q["invalid_draws"]==1 for q in lim)
    assert {v["groups"] for v in stats}=={2,4}
    assert len(lim)==7


def test_constant_histories_and_tails():
    d=np.full((96,32),42.)
    lim,stats=inf.bounds(d,d>0.,False)
    assert all(r["limit"]==0. for r in lim if r["side"]=="lower")
    assert all(0<q["limit"]<.1 for q in lim if q["side"]=="upper")
    d[0,0]=-1.e80
    q,_=inf.bounds(d,d>0.,True)
    assert all(np.isfinite(r["limit"]) and r["limit"]>=0 for r in q)


def test_covariance_and_failure():
    a=np.tile(np.arange(32.),(96,1))
    b=32.-a
    d=a+b+.00001
    z=inf.variance(dict(alignment=a,square=b,pulse=d))
    assert z["negative_cov"]==z["variances_reduced"]==96 and z["cancellation"]==1.
    d[0,2]=np.nan
    assert np.isnan(inf.variance(dict(alignment=a,square=b,pulse=d))["cancellation"])


def test_entire_assignment():
    rng=np.random.default_rng(178)
    jobs=[dict(config=dict(env=e)) for e in inf.rt.ENV for _ in range(96)]
    pulse=rng.normal(size=(192,3,33))
    path=rng.normal(size=pulse.shape)
    q=rng.random(pulse.shape)
    data=dict(pulse=pulse,pulse_valid=np.ones(pulse.shape,bool),pulse_event=pulse>0,
              path=path,path_event=path>0,square=q,alignment=pulse-q-.001,
              accepted=rng.random(192)>.5,pulse_scores=rng.random((192,2,9)))
    result=inf.results({"jobs":jobs},data)
    assert [len(x) for x in result.values()]==[26,130,46,6]
    assert all(d["limit"]>0 for d in result["future_limits"])
