import numpy as np
import pytest
from paper.wave10.review import risk_exchange_metrics as m, risk_swap_review as s


def scores():
    gains={k:np.full(32,13.) for k in m.ORDER}
    rates={k:np.zeros(32) for k in m.ORDER}
    for r in m.RULES:
        gains["base",r,"base"][:]=-4
        gains["single",r,"base"][:]=2
    rates["layout","frozen","layout"][:]=1.
    gains["layout","frozen","layout"][:]=-6.
    return m.Block(gains,rates,None)


def test_registration_and_correction():
    assert np.isclose(m.power(),.0035001833457499743)
    assert m.power(q=23)>.05/12>m.power(q=24)
    assert m.power(p=.8)==pytest.approx(.825,abs=.001)
    b=scores()
    w=m.rt.weights(32,20)
    b.gains["base","fir","base"][:8]=0
    result=m.tests("turb",b,w)
    assert [x["successes"] for x in result["tests"]]==[24,32]
    b.gains["base","fir","base"][8]=np.nan
    result=m.tests("turb",b,w)
    assert result["tests"][0]["invalid"]==1 and not result["tests"][0]["passes"]
    assert result["tests"][1]["passes"]
    for r in m.RULES:
        b.gains["base",r,"base"][:]=40
    b.losses["layout","frozen","layout"][0]=0
    b.gains["layout","fir","layout"][1]=0
    b.gains["base","contrast","base"][2]=33
    result=m.tests("jets",b,w)
    assert [x["successes"] for x in result["tests"]]==[31,30]


def test_two_paths_and_interaction():
    b=scores()
    a=m.parts(b.gains,"base","single","contrast")
    np.testing.assert_array_equal(a["total"],a["receiver_with_new"]+a["commands_on_old"])
    np.testing.assert_array_equal(a["total"],a["receiver_with_old"]+a["commands_on_new"])
    np.testing.assert_array_equal(a["interaction"],a["commands_on_new"]-a["commands_on_old"])


def test_index_names_follow_source_rule_receiver():
    keys=[("jets",i,j,v) for i in range(3) for j in (0,16,32,48) for v in m.ORIGINS]
    jobs={k:j for j,k in enumerate(reversed(keys))}
    x=np.arange(72*5*5*2*16).reshape(72,5,5,2,16)
    b=s.flatten(jobs,{"id":x},"jets")["id"]
    for i in (0,1,2):
        for j,(source,rule,target) in enumerate(m.PAIRS):
            for n in (0,17,39,63):
                assert b[i,3,j,n]==x[jobs["jets",i,(n//16)*16,source],3,m.DEST.index(target),m.RULES.index(rule),n%16]


def test_flag_or_wrong_shared_command():
    n=3,5,len(m.PAIRS),64
    x={k:np.zeros(n,bool) for k in ("valid","invalid_numerator","invalid_reference","negative","adverse",
        "alarm","latent_alarm","physical_alarm","reference_alarm")}
    x.update(cost=np.ones(n),zero=np.ones(n),gain=np.zeros(n),nonzero=np.zeros(n,int),effort=np.zeros(n))
    x["valid"][:]=True
    r=m.analyze("turb",x)
    assert len(r["endpoints"])==150 and len(r["fits"])==450
    x["effort"][0,0,1,0]=1
    with pytest.raises(AssertionError):
        m.check(x,m.PAIRS)
    x["effort"][:]=0.
    x["negative"][0,0,0,0]=True
    with pytest.raises(ValueError):
        m.analyze("turb",x)
