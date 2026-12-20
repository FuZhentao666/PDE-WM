import numpy as np
import pytest

from paper.wave10.review import risk_confirm_resolution as r


def test_zeros_invalid_and_flips():
    a=np.array([1.,0.,-1.,-1.,-1.,1.,2.,np.nan])
    b=np.array([0.,1.,0.,1.,-1.,-1.,np.nan,1.])
    s=r.changes(a,b)
    assert s["opposite"]==2 and s["sign_flip"]==5 and s["loss_flip"]==3
    assert s["negative_one"]==3 and s["invalid"]==2 and s["n"]==8


def test_numerical_denominators():
    k=np.array([[1,0],[0,0]],int)
    n=np.array([[1,1],[0,0]],int)
    q=r.ratio(k,n,np.eye(2))
    assert q["rate"]==.5 and q["empty_draws"]==1 and np.isnan(q["lo"])
    with pytest.raises(ValueError):
        r.ratio(n,k,np.eye(2))


def jump():
    signs=np.array([1,0,-1])
    cert=signs!=0
    no=np.zeros(3,bool)
    y=np.tile([1.,2.,-1.],(4,2,1))
    valid=np.ones_like(y,bool)
    x=dict(direction=signs,valid=~no,prior_valid=~no,wrong=no,unknown=no,alarm=no,outside=no,
           upper=signs+.1,lower=signs-.1,observed=signs,mean=signs,proxy=signs*.5,
           certificate=cert,switch=np.full(3,7),future_valid=valid,next_excess=y)
    return r.stack([x])


def test_delayed_failure_keeps_early_certification():
    low=jump()
    high=jump()
    high["future_valid"][0,3,0,0]=False
    high["next_excess"][0,3,0,0]=np.nan
    high["next_excess"][0,3,0,2]=1.
    tables=r.switch_view("jets",dict(low=low,low16=low,fine=high),np.ones((1,1)))
    assert all(v["certified"]==2 for v in tables["jump_instant"])
    u=tables["jump_retention"][-2]
    assert u["rate"]==0 and u["wrong"]==u["missing"]==1 and u["h"]==8 and u["scale"]==1.
    p=tables["jump_matched"][-2]
    assert p["effect_flip"]==p["invalid"]==p["cert_effect_flip"]==1 and p["drift"] is None
    assert tables["jump_matched"][-1]["both_match"]==2


def test_reversal_of_ratio_does_not_imply_increase_in_cost():
    def case(g,ref):
        gain=np.full((5,4),g,dtype=float)
        ok=np.ones_like(gain,bool)
        x=dict(nonzero=np.ones_like(gain),zero=np.full_like(gain,ref),gain=gain,cost=ref*(1-gain/100),
               alarm=~ok,valid=ok,negative=gain<0,invalid_numerator=~ok,invalid_reference=~ok,
               first_invalid=np.full(4,-1),net=np.ones((3,5,4)),valid_branch=np.ones((3,5,4),bool),
               S1=np.ones((3,5,4)),local_base=np.ones((3,4)),accepted=np.ones((3,4),bool),
               proposed=np.ones((3,4,8)))
        return r.stack([r.grid_panel(x)])
    bank={g:dict(base=case(-2.,100.),weaker=case(-4.,1.)) for g in r.GRIDS}
    bank["fine"]["weaker"]=case(4.,1.)
    x=r.grid_view("turb",bank,np.ones((1,1)))
    assert x["grid_outcomes"][4]["raw_relative_disagree"]==4
    assert x["grid_outcomes"][14]["block_pass"]==1
    assert x["grid_outcomes"][14]["to_gain"]==4 and x["grid_outcomes"][14]["gain_shift"]==6.
    assert all(v["cleared_both"]==4 for v in x["grid_pulses"])
