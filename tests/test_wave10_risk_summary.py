import numpy as np
import torch
from pde_wm.wave10_risk_summary import endpoints, terms


def test_invalid_cost_and_zero_remain_separate():
    cost=np.ones((50,2,3))
    base=np.ones((50,3))
    action=np.zeros((50,2,3,8))
    action[19,1,2]=.5
    base[22,1]=np.nan
    mask=np.zeros_like(cost,bool)
    bad=mask.copy()
    bad[20,1,0]=True
    alarm=mask.copy()
    alarm[13,0,2]=True
    v=endpoints(cost,base,action,alarm,mask,bad,np.zeros_like(base,bool))
    assert v["valid"][0].all()
    assert v["first_reference"][0,1]==-1
    assert v["first_invalid_reference"][0,1]==23
    assert v["first_physical"][0,2]==14
    assert np.isnan(v["gain"][1,:,1]).all()
    assert v["invalid_numerator"][1,1,0] and not v["invalid_reference"][1,1,0]
    assert v["nonzero"][0,1,2]==1
    assert v["adverse"].sum()==3


def test_same_state_menu_and_terminal_charge():
    a=torch.ones(20,2,8,dtype=torch.double)
    b=torch.zeros(2,20,5,2,3,dtype=torch.double)
    b[0,:,1:,:,1:]=.2
    b[1,19,1:,:,1:]=.1
    x=terms(dict(positions=torch.tensor([0,19]),branch=b,action=a,accepted=a.bool(),
                 direction=a,target=a,initial_free=a[...,0]))
    np.testing.assert_allclose(x["net"][:,-1,0],[4.01,.11])
    np.testing.assert_allclose(x["T16"][:,-1,0],[.8,0])
    assert np.isnan(x["amplification"][:,0]).all()
