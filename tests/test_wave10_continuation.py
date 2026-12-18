"""Independent finite-dimensional checks of the matched linear comparator."""
import pytest
import torch

from pde_wm.wave10.continuation_filter import fit, gains, read
from pde_wm.wave10.observer import Causal


def synthetic():
    g=torch.Generator().manual_seed(77)
    z=torch.randn(32,17,4,generator=g)
    action=torch.randn(32,16,2,generator=g)
    w=torch.randn(4,2,generator=g)
    for j in range(16):
        z[:,j+1]=.8*z[:,j]+.1*(action[:,j]@w.T)
    return dict(valid=torch.ones(32,17,dtype=torch.bool),z=z,clean=z.clone(),
                action=action,work=z@w),w


def test_covariances_with_inverse_reference():
    g=torch.Generator().manual_seed(512)
    a,c=torch.randn(5,5,generator=g,dtype=torch.double)*.3,torch.randn(5,3,generator=g,dtype=torch.double)
    p,q,r=[scale*torch.eye(n,dtype=torch.double) for scale,n in ((1,5),(.07,5),(.1,3))]
    for k in gains(a,c,q,r,p,20):
        post=torch.linalg.inv(torch.linalg.inv(p)+c@torch.linalg.inv(r)@c.T)
        torch.testing.assert_close(k.T,post@c@torch.linalg.inv(r))
        p=a.T@post@a+q


@pytest.mark.parametrize("obj",["kf_state","kf_joint"])
def test_sensor_only_and_prefix(obj):
    data,w=synthetic()
    obs,stats=fit(data,w,1.e-3,obj)
    assert stats["transitions"]==32*16
    bridge=Causal(obs)
    for j in range(17):
        a=data["action"][:,j-1]
        y=data["clean"][:,j]
        _,pred=bridge.update(j,y,torch.ones_like(y),a)
        assert (pred-data["work"][:,j]).abs().max()<1.e-3
    data["z"][0,-1]=torch.nan
    data["clean"][0,-1]=torch.nan
    data["valid"][0,-1]=False
    assert fit(data,w,1.e-3,obj)[1]["transitions"]==32*16-1
    data["valid"][1,-2]=False
    with pytest.raises(ValueError):
        fit(data,w,1.e-3,obj)


def test_no_early_use_of_the_preceding_action():
    data,w=synthetic()
    net,_=fit(data,w,.2,"kf_joint")
    y=data["clean"][:,:1]
    m=torch.ones_like(y)
    a=data["action"][:,:1]
    p=net(y,y,m,m,a)
    q=net(y,y*0,m,m,-a)
    torch.testing.assert_close(p[1],q[1])
    assert (net(y,y,m,m,a,p[2])[1]-net(y,y,m,m,-a,p[2])[1]).norm()>1.e-3
