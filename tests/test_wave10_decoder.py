"""Independent algebra and read-boundary tests for development interventions."""
import math

import pytest
import torch

from pde_wm import wave10_decoder as x
from pde_wm.wave10.load_filter import LoadFilter,fit,sensor_geometry
from scripts import run_wave10_decoder as dispatch


def synthetic(env):
    torch.manual_seed(31415)
    m=x.phase.metadata(env)
    p,ops,_=x.phase.operators(env,0)
    response,axes,_=sensor_geometry(p,ops["arrays"][0]["coords"])
    native=ops["native"].double()
    z,_=x.phase.harmonic_decoder(p,m)
    a=torch.randn(53,17,8)*.08
    y=torch.randn(53,18,m["num_sensors"])*.15
    load=torch.randn(53,18,2).double()@native
    keep=torch.ones(53,18,dtype=torch.bool)
    keep[:,-1]=False
    keep[1,-5:]=False
    data=dict(clean=y,action=a,work=load.float(),valid=keep)
    return data,ops,response,axes,z,native,m["noise_std"]


def test_single_boundary_correlations_and_prior():
    # Uniform random renewal age with length bias in the stationary population.
    ages=[length-age for length in range(9,15) for age in range(length)]
    e=-(math.sin(.4*math.pi)/(.4*math.pi))*(1.05**2)/x.phase.AMP_SECOND
    for t in range(10):
        r=sum(e if i<=t else 1. for i in ages)/len(ages)
        assert r==pytest.approx(x.renewal_corr(t),abs=1e-13)
    with pytest.raises(ValueError):
        x.renewal_corr(10)
    _,_,_,_,z,b,_=synthetic("jets")
    xx,xy=x.prior(z,b,x.TAPS)
    for i,j in ((0,5),(2,13),(47,8),(128,211)):
        v=float(z[i//6]@z[j//6])
        assert float(xx[i,j])==pytest.approx(x.phase.VAR*v*x.renewal_corr(abs(i%6-j%6)))
        assert torch.allclose(xy[j],x.phase.VAR*(z[j//6]@b)*x.renewal_corr(6-j%6))
    joint=torch.cat([torch.cat([xx,xy],1),torch.cat([xy.T,x.phase.VAR*b.T@b],1)])
    assert float(torch.linalg.eigvalsh(joint).min())>-1.e-11


@pytest.mark.parametrize("env",("jets","turb"))
def test_wiener_never_uses_the_realized_force_labels(env):
    data,ops,r,axes,z,b,sigma=synthetic(env)
    actual,info=x.weights(data,r,z,b,sigma)
    assert info["training_windows"]==53*11-4
    other,_=x.weights(dict(data,work=-data["work"]),r,z,b,sigma)
    for k in actual:
        torch.testing.assert_close(other[k],actual[k] if k.startswith("wiener") else -actual[k],atol=0.,rtol=0.)
    prior,_=x.prior(z,b,1)
    xx=.1*torch.eye(len(z),dtype=z.dtype)
    adjusted=x.conservative_signal(xx,prior)
    for base in (prior,xx):
        assert float(torch.linalg.eigvalsh(adjusted-base).min())>-1.e-12
    existing,_=fit(data,r,axes,sigma)
    torch.testing.assert_close(actual["empirical6"],existing.weight@existing.directions,atol=3.e-6,rtol=3.e-5)
    y=data["clean"]
    inc=(y[:,6:-1].double()-y[:,5:-2].double()-data["action"][:,5:-1].double()@r)
    good=data["valid"][:,6:-1]
    X=inc[good]
    Y=data["work"][:,6:-1][good].double()
    diag=2*sigma**2+info["taps1"]["ridge"]
    W=torch.linalg.solve(X.T@X/len(X)+diag*torch.eye(X.size(1),dtype=z.dtype),X.T@Y/len(X))
    torch.testing.assert_close(actual["empirical1"],W.float(),rtol=3.e-5,atol=3.e-6)


@pytest.mark.parametrize("env",("jets","turb"))
def test_internal_feedback_held_fixed_and_no_leakage(env):
    data,ops,r,axes,z,b,sigma=synthetic(env)
    w,_=x.weights(data,r,z,b,sigma)
    memory=r@ops["decode"].double()@b
    n=float(torch.linalg.matrix_norm(memory,ord=2))
    alpha=min(1.,.8/n)
    assert (x.radius(r,ops["decode"].double()@b)>1.)==(env=="turb")
    assert x.radius(r*alpha,ops["decode"].double()@b)<.801
    prepared=dict(w=w,frozen=LoadFilter(len(z),8),contraction=alpha)
    y=data["clean"][:,:2]
    prev=data["action"][:,0]
    actions={}
    for name in x.MODES[1:]:
        agent=x.Decoder(name,env,ops,prepared)
        a,q=agent.deploy(0,y[:,0],prev)
        assert not a.any() and not q.any()
        a,q=agent.deploy(1,y[:,1],prev)
        assert a.shape==prev.shape and a.abs().max()<=1.20001
        actions[name]=a
    for tag,scale in (("scale_half",.5),("scale_eighth",.125),("scale_sixteenth",.0625)):
        torch.testing.assert_close(actions[tag],scale*actions["inverse"],rtol=0.,atol=0.)
    # With identical readings, the only term before clipping is the signed
    # previous-action feedback. Test against a direct Jacobian product.
    y=torch.zeros_like(y[:,0])
    rule=x.Decoder("inverse",env,ops,prepared)
    rule.deploy(0,y,prev)
    _,q=rule.deploy(1,y,prev)
    torch.testing.assert_close(q,(-prev.double()@memory).float(),atol=1e-6,rtol=1e-6)


def test_companion_and_recipe():
    r=torch.tensor([[1.]],dtype=torch.double)
    w=torch.tensor([[.16],[.60]],dtype=torch.double)
    assert x.radius(r,w)==pytest.approx(.8)
    assert x.radius(-r,w)==pytest.approx(.4)
    ids=[c["experiment_id"] for i in (2,4) for c in dispatch.recipe(i)]
    assert len(set(ids))==8
    with pytest.raises(ValueError):
        list(dispatch.recipe(1))
