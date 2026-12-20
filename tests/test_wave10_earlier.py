"""Checks against direct conditionals, independent matrix recursions and sampled flows."""
from fractions import Fraction as F

import numpy as np
import pytest

from paper.wave10.review import earlier as e
from scripts.check_wave10_earlier import ABS_TOL, NOISE, bounds, plant, spatial, sensor_check


def dense(n,z,kind):
    if n==1:
        return 1.
    s=sum(z**(2*j) for j in range(n-1))
    d=z*(1-z) if kind=="positive" else 1-z*z
    return 1.+z*z*d*s*s/(1+(z*z+d)*s)


@pytest.mark.parametrize("kind",["positive","symmetric"])
@pytest.mark.parametrize("n",[1,2,3,5,20,500])
def test_bracket_contains_direct_geometric_maximum(kind,n):
    q,p,visited=e.maximum(n,kind)
    assert 0<=q.hi-q.lo<=e.UNIT//10**12
    assert F(bounds(q)[0])<=F(q.lo,e.UNIT)<=F(q.hi,e.UNIT)<=F(bounds(q)[1])
    if n==1:
        assert q==e.number(1)
        return
    if n==2 and kind=="symmetric":
        assert q==e.number(9,8)
        p=2**-.5
    else:
        assert 0<p<1 and 0<visited<1200
    assert dense(n,float(p),kind)==pytest.approx(q.middle(),abs=1.2e-12)
    assert np.max(dense(n,np.linspace(0,1,2001),kind))<=q.hi/e.UNIT+2.e-14


def quadratic(a,b,r,h):
    # Directly square the state and command maps at each step.
    u=-np.linalg.solve(b.T@b+2*r,b.T)
    f=np.eye(len(a))
    g=np.zeros_like(a)
    sums=[g]
    for _ in range(h):
        action=u@f
        x=f+b@action
        g=g+x.T@x+2*action.T@r@action
        sums.append(g)
        f=a@x
    return sums


def largest(a,b,r,h):
    g=quadratic(a,b,r,h)
    den=np.eye(len(a))+a.T@g[-2]@a
    m=np.linalg.inv(np.linalg.cholesky(den))
    return np.linalg.eigvalsh(m@g[-1]@m.T)[-1]


@pytest.mark.parametrize("kind",e.CLASSES)
def test_direct_generalized_eigenvalue(kind):
    rng=np.random.default_rng(844)
    for n in (2,3,10):
        for _ in range(30):
            x=rng.normal(size=(6,6))
            a=x if kind=="general" else (x@x.T if kind=="positive" else x+x.T)
            a/=np.linalg.norm(a,ord=2)
            b=rng.normal(size=(6,3))
            r=rng.normal(size=(3,3))
            r=r.T@r+.01*np.eye(3)
            assert largest(a,b,r,n)<e.maximum(n,kind)[0].hi/e.UNIT+1.e-12


@pytest.mark.parametrize("kind",e.CLASSES)
@pytest.mark.parametrize("n",[2,3,5,20])
def test_invertible_normal_single_input_approach(kind,n):
    eps=1.e-10
    q,p,_=e.maximum(n,kind)
    if kind=="general":
        a=np.zeros((n+1,n+1))
        a[1,0]=a[-1,0]=a[1,-1]=2**-.5
        a[-1,-1]=-2**-.5
        a[0,n-1]=1.
        for j in range(1,n-1):
            a[j+1,j]=1.
        a*=1-eps
    else:
        z=2**-.5 if n==2 and kind=="symmetric" else float(p)
        pos=kind=="positive"
        c=(z*(1-z) if pos else 1-z*z)**.5
        a=np.array([[z,c],[c,1-z if pos else -z]])
        a=(1-2*eps)*a+eps*np.eye(2) if pos else (1-eps)*a
    assert np.max(np.abs(a.T@a-a@a.T))<1.e-14
    assert np.linalg.norm(a,ord=2)<1 and np.linalg.svd(a,compute_uv=False)[-1]>0.
    b=np.eye(len(a))[:,-1:]
    assert 0<=q.hi/e.UNIT-largest(a,b,np.array([[eps]]),n)<3.e-8


def direct(a,b,r,states,weights,histories):
    """Enumerate the probability space. Estimate free state after propagating every past action."""
    dest=states.copy()
    total=0.
    k=-np.linalg.solve(b.T@b+2*r,b.T)
    moments=[]
    for history in histories:
        y=dest@a.T
        same=history[:,None]==history[None,:]
        cond=same*weights
        cond=cond/cond.sum(axis=1,keepdims=True)
        action=(cond@y)@k.T
        dest=y+action@b.T
        total+=np.sum(weights*(np.sum(dest**2,axis=1)+2*np.sum(action*(action@r),axis=1)))
        z=cond@states@a.T
        moments.append((z.T*weights)@z)
    return total,moments


def test_random_posterior_increments_do_not_require_gaussianity():
    rng=np.random.default_rng(25307)
    leaves=np.arange(32)
    # A nonzero prior mean, dependent state components and an unrevealed residual.
    early=[leaves//16,leaves//8,leaves//8,leaves//2]
    late=[leaves//32,leaves//16,leaves//8,leaves//4]
    for _ in range(32):
        aa=rng.normal(size=(5,5))
        a=aa@aa.T
        a/=np.linalg.norm(a,ord=2)
        b=rng.normal(size=(5,2))
        r=np.array([[.2,.02],[.02,.05]])
        states=rng.normal(size=(32,5))+2.
        weights=rng.exponential(size=32)
        weights/=weights.sum()
        fast,me=direct(a,b,r,states,weights,early)
        slow,md=direct(a,b,r,states,weights,late)
        assert fast<e.maximum(4,"positive")[0].hi/e.UNIT*slow
        g=quadratic(a,b,r,4)
        diff=0.
        for i in range(4):
            k=4-i
            d=np.linalg.matrix_power(a,i)
            delta=d.T@(np.eye(len(a))+a.T@g[k-1]@a-g[k])@d
            diff+=np.trace(delta@(me[i]-md[i]))
        assert slow-fast==pytest.approx(diff,abs=4.e-13)
        for histories in ([leaves//32]*4,[leaves//32]*2+[leaves//2]*2):
            delayed,_=direct(a,b,r,states,weights,histories)
            # Information inclusion alone, with a gap greater than one.
            assert fast<e.maximum(4,"general")[0].hi/e.UNIT*delayed


def test_fixed_vector_sign_criterion():
    a=np.diag([.95,.95,.3])
    r=np.array([[.02]])
    for shape,mixed in [([.1,.3,.6],True),([.2,.2,0.],False)]:
        b=np.array(shape)[:,None]
        u=largest(a,b,r,2)
        assert (u>1+1.e-5) if mixed else abs(u-1)<1.e-14


def test_crossed_information_cannot_be_ordered_by_mse():
    # A lower-MSE estimate can omit a cheap, fully controllable direction.
    states=np.array([[x,y] for x in (-1.,1.) for y in (-.5,.5)])
    args=(np.eye(2),np.array([[0.],[1.]]),np.array([[.001]]),states,np.ones(4)/4)
    first,_=direct(*args,[states[:,0]])
    second,_=direct(*args,[states[:,1]])
    assert first>1.24*second   # Violates the H=1 bound for nested histories.


def test_physical_replay_and_noisy_channels():
    rate,b,prior=plant()
    assert np.linalg.norm(prior)<1. and np.linalg.norm(b)==pytest.approx(1.)
    curves=spatial(2048)
    costs,act=e.shear()
    assert e.crossing(costs)==48 and act.hi<e.UNIT//250
    f,l,u=[np.array([t.middle() for t in costs[k]]) for k in ("early","late","zero")]
    for j,p in enumerate(NOISE):
        np.testing.assert_allclose(curves[:,j],l+(1-2*p)**2*(f-l),rtol=0.,atol=ABS_TOL)
    np.testing.assert_allclose(curves[:,-1],u,rtol=0.,atol=ABS_TOL)
    assert np.all(np.diff(curves[0,:-1])>0.) and np.all(np.diff(curves[-1,:-1])<0.)
    assert e.crossing(e.shear(47)[0]) is None


def test_invalid_requests():
    with pytest.raises(ValueError):
        spatial(1500)
    with pytest.raises(ValueError):
        e.maximum(2,"other")
    with pytest.raises(ValueError):
        e.number(1)/(e.number(0)-e.number(1))
    with pytest.raises(ValueError):
        e.crossing(dict(early=[e.number(2)],late=[e.number(2)]))


@pytest.mark.parametrize("i,j",[(-7,4),(-47,50),(-1,3),(1,7),(0,1),(1,1)])
def test_outward_decimal_format(i,j):
    x=e.number(i,j)
    lo,hi=map(F,bounds(x))
    assert lo<=F(i,j)<=hi and hi-lo<=F(1,10**16)


def test_same_mse_different_signed_value_of_information():
    info,x=sensor_check()
    assert info["mse"]==[1.,.5,.5,0.]
    for j,label in enumerate(e.LAYOUTS[1:],1):
        gain=1.-x[-1,j]/x[-1,0]
        assert np.isclose(gain,float(info["gains"][label][0]),rtol=0,atol=2.e-15)
    assert np.all(x[:3,1]<x[:3,0]) and np.all(x[3:,1]>x[3:,0])
    assert np.all(x[:3,3]<x[:3,2]) and np.all(x[3:,3]>x[3:,2])
    assert np.all(x[:,2]<x[:,0])
    np.testing.assert_allclose(x[:,0]+x[:,3],x[:,1]+x[:,2],rtol=0,atol=2.e-15)
