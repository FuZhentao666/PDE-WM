import numpy as np
import pytest

from paper.wave10.review import risk_rotation_law as law


def direct(c,d,m):
    theta=np.pi+law.A*np.linspace(-1+1/m,1-1/m,m)
    return c*(np.cos(theta)-1.)+d*np.sin(theta)


def test_degenerate_constant_channel():
    q=np.zeros((2,2))
    result=law.probability(q,[-1.,0.,.1])
    np.testing.assert_array_equal(result,[[1.,1.],[0.,0.],[0.,0.]])
    for k in range(2):
        q=np.zeros((2,2))
        q[k,1]=1.
        np.testing.assert_allclose(law.probability(q),.5,atol=1.e-12)
        q[k]=[1.,0.]
        np.testing.assert_array_equal(law.probability(q),0.)
        np.testing.assert_array_equal(law.probability(-q),1.)


def test_periodic_intervals_and_support():
    rng=np.random.default_rng(214)
    levels=np.linspace(-2.,2.,17)
    for a,b in rng.normal(size=(20,2)):
        x=direct(a,b,100001)
        expected=np.array([(x>t).mean() for t in levels])
        np.testing.assert_allclose(law.survival(a,b,levels),expected,atol=2.e-5,rtol=0)
        lo,hi=law.support([[a,b],[0.,0.]],law.A)
        assert lo<=x.min()+1.e-12 and hi>=x.max()-1.e-12
        assert max(x.min()-lo,hi-x.max())<1.e-4


@pytest.mark.parametrize("pair",[
    [[1.,.1],[-1.,-.1]], [[.03,.75],[.04,-.39]], [[-.52,-.3],[.41,-.11]], [[.001,-.55],[1.,1.]],
    [[-.99,.024],[-1.,-.02]]])
def test_integration_and_closed_form_sign_moments(pair):
    limits=np.array([-.4,0.,.05,.12])
    f=law.probability(pair,limits,256)
    g=law.probability(pair,limits,8192)
    assert (f[:,0]<=g[:,0]+1.e-11).all() and (g[:,1]<=f[:,1]+1.e-11).all()
    assert (np.diff(f)<=1./256+1.e-12).all()
    # Independent product quadrature counting strict signs via a binary search.
    x,y=(direct(*v,20001) for v in pair)
    z=np.sort(y)
    approx=np.array([(len(y)-np.searchsorted(z,t-x,side="right")).mean()/len(y) for t in limits])
    assert np.all(approx>=g[:,0]-2.e-4) and np.all(approx<=g[:,1]+2.e-4)
    np.testing.assert_allclose(law.probability(pair[::-1],limits),law.probability(pair,limits))
    neg=law.probability(-np.asarray(pair),-limits)
    np.testing.assert_allclose(1.-neg[:,::-1],law.probability(pair,limits),atol=1.e-12)


def test_nonzero_magnitude_and_scale_order():
    terminal=np.zeros((2,10))
    terminal[:,0]=-2.
    terminal[:,1]=2.
    terminal[:,2:4]=np.array([[.005,.001],[.00125,.0004]])
    q=np.array([[.17,-.13],[-.1,.25]])
    interval,linear,ordered=law.advance(q,terminal)
    rng=np.random.default_rng(129)
    t=np.pi+law.A*rng.uniform(-1,1,(200000,2))
    m=rng.uniform(.8,1.3,200000)
    x=((np.cos(t)-1.)@q[:,0]+np.sin(t)@q[:,1])*m
    y=x+.006
    z=.5*x-.00165
    rate=np.array([(y>0).mean(),(z>0).mean()])
    assert (rate>=interval[:,0]-.004).all() and (rate<=interval[:,1]+.004).all()
    assert ((y*z>0)&(abs(y)>abs(z))).mean()>=ordered-.004
    assert 0<ordered<1 and np.diff(linear)[0]<1./2048
    terminal[:,2:4]=np.inf
    lost,_,order=law.advance(q,terminal)
    np.testing.assert_array_equal(lost,[[0.,1.],[0.,1.]])
    assert order==0.


def test_coefficient_and_phase_only():
    y=dict(initial=np.array([[1.,0.,0.,1.],[1.,0.,0.,1.]]),
           coefficient=np.array([[1.,0.,0.,.4],[0.,-1.,0.,0.]]),prior_valid=np.array([True,False]))
    q,t=law.prior(y)
    assert t[0,1]<0 and q[0].sum()==0 and np.isnan(q[1]).all() and np.isnan(t[1]).all()
    y["prior_valid"][1]=True
    q,t=law.prior(y)
    np.testing.assert_allclose(q[1],.5)
    rt,br=law.loss_floor([.4,.61])
    assert np.isclose(rt,.39) and np.isclose(br,.61*.39)
