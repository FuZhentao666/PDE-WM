"""Independent integer calculations, transform signs, flux products and exact RK checks."""
from fractions import Fraction as F
import math
import numpy as np
import pytest
from scipy import fft
from paper.wave10.review import risk_angle as a

m,v,Q,Z=a.m,a.v,a.m.Q,a.Z


def as_complex(w):
    return (w[...,0,:,:].astype(float)+1j*w[...,1,:,:])/Q


def random_field(b=1,d=1):
    rng=np.random.default_rng(18)
    x=rng.integers(-(Q//1024),Q//1024,size=(b,d,2,64,64),dtype=np.int64)
    return m.real_field(x)


def test_exact_limb_products_and_quotients():
    rng=np.random.default_rng(16)
    for aa,bb in ((64,1),(10,4),(2,1)):
        x,y=(rng.integers(-c*Q,c*Q+1,5000,dtype=np.int64) for c in (aa,bb))
        x[:5]=[aa*Q,-aa*Q,1,1,-1]
        y[:5]=[-bb*Q,-bb*Q,Q//2,-Q//2,Q//2]
        expected=np.array([(int(s)*int(t)+Q//2)//Q for s,t in zip(x,y)])
        np.testing.assert_array_equal(expected,m.mul(x,y))
    for c,d in ((-5,11),(441,882),(-1024,2048),(0,1)):
        expected=np.array([(c*int(t)+d//2)//d for t in y])
        np.testing.assert_array_equal(expected,m.scaled(y,c,d))


@pytest.mark.parametrize("back",[False,True])
def test_transform_and_transpose(back):
    q=random_field(1,3)
    c=as_complex(q)
    target=fft.fft2(c,norm="forward") if back else fft.ifft2(c,norm="forward")
    y=as_complex(m.fft(q,back))
    np.testing.assert_allclose(y,target,atol=1.e-13,rtol=0.)
    rng=np.random.default_rng(21)
    top=rng.integers(-2**52,2**52,(2,64,64),dtype=np.int64)
    r=m.fft(top,True)
    np.testing.assert_allclose(as_complex(r),fft.fft2(as_complex(top),norm="forward"),atol=2.e-15,rtol=0.)


def test_velocity_strain_and_taylor_products():
    q=random_field(2,3)
    h=as_complex(q)
    velx=1j*m.Y*h/m.SAFE
    vely=-1j*m.X*h/m.SAFE
    wind=velx+1j*vely
    shear=1j*m.X*velx-.5*(m.Y*velx+m.X*vely)
    inverse=lambda x:fft.ifft2(x,norm="forward")
    k,(w,u,s,_)=m.slope(q,np.zeros_like(q))
    np.testing.assert_allclose(inverse(wind),as_complex(u),atol=2.e-14,rtol=0.)
    np.testing.assert_allclose(inverse(shear),as_complex(s),atol=2.e-14,rtol=0.)
    # Compare an independent advective product, also off the frequency axes.
    gx=inverse(1j*m.X*h)
    gy=inverse(1j*m.Y*h)
    for j in range(3):
        prod=sum(inverse(velx[:,i])*gx[:,j-i]+inverse(vely[:,i])*gy[:,j-i] for i in range(j+1))
        ref=-fft.fft2(prod,norm="forward")*m.USE-m.R2*h[:,j]/100.
        np.testing.assert_allclose(as_complex(k)[:,j],ref,atol=3.e-14,rtol=0.)


def test_shear_solution_exact_rational():
    w=np.zeros((1,1,2,64,64),np.int64)
    w[0,0,0,4,0]=Q//2
    w=m.real_field(w)
    initial=w.copy()
    g=F(-16,100*200)
    multiplier=sum(g**j/math.factorial(j) for j in range(5))
    r=[0]
    for j in range(3):
        w,r=v.step(w,r,np.zeros_like(w))
        err=abs(F(int(w[0,0,0,4,0]),Q)-multiplier**(j+1)/2)
        assert err*err/8<=F(r[0],Z)**2
        pol,bound=v.payment(w,r)
        assert abs(F(pol[0][0],Z)-multiplier**(2*j+2)/4)<=F(bound[0],Z)
    assert r[0]<Z//10**10 and np.count_nonzero(w)==np.count_nonzero(initial)


def test_degree_two_taylor_enclosure_against_ensemble():
    q=a.phase.read(a.FIXED,"jets")
    seq=a.sequence_of(q)
    z=np.zeros((1,3,2,64,64),np.int64)
    z[:,0]=a.field(q["initial"])
    c,p=a.center(seq,43)
    force=a.forcing(seq[82],(c,p))[None]
    g=m.ceildiv((p**3*Z).numerator,(p**3*Z).denominator*6)+1
    w,r=v.step(z,[31*v.UNIT],force,g)
    polynomial,err=v.payment(w,r)
    fx=a.phase.fx
    op,_,_=fx.setup("jets","low",q["jets"])
    base=fx.flow.unpack(q["initial"],64,21)
    for t in np.linspace(-1.,1.,11):
        drive=seq[82].astype(float)
        drive[0]=float(c)+t*float(p)
        end=op.step(base,fx.flow.forcing(fx.coefficients(drive),64)[None])
        center=sum(y*t**i/Z for i,y in enumerate(polynomial[0]))
        assert abs(center-.5*op.inner(end,end)[0])<=err[0]/Z
        approx=sum(x*t**i for i,x in enumerate(as_complex(w)[0]))[:,:33]
        value=op.norm((end-approx)/np.sqrt(m.SAFE[:,:33]))[0]
        assert value<=r[0]/Z


def test_arc_and_trig():
    seq=a.sequence_of(a.phase.read(a.FIXED,"jets"))
    lo,hi=a.arc(seq)
    assert 3<lo<hi<6
    for i in (0,17,63):
        x,r=a.center(seq,i)
        assert x-r==lo+i*(hi-lo)/64
        assert x+r==lo+(i+1)*(hi-lo)/64
        y,z=map(float,a.circle(x))
        assert abs(y-math.cos(float(x)))<1.e-15 and abs(z-math.sin(float(x)))<1.e-15
    assert F(7**96,math.factorial(96))<F(1,2**180)
    assert abs(a.circle(a.pi())[0]+1)<F(1,2**125)
    with pytest.raises(ValueError):
        a.center(seq,64)


def test_range_guards_and_reality():
    q=random_field()
    q[0,0,0,0,0]=1
    with pytest.raises(ValueError):
        m.slope(q,q)
    q=np.zeros_like(q)
    q[...,0,0,1]=65*Q
    with pytest.raises(ValueError):
        m.fft(q)
    with pytest.raises(ValueError):
        v.advance(-1,[],[],0,False)
    with pytest.raises(ValueError):
        a.check(dict(cell=-1,den=Z,n=64,source=a.SOURCE,trace=[]),-1)


def test_energy_identity_integer():
    z=random_field(2,3)
    poly=m.integer_energy(z)
    for t in (-1,0,1):
        raw=z[:,0]+t*z[:,1]+t*t*z[:,2]
        for p,w in zip(poly,raw):
            assert sum(x*t**i for i,x in enumerate(p))==sum(int(y)**2 for y in w.flat)
            assert sum(int(y)**2 for y in w.flat)<=(int(m.norm2(w))*(Q//m.COARSE)**2)
