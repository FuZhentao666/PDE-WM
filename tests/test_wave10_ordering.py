"""Independent direct integrals and negative checks for the ordering proof."""
from copy import deepcopy
from fractions import Fraction as F
from math import comb

import numpy as np
import pytest

from paper.wave10.review import ordering as order


def test_full_certificate_and_deliberate_corruption():
    assert order.verify() == (17, 88)
    altered = deepcopy(order.TAPS)
    altered[2] = [0]*len(altered[2])
    with pytest.raises(ArithmeticError):
        order.small(altered)
    end,k,p,modes = order.HARMONICS[0]
    with pytest.raises(ArithmeticError, match="Initial inequality"):
        order.middle([(end,2*k,p,modes)])
    with pytest.raises(ArithmeticError, match="Prefix"):
        order.prefix_check(modes, 2*k)
    with pytest.raises(ArithmeticError, match="Taylor"):
        order.rotation(order.BASE*order.GRID)
    with pytest.raises(ArithmeticError, match="Missing"):
        order.middle(order.HARMONICS[:1])


@pytest.mark.parametrize("degree", (3,4,7))
def test_hull_coefficients(degree):
    poly = lambda x: sum((i-2)*x**i for i in range(degree+1))
    lo,hi = F(-2,5),F(3,7)
    coeffs = order.bernstein(poly,lo,hi,degree)
    for j in range(17):
        t = F(j,16)
        expected = poly(lo+(hi-lo)*t)
        assert expected == sum(c*comb(degree,i)*t**i*(1-t)**(degree-i)
                               for i,c in enumerate(coeffs))
    with pytest.raises(ArithmeticError):
        order.positive(lambda x:(x-F(3,7))**2-F(1,1000),0,1,degree)


def evaluate(taps, s, length, norm):
    # Antiperiodic extension. No use of the reader's autocorrelations.
    turn = np.floor(s/length).astype(int)
    local = s-length*turn
    sign = (1-2*(turn % 2))/np.sqrt(norm)
    taps = np.array(taps,dtype=float)
    knots = np.arange(len(taps)+1)/10.
    values = np.r_[0.,np.cumsum(taps)]-np.sum(taps)/2.
    wave = np.interp(local,knots,values)
    slope = 10*np.r_[taps,0.][np.minimum((10*local).astype(int),len(taps))]
    return sign*wave, sign*slope


def integrate(T, times):
    """Exact up to roundoff by two-node quadrature on the translated cells."""
    norm = sum(sum(row)**2 for row in order.TAPS)/4
    products = np.zeros((2*len(times),)*2)
    for j,taps in enumerate(order.TAPS,2):
        length = T+j/10
        breaks = [0.,length]
        for t in times:
            breaks.extend((np.arange(len(taps)+1)/10+t)%length)
        breaks = np.unique(breaks)
        a,b = breaks[:-1],breaks[1:]
        mask = b-a>1.e-11
        a,b = a[mask],b[mask]
        nodes = np.r_[(a+b)/2-(b-a)/np.sqrt(12),(a+b)/2+(b-a)/np.sqrt(12)]
        weights = np.tile((b-a)/2,2)
        rows = np.array([evaluate(taps,nodes-t,length,norm)
                         for t in times]).reshape(2*len(times),-1)
        products += (rows*weights)@rows.T
    return products


@pytest.mark.parametrize("T", (10., 11.57, 37., 203.25))
def test_actual_translations(T):
    # Includes fractions of cells on both ends and the connection in between.
    rng = np.random.default_rng(411)
    r = 1/T
    eta = r*(1-.45*r)*(1-.73*r)
    times = np.unique(np.r_[np.arange(47)/10, np.linspace(4.6,T-4.6,10),
                            T-np.arange(47)/10, T*rng.random(18)])
    G = integrate(T,times)
    (L,U,cross,D,P,Q,C),profiles = order.kernel(order.TAPS)
    expect_norm = T+float(L)
    np.testing.assert_allclose(G.diagonal()[::2], expect_norm, rtol=2.e-10)
    np.testing.assert_allclose(G.diagonal()[1::2], float(U), atol=2.e-9)
    assert np.isclose(G[1,-1],-float(cross))
    assert np.isclose(G[1,-2],-float(P))
    assert np.isclose(G[0,-2],float(D)-expect_norm)
    x = np.zeros(len(G))
    x[0],x[1],x[-2],x[-1] = (1.,.75,-1.,-.06)
    raw = x@G
    local = raw[0]-raw[::2]
    for i in range(47):
        front,back = profiles(F(i,10))
        assert np.isclose(local[np.searchsorted(times,i/10)],float(front),atol=5.e-9)
        assert np.isclose(local[-1]-local[np.searchsorted(times,T-i/10)],float(back),atol=5.e-9)
    assert np.isclose(local[-1],4*T+float(Q))
    assert np.all(local[1:-1] > local[-1]*times[1:-1]/T)
    scale = (1-.73*r)/eta
    K = local[-1]*scale/expect_norm
    assert scale*T*raw[1]-T*T*G[1,1]/2 > expect_norm*K
    val = eta*(2*K-eta*scale**2*(raw@x)/expect_norm)
    assert val > float(order.short_upper(F(eta)))
    assert np.isclose(2*local[-1]-raw@x,4*expect_norm-float(C))


def test_rotation_pairs_on_finer_grid_and_parameter_interiors():
    lo = 1/12
    for end,threshold,phase,rows in order.HARMONICS:
        w,p,x,y = np.array(rows,dtype=float).T/order.BASE
        p /= p.sum()
        k = threshold/1e7
        t = np.arange(1,39002)/39001
        a = np.outer(t,w)
        gaps = (1-np.cos(a))@(p*x)+np.sin(a)@(p*y)-k*t
        assert np.min(gaps) > 0 and ((y-.5*w)*w)@p > k
        hi = end/3.e6
        eta = np.linspace(lo,hi,105)
        z = phase/1.e7
        bound = ((z**2-eta*(z+1)/2)**2/(z**2-1) if z
                 else (2-1.2535*eta)**2-.25*eta**2)
        assert np.all(2*eta*k-eta**2*((x*x+y*y)@p)>bound)
        lo = hi
