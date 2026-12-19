from fractions import Fraction as F
from math import sqrt, pi

import numpy as np
import pytest

from paper.wave10.review import critical
from scripts import check_wave10_critical as c


def test_brackets_use_strict_rational_comparisons():
    assert critical.enclose(F(1), F(1)) == (584570150, 584570151)
    assert critical.enclose(F(1), F(25, 26)) == (570091704, 570091705)
    assert critical.integral(F(4)) == (F(1, 2), F(1, 2))
    with pytest.raises(ValueError):
        critical.integral(F(0))
    for x in (F(1, 1000), F(3), F(4, 3), F(81, 4), F(1000)):
        a, b = critical.integral(x)
        assert 0 < b-a < F(1, 10**18)
        assert abs(float(a)-(c.lifetime(float(x/4), 1., 1.)*4/float(x)-1.)) < 1.e-12


@pytest.mark.parametrize("beta", [1., 25/26, .5, 2., 3/5])
def test_explicit_solution_and_outer_limits(beta):
    l = sqrt(2/(3*beta))
    root, switch, _ = c.corner(l, beta)
    assert np.isclose(root, 2*beta/3, rtol=1.e-12, atol=1.e-14)
    assert np.isclose(switch, 1/3)
    assert abs(c.coefficient(.0001, beta)-beta) < 1.e-6
    assert abs(c.coefficient(500., beta)*(500*pi)**2/16-1.) < 2.e-5
    values = [c.coefficient(x, beta) for x in (.1, .5, 1., 2., 10.)]
    assert max(np.diff(values)) < 0.


@pytest.mark.parametrize("eta", [.01, .05, .2, .6, .97, 1.])
def test_free_map_and_upper_square(eta):
    rng = np.random.default_rng(1415)
    u = rng.normal(size=(4, 1500))
    u[:, 0] = 0.
    x, y = u[0]+1j*u[1], u[2]+1j*u[3]
    axis = c.unit(1.7)
    theta = np.arccos(eta-1)
    w = 2*np.tan(theta/2)
    args = (axis, w/512, theta)
    a, b = c.free(x, *args), c.free(y, *args)
    assert np.allclose(abs(x), abs(a))
    assert np.all(abs(a-b) <= abs(x-y)+1.e-13)
    t = np.linspace(0, 1., 5000)
    lower = np.cos(np.maximum(theta-w*t, 0.))-np.cos(theta)
    assert (lower >= (1-np.cos(theta))*t-1.e-14).all()
    beta = 25/26
    A, f = eta*beta, eta/(2-eta)
    z, v, r = abs(u[:3])
    z[0], v[0], r[0] = 2/A, (1-eta)*2/A, 1.
    lhs = f*beta*(z*z-v*v)+2*(1-f)*(z+v)*r
    rhs = A*z*z+4*(1/A-1/beta)*r*r
    assert np.all(lhs <= rhs+1.e-12)
    assert abs(lhs[0]-rhs[0]) < 1.e-12


@pytest.mark.parametrize("m,rho", [(32, .01), (64, .01), (80, 0.), (128, .03)])
def test_all_lengths_and_active_transitions(m, rho):
    design = c.design(m, rho)
    direct = c.simulate(design)
    grouped = c.compressed(design)
    assert abs(direct["ratio"]-grouped["ratio"]) < 1.e-7
    assert abs(direct["max_command"]-grouped["max_command"]) < 1.e-10
    assert direct["adverse"] > 0 and direct["lost"] == grouped["lost"]
    if m == 32:
        assert direct["lost"] == 183 and not direct["eligible"]
    else:
        assert direct["eligible"] and direct["min_saving"] > 0
        assert grouped["min_scaled_phase_saving"] > 0


def test_aggregate_arithmetic_resolves_more_phases():
    results = [c.compressed(c.growing(2**j)) for j in (7, 9, 11, 13)]
    assert all(x["lost"] == 0 for x in results)
    assert min(np.diff([x["ratio_over_h"] for x in results])) > 0
    assert .5 < results[-1]["ratio_over_h"] < results[-1]["limit"]
    with pytest.raises(ValueError):
        c.design(8)


def test_final_charge_separates_limiting_constants():
    from scipy.integrate import quad
    for beta, bound, lower in ((F(1), F(9, 16), 1.000013), (F(25, 26), F(549, 1000), 1.00036)):
        def ratio(a):
            r = a/float(beta)
            w = 1-r/(4*(1+sqrt(2-r)))
            return float(bound)/(a*a+4*float(bound)*(1-r)*w*w)
        time = float(bound/beta)+quad(ratio, 0., float(beta), epsabs=1.e-13)[0]
        cert = critical.last_charge(bound, beta)
        assert lower < float(cert) < time < float(cert)+1.e-6
        assert critical.lifetime(bound, F(1), beta)[1] < 1


def test_combining_the_last_inspection_with_the_prefixes():
    beta = 25/26
    alpha = 1/beta
    eta = np.linspace(.0001, .9999, 10000)
    r = 1/np.sqrt(2-eta)
    A = beta*eta
    a = eta*r*r*(1+r)/2
    c = eta*r*(1-r*r)/2
    b = 1-a-c
    U, B = A*r*r, A*(1-r*r)
    f = 1-eta/(4*(1+np.sqrt(2-eta)))
    assert np.all(b > 0.) and np.all(np.diff(b) < 0)
    assert np.allclose(b, 2*(1-r*r)*f, rtol=1.e-11, atol=1.e-14)
    assert np.allclose(a*alpha-c*c/B, a*a/U, rtol=1.e-11, atol=1.e-14)
    assert np.allclose(b*b*(1/B+1/U), 4*(1/A-alpha)*f*f, rtol=1.e-10, atol=1.e-13)
    assert np.max(f) < 1.
