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


def test_pointwise_coefficient_sandwich():
    from scipy.integrate import quad
    from scripts.check_wave10_critical import coefficient as cumulative
    for n, d, x, y, lo, hi, before, after in critical.pointwise():
        beta, length, c, upper = n/d, x/y, lo/1e5, hi/1e5

        def explicit(u):
            v = u*u
            return c*beta*(3*v-2)/(beta**2*v*(2-v)**2+c*v*v*(v-1)/length**2)

        def final(u):
            v = u*u
            return (upper*beta*2*(3*v+2*u*v-2)
                    / (4*beta**2*v*(2-v)**2+upper*v*(v-1)*(u+2)**2/length**2))
        ta = c/beta+quad(explicit, 1., sqrt(2.), epsabs=1e-13)[0]
        tb = upper/beta+quad(final, 1., sqrt(2.), epsabs=1e-13)[0]
        assert ta <= float(before) < 1 < float(after) <= tb
        assert max(float(before)-ta, tb-float(after)) < 1.5e-6
        assert c < upper < cumulative(length, beta)
    with pytest.raises(ValueError):
        critical.curve_time_upper(F(1), F(0))


def _gram_construction(x, alpha, m):
    """Inner products of q(0),...,q(1-1/m), v, Z, from the integral kernel."""
    K = x**3/(2-x*x)
    U2 = K*x
    a = 1/(1+U2/K**2)
    lam = U2/(2*a)
    t = np.arange(m)/m
    def integral_kernel(s):
        return (s+np.expm1(-lam*s)/lam)/lam
    lag = abs(t[:, None]-t[None, :])
    gram = np.empty((m+2, m+2))
    gram[:m, :m] = 1-U2*integral_kernel(lag)
    gram[-2, :-2] = U2*(np.expm1(-lam*t)/lam-sqrt(2*lam*(1-a))*integral_kernel(t))
    gram[-1, :-2] = alpha*((K-x)/2-K*t)
    gram[-2, -2] = 2*U2
    gram[-1, -2] = alpha*(K+U2)
    gram[-1, -1] = alpha**2*(K*K/U2+(K*K+U2)**2/(4*K*K))
    gram[:-1, -1] = gram[-1, :-1]
    gram[:-2, -2] = gram[-2, :-2]
    g = 2*alpha*K
    A = x*(2-x*x)/alpha
    assert np.isclose(A*(g-A*gram[-1, -1]), x**4*(x*x-1))
    assert np.all(gram[-2, :m] <= U2*np.expm1(-lam*t)/lam+1.e-14)
    values, vectors = np.linalg.eigh(gram)
    assert values.min() > -1e-11
    coords = vectors*np.sqrt(np.maximum(0., values))
    assert np.max(abs(coords@coords.T-gram)) < 1e-9
    return np.pad(coords, ((0, 0), (0, 3))), g


@pytest.mark.parametrize("x", [1.01, 1.15, 1.295, 1.36])
@pytest.mark.parametrize("alpha", [1., 26/25])
def test_realize_separate_savings_by_an_actual_greedy_pulse(x, alpha):
    from scipy.optimize import brentq
    m, tau = 128, .01
    coords, g = _gram_construction(x, alpha, m)
    gp = .7*g
    v, Z = coords[-2], coords[-1]/sqrt(1-tau)
    b = np.exp(-gp/(2*m*m))
    phase = np.r_[-2, np.arange(m)]/m

    def directions(B):
        p = coords[0]+v/m
        p[-3] = B/m
        u = sqrt(1-tau)*np.vstack((p/np.linalg.norm(p), coords[:-2]))
        u[:, -2:] = sqrt(tau)*np.column_stack((np.cos(phase), np.sin(phase)))
        return u

    def boundary(B):
        u = directions(B)
        diff = u[0]-b*u[1]
        return 2*m*(Z@diff)-m*m*(1-b*b+alpha*(diff@diff))

    B = brentq(boundary, 0., sqrt(2*g+1))
    U = directions(B)
    gram = U@U.T
    assert np.allclose(np.diag(gram), 1.)
    assert np.min(gram[1:, 1:]-gram[:-1, :-1]) > -2.e-12
    assert np.min(gram[1, 2:]-gram[0, 1:-1]) > 0.
    # The command moves the free successor in the negative gap direction.
    z = Z/m
    before = z-b*U[1]
    r = U[0]-b*U[1]
    size = np.linalg.norm(r)
    rho = (alpha-1)/4
    exact = before@(r/size)/(1+2*rho)
    assert 0 < size < 1 and exact == pytest.approx(size, abs=1.e-10)
    for j in range(m):
        ref = z*b**(-j)
        tested = ref-U[j]
        untreated = ref-b*U[j+1]
        effort = rho*size**2 if j == 0 else 0.
        saving = .5*(untreated@untreated-tested@tested)-effort
        assert saving > 0.
        if j == 0:
            assert saving == pytest.approx(.5*size**2+effort, abs=1.e-10)


@pytest.mark.parametrize("alpha", [.4, 1., 1.04, 2.])
def test_three_comparisons_weighted_square_identity(alpha):
    from scipy.optimize import brentq
    rng = np.random.default_rng(912)
    for eta in [.01, .25, .5, .99]:
        x = brentq(lambda t: 2*t*(2-t*t)/(1+t)-eta, 1., sqrt(2.))
        r, A = 1/x, eta/alpha
        U, B = A*r*r, A*(1-r*r)
        a, c = eta*r*r*(1+r)/2, eta*r*(1-r*r)/2
        b = 1-a-c
        assert min(a, b, c, U, B) > 0.
        assert a*alpha == pytest.approx(a*a/U+c*c/B)
        target = (x-1)*(x+2)**2*x*x/(1+x)
        assert A*b*b*(1/U+1/B) == pytest.approx(target, abs=1.e-12)
        grid = np.linspace(.5, .99999, 1001)
        assert np.min((1-eta*(grid**2+grid)/2)**2/(grid**2*(1-grid**2))) >= target-1.e-12
        for _ in range(5):
            p, q, v, w, z = rng.normal(size=(5, 11))
            p, q = p/np.linalg.norm(p), q/np.linalg.norm(q)
            v, w = v-p*(p@v), w-q*(q@w)
            g = rng.normal()
            slack = (a*(2*(z@v)-alpha*(v@v)-g)+b*(2*(z@(p-q))-g)+c*(2*(z@w)-g))
            gap = b*b*(1/U+1/B)-(g-A*(z@z))
            sq1 = z-(a*v+b*p)/U
            sq2 = z-(c*w-b*q)/B
            rhs = U*(sq1@sq1)+B*(sq2@sq2)+c*c/B*((v@v)-(w@w))+slack
            assert gap == pytest.approx(rhs, abs=1.e-10)
