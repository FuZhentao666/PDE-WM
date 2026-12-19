"""Independent checks of the stationary family and both branches of the uniform factor."""
from fractions import Fraction as F
import math

import numpy as np
import pytest

from paper.wave10.review import contraction as cert, driven
from scripts import check_wave10_contraction as check


@pytest.mark.parametrize("q2", cert.Q)
def test_margins_trajectory_and_windows(q2):
    p = cert.parameters(q2)
    windows = cert.windows(p)
    assert windows["separate_min"] <= windows["separate"] <= windows["cumulative"]
    assert windows["separate_min"] <= windows["cumulative_min"] <= windows["cumulative"]
    short = cert.trajectory(p, "controlled", 50)
    _, _, mu, force, _, x = check.system(math.sqrt(q2), 1., float(cert.PRICE))
    u = x
    total = 0.
    for t in range(1, 51):
        u = mu*u+force
        total += abs(u)**2
        if t in short["ratios"]:
            check.check_interval(t*(abs(x)**2+.02)/total, short["ratios"][t])


@pytest.mark.parametrize("q,gamma,price,kind", [
    (.5, 0., 0., "reflection"), (.25, 0., .02, "reflection"), (.8, 0., 4., "rotation"),
    (.96, .9, 0., "rotation"), (.4, 1., 100., "rotation"), (.1, .01, .01, "reflection")])
def test_horizon_limit(q, gamma, price, kind):
    L, law, mu, f, z, x = check.system(q, gamma, price)
    assert law == kind and L > 1.
    assert math.isclose(abs(mu), q)
    assert L == pytest.approx((abs(x)**2+2*price)/abs(z)**2)
    assert abs(mu*x+f-x-1.) < 1.e-12
    assert math.isclose(1+2*x.real, gamma+2*price*(1+gamma), abs_tol=1.e-13)
    finite = [driven.locate(H, q*q, gamma, price) for H in (2, 5, 17, 58)]
    assert all(a <= b+1.e-11 for a, b in zip(finite, finite[1:]+[L]))
    if price == gamma == 0:
        assert L == pytest.approx(((1+q)/(1-q))**2)


@pytest.mark.parametrize("gamma,price", [(F(1), F(0)), (F(0), F(0)), (F(1, 3), F(1, 9)),
                                          (F(1), F(1, 100))])
def test_square_completion_including_negative_slacks(gamma, price):
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    T = F(16, 7)
    q2 = 1-1/T
    A = T*gamma+2*price*((1+gamma)*T-1)
    b = (1+gamma)*(1+2*price)/2-1
    g = F(4, 7)
    for lam in (F(9, 8), F(5), F(30, 7)):
        linear = (lam-1)*A-T*(T-1)
        assert linear+((lam-1)*b+lam*g-T)**2 == (lam-1)*(lam*(b+g)**2-b*b-2*price)
        # Arbitrary histories including violations of contraction and of the margin.
        for r in ((-2, 3, 0), (0, 1, 1), (0, 0, 0)):
            for E in (F(0), F(2), F(70, 3)):
                z, x = (1, 0, -1), (-1, 2, 3)
                d = [a-k for a, k in zip(z, x)]
                w = [v-u for v, u in zip(d, r)]
                sq = [lam*zz-xx-T*rr for zz, xx, rr in zip(z, x, r)]
                free = q2*dot(d, d)-dot(w, w)
                margin = 2*dot(x, r)+(1-gamma)*dot(r, r)-2*(1+gamma)*E
                actual = (lam-1)*(lam*dot(z, z)-dot(x, x)-2*E)
                rhs = dot(sq, sq)+T*lam*free+(lam-1)*(
                    T*margin+2*(T*(1+gamma)-1)*(E-price*dot(r, r)))+linear*dot(r, r)
                assert actual == rhs


def test_limit_times_and_three_distinct_signs():
    p = cert.parameters(F(62499,62500))
    seen = cert.windows(p)
    assert seen == dict(separate=267, cumulative=483, separate_min=50, cumulative_min=86)
    L, _, mu, f, z, x = check.system(math.sqrt(p["q2"]), 1., .01)
    t = np.arange(1, 2001)
    zero = z+(x-z)*mu**t
    legacy = (abs(zero)**2-abs(x)**2-.02)/2
    # The reported lengths count all passes before the first unfavorable length.
    assert t[1:][np.diff(legacy) <= 0][0] == seen["separate"]+1
    assert t[legacy <= 0][0] == seen["cumulative"]+1
    assert t[np.cumsum(legacy) < 0][0] == 710
    assert L > 60096 and abs(mu*x+f-x-1.) < 1.e-11


def test_zero_price_limit_is_known_projection_factor():
    for a in cert.Q:
        p = cert.parameters(a, 0)
        assert p["ratio"] == 1/(1-a) and p["g"] == 1


def test_reject_invalid_parameters():
    for q in (0, 1, -1, 2):
        with pytest.raises(ValueError):
            cert.parameters(q)
        with pytest.raises(ValueError):
            check.factor(q, 1, 0)
