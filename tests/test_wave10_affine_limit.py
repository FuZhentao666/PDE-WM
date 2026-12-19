"""Affine free dynamics at the critical inspection length."""

from fractions import Fraction as F

import numpy as np
import pytest
from scipy.optimize import brentq

from paper.wave10.review import critical as reader


def test_affine_gap_uses_two_explicit_squares():
    base, error, example = reader.affine_gap()
    assert base == F(1547679329340424841, 500000000000000000)
    assert error == F(8837254047233, 750000000000000000)
    assert base+error < F(31, 10) < F(78, 25) < example == F(13920847, 4461600)


def test_perturbing_the_certificate_is_detected(monkeypatch):
    monkeypatch.setattr(reader, "AFFINE_STEPS", (0,)*24)
    with pytest.raises(ArithmeticError):
        reader.affine_gap()
    monkeypatch.setattr(reader, "AFFINE_TESTS", (-1,)*24)
    with pytest.raises(ArithmeticError):
        reader.affine_gap()


@pytest.mark.parametrize("seed", range(6))
def test_expansion_against_direct_vector_products(seed):
    rng = np.random.default_rng(394+seed)
    n = 24
    t = np.arange(n+1)/n
    speed = rng.uniform(0, 9, size=7)
    weights = rng.dirichlet(np.ones(len(speed)))
    phase = speed[None]*t[:, None]
    q = (np.stack([np.cos(phase), -np.sin(phase)], axis=-1)
         * np.sqrt(weights)[None, :, None]).reshape(n+1, -1)
    q = np.column_stack((q, np.zeros(n+1)))
    v = np.zeros(q.shape[1])
    v[1::2] = speed*np.sqrt(weights)
    v[-1] = rng.normal()
    z = rng.normal(size=v.shape)
    g = rng.uniform(0, 8)
    u2 = v@v
    # Check all individual signs without relying on floating point optimization.
    diff = q[:-1]-q[1:]
    trapezoid = n*(diff@q[0])+.5*((q[:-1]+q[1:])@v)
    assert np.max(abs(trapezoid)) <= u2/(4*n)
    e = np.asarray(reader.AFFINE_STEPS)/1e9
    t = np.asarray(reader.AFFINE_TESTS)/1e9
    r = np.asarray(reader.AFFINE_SQUARES)/1e9
    data = np.vstack((q, v, z))
    direct = (g-(z@z)/2+.397689285*(2*z@v-g-u2)
              +17.746925163*(u2/n**2-diff[0]@diff[0])
              +t@(2*n*(diff@z)-g)
              +np.sum(abs(e)*u2/(4*n)-e*trapezoid)+np.sum((r@data)**2))
    poly = reader.affine_residual()
    residual = g*float(poly.pop("g"))
    residual += sum(float(val)*(data[i]@data[j]) for (i,j),val in poly.items())
    assert abs(direct-residual) < 2e-12


def rotate(x, theta, m):
    """Orthogonal extension of the sample shift, including the extra increment."""
    out = x.copy()
    c, s = np.cos(theta/m), np.sin(theta/m)
    out[:2] = [c*x[0]+s*x[1], -s*x[0]+c*x[1]]
    a = x[2:].reshape(m, 2)
    out[2:] = np.r_[-a[-1], a[:-1].ravel()]
    return out


@pytest.mark.parametrize("theta,pointwise", [(4/5, True), (9/5, False)])
@pytest.mark.parametrize("rho", [0., .01, .2])
@pytest.mark.parametrize("m", [48, 79])
def test_stationary_shift_in_the_paid_system(theta, pointwise, rho, m):
    alpha = 1+4*rho
    g = alpha*theta**2
    rate = .9*g
    b = np.exp(-rate/(2*m*m))
    p = .65
    z = np.r_[0., alpha*theta, alpha*p, np.zeros(2*m-1)]

    def direction(B):
        return np.r_[np.sqrt(1-(p*p+B*B)/(4*m)), 0., np.tile([p,B], m)/(2*m)]

    def residual(B):
        q = direction(B)
        delta = q-b*rotate(q, theta, m)
        return 2*m*(z@delta)-m*m*(1-b*b+alpha*(delta@delta))

    B = brentq(residual, 0., 3.)
    assert B > 0
    q = direction(B)
    us = [q]
    for j in range(m):
        us.append(rotate(us[-1], theta, m))
    U = np.array(us)
    lag = np.abs(np.subtract.outer(np.arange(m+1), np.arange(m+1)))
    norm = p*p+B*B
    target = ((1-norm/(4*m))*np.cos(theta*lag/m)
              +(m/4-lag/2)*norm/m**2)
    assert np.max(abs(U@U.T-target)) < 5e-14
    extra = m*((U[:-1,2:]-U[1:,2:])@z[2:])
    assert np.allclose(extra, np.r_[alpha*p*p, np.zeros(m-1)], atol=1e-13)
    reference = z/m
    free = reference-b*us[1]
    delta = us[0]-b*us[1]
    actuator = -delta/np.linalg.norm(delta)
    optimal = -(actuator@free)/(1+2*rho)
    assert abs(optimal-np.linalg.norm(delta)) < 1e-12
    assert 0 < optimal < 1
    pulse = free+actuator*optimal
    assert np.linalg.norm(pulse-(reference-us[0])) < 1.e-12
    saving = []
    for j in range(m):
        # Reintegrate each pair under the common reference, paying effort once.
        fee = rho*optimal**2 if j == 0 else 0.
        direct = free@free-pulse@pulse-2*fee
        identity = (2*m*b**(-j)*(z@(us[j]-b*us[j+1]))
                    -m*m*(1-b*b)-2*m*m*fee)
        assert abs(m*m*direct-identity) < 3.e-10
        saving.append(direct)
        free = reference/b+rotate(free-reference, theta, m)
        pulse = reference/b+rotate(pulse-reference, theta, m)
        reference = reference/b
    assert min(np.cumsum(saving)) > 0
    assert bool(min(saving) > 0) == pointwise


def test_endpoint_rotation_alone_misses_a_shorter_check():
    # A nontrivial solution of u=theta+2*pi, u=2*tan(theta/2).
    theta = brentq(lambda x: 2*np.tan(x/2)-x-2*np.pi, 1.6, 3.13)
    speed = 2*np.tan(theta/2)
    eta = 1+np.cos(theta)
    z = np.array([-np.cos(theta), np.sin(theta)])*2/eta
    g = speed**2

    def product(t):
        return 2*z@np.array([1-np.cos(speed*t), np.sin(speed*t)])

    assert abs(product(1)-g) < 1e-10
    first = 2*np.pi/speed
    assert 0 < first < 1
    assert abs(product(first)) < 1e-12 and g*first > 1
