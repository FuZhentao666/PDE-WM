"""One-step forward error audit with a self-contained radix-two transform.

All inequalities concern the exact real RK4 map at the canonical real-valued
representative of a supplied binary64 field. See WAVE10_RISK_RKBOUND.md for
the binary64 assumptions and analytical padding of the intermediate results.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import math
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import risk_rkreplay as rr
else:
    import risk_rkreplay as rr

need = rr.need
EPS = 2.**-42       # transform allowance
DOT = 2.**-36       # inner products, including naive serial accumulation
PAD = 2.**-34       # affine updates on checked range
OUT = 2.**-32       # terminal support and endpoint arithmetic
TINY = 1.e-120
MIN = np.array([.799997, .3999985])
MAX = np.array([1.300003, .6500015])
COS_MIN = .30899
Q = 1 << 160
NAMES = ("lower", "upper", "free", "paid", "linear_lower", "linear_upper",
         "quadratic", "energy_pad", "canonical_change")


@lru_cache(None)
def dyadic(j, n):
    """Integer enclosure of Q*cos(2*pi*j/n) by halving the angle."""
    j %= n
    if j == 0:
        return Q, Q
    if 2*j == n:
        return -Q, -Q
    if 4*j == n or 4*j == 3*n:
        return 0, 0
    if 2*j > n:
        return dyadic(n-j, n)
    if 4*j > n:
        lo, hi = dyadic(n//2-j, n)
        return -hi, -lo
    lo, hi = dyadic(j, n//2)
    return math.isqrt((Q+lo)*(Q//2)), math.isqrt((Q+hi)*(Q//2))+1


def cosine(j, n):
    lo, hi = dyadic(j, n)
    x = lo/Q
    a, b = x.as_integer_ratio()
    need((max(abs(lo*b-a*Q), abs(hi*b-a*Q)) << 52) <= b*Q, "Twiddle proof failed")
    return x


@lru_cache(None)
def plan(n, reverse):
    need(n in (16, 32, 64, 128), "Unsupported audit grid")
    k = n.bit_length()-1
    indices = np.array([int(format(j, f"0{k}b")[::-1], 2) for j in range(n)])
    factors = []
    sign = -1 if reverse else 1
    for m in (2**p for p in range(1, k+1)):
        roots = [complex(cosine(j, m), sign*cosine(n//4-j*(n//m), n))
                 for j in range(m//2)]
        factors.append(np.asarray(roots))
    return indices, factors


def fft2(z, reverse=False):
    """Unnormalized positive-sign synthesis, normalized negative-sign analysis."""
    n = z.shape[-1]
    order, factors = plan(n, reverse)
    for _ in range(2):
        z = np.take(z.swapaxes(-1, -2), order, axis=-1)
        for roots in factors:
            m = len(roots)
            a, b = z.reshape(-1, 2, m).transpose(1, 0, 2)
            t = b*roots
            b[:] = a-t
            a += t
    return z/(n*n) if reverse else z


def reflect(v):
    return np.roll(np.conjugate(v[..., ::-1, ::-1]), (1, 1), axis=(-2, -1))


def canonical(pair):
    """Take positive kx and the upper half of the zero-kx line as independent."""
    n = pair.shape[-2]
    need(pair.shape == (2, n, n//2+1) and pair.dtype == np.complex128 and
         np.isfinite(pair).all(), "Bad supplied pair")
    full = np.zeros((2, n, n), dtype=np.complex128)
    full[:, :, 1:n//2] = pair[:, :, 1:n//2]
    full[:, 1:n//2, 0] = pair[:, 1:n//2, 0]
    full += reflect(full)
    change = np.max(np.abs(full[:, :, :n//2+1]-pair))
    need(change < 1.e-12, "Large canonicalization change")
    return full, change


def norm(v):
    x = np.sum(v.real*v.real+v.imag*v.imag, axis=(-2, -1))
    return (1+DOT)*np.sqrt(x)+TINY


def major(coeff):
    return (1+DOT)*(coeff[:, 0][None]+MAX[:, None]*coeff[:, 1:].sum(1))


def dot(a, b):
    return np.sum(a.real*b.real+a.imag*b.imag, axis=(-2, -1))


def setup(n, k, reynolds):
    need(n > 3*k and n <= 128 and 4 <= k <= 42 and 100 <= reynolds <= 1000,
         "Outside audit assumptions")
    ky = np.r_[np.arange(n//2), np.arange(-n//2, 0)][:, None]
    kx = ky.T
    lam = ky**2+kx**2
    active = (abs(ky) <= k) & (abs(kx) <= k) & (lam > 0)
    weights = np.stack([ky/np.maximum(1, lam), -kx/np.maximum(1, lam),
                        np.broadcast_to(kx, lam.shape), np.broadcast_to(ky, lam.shape)])
    # Column of the velocity operator in either coordinate has l2 norm below 4.
    need(np.sum(active/np.maximum(lam, 1)) < 31., "Velocity bound violated")
    source = np.zeros((4, n, n), dtype=np.complex128)
    source[0, 4, 0] = source[0, -4, 0] = -2.
    source[1, 4, 0], source[1, -4, 0] = -2j, 2j
    source[2, 0, 4] = source[2, 0, -4] = -1.
    source[3, 0, 4], source[3, 0, -4] = -1j, 1j
    return active, 1j*weights, -lam/reynolds, source


def stage(x, r, params, k, reynolds):
    mask, weights, damp, source = params
    n = x.shape[-1]
    # Exact projection on conjugate-symmetric arrays is norm nonincreasing.
    field = fft2(x[None]*weights[:, None, None]).real
    u, v, dx, dy = field
    n0 = u[:, :1]*dx[:, :1]+v[:, :1]*dy[:, :1]
    n1 = (u[:, :1]*dx[:, 1:]+v[:, :1]*dy[:, 1:]
          +u[:, 1:]*dx[:, :1]+v[:, 1:]*dy[:, :1])
    coeff = fft2(np.concatenate((n0, n1), axis=1).astype(np.complex128), reverse=True)
    f = damp*x-.5*(coeff+reflect(coeff))*mask
    f[:, 1:] += source
    # Bound N(Uv,Uv) directly before projection using the sum of the
    # sixteen physical product norms and a separate arithmetic error.
    q = u[:, 1:, None]*dx[:, None, 1:]+v[:, 1:, None]*dy[:, None, 1:]
    qbound = (MAX[:, None]**2/n)*norm(q).sum((1, 2))
    s, output = major(norm(x)), major(norm(f))
    need(np.all(s < 128) and np.all(output < 1.e5) and np.all(r < 1.),
         "Stage outside roundoff envelope")
    damp_bound = 2*k*k/reynolds
    # beta <= 4*sqrt(2)*k. Use 6*k.
    nonlinear = 4*EPS*(n+10)*k*s**2
    linear = EPS*(8+damp_bound*s)
    bound = (damp_bound+6*k*(2*s+r))*r+qbound+nonlinear+linear
    return f, (1+DOT)*bound+TINY


def dual(a, b):
    """Upper support of a*x+b*y on x^2+y^2<=1 and x<=-COS_MIN."""
    lam = max(0., a+COS_MIN*abs(b)/math.sqrt(1.-COS_MIN**2))
    return math.sqrt((a-lam)**2+b*b)-COS_MIN*lam


def interval(pair, initial, n, k, reynolds, h):
    """Raw one-substep contrasts for full then half-amplitude comparisons."""
    params = setup(n, k, reynolds)
    y, difference = canonical(pair)
    need(y.shape[-1] == n and not y[:, ~params[0]].any() and
         0 < h <= .0051 and np.all(norm(y) < 64.), "Bad incoming state")
    x = np.zeros((2, 5, n, n), dtype=np.complex128)
    x[:, 0] = y
    z, r = x.copy(), np.zeros((2, 2))
    f, m = np.zeros_like(x), np.zeros_like(r)
    for a, w in ((0., 1), (.5, 2), (.5, 2), (1., 1)):
        f, m = stage(x+a*h*f, (1+DOT)*(a*h*m)+PAD, params, k, reynolds)
        z += (w*h/6)*f
        r += (w*h/6)*m
    r = (1+DOT)*r+PAD
    s = major(norm(z))
    need(np.all(s < 128.) and np.all(r < 1.), "Bad endpoint magnitude")
    R = (s+.5*r)*r+DOT*s*s+TINY
    g = np.diff(dot(z[:, :1], z[:, 1:]), axis=0)[0]
    K = np.diff(dot(z[:, 1:, None], z[:, None, 1:]), axis=0)[0]
    need(np.sum(abs(g))+np.sum(abs(K)) < 4., "Projection outside support guard")
    base = initial.reshape(2, 2)
    lengths = np.sqrt(np.sum(base*base, axis=-1))
    need(np.all((.7 <= lengths) & (lengths <= 1.4)), "Bad old amplitude")
    ref = base/lengths[:, None]
    lo, hi = 0., 0.
    for (a, b), (p, t) in zip(ref, g.reshape(2, 2), strict=True):
        c, d = a*p+b*t, a*t-b*p
        lo += -dual(-c, -d)-c
        hi += dual(c, d)-c
    fixed = np.sum(K*ref.ravel()[:, None]*ref.ravel()[None, :])
    gram = .5*MAX**2*(np.sum(np.abs(K))+abs(fixed))
    pad = 2*R.sum(1)*(1+DOT)+OUT
    lower = np.minimum(MIN*lo, MAX*lo)-gram-pad
    upper = np.maximum(MIN*hi, MAX*hi)+gram+pad
    return np.stack((np.nextafter(lower, -np.inf), np.nextafter(upper, np.inf),
                     r[:, 0], r[:, 1], np.full(2, lo), np.full(2, hi), gram, pad,
                     np.full(2, difference)), axis=-1)


def evaluate(folder, out, index, lo, hi):
    tic = time.perf_counter()
    job = rr.ledger(folder)["jobs"][index]
    label, spec = job["name"], job["spec"]
    part = rr.part(label, lo, hi)
    inputs, source = rr.load(folder, part)
    need(source["name"] == label and source["lo"] == lo and source["hi"] == hi
         and source["spec"] == spec and source["index"] == index, "Mismatched source")
    need(source["input_sha256"] == rr.sha(folder/(label+"_source.npz")), "Input drift")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        path = np.stack([interval(pair, initial, spec["grid"], spec["cutoff"],
                                  spec["reynolds"], spec["dt"])
                         for pair, initial in zip(inputs["pair"], inputs["initial"], strict=True)])
    need(np.isfinite(path).all(), "Nonfinite interval")
    details = dict(job=job, index=index, lo=lo, hi=hi, source=source["sha256"], pid=os.getpid(),
                   guard_sha256=rr.sha(__file__), seconds=time.perf_counter()-tic)
    rr.save(out, part, dict(path=path), details)
    count = ((path[..., 0] > 0) | (path[..., 1] < 0)).sum(axis=0)
    print(part, "elapsed", details["seconds"], "counts", count.tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", nargs=3, type=int, metavar=("JOB", "LO", "HI"), required=True)
    args = parser.parse_args()
    evaluate(args.folder, args.out, *args.part)


if __name__ == "__main__":
    main()
