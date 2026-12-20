"""CPU enclosure of a phase rotation through consecutive RK4 substeps.

This version re-evaluates every stage with checked radix-two roots. It
integrates the signed energy-work polynomial and bounds its non-affine error
including the exact RK defect. Domain and error budget in WAVE10_RISK_RKBOUND.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import risk_rkguard as audit
else:
    import risk_rkguard as audit

rr, need = audit.rr, audit.need
MIN, MAX = audit.MIN, audit.MAX
SHIFT = 2.**-36
ACC = 2.**-30
SMALL = 1.e-100
PAIR = np.triu_indices(4, 1)
WEIGHTS = (1/6, 1/3, 1/3, 1/6)
NAMES = ("lower", "upper", "quadratic", "energy_pad", "free_radius", "paid_radius",
         "delta_radius", "linear_lower", "linear_upper", "canonical_change")


def up(a):
    """Outward allowance after positive sums, products and norm evaluations."""
    return a*(1.+ACC)+SMALL


def both(x):
    return np.stack((x[0], x[1], x[1]-x[0]))


def envelope(a):
    """Cauchy separately on each amplitude-bounded channel."""
    d = a[..., 1:]**2
    return up(a[..., 0]+MAX[:, None]*(np.sqrt(d[..., 0]+d[..., 1])+np.sqrt(d[..., 2]+d[..., 3])))


def magnitude(x):
    return envelope(audit.norm(both(x)))


def quad(q):
    d = np.mean(both(q)**2, axis=(-2, -1))
    factor = (np.sqrt(d[:, 0]+d[:, 1]+.5*d[:, 4])+np.sqrt(d[:, 2]+d[:, 3]+.5*d[:, 9])
              +np.sqrt(d[:, 5:9].sum(1)))
    return up(MAX[:, None]**2*factor)


def product(A, B):
    """Bilinear work coefficients. Real part of the full complex inner product."""
    rows = []
    for row in range(5):
        a = A[:, row:row+1]
        rows.append(np.sum(a.real*B.real+a.imag*B.imag, axis=(-2, -1)))
    return np.stack(rows, axis=1)


def setup(n, k, reynolds, h):
    need(n in (16, 32, 64, 128) and 0 < h <= .0051, "Unsupported grid or time step")
    mask, weights, damp, source = audit.setup(n, k, reynolds)
    # Pack real horizontal and vertical components into a single complex transform.
    packed = np.stack((weights[0]+1j*weights[1], weights[2]+1j*weights[3]))
    lam = weights[2].imag**2+weights[3].imag**2
    harmonic = mask/np.maximum(1., lam)
    cut = np.arange(1., 26.)
    low = up(np.sqrt(.5*np.array([harmonic[lam < l].sum() for l in cut])))
    high = up(1/np.sqrt(cut))
    beta = up(k*math.sqrt(harmonic.sum()))
    return mask, packed, damp, source, up(2*k*k/reynolds), beta, low, high, k, n


def evaluate_stage(x, params):
    mask, packed, damp, source, visc, beta, low, high, k, n = params
    velocity, gradient = audit.fft2(x[None]*packed[:, None, None])
    u, v = velocity.real, velocity.imag
    gx, gy = gradient.real, gradient.imag
    diag = -(u*gx+v*gy)
    linear = -(u[:, :1]*gx[:, 1:]+v[:, :1]*gy[:, 1:]
               +u[:, 1:]*gx[:, :1]+v[:, 1:]*gy[:, :1])
    left, right = (idx+1 for idx in PAIR)
    mixed = -(u[:, left]*gx[:, right]+v[:, left]*gy[:, right]
              +u[:, right]*gx[:, left]+v[:, right]*gy[:, left])
    q = np.concatenate((diag[:, 1:], mixed), axis=1)
    raw = np.concatenate((diag[:, :1], linear), axis=1).astype(np.complex128)
    coeff = audit.fft2(raw, reverse=True)
    physical = x*damp
    physical[:, 1:] += source
    f = physical+.5*(coeff+audit.reflect(coeff))*mask
    # Norms of the affine field, pressure-free velocity and gradient.
    W = up(envelope(np.max(np.sqrt(both(velocity.real)**2+both(velocity.imag)**2), axis=(-2, -1)))+1.e-6)
    G = both(gradient)
    G2 = up(envelope(audit.norm(G)/n)+1.e-5)
    Ginf = up(envelope(np.max(np.sqrt(G.real*G.real+G.imag*G.imag), axis=(-2, -1)))+1.e-5)
    gamma = up(np.sqrt(np.min((low*G2[..., None])**2+(high*Ginf[..., None])**2, axis=-1)))
    flow = up(math.sqrt(2)*k*W+gamma)
    size = audit.major(audit.norm(x))
    need(np.all(size < 128.) and np.all(audit.major(audit.norm(f)) < 2.e4),
         "Outside the checked stage range")
    # Defect of the stored affine slope at the ideal stage X0 + h*a*F_prev.
    allowance = (4*audit.EPS*(n+10)*k*size**2 + audit.EPS*(8+visc*size)
                 + SHIFT*(visc+beta*(2*size+SHIFT)))
    gap = up(np.stack((allowance[:, 0], allowance[:, 1], allowance.sum(1)), axis=1))
    lap = magnitude(x*damp)
    polynomial = product(x, physical)
    matrix_error = up(ACC*np.sum(size*(visc*size+8), axis=1))
    return f, q, gamma, flow, gap, lap, polynomial, matrix_error


def bound_stage(x, r, dx, previous, params):
    visc, beta = params[4:6]
    f, q, gamma, flow, gap, lap, polynomial, matrix_error = evaluate_stage(x, params)
    C = up(quad(q)+gap)
    ext = up((visc+flow+beta*r)*r+C)
    work = up((gamma*r+C)*r)
    z, p, d = r.T
    additive = up(flow[:, 2]*z+C[:, 2])
    ext[:, 2] = np.minimum(up(ext[:, 0]+ext[:, 1]),
                           up((visc+flow[:, 1]+beta*(z+p))*d+additive))
    work[:, 2] = up(((gamma[:, 1]+beta*p)*d+additive)*d)
    # Charge against the stored stage, not the ideal affine combination.
    e, a, b = up(r+np.array([SHIFT, SHIFT, 2*SHIFT])).T
    rate = up((math.sqrt(10)*MAX+2*lap[:, 1]+visc*(e+a))*b+2*lap[:, 2]*e+matrix_error)
    diff = delta_f = None
    if previous is not None:
        old_x, old_q, old_r, old_f, old_ext, old_gap = previous
        change = up(2*beta*(magnitude(x-old_x)+4*SHIFT))
        change_q = up(quad(q-old_q)+gap+old_gap)
        diff = up((visc+flow+beta*(r+old_r))*dx+change*old_r+change_q)
        z0, _, d0 = old_r.T
        diff[:, 2] = up((visc+flow[:, 1]+beta*(p+z0))*dx[:, 2]
                        +(flow[:, 2]+beta*d)*dx[:, 0]+beta*d0*dx[:, 1]
                        +change[:, 1]*d0+change[:, 2]*z0+change_q[:, 2])
        diff = np.minimum(diff, up(ext+old_ext))
        diff[:, 2] = np.minimum(diff[:, 2], up(diff[:, 0]+diff[:, 1]))
        delta_f = f-old_f
    return (x, q, r, f, ext, gap), work, rate, polynomial, diff, delta_f


def rk4(params, h, base, r0):
    approx, combined = base.copy(), np.zeros((2, 5, 5))
    r, en, work = r0.copy(), r0**2, np.zeros(2)
    df, dH, dk = [], np.zeros_like(r), np.zeros_like(r)
    prev = diff = None
    for i, w in enumerate(WEIGHTS):
        if not i:
            x, R, dx = base, r0, None
        else:
            s = h if i == 3 else .5*h
            x = base+s*prev[3]
            R = up(r0+s*prev[4])
            if i == 1:
                dx = up(.5*h*prev[4])
            elif i == 2:
                dx = up(.5*h*diff)
            else:
                dx = up(.5*h*(diff+prev[4]))
        prev, inner, rate, mat, diff, delta_f = bound_stage(x, R, dx, prev, params)
        approx += h*w*prev[3]
        r += h*w*prev[4]
        en += 2*h*w*inner
        work += h*w*rate
        combined += h*w*mat
        if i:
            dH += diff**2
            dk += magnitude(delta_f)**2
            df.append(delta_f)
    need(np.all(audit.major(audit.norm(approx)) < 128.), "Outside checked update range")
    first, mid, last = df
    # 36 times the RK defect matrix on consecutive differences.
    rows = (first-3*mid-last, -3*(first+mid+last), last-3*mid-first)
    for row, weighted in zip(df, rows, strict=True):
        combined += (h*h/72)*product(row, weighted)
    z, p, d = np.sqrt(dH).T
    _, lp, ld = np.sqrt(dk).T
    work = up(work+(h*h/6)*(lp*d+ld*z+.5*(p+z)*d)+ACC*(h*h)*dk[:, :2].sum(1))
    r = up(np.minimum(r, np.sqrt(en+(h*h/12)*dH))+np.array([SHIFT, SHIFT, 2*SHIFT]))
    r[:, 2] = np.minimum(r[:, 2], up(r[:, 0]+r[:, 1]))
    return approx, r, combined[1]-combined[0], work


def range_of_work(mat, error, ref, r, change):
    g = mat[0, 1:]+mat[1:, 0]
    gram = .5*(mat[1:, 1:]+mat[1:, 1:].T)
    need(np.sum(abs(g))+np.sum(abs(gram)) < 4., "Range outside terminal guard")
    # Isotropic terms cancel because each of the two channels has unit length.
    for i in (0, 2):
        gram[i:i+2, i:i+2] -= .5*np.trace(gram[i:i+2, i:i+2])*np.eye(2)
    fixed = np.sum(gram*ref.ravel()[:, None]*ref.ravel()[None, :])
    quadratic = MAX**2*(2*math.sqrt(np.sum(gram**2))+abs(fixed))
    lo, hi = 0., 0.
    for (a, b), (p, t) in zip(ref, g.reshape(2, 2), strict=True):
        c, d = a*p+b*t, a*t-b*p
        lo += -audit.dual(-c, -d)-c
        hi += audit.dual(c, d)-c
    pad = 2*up(error)+audit.OUT
    lower = np.nextafter(np.minimum(MIN*lo, MAX*lo)-quadratic-pad, -np.inf)
    upper = np.nextafter(np.maximum(MIN*hi, MAX*hi)+quadratic+pad, np.inf)
    return np.stack((lower, upper, quadratic, pad, *r.T, np.full(2, lo), np.full(2, hi),
                     np.full(2, change)), axis=-1)


def enclose(pair, initial, spec):
    n, k, h, steps = (spec[key] for key in ("grid", "cutoff", "dt", "substeps"))
    params = setup(n, k, spec["reynolds"], h)
    y, change = audit.canonical(pair)
    need(y.shape[-1] == n and not y[:, ~params[0]].any() and np.all(audit.norm(y) < 64.)
         and 1 <= steps <= 80, "Pair or horizon outside audit domain")
    a = initial.reshape(2, 2)
    lengths = np.sqrt(np.sum(a*a, axis=1))
    need(np.all((.7 <= lengths) & (lengths <= 1.4)), "Invalid pre-event drive")
    ref = a/lengths[:, None]
    x = np.zeros((2, 5, n, n), dtype=np.complex128)
    x[:, 0] = y
    r, matrix, error = np.zeros((2, 3)), np.zeros((5, 5)), np.zeros(2)
    exhausted = np.zeros(2, dtype=bool)
    path = []
    for _ in range(steps):
        exhausted |= np.any(r > 4096., axis=1)
        r[exhausted], error[exhausted] = 0., 0.
        x, r, increment, charge = rk4(params, h, x, r)
        matrix += increment
        error = up(error+charge)
        values = range_of_work(matrix, error, ref, r, change)
        need(np.isfinite(values).all(), "Bad scalar enclosure")
        values[exhausted, 0] = -np.inf
        values[exhausted, 1:7] = np.inf
        path.append(values)
    return np.stack(path)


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
        path = np.stack([enclose(pair, initial, spec)
                         for pair, initial in zip(inputs["pair"], inputs["initial"], strict=True)])
    details = dict(job=job, index=index, lo=lo, hi=hi, source=source["sha256"], pid=os.getpid(),
                   guard_sha256=rr.sha(audit.__file__), cert_sha256=rr.sha(__file__),
                   seconds=time.perf_counter()-tic)
    rr.save(out, part, dict(path=path), details)
    count = ((path[..., 0] > 0) | (path[..., 1] < 0)).sum(axis=0)
    print(part, "elapsed", details["seconds"], "counts", count[[0, -1]].tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", nargs=3, type=int, metavar=("JOB", "LO", "HI"), required=True)
    args = parser.parse_args()
    evaluate(args.folder, args.out, *args.part)


if __name__ == "__main__":
    main()
