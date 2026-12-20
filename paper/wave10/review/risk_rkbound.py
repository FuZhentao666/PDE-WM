"""Condition on pre-switch fields, enclose a finite RK4 rotation contrast.

The multi-step inequalities apply to the exact Galerkin RK map. The vectorized
implementation uses binary64 with a guard and independent flux-form checks.
See WAVE10_RISK_RKBOUND.md for the distinction from directed rounding.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import risk_rkreplay as rr
else:
    import risk_rkreplay as rr

cpu, need = rr.cpu, rr.need
LOW, HIGH = .8-2.e-6, 1.3+2.e-6
BAND = .4*math.pi+2.e-5
SCALE = np.array([1., .5])
FLOOR, M = SCALE*LOW, SCALE*HIGH
GUARD = 1.e-10
PAIRS = np.triu_indices(4, 1)
WEIGHTS = np.array([1., 2., 2., 1.])/6
COUNTS = ("lower", "upper", "quadratic", "remainder", "endpoint", "work", "free_radius",
          "paid_radius", "delta_radius", "linear_lower", "linear_upper")


def directions(initial):
    v = np.asarray(initial).reshape(2, 2)
    size = np.linalg.norm(v, axis=1, keepdims=True)
    need(np.isfinite(v).all() and (size > 0).all()
         and abs(size[0, 0]-size[1, 0]) < 1.e-12, "Ill-defined old phase")
    return (v/size).ravel()


def support(g, ref):
    """Extrema per unit amplitude, with two independently supported rotated phases."""
    u, w = ref.reshape(2, 2), g.reshape(2, 2)
    c = np.sum(w*u, axis=1)
    d = np.abs(w[:, 1]*u[:, 0]-w[:, 0]*u[:, 1])
    r = np.hypot(c, d)
    a, b = math.cos(BAND), math.sin(BAND)
    lo = np.where(c >= a*r, -r, -a*c-b*d)
    hi = np.where(-c >= a*r, r, -a*c+b*d)
    return np.sum(lo-c), np.sum(hi-c)


def quadradius(A, ref):
    """Bound |u'Au - ref'Aref| for two unit channel vectors."""
    B = (A+A.T)*.5
    for k in (0, 2):
        B[k:k+2, k:k+2] -= .5*np.trace(B[k:k+2, k:k+2])*np.eye(2)
    return 2*np.linalg.norm(B)+abs(ref@B@ref)


def envelope(size):
    """Norm majorant for affine state. Last axis is constant and four columns."""
    pairs = size[..., 1:]**2
    return size[..., 0]+M[:, None]*(np.sqrt(pairs[..., :2].sum(-1))+np.sqrt(pairs[..., 2:].sum(-1)))


def together(x):
    return np.stack((x[0], x[1], x[1]-x[0]))


def magnitude(op, x):
    return envelope(op.norm(together(x)))


def sup(x):
    # x has dimensions (2 vector components, 2 histories, 5 affine coefficients, n, n)
    return envelope(np.sqrt(np.max(np.sum(together(x.transpose(1, 0, 2, 3, 4))**2, axis=1),
                                   axis=(-2, -1))))


def physical_norm(q):
    """Enclose sum_ij Q_ij v_i v_j by Cauchy over space and the two channel blocks."""
    a = together(q)
    n = np.mean(a**2, axis=(-2, -1))
    # Diagonals first then mixed 01,02,03,12,13,23. Diagonal blocks use
    # symmetric off-diagonal coefficients. Cross-block norm has no factor 2.
    scale = np.sqrt(n[:, 0]+n[:, 1]+.5*n[:, 4])+np.sqrt(n[:, 2]+n[:, 3]+.5*n[:, 9])
    scale += np.sqrt(n[:, 5:9].sum(1))
    return M[:, None]**2*scale


def constants(op):
    lam = np.sum(abs(op.grad)**2, axis=0)
    factor = op.multiplicity/np.maximum(lam, 1.)
    k = math.sqrt(lam.max())
    beta = k*op.transport*math.sqrt(.5*factor.sum())
    # Bounds for split low/high frequencies in induced velocity.
    levels = np.unique(lam[lam > 0])
    levels = levels[levels <= 25]
    low = np.sqrt(.5*np.array([factor[lam < l].sum() for l in levels]))
    return k, float(np.max(-op.damp[lam > 0])), beta, low, 1./np.sqrt(levels)


def stage(op, src, x, r, params, previous, dx):
    """Enclose residual slopes for free/paid trajectories and their difference."""
    k, lam, beta, low, high = params
    wind = op.real(op.velocity[:, None, None]*x[None])
    grad = op.real(op.grad[:, None, None]*x[None])
    diag = -op.transport*(wind*grad).sum(0)
    linear = -op.transport*(wind[:, :, 1:]*grad[:, :, :1]+wind[:, :, :1]*grad[:, :, 1:]).sum(0)
    left, right = PAIRS
    u, v = wind[:, :, 1:], grad[:, :, 1:]
    cross = -op.transport*(u[:, :, left]*v[:, :, right]+u[:, :, right]*v[:, :, left]).sum(0)
    q = np.concatenate([diag[:, 1:], cross], axis=1)
    convection = np.concatenate([diag[:, :1], linear], axis=1)
    slope = op.damp*x+op.modes(convection)*(op.multiplicity > 0)
    slope[:, 1:] += src
    # <Y, N(Uv,Uv)> is an exactly quadratic signed work correction.
    y = op.real(x[:, 0])
    correction = np.mean(q*y[:, None], axis=(-2, -1))
    gmax = sup(grad)
    grms = envelope(np.sqrt(np.mean(np.sum(together(grad.transpose(1, 0, 2, 3, 4))**2,
                                              axis=1), axis=(-2, -1))))
    gamma = op.transport*np.sqrt(np.min((low*grms[..., None])**2+(high*gmax[..., None])**2, axis=-1))
    mixed = op.transport*k*sup(wind)+gamma
    C = physical_norm(q)
    bound = (lam+mixed+beta*r)*r+C
    inner = (gamma*r+C)*r
    # H_d = H_paid - H_free. Isolate linear advection by X_paid, then
    # use skew symmetry for N(e_free,e_d) and N(X_paid,e_d).
    z, p, d = r.T
    term = mixed[:, 2]*z+C[:, 2]
    bound[:, 2] = np.minimum(bound[:, 0]+bound[:, 1],
                             (lam+mixed[:, 1]+beta*(p+z))*d+term)
    inner[:, 2] = ((gamma[:, 1]+beta*p)*d+term)*d
    # Work estimate per paired history. Spectral damping on retained modes.
    lap = magnitude(op, op.damp*x)
    rate = (math.sqrt(10)*M+2*lap[:, 1]+lam*(p+z))*d+2*lap[:, 2]*z
    delta, delta_linear = None, None
    if previous is not None:
        old_x, old_q, old_r, old_f, old_bound = previous
        # Operator change <= 2 beta times the change in the affine state.
        change = 2*beta*magnitude(op, x-old_x)
        cdiff = physical_norm(q-old_q)
        delta = (lam+mixed+beta*(r+old_r))*dx+change*old_r+cdiff
        z0, _, d0 = old_r.T
        delta[:, 2] = ((lam+mixed[:, 1]+beta*(p+z0))*dx[:, 2]
                       +(mixed[:, 2]+beta*d)*dx[:, 0]+beta*d0*dx[:, 1]
                       +change[:, 1]*d0+change[:, 2]*z0+cdiff[:, 2])
        delta = np.minimum(delta, bound+old_bound)
        delta[:, 2] = np.minimum(delta[:, 2], delta[:, 0]+delta[:, 1])
        delta_linear = magnitude(op, slope-old_f)
    state = x, q, r, slope, bound
    return state, inner, correction[1]-correction[0], rate, delta, delta_linear


def substep(op, src, x, r, params):
    """Advance one RK4 step plus scalar radii and quadratic energy correction."""
    h = op.h
    x1, r1 = x.copy(), r.copy()
    en, work, corr = r*r, np.zeros(len(M)), np.zeros(10)
    previous, delta = None, None
    diff, diff_linear = np.zeros_like(r), np.zeros_like(r)
    for i, w in enumerate(WEIGHTS):
        if i == 0:
            X, R, dx = x, r, None
        else:
            factor = h if i == 3 else .5*h
            X, R = x+factor*previous[3], r+factor*previous[4]
            if i == 1:
                dx = .5*h*previous[4]
            elif i == 2:
                dx = .5*h*delta
            else:
                dx = .5*h*(delta+previous[4])
        previous, inner, correction, rate, delta, ds = stage(op, src, X, R, params, previous, dx)
        x1 += h*w*previous[3]
        r1 += h*w*previous[4]
        en += 2*h*w*inner
        work += h*w*rate
        corr += h*w*correction
        if delta is not None:
            diff += delta**2
            diff_linear += ds**2
    # The RK defect on consecutive slope differences has eigenvalues
    # -1/6, 1/18, 1/12. Use the upper eigenvalue for the squared norm.
    r1 = np.minimum(r1, np.sqrt(en+(h*h/12)*diff))
    r1[:, 2] = np.minimum(r1[:, 2], r1[:, 0]+r1[:, 1])
    z, p, d = np.sqrt(diff).T
    _, lp, ld = np.sqrt(diff_linear).T
    work += (h*h/6)*(lp*d+ld*z+.5*(p+z)*d)
    mat = np.diag(corr[:4])
    mat[PAIRS] = .5*corr[4:]
    mat[(PAIRS[1], PAIRS[0])] = .5*corr[4:]
    return x1, r1, work, mat


def report(op, ref, x, r, work, corr):
    g = np.diff(op.inner(x[:, :1], x[:, 1:]), axis=0)[0]
    A = .5*np.diff(op.inner(x[:, None, 1:], x[:, 1:, None]), axis=0)[0]
    lo, hi = support(g, ref)
    z, p, d = r.T
    free, paid, diff = magnitude(op, x).T
    endpoint = np.minimum((free+.5*z)*z+(paid+.5*p)*p,
                          diff*z+(paid+.5*(z+p))*d)
    raw, corrected = M*quadradius(A, ref), M*quadradius(A+corr, ref)
    use_work = raw+2*endpoint/FLOOR > corrected+2*work/FLOOR
    quad = np.where(use_work, corrected, raw)
    rem = 2*np.where(use_work, work, endpoint)/FLOOR
    radius = quad+rem+GUARD
    lower = np.minimum(FLOOR*(lo-radius), M*(lo-radius))
    upper = np.maximum(FLOOR*(hi+radius), M*(hi+radius))
    return np.stack((lower, upper, quad, rem, endpoint, work, z, p, d,
                     np.full(2, lo), np.full(2, hi)), axis=-1)


def enclose(op, pair, initial, steps):
    """Use only pre-switch information. Results are raw energy contrasts."""
    need(pair.shape == (2, op.n, op.n//2+1) and pair.dtype == np.complex128 and
         np.isfinite(pair).all() and not np.any(pair[:, op.multiplicity == 0])
         and steps > 0, "Bad incoming fields or horizon")
    ref = directions(initial)
    src = np.stack([cpu.forcing(v, op.n) for v in np.eye(4)])
    params = constants(op)
    x = np.zeros((2, 5, *op.damp.shape), dtype=np.complex128)
    x[:, 0] = pair
    r, work, corr = np.zeros((2, 3)), np.zeros(2), np.zeros((4, 4))
    path = []
    # Preserve every prefix. An exploding scalar majorant is an abstention
    # only on the affected amplitude, independent of the observed response.
    exhausted = np.zeros(2, dtype=bool)
    for _ in range(steps):
        exhausted |= np.any(r > 4096., axis=1)
        r[exhausted] = 0.
        work[exhausted] = 0.
        x, r, increment, signed = substep(op, src, x, r, params)
        work += increment
        corr += signed
        values = report(op, ref, x, r, work, corr)
        need(np.isfinite(values).all(), "Nonfinite enclosure")
        values[exhausted, 0] = -np.inf
        values[exhausted, 1:9] = np.inf
        path.append(values)
    return np.stack(path)


def actual(op, pair, initial, post, steps):
    """Separate flux-form validation with the recorded force, never used for enclose."""
    ref = directions(initial)
    b = np.linalg.norm(post[:2])
    need(LOW <= b <= HIGH and abs(np.linalg.norm(post[2:])-b) < 1.e-12, "Amplitude mismatch")
    projection = np.sum((post/b).reshape(2, 2)*ref.reshape(2, 2), axis=1)
    need(np.all(projection <= -math.cos(BAND)), "Rotation outside declared arc")
    drive = np.stack([cpu.forcing(v, op.n) for v in (post, b*ref)])
    f = (SCALE[:, None, None, None]*drive[None]).repeat(2, axis=1).reshape(8, *op.damp.shape)
    x = np.tile(pair, (4, 1, 1))
    rates = op.inner(x, op.slopes(x, f)[0]).reshape(4, 2)
    gap = rates[:, 1]-rates[:, 0]
    path = []
    for _ in range(steps):
        x = op.step(x, f)
        e = .5*op.inner(x, x).reshape(4, 2)
        val = (e[:, 1]-e[:, 0]).reshape(2, 2)
        path.append(val[:, 0]-val[:, 1])
    return np.stack(path), e, gap


def evaluate(folder, out, index, lo, hi):
    tic = time.perf_counter()
    job = rr.ledger(folder)["jobs"][index]
    label = job["name"]
    op = rr.operator(job["spec"])
    steps = job["spec"]["substeps"]
    part = rr.part(label, lo, hi)
    inputs, source = rr.load(folder, part)
    need(source["name"] == label and source["lo"] == lo and source["hi"] == hi
         and source["spec"] == job["spec"] and source["index"] == index, "Pair record mismatch")
    need(source["input_sha256"] == rr.sha(folder/(label+"_source.npz")), "Input drift")
    bounds, actuals, errors = [], [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for pair, initial in zip(inputs["pair"], inputs["initial"], strict=True):
            bounds.append(enclose(op, pair, initial, steps))
    elapsed = time.perf_counter()-tic
    # This is the first access to post-switch information for the entire chunk.
    check, meta = rr.load(folder, label+"_outcome")
    need({k: meta[k] for k in job} == job and not np.any(check["invalid"][lo:hi]),
         "Invalid outcomes or mismatched job")
    np.testing.assert_array_equal(check["initial"][lo:hi], inputs["initial"])
    for i, pair in enumerate(inputs["pair"], start=lo):
        y, energy, rates = actual(op, pair, check["initial"][i], check["post_force"][i], steps)
        errors.append([rr.compare(energy, check["end_energy"][:, :, i], "energy"),
                       rr.compare(rates, check["rate"][:, i], "rate"),
                       rr.compare(rates[0]-rates[1], check["actual"][i], "actual")])
        actuals.append(y)
    y, b = np.stack(actuals), np.stack(bounds)
    valid = (b[..., 0] <= y) & (y <= b[..., 1])
    need(valid.all(), f"Interval miss in {part} {np.argwhere(~valid)}")
    direction = (b[..., 0] > 0).astype(int)-(b[..., 1] < 0).astype(int)
    need(np.all((direction == 0) | (direction*y > 0)), "Wrong strict sign")
    data = dict(path=b, observed=y, errors=np.array(errors), replay_errors=inputs["errors"],
                instantaneous=check["sign"][lo:hi], alarm=check["alarm"][lo:hi],
                switch=check["switch"][lo:hi])
    details = dict(job=job, index=index, lo=lo, hi=hi, source=source["sha256"], pid=os.getpid(),
                   checks=["energy", "rate", "actual"], replay_checks=source["checks"],
                   outcome=meta["sha256"], bound_sha256=rr.sha(__file__),
                   seconds=time.perf_counter()-tic, bound_seconds=elapsed)
    rr.save(out, part, data, details)
    print(part, "elapsed", details["seconds"], "counts",
          np.sum(direction[:, [0, steps//2-1, -1]] != 0, axis=0).tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", nargs=3, type=int, metavar=("JOB", "LO", "HI"), required=True)
    args = parser.parse_args()
    evaluate(args.folder, args.out, *args.part)


if __name__ == "__main__":
    main()
