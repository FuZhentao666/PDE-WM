"""Conditional cost enclosures when at most one unknown switch remains.

These functions have no input for a future switch time, future angle, future
amplitude, future field, realized bill or future observation noise.
"""
from __future__ import annotations
import math
import numpy as np

if __package__:
    from . import risk_rkcert as cert
else:
    import risk_rkcert as cert

guard, cpu = cert.audit, cert.rr.cpu
need = cert.need
LOW, HIGH = guard.MIN[0], guard.MAX[0]
PAD = 2.**-20
STATUS = ("known","bounded","radius","stage","matrix","arithmetic","input")
MAX_PERIODS = 8
FEE = .01


def options(age, remaining):
    """Distinct values of the count of periods under the current forcing, including today."""
    need(isinstance(age,(int,np.integer)) and 1<=age<=14 and
         isinstance(remaining,(int,np.integer)) and 1<=remaining<=MAX_PERIODS, "clock")
    return sorted(set(min(remaining, d-age+1) for d in range(max(age,9),15)))


def direction(v):
    q = np.asarray(v,float).reshape(2,2)
    mag = np.linalg.norm(q, axis=1)
    need(np.all((mag>=LOW)&(mag<=HIGH)) and abs(mag[0]-mag[1]) < 2.e-12, "current forcing")
    return q/mag[:,None]


def extrema(c, linear, square):
    """Range of a scalar quadratic on a closed amplitude interval."""
    points = [LOW,HIGH]
    if abs(square)>1.e-18:
        mid = -.5*linear/square
        if LOW<mid<HIGH:
            points.append(mid)
    values = [c+b*(linear+b*square) for b in points]
    return min(values),max(values)


def support(matrix, drive, anchor, residual):
    """The common-amplitude trace contribution is exact. Only its remainder is bounded."""
    need(matrix.shape==(5,5) and np.abs(matrix).sum()<512 and
         abs(anchor)<1.e5 and 0<=residual<1.e5, "coefficient range")
    p = direction(drive)
    g = (matrix[0,1:]+matrix[1:,0]).reshape(2,2)
    Q = .5*(matrix[1:,1:]+matrix[1:,1:].T)
    low, high, exact = 0.,0.,0.
    for j in range(2):
        c = float(g[j] @ p[j])
        d = float(g[j,1]*p[j,0]-g[j,0]*p[j,1])
        low -= guard.dual(-c,-d)
        high += guard.dual(c,d)
        ix = slice(j*2,j*2+2)
        t = .5*np.trace(Q[ix,ix])
        Q[ix,ix] -= t*np.eye(2)
        exact += t
    remainder = HIGH**2 * min(2*np.linalg.norm(Q), np.abs(Q).sum())
    error = cert.up(remainder+residual)+PAD
    a = anchor+matrix[0,0]
    left = extrema(a, low, exact)[0]
    right = extrema(a, high, exact)[1]
    return np.array([np.nextafter(left-error,-np.inf), np.nextafter(right+error,np.inf)])


def evaluate(x, drive):
    u = np.r_[1.,drive]
    return x["anchor"] + u @ x["matrix"] @ u


def advance(op, pair, force, substeps):
    for _ in range(substeps):
        pair = op.step(pair,force)
    return pair


def constant(op, steps, field, jets, action, drive, horizon):
    """Numerical known prefix and the separate frozen-drive comparator."""
    need(1<=horizon<=8 and isinstance(steps,(int,np.integer)) and 1<=steps<=80, "budget")
    need(action.shape==(8,) and np.max(np.abs(action))<=.3000001 and
         field.shape==(op.n,op.n//2+1) and jets.shape==(8,*field.shape), "pulse")
    direction(drive)
    source = cpu.forcing(drive,op.n)
    f = np.stack([source,source+np.einsum("i,ijk->jk",action,jets)])
    pair = np.stack([field,field])
    fee = FEE*np.mean(action*action)
    states, energies = [],[]
    for i in range(horizon):
        pair = advance(op, pair, f if not i else source, steps)
        states.append(pair)
        energies.append(.5*op.inner(pair,pair))
    a = np.stack(energies)
    changes = a[:,1]-a[:,0]
    cost = np.cumsum(changes)+fee
    return dict(states=states, energies=a, cost=cost, horizon=horizon, fee=float(fee), drive=drive.copy())


def segment(params, spec, trials, r):
    """One conditional renewal date. The work increments share a single forcing vector."""
    L = trials["horizon"]
    m = L-r
    need(0<=m<=7 and r>=1, "unknown segment")
    base = float(trials["cost"][r-1])
    out = dict(r=r, status=0, substeps=0, interval=np.array([base,base]), anchor=base, canonical=0.,
               matrix=np.zeros((5,5)), residual=0., radius=np.zeros(3))
    if not m:
        return out
    def failed(status):
        return dict(out, status=status, interval=np.array([-np.inf,np.inf]), residual=np.inf)
    pair = trials["states"][r-1]
    if not np.isfinite(pair).all() or not np.isfinite(base):
        return failed(6)
    y,change = guard.canonical(pair)
    if np.any(guard.norm(y)>=64.) or y[:,~params[0]].any():
        return failed(6)
    gap = .5*np.sum(y.real**2+y.imag**2, axis=(1,2))
    anchor = base + m*(gap[1]-gap[0])
    out.update(anchor=float(anchor),canonical=float(change))
    if abs(anchor)>=1.e5:
        return failed(4)
    n,h,k = spec["grid"],spec["dt"],spec["substeps"]
    need(y.shape[-1]==n and 1<=k<=80, "incompatible grid")
    x = np.zeros((2,5,n,n),np.complex128)
    x[:,0] = y
    radius = np.zeros((2,3))
    matrix = out["matrix"]
    remainder = 0.
    # Each RK step in unknown period i contributes also to every later endpoint.
    # Row 0 is the full-amplitude envelope. Row 1 is not used for decisions.
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for j in range(m):
                weight = m-j
                for _ in range(k):
                    if np.any(radius>4096.):
                        return failed(2)
                    out["substeps"] += 1
                    x,radius,inc,error = cert.rk4(params,h,x,radius)
                    if not np.isfinite(radius).all() or not np.isfinite(inc).all():
                        return failed(5)
                    if np.abs(inc).sum()>=32.:
                        return failed(4)
                    matrix += weight*inc
                    remainder = cert.up(remainder+weight*error[0])
                    out["radius"] = radius[0].copy()
                    if not np.isfinite(remainder) or remainder>=1.e5 or np.abs(matrix).sum()>=512.:
                        return failed(4)
    except FloatingPointError:
        return failed(5)
    except ValueError as exc:
        if str(exc) in ("Outside the checked stage range","Outside checked update range"):
            return failed(3)
        raise
    bounds = support(matrix,trials["drive"],anchor,remainder)
    return dict(out, status=1, interval=bounds, residual=remainder)


def envelope(spec, trials, age):
    remaining = trials["horizon"]
    params = cert.setup(spec["grid"],spec["cutoff"],spec["reynolds"],spec["dt"])
    rows = [segment(params,spec,trials,r) for r in options(age,remaining)]
    values = np.stack([v["interval"] for v in rows])
    if not np.isfinite(values).all():
        lo,hi = -np.inf,np.inf
    else:
        lo,hi = values[:,0].min(),values[:,1].max()
    need(lo<=hi,"empty interval")
    return np.array([lo,hi]), rows
