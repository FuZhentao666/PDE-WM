"""Bounds from evaluating a fixed command sequence, its negative and zero.

All percentages use the matched zero vector. We always put the start index
last. Accumulation intervals concern summing stored nonnegative stage costs,
not solver truncation, precision of the fields, or the continuum PDE.
"""
from __future__ import annotations

import numpy as np


def summation_radius(value, horizon, precision=24):
    """Upper bound on |observed - exact| in observed units, with two spare operations."""
    if not (0 <= horizon <= 500 and precision in (24, 53)):
        raise ValueError("Unsupported accumulator")
    q = (horizon + 2) * 2.**(-precision)
    # If |s'-s| <= gamma_n s, gamma_n=q/(1-q), then
    # |s'-s| <= gamma_n/(1-gamma_n) s' = q/(1-2q) s'.
    return np.asarray(value, dtype=np.float64) * q / (1. - 2.*q)


def window(end, stop, start=None, first=0, precision=24):
    """Use both endpoints when enclosing a sum obtained by differencing two prefixes."""
    if (first == 0) != (start is None) or not 0 <= first < stop:
        raise ValueError("Inconsistent interval")
    end = np.asarray(end, dtype=np.float64)
    start = np.zeros_like(end) if start is None else np.asarray(start, dtype=np.float64)
    if end.ndim != 2 or end.shape[0] != 3 or end.shape != start.shape or end.shape[1] == 0:
        raise ValueError("Expected zero, plus and minus at each start")
    if not np.isfinite([start, end]).all() or (start < 0).any() or (end < 0).any():
        raise ValueError("An incomplete cost triple cannot certify this panel")
    radius = summation_radius(end, stop, precision) + summation_radius(start, first, precision)
    v = end - start
    if (v + radius < 0.).any():
        raise ValueError("Impossible decrease of a cumulative cost")
    return v, np.maximum(0., v - radius), v + radius


def radii(field):
    """Conservative distance of the untreated norm to the feasible midpoint interval."""
    _, lo, hi = field
    z, p, m = np.sqrt(lo)
    Z, P, M = np.sqrt(hi)
    if (z <= 0).any():
        raise ValueError("Missing untreated field norm")
    return np.maximum.reduce([z - .5*(P+M), .5*(p-M)-Z, .5*(m-P)-Z,
                              np.zeros_like(Z)]) / Z


def contrasts(raw, field):
    """Assess convexity, orientation, the two-menu diagnostic and affine compatibility."""
    if raw[0].shape != field[0].shape:
        raise ValueError("Different sample counts")
    z, p, m = raw[0]
    zlo, plo, mlo = raw[1]
    zhi, phi, mhi = raw[2]
    if (zlo <= 0).any():
        raise ValueError("Missing untreated cost")
    plus = 100.*(z-p)/z
    minus = 100.*(z-m)/z
    even = .5*(plus+minus)
    common = np.minimum(plus, minus)
    common_lo = 100.*(1.-np.maximum(phi, mhi)/zlo)
    distance = 100.*radii(field)
    robust_even = 100.*(1.-.5*(phi+mhi)/zlo)
    return dict(
        plus=plus, minus=minus, orientation=.5*(plus-minus), symmetric=even,
        nonconvex=even > 0., nonconvex_margin=robust_even > 0.,
        nonconvex_one=robust_even > 1.,
        two_wins=common > 0., two_losses=np.maximum(plus,minus) < 0.,
        two_wins_margin=common_lo > 0., two_wins_one=common_lo > 1.,
        regret=.5*np.maximum(common,0.), regret_margin=.5*np.maximum(common_lo,0.),
        regret_raw=.5*np.maximum(zlo-np.maximum(phi,mhi), 0.),
        uniform_error=.5*np.maximum(robust_even,0.),
        affine_incompatible=distance > 0., midpoint_one=distance > 1., midpoint=distance,
        rank_mixed=(np.maximum(plus,minus) > 0.) & (common <= 0.),
        ties=(p==z)|(m==z),
    )
