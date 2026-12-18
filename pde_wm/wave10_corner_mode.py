"""An explicit scalar stability calculation for the masked Fourier corner.

This is a frozen-velocity diagnostic. It never overrides the numerical or
physical event labels of the nonlinear driven PDE.
"""
from __future__ import annotations

import numpy as np


def update(d,b):
    """Predictor and corrector for w' = (-2*d+i*b)*w/dt."""
    prediction = (1.-d+1j*b)/(1.+d)
    return (1.-d+.5j*b*(1.+prediction))/(1.+d)


def excess(d,b):
    """Squared magnitude minus one in real arithmetic."""
    return (-4*d*(1.+d)**2+d*d*b*b+.25*b**4)/(1.+d)**4


def threshold(d):
    if not d>0.:
        raise ValueError("A positive modal diffusion factor is required")
    return np.sqrt(2.*(np.sqrt(d**4+4*d*(1+d)**2)-d*d))


def corner(pde, courant, factor=1):
    """Worst across the four corners and grid sites from the saved velocity maximum."""
    if factor<=0:
        raise ValueError("Nonpositive integration refinement")
    n = pde.resolution
    cut = int((n//2)*2/3)
    if not pde.dealias[cut,cut] or pde.dealias[cut,cut+1]:
        raise ValueError("Unexpected product mask")
    d = pde.dt*(2*cut**2)/(2*pde.reynolds*factor)
    scale = 2*np.pi*cut/(n*factor)
    b = scale*np.asarray(courant,dtype=float)
    critical = threshold(d)
    with np.errstate(over="ignore",invalid="ignore"):
        ratio = b/critical
        log_amp = .5*pde.substeps*factor*np.log1p(excess(d,b))
    return dict(ratio=ratio,period_log_gain=log_amp,d=d,courant_limit=float(critical/scale))
