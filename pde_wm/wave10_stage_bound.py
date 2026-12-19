"""Quadratic continuation after an impulse and an invariant Navier--Stokes shear example."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np


def continuation(transitions,forcing):
    """Post-step values of following zero thereafter, including the current field energy."""
    a,b = np.asarray(transitions,dtype=float),np.asarray(forcing,dtype=float)
    if a.ndim!=3 or a.shape[1]!=a.shape[2] or b.shape!=a.shape[:2] or 0 in a.shape:
        raise ValueError("Expected H square matrices and H matching offsets")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("A continuation needs finite operators")
    h,n = b.shape
    eye = np.eye(n)
    m,g = np.empty_like(a),np.zeros_like(b)
    m[-1] = eye
    for k in range(h-1,0,-1):
        m[k-1] = eye+a[k].T@m[k]@a[k]
        g[k-1] = a[k].T@(m[k]@b[k]+g[k])
    return m,g


def all_impulses(M,g,B,tol=1.e-11):
    """Diagnostics of the common scalar and affine conditions at one period."""
    M,g,B = (np.asarray(x,dtype=float) for x in (M,g,B))
    if (M.shape!=(g.size,g.size) or g.ndim!=1 or B.ndim!=2 or B.shape[0]!=g.size
        or not all(np.isfinite(x).all() for x in (M,g,B)) or tol<=0):
        raise ValueError("Invalid continuation dimensions")
    q,d,_ = np.linalg.svd(B,full_matrices=False)
    if d.size==0 or d[0]==0:
        return dict(rank=0,multiplier=1.,spread=0.,offset=0.,passes=True)
    rank = int((d>d[0]*tol).sum())
    q = q[:,:rank]
    scale = float(np.trace(q.T@M@q)/rank)
    spread = float(np.linalg.norm(M@q-scale*q,ord=2))
    offset = float(np.linalg.norm(q.T@g))
    return dict(rank=rank,multiplier=scale,spread=spread,offset=offset,
                passes=bool(spread<=tol*max(1.,abs(scale)) and offset<=tol*max(1.,np.linalg.norm(g))))


def envelope(M,g,d,fee,radius,margin=0.):
    """Maximum impulse cost excess in a ball under a prescribed local saving.

    The ball bounds the untreated successor, not the current state. This is an
    equality only when that successor is reachable. For other reachable sets
    the same formula is an upper bound. Returns a maximizing successor as well.
    """
    M,g,d = (np.asarray(x,dtype=float) for x in (M,g,d))
    if (not all(np.isfinite(x).all() for x in (M,g,d,[fee,radius,margin])) or d.ndim!=1 or
        d.size==0 or g.shape!=d.shape or M.shape!=(d.size,d.size) or min(fee,radius,margin)<0):
        raise ValueError("Nonnegative costs, margin and radius and matching finite operators required")
    if not np.allclose(M,M.T,rtol=1.e-11,atol=1.e-12) or np.linalg.eigvalsh(M).min()<1.-1.e-10:
        raise ValueError("The value matrix must include the current energy")
    size = float(np.linalg.norm(d))
    if size==0.:
        if margin or fee:
            raise ValueError("Infeasible local saving")
        return 0.,np.zeros_like(d)
    a = .5*size**2+fee+margin
    if a>size*radius:
        raise ValueError("Infeasible local saving")
    normal = d/size
    scale = float(normal@M@normal)
    orth = M@d-scale*d
    # Remove floating leakage along d before constructing the maximizing point.
    orth = orth-normal*(normal@orth)
    z = float(np.linalg.norm(orth))
    span = math.sqrt(max(0.,(radius-a/size)*(radius+a/size)))
    y = -(a/size)*normal
    if z>1.e-13*max(1.,np.linalg.norm(M@d)):
        y += span*orth/z
    return float(span*z+g@d-(scale-1.)*fee-scale*margin),y


def shear_values(n=500):
    """Exact integer-ratio costs for the two-mode pulse. E is half the squared norm."""
    if n<1:
        raise ValueError("A positive horizon is required")
    F = Fraction
    one,two = F(51,1250),F(27,625)
    # The two changes in modal energy at the first period are +0.0408 and -0.0432.
    first = one-two+F(1,62500)
    excess = one*(1-F(1,4)**n)*F(4,3)-two*(1-F(1,256)**n)*F(256,255)+F(1,62500)
    return first,excess


def simulate_shear(grid,steps):
    """Numerical check via the nonlinear Galerkin code on the full spatial grid."""
    import torch
    from pde_wm.wave10_galerkin import FourierFlow, embed, project
    kmax=min(10,grid//4)
    if kmax<2 or 2*kmax*kmax*math.log(2.)/steps>2.7:
        raise ValueError("Resolve both frequencies and satisfy the RK4 diffusion restriction")
    flow = FourierFlow(grid,kmax,1./math.log(2.),1./steps)
    y = torch.arange(grid,dtype=torch.float64)*(2*math.pi/grid)
    modes = torch.stack([math.sqrt(2.)*torch.sin(k*y) for k in (1,2)])
    shape = torch.tensor([2.,-17.6],dtype=torch.float64)
    load = torch.tensor([math.log(2.)*k*k/(1.-2.**(-k*k)) for k in (1,2)],dtype=torch.float64)
    image = lambda b: (b@modes)[:,None].expand(grid,grid)
    x = embed(project(image(shape)[None],flow.k),grid).repeat(2,1,1)
    u = torch.tensor([0.,.04],dtype=torch.float64)
    drive = embed(project(u[:,None,None]*image(load),flow.k),grid)
    history = []
    for j in range(2):
        src = drive if j==0 else torch.zeros_like(drive)
        for _ in range(steps):
            x = flow.step(x,src)
        value = flow.energy(x)[0]
        if j==0:
            value += .01*u.square()
        history.append(float(value[1]-value[0]))
    return history[0],sum(history)
