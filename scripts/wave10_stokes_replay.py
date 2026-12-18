"""Compute a time-integrated Stokes counterfactual with the executed actions fixed.

Exact quadratic contraction in decision time, using all Fourier shells. No
rank truncation. The idealized forcing uses exact trigonometric mode shapes
and the recorded phases. All commands, including the pure-input replay, are
already constrained upstream.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from scripts.verify_wave10_stokes import control_period, shells


def forcing_shapes():
    y,x = np.meshgrid(*(2.*np.pi*np.arange(64)/64.,)*2,indexing="ij")
    return 4.*np.stack((-np.cos(4.*y),np.sin(4.*y),-.5*np.cos(4.*x),.5*np.sin(4.*x)))


def sums(a, n):
    """Stable value of (1-a^j)/(1-a^2), including the zero spatial mode."""
    if not np.all((a>0)&(a<=1)):
        raise ValueError("Only the registered positive substep dampings are supported")
    index = np.arange(n)[:,None]
    v = np.empty((n,len(a)))
    keep = a!=1.
    v[:,keep] = -np.expm1(np.log(a[keep])*index)/(1.-a[keep]**2)
    v[:,~keep] = .5*index
    return v


@dataclass
class Operator:
    energy: np.ndarray
    initial: np.ndarray
    phase: np.ndarray
    cross: np.ndarray
    basis: np.ndarray
    shell_index: np.ndarray


def operator(pde, curls, h):
    """Precompute a Gramian, two linear maps and the shell coordinates.

    All entries include the 1/h time average. The full 8h x 8h energy
    matrix includes the enstrophy factor of one half. Effort is separate.
    """
    curls = np.asarray(curls,dtype=np.float64)
    if curls.shape!=(8,64,64) or pde.kf!=4:
        raise ValueError("Expected eight actuators on the registered grid")
    k,gram = shells(curls)
    a,b = control_period(pde,k)
    # Mean (over t) of b^2 * a^|i-j| * sum_{t=max(i,j)}^{h-1} a^{2(t-max(i,j))}
    # equals b^2/h times (S[2h-i-j] - S[|i-j|]).
    s = sums(a,2*h+2)
    i = np.arange(h)
    origin = (s[2*h-i+1]-s[i+1])*b/h
    delta = np.abs(i[:,None]-i)
    lag = 2*h-i[:,None]-i
    temporal = s*(b*b/h)
    summed = (.5*temporal@gram.reshape(len(k),64)).reshape(-1,8,8)
    full = (summed[lag]-summed[delta]).transpose(0,2,1,3).reshape(8*h,8*h)
    w = temporal[:,k==16].ravel()
    phase = w[lag]-w[delta]
    cross = forcing_shapes().reshape(4,-1)@curls.reshape(8,-1).T/4096
    freq = np.fft.fftfreq(64,1./64)
    shell_index = np.searchsorted(k,(freq[None,:]**2+freq[:,None]**2).ravel())
    basis = np.fft.fft2(curls,norm="forward").reshape(8,-1)
    return Operator(full,origin,phase,cross,basis,shell_index)


def drivers(op, x, coeff):
    """Two cross-product vectors for the initial field and phase histories."""
    x = np.asarray(x,dtype=np.float64)
    n,h,_ = coeff.shape
    if x.shape!=(n,1,64,64) or h!=len(op.phase) or coeff.shape[-1]!=4:
        raise ValueError("Expected the paired inputs")
    transformed = np.fft.fft2(x[:,0],norm="forward").reshape(n,-1)
    shell = np.empty((n,8,op.initial.shape[1]))
    for a,c in enumerate(op.basis):
        for r,z in enumerate((transformed*c.conj()).real):
            shell[r,a] = np.bincount(op.shell_index,weights=z)
    initial = (shell@op.initial.T).transpose(0,2,1)
    forcing = (op.phase@coeff)@op.cross
    return initial,forcing


def parts(op, terms, u):
    """Use the negative action. Sum returned columns with signs +,+,-,-."""
    initial,forcing = terms
    n,h,m = u.shape
    if not (initial.shape==forcing.shape==u.shape and m==8):
        raise ValueError("Unpaired paths")
    u = np.ascontiguousarray(u,dtype=np.float64)
    def dot(x,y):
        return np.einsum("ijk,ijk->i",x,y)
    gram = (u.reshape(n,-1)@op.energy).reshape(u.shape)
    return np.stack((dot(u,initial),dot(u,forcing),dot(u,gram),.01*dot(u,u)/(h*m)),axis=1)
