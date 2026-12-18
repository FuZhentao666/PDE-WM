"""Linear and finite-path identities for differenced sensors and action subtraction.

Plant matrices act on columns. Sensors and commands in the filter are rows.
The full characteristic polynomial is checked on small systems, including
complex frequencies. The PDE calculation only evaluates tiny return matrices.
"""
from __future__ import annotations

import numpy as np


def newest(W, m):
    """Return a sequence of matrices with the most recent tap first."""
    a = np.asarray(W, dtype=float)
    if a.ndim!=2 or len(a)%m:
        raise ValueError("Expected sensor-major chronological taps")
    return a.reshape(m,-1,a.shape[1]).transpose(1,0,2)[::-1].copy()


def augmented(A, B, C, R, W, P):
    """Direct action on basis vectors with state [x, last y, last a, previous innovations]."""
    n,m,u = len(A),len(C),len(R)
    taps = newest(W,m)
    size = n+len(taps)*m+u
    if A.shape!=(n,n) or B.shape!=(n,u) or C.shape!=(m,n) or R.shape!=(u,m) or P.shape!=(u,u):
        raise ValueError("Inconsistent plant and filter")
    rows = np.eye(size)
    x, y0, a0, history = np.split(rows,[n,n+m,n+m+u],axis=1)
    y = x @ C.T
    d = y-y0-a0@R
    window = np.concatenate((d,history),axis=1)
    a = -window @ taps.reshape(-1,u) @ P
    plus = x@A.T+a@B.T
    return np.concatenate((plus,y,a,window[:,:-m]),axis=1).T


def return_matrix(z, H, R, taps, P):
    """H is the transpose of C(zI-A)^(-1)B. The gain is already in taps."""
    if z==0:
        raise ValueError("Evaluate away from zero and the poles of the plant")
    G = sum(block*z**(-j) for j,block in enumerate(taps))
    return np.eye(len(R)) + (((z-1)*H-R)/z) @ G @ P


def characteristic(z, A, B, C, R, W, P):
    taps = newest(W,len(C))
    L = z*np.eye(len(A))-A
    H = (C @ np.linalg.solve(L,B)).T
    return z**(len(W)+len(R))*np.linalg.det(L)*np.linalg.det(return_matrix(z,H,R,taps,P))


def derivative(H1, R, W, P, critical):
    """Local slope dz/d eta at z=1 with gain eta times the critical gain."""
    taps = newest(W, R.shape[1])*critical
    total = taps.sum(0)
    M = R @ total @ P
    D = np.eye(len(R))-M
    left, values, right = np.linalg.svd(D)
    if values[-1]>1.e-7 or (len(values)>1 and values[-2]<1.e-6):
        raise ValueError("Expected a simple zero singular value")
    u, v = left[:,-1],right[-1]
    partial = ((H1+R) @ total + R @ sum(j*b for j,b in enumerate(taps))) @ P
    divisor = u @ partial @ v
    if abs(divisor)<1.e-10:
        raise ValueError("The characteristic zero is not simple")
    return float((u @ M @ v)/divisor)


class ViscousResponse:
    """At zero forcing and zero field the Jacobian has no advective term.

    The spatial mean mode is explicitly removed. Fields use a periodic
    square of side 2*pi. B includes all Crank-Nicolson substeps.
    """
    def __init__(self, pde, coords):
        self.points = np.asarray(coords, dtype=int)
        n = pde.resolution
        k = np.fft.fftfreq(n, 1./n)
        squared = k[:,None]**2 + k[None,:]**2
        rate = squared / pde.reynolds
        half = pde.dt*rate/2
        self.A = ((1-half)/(1+half))**pde.substeps
        self.A[0,0] = 0.
        gain = np.divide(1-self.A,rate,out=np.zeros_like(rate),where=rate!=0.)
        self.B = np.fft.fft2(pde.ctrl_curls.detach().cpu().double().numpy()) * gain
        self.n = n

    def transfer(self, z):
        """Response from command to sensors with a full-period diffusion resolvent."""
        X = np.fft.ifft2(self.B/(z-self.A))
        if np.isrealobj(z):
            X = X.real
        return X[:, self.points[:,0], self.points[:,1]]


def positive_root(response, R, W, P):
    """Numerically bracket one root above one when the determinant is negative at one.

    This is not a count or a claim to find the dominant pole of the plant.
    """
    taps = newest(W, R.shape[1])

    def value(z):
        return np.linalg.det(return_matrix(z,response.transfer(z),R,taps,P))

    lo,hi = 1.,2.
    if value(lo)>=-1.e-8:
        return None
    while value(hi)<=0.:
        hi *= 2.
        if hi>256.:
            raise ValueError("Unable to bracket positive root")
    for _ in range(52):
        mid = (lo+hi)*.5
        if value(mid)<=0.:
            lo = mid
        else:
            hi = mid
    z = (lo+hi)*.5
    return dict(root=float(z),error=abs(float(value(z))),factor500=float(z**500))


def command_map(a, R, W, P):
    """One constant-observation steady command update, both output constraints included."""
    raw = a @ R @ newest(W,R.shape[1]).sum(0)
    clipped = np.clip(raw,-1.2,1.2) @ P
    return clipped/np.maximum(1.,np.max(abs(clipped),axis=-1,keepdims=True)/1.2)


def balances(y, a, R, W, P):
    """Check aggregate command identity on a finite prefix, including clipping.

    Time 0 has zero action. Earlier innovations have zero padding. Windows are
    allowed to end before the first full six-innovation history. For every lag
    ell the observation difference telescopes to y[T-1-ell] minus y[0].
    """
    m = R.shape[1]
    taps = newest(W,m)
    if a.ndim!=2 or y.shape!=(len(a),m) or len(a)<1 or not np.all(a[0]==0):
        raise ValueError("Expected one aligned zero-initialized prefix")
    increments = np.diff(y,axis=0)-a[:-1]@R
    output = np.zeros_like(a,dtype=float)
    boundary = np.zeros(len(R))
    for j,B in enumerate(taps):
        end = max(0,len(a)-1-j)
        if end:
            output[j+1:] -= increments[:end] @ B @ P
        boundary -= (y[end]-y[0]+a[end:].sum(0)@R) @ B @ P
    defect = a-output
    M = R @ taps.sum(0) @ P
    lhs = a.sum(0) @ (np.eye(len(R))-M)
    return lhs, boundary, defect
