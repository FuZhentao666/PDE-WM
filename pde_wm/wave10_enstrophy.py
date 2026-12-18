"""Energy-consistency audit for the two periodic vorticity solvers.

No assumption about a learned controller, viscosity magnitude or stationary
equilibrium is needed for the one-period upper bound. The comparison system
must have nonpositive unforced enstrophy production in the grid RMS norm.
"""
from __future__ import annotations

from itertools import product

import numpy as np

# All eight actions inside the stepper lie in [-1.5,1.5]. Drift is among
# the schedules audited here, so allow the full 1.3*1.15 amplitude.
MAX_ACTION = 1.5
MAX_LOAD = 1.5
BUFFER = .01


def bound(pde):
    jets = pde.ctrl_curls.detach().cpu().double().numpy()
    if jets.shape!=(8,64,64) or float(pde.kf)!=4.:
        raise ValueError("Expected the switched 8-jet benchmark")
    U = jets.reshape(8,-1)
    vertices = np.array(list(product((-MAX_ACTION,MAX_ACTION),repeat=8)))
    gram = (U @ U.T)/U.shape[1]
    norm = np.sqrt(((vertices@gram)*vertices).sum(1))
    # Componentwise envelope for both cosines. Valid also when their
    # discrete spatial inner product is not exactly zero.
    forcing = float(pde.kf)*MAX_LOAD*1.5
    period = float(pde.dt*pde.substeps)
    cap = (float(norm.max())+forcing)*period
    return dict(action=float(norm.max()),forcing=forcing,period=period,step=cap,buffer=BUFFER,
                gram=gram.tolist(),control_vertices=len(vertices))


def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,-1)


def check(field,initial_energy,cap,stop=None):
    """Check all adjacent finite values up to the assigned exposure, including alarms.

    Nonfinite costs, the initial condition of each interval and the following
    energy have distinct meanings. A nonfinite endpoint cannot serve as a
    finite lower bound. The caller separately reports nonfinite events.
    """
    x = np.asarray(field,dtype=np.float64)
    y = np.asarray(initial_energy,dtype=np.float64)
    if x.ndim!=2 or y.shape!=(len(x),) or not np.isfinite(y).all() or (y<0).any():
        raise ValueError("Invalid initial vorticity energy or dimensions")
    if (x<0).any() or not np.isfinite(cap) or cap<=0:
        raise ValueError("Invalid enstrophy observation or input bound")
    length = np.full(len(y),x.shape[1],dtype=int) if stop is None else np.asarray(stop)
    if length.shape!=y.shape or length.dtype.kind not in "iu" or (length<0).any() or (length>x.shape[1]).any():
        raise ValueError("Invalid exposure")
    rms = np.sqrt(2*np.column_stack((y,x)))
    with np.errstate(invalid="ignore"):
        growth = np.diff(rms,axis=1)
    assigned = np.arange(x.shape[1])<length[:,None]
    ok = np.isfinite(growth)&assigned
    strict = growth > cap*(1.+BUFFER)
    mark = first(ok&strict)
    j = (np.where(ok,growth,-np.inf)).argmax(1)
    idx = np.arange(len(y))
    valid = ok.any(1)
    out = dict(exposed=length,checked=ok.sum(1),first=mark,count=(ok&strict).sum(1),
               step=np.where(valid,j+1,-1),peak=np.where(valid,growth[idx,j],np.nan),
               before=np.where(valid,rms[idx,j],np.nan),after=np.where(valid,rms[idx,j+1],np.nan))
    if not np.array_equal(out["first"]>0,out["peak"]>cap*(1.+BUFFER)):
        raise ValueError("Inconsistent maximal witness")
    return out
