"""Replay a fixed four-charge field controller on a finite Fourier grid."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

# Grid width, retained coordinate cutoff, RK4 steps per physical period.
GRIDS = ((64,21,40),(128,42,40),(128,42,80),(128,42,160),
         (192,63,80),(192,63,160),(256,84,80),(256,84,160))
CPU = (0,2)
SLOT = 15
DATA = {
    "drive": ((16,500,4),"<f8","a349e54ae8984391452b7a5561aa0b4a84b44133f41ff7872b72c4158bb7dbcc"),
    "initial": ((16,43,22),"<c16","c6d3cca4322cf7b168d86a82ba61fd56037b1b8eac55250959158c99c0786288"),
    "jets": ((8,43,22),"<c16","77d7233a20c95a835adda0d924092d8745ac74c3a3ce73e2c2aba1bba87dfe66"),
    "original_readout": ((4096,8),"<f4","8b68950703760468f996ae8cfba266e878e263a56fd15889cd84e3211f862c80")
}


def need(test, message):
    if not test:
        raise ValueError(message)


def digest(x):
    x = np.ascontiguousarray(x)
    h = hashlib.sha256(str((x.dtype,x.shape)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def inputs(file):
    with np.load(file, allow_pickle=False) as f:
        need(sorted(f.files)==sorted(DATA), "Unexpected field inputs")
        info = {k:f[k] for k in f.files}
    for k,(shape,fmt,signature) in DATA.items():
        x = info[k]
        need(x.shape==shape and x.dtype==np.dtype(fmt) and np.isfinite(x).all()
             and digest(x)==signature, "Different "+k)
    need(digest(info["initial"][SLOT])=="5e90a71dc85e067df02ab238f09e2e7c57afb1d51defb1b5de0ac095a778742b",
         "Different selected start")
    return info


def pad(a, n):
    need(a.shape[-2:]==(43,22) and n>=64, "Bad spectral array")
    x = np.zeros((*a.shape[:-2],n,n//2+1), np.complex128)
    x[...,:22,:22] = a[...,:22,:]
    x[...,-21:,:22] = a[...,-21:,:]
    return x


def drive(coeff):
    # In physical space -4 b cos(4y+phase_y) - 2 b cos(4x+phase_x).
    # The y mode is stored twice. Only the positive x mode is explicit.
    a,b,c,d = np.moveaxis(coeff, -1, 0)
    modes = np.zeros((*a.shape,43,22), np.complex128)
    modes[...,4,0] = -2*(a+1j*b)
    modes[...,-4,0] = -2*(a-1j*b)
    modes[...,0,4] = -(c+1j*d)
    return modes


def frequencies(n,k):
    need(n%64==0 and n>3*k>0, "The product grid must separate all retained modes")
    y = np.r_[np.arange(n//2),np.arange(-n//2,0)][:,None]
    x = np.arange(n//2+1)[None,:]
    q = x*x+y*y
    keep = (np.abs(y)<=k)&(x<=k)&(q>0)
    return 1j*x,1j*y,keep,q.astype(float)


class Gradient:
    """CPU. Compute both derivatives of vorticity in physical space."""
    def __init__(self,n,k):
        from scipy import fft
        self.fft = fft
        self.n = n
        x,y,self.keep,q = frequencies(n,k)
        self.damp = q*.001
        inverse = 1./np.maximum(1.,q)
        self.operators = np.stack(np.broadcast_arrays(y*inverse,-x*inverse,x,y))[:,None]

    def array(self,x):
        return np.asarray(x)

    def values(self,x):
        return self.fft.irfft2(x,norm="forward",workers=1)

    def energy(self,x):
        # Parseval with a single copy of x frequency zero.
        amp = x.real**2+x.imag**2
        return amp[...,1:].sum((-2,-1))+.5*amp[...,0].sum(-1)

    def slope(self,x,f):
        u,v,dx,dy = self.values(self.operators*x)
        advect = self.fft.rfft2(u*dx+v*dy,norm="forward",workers=1)
        return (f-self.damp*x-advect)*self.keep

    def host(self,x):
        return x

    def advance(self,x,f,steps):
        h = .1/steps
        for _ in range(steps):
            a = self.slope(x,f)
            b = self.slope(x+a*h*.5,f)
            c = self.slope(x+b*h*.5,f)
            d = self.slope(x+c*h,f)
            x = x + (h/6)*(a+2*b+2*c+d)
        return x


class Flux:
    """Accelerator. Differentiate the two components of vorticity flux in Fourier space."""
    def __init__(self,n,k,device="cuda"):
        import torch
        self.ops = torch
        self.device = device
        self.n = n
        x,y,keep,q = frequencies(n,k)
        self.keep = self.array(keep)
        self.visc = self.array(-q/1000)
        self.dx = self.array(x)
        self.dy = self.array(y)
        inverse = 1./np.maximum(1.,q)
        self.lift = self.array(np.stack([np.ones_like(inverse),y*inverse,-x*inverse]))[:,None]

    def array(self,x):
        return self.ops.as_tensor(x,device=self.device)

    def values(self,x):
        return self.ops.fft.irfft2(x,norm="forward")

    def energy(self,x):
        return .5*self.values(x).square().mean((-2,-1))

    def slope(self,x,f):
        physical = self.values(self.lift*x)
        product = physical[1:]*physical[:1]
        a,b = self.ops.fft.rfft2(product,norm="forward").unbind(0)
        return (self.visc*x+f-self.dx*a-self.dy*b)*self.keep

    def host(self,x):
        return x.cpu().numpy()

    def advance(self,x,f,steps):
        h = .1/steps
        for _ in range(steps):
            first = self.slope(x,f)
            mid1 = self.slope(x+(.5*h)*first,f)
            mid2 = self.slope(x+(.5*h)*mid1,f)
            last = self.slope(x+h*mid2,f)
            x = x + (first+last+2*(mid1+mid2))*(h/6)
        return x


def choose(cost, displacement, fee, valid):
    # [start, candidate, inspected time]. The terminal window can be shorter.
    need(cost.ndim==3 and cost.shape[1]==5 and 0<cost.shape[-1]<=4,"Bad trial dimensions")
    valid = valid & np.isfinite(cost).all((1,2)) & np.isfinite(displacement+fee).all(1)
    trial = np.cumsum(cost, axis=2)
    valid &= np.isfinite(trial).all((1,2))
    def savings(x):
        return x[:,:1]-x-1.e-9*np.maximum(1.,np.maximum(x,x[:,:1]))
    enough = (cost[:,:1,0]-cost[:,:,0])-(displacement+fee)
    admissible = enough > 1.e-9*np.maximum(1.,np.maximum(cost[:,:,0],cost[:,:1,0]))
    admissible &= (savings(cost[:,:,1:])>0).all(2)
    admissible &= (savings(trial[:,:,1:])>0).all(2)
    admissible[:,0] = True
    scores = np.where(admissible,trial[:,:,-1],np.inf)
    return np.where(valid,scores.argmin(1),0).astype(np.int8)


def simulate(info, backend, steps, slots, periods=500, progress=None):
    """Keep actual and zero-input histories independent. Never reuse a simulated continuation."""
    n = backend.n
    ids = np.asarray(slots,dtype=int)
    m = len(ids)
    need(0<periods<=500 and len(set(slots))==m and m>0 and ((0<=ids)&(ids<16)).all(),"Invalid cases")
    f = drive(info["drive"][ids,:periods])
    jets = info["jets"].reshape(8,-1)
    matrix = info["original_readout"].astype(np.float64)
    current = backend.array(pad(info["initial"][ids],n))
    idle = current
    output = dict(initial=backend.host(backend.energy(current)), zero=np.zeros((m,periods)),
                  field=np.zeros((m,periods,5,4)), distance=np.zeros((m,periods,5)),
                  readout=np.zeros((m,periods,8)), choice=np.zeros((m,periods),np.int8),
                  action=np.zeros((m,periods,8)))
    scales = np.arange(5,dtype=float)/4.
    indices = backend.array(np.arange(m))
    cache = {}
    t0 = time.monotonic()
    for t in range(periods):
        w = min(4,periods-t)
        for j in range(t,t+w):
            if j not in cache:
                cache[j] = backend.array(pad(f[:,j],n))
        lattice = backend.host(backend.values(current)[:,::n//64,::n//64])
        q = lattice.reshape(m,4096)@matrix
        output["readout"][:,t] = q
        valid = np.isfinite(q).all(1)
        proposal = -.25*np.where(valid[:,None],np.clip(q,-1.2,1.2),0.)
        commands = proposal[:,None,:]*scales[None,:,None]
        fee = .01*(commands**2).mean(-1)
        inputs_t = (commands.reshape(m*5,8)@jets).reshape(m,5,43,22)
        load = backend.array(pad(inputs_t+f[:,t,None],n))
        idle = backend.advance(idle,cache.pop(t),steps)
        output["zero"][:,t] = backend.host(backend.energy(idle))
        # Separate the candidate axis during setup, then batch all independent integrations.
        if isinstance(backend,Flux):
            entering = current[:,None].expand(-1,5,-1,-1)
        else:
            entering = np.broadcast_to(current[:,None],load.shape)
        first = backend.advance(entering.reshape(m*5,n,-1),load.reshape(m*5,n,-1),steps).reshape(m,5,n,-1)
        delay = backend.host(backend.energy(first-first[:,:1]))
        output["distance"][:,t] = delay
        branch = first
        for j in range(w):
            if j:
                future = cache[t+j]
                # Broadcast the exogenous input across all candidate states.
                if isinstance(backend,Flux):
                    future = future[:,None].expand(-1,5,-1,-1)
                else:
                    future = np.broadcast_to(future[:,None],load.shape)
                branch = backend.advance(branch.reshape(m*5,n,-1),future.reshape(m*5,n,-1),steps).reshape(m,5,n,-1)
            output["field"][:,t,:,j] = backend.host(backend.energy(branch))
        charges = output["field"][:,t,:,:w].copy()
        charges[:,:,0] += fee
        pick = choose(charges,delay,fee,valid)
        current = first[indices,backend.array(pick.astype(np.int64))]
        output["choice"][:,t] = pick
        output["action"][:,t] = commands[np.arange(m),pick]
        if progress is not None and ((t+1)%10==0 or t+1==periods):
            progress(t+1,time.monotonic()-t0)
    return output


def announce(t,seconds):
    print("Decisions",t,"seconds",round(seconds,2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid",type=int,choices=range(len(GRIDS)),default=0)
    p.add_argument("--all-starts",action="store_true")
    p.add_argument("--cuda",action="store_true")
    p.add_argument("--periods",type=int,default=500,help="Short runs shrink the last window at this horizon")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    g,k,s = GRIDS[args.grid]
    data = inputs(Path(__file__).with_name("fields.npz"))
    backend = Flux(g,k) if args.cuda else Gradient(g,k)
    result = simulate(data,backend,s,range(16) if args.all_starts else [SLOT],args.periods,announce)
    with args.out.open("xb") as out:
        np.savez_compressed(out,**result)
