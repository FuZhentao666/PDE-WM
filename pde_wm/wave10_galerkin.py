"""Independent dealiased Fourier-Galerkin vorticity dynamics on the 2-pi torus.

Evolve Fourier coefficients, retaining exactly the nonzero box |kx|,|ky| <= K.
The convolution grid has more than 3K sites per axis. No call into the
benchmark integrator, nonlinear term, spectral mask or time stepping code.
"""
from __future__ import annotations

import torch

BASE_K = 21


def require(ok,why):
    if not ok:
        raise ValueError(why)


def project(field,k=BASE_K):
    """Normalized Fourier series. Return rows 0,...,k,-k,...,-1. Drop the mean."""
    n=field.shape[-1]
    require(field.shape[-2]==n and 2*k<n and field.dtype==torch.float64,"Invalid source grid")
    f=torch.fft.rfft2(field.contiguous(),norm="forward")
    out=torch.cat((f[...,:k+1,:k+1],f[...,-k:,:k+1]),dim=-2).clone()
    out[...,0,0]=0.
    return out.contiguous()


def embed(box,n):
    """Exact zero-padding of compact normalized coefficients."""
    k=box.shape[-1]-1
    require(k>0 and box.shape[-2]==2*k+1 and 3*k<n and box.is_complex(),"Aliasing or invalid box")
    out=box.new_zeros((*box.shape[:-2],n,n//2+1))
    out[...,:k+1,:k+1]=box[...,:k+1,:]
    out[...,-k:,:k+1]=box[...,k+1:,:]
    return out


def forcing_basis(k=BASE_K,freq=4):
    """Coefficients multiply amplitude times (cos y, sin y, cos x, sin x) of the phases."""
    require(0<freq<=k,"Drive outside the retained band")
    out=torch.zeros(4,2*k+1,k+1,dtype=torch.complex128)
    out[0,freq,0]=out[0,-freq,0]=-freq/2
    out[1,freq,0]=-1j*freq/2
    out[1,-freq,0]=1j*freq/2
    out[2,0,freq]=-freq/4
    out[3,0,freq]=-1j*freq/4
    return out


def selectors(fp):
    y,x,b=fp.double().unbind(-1)
    return b[...,None]*torch.stack((y.cos(),y.sin(),x.cos(),x.sin()),dim=-1)


class FourierFlow:
    """Classical RK4 for the Galerkin ODE, including viscosity in each stage."""
    def __init__(self,n,k,re,dt,device="cpu",dtype=torch.float64):
        require(0<3*k<n and n%2==0 and re>0 and dt>0 and dtype in (torch.float32,torch.float64),
                "Require 3K < grid size, positive Re and time step")
        self.n,self.k,self.dt=n,k,dt
        y=torch.fft.fftfreq(n,d=1./n,dtype=dtype)[:,None]
        x=torch.fft.rfftfreq(n,d=1./n,dtype=dtype)[None,:]
        r=x.square()+y.square()
        for a in (x,y):
            require((a-a.round()).abs().max()<1.e-6,"Noninteger wavenumber")
        keep=(x<=k)&(y.abs()<=k)&(r>0)
        inv=1./r.clamp_min(1.)
        self.keep=keep.to(device)
        self.ops=(1j*torch.stack((y*inv,-x*inv,x.expand_as(r),y.expand_as(r)))*keep).to(device)
        self.visc=(-r/float(re)).to(device)
        # The conjugate x<0 half is implicit. Neither Nyquist line is active.
        self.weight=(torch.where(x==0,.5,1.).to(dtype)*keep).to(device)
        self.high=(self.weight*((x>BASE_K)|(y.abs()>BASE_K)).to(device))

    def physical(self,w):
        return torch.fft.irfft2(w,s=(self.n,self.n),norm="forward")

    def nonlinear(self,w):
        u,v,dx,dy=self.physical(self.ops[:,None]*w[None]).unbind(0)
        return torch.fft.rfft2(-(u*dx+v*dy),norm="forward")*self.keep

    def rhs(self,w,f):
        return self.nonlinear(w)+w*self.visc+f

    def step(self,w,f):
        h=self.dt
        a=self.rhs(w,f)
        b=self.rhs(w+(h/2)*a,f)
        c=self.rhs(w+(h/2)*b,f)
        d=self.rhs(w+h*c,f)
        return w+(h/6)*(a+d+2*(b+c))

    def energy(self,w):
        z=w.real.square()+w.imag.square()
        return (z*self.weight).sum((-2,-1),dtype=torch.float64), (z*self.high).sum((-2,-1),dtype=torch.float64)


def spatial_map(box,n,device):
    # A real GEMM synthesizes a complex series from real command coefficients.
    return torch.view_as_real(embed(box,n)).flatten(1).to(device)


def linear_combination(coefficients,mapping,n):
    return torch.view_as_complex((coefficients@mapping).reshape(-1,n,n//2+1,2))
