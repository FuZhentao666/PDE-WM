"""Checks independent of archived controller outcomes and GPU arithmetic."""
import math
import pytest
import torch

from pde_wm.wave10_galerkin import (FourierFlow, embed, forcing_basis, linear_combination,
                                      project, selectors, spatial_map)


def periodic(n):
    t=torch.arange(n,dtype=torch.double)*2*math.pi/n
    return t[:,None],t[None,:]


def test_constant_coefficients_and_shear_solution():
    y,x=periodic(64)
    base=torch.cos(4*y+.2).expand(64,64)[None]
    w=embed(project(base),128)
    analytic=torch.cos(4*periodic(128)[0]+.2).expand(128,128)[None]
    pde=FourierFlow(128,42,100.,.01)
    torch.testing.assert_close(pde.physical(w),analytic,atol=3.e-14,rtol=0.)
    torch.testing.assert_close(pde.nonlinear(w),torch.zeros_like(w),atol=1.e-14,rtol=0.)
    initial=w.clone()
    for _ in range(8):
        w=pde.step(w,2*initial)
    exact=math.exp(-.16*.08)+2/.16*(1-math.exp(-.16*.08))
    torch.testing.assert_close(w,exact*initial,atol=2.e-14,rtol=1.e-13)
    torch.testing.assert_close(pde.energy(w)[0],torch.tensor([.25*exact**2],dtype=torch.double),
                               atol=2.e-14,rtol=1.e-13)


def test_projected_channels_and_analytic_phase_drive():
    torch.manual_seed(70717)
    fp=torch.randn(3,3,dtype=torch.double)
    act=torch.randn(3,8,dtype=torch.double)
    y,x=periodic(64)
    shapes=torch.stack([torch.sin((i+1)*x+2*y) for i in range(8)])
    box=torch.cat([project(shapes),forcing_basis()])
    coeff=torch.cat([act,selectors(fp)],1)
    for n,k in ((64,21),(128,42)):
        f=FourierFlow(n,k,1000.,.0025)
        w=linear_combination(coeff,spatial_map(box,n,"cpu"),n)
        y,x=periodic(n)
        for j,(py,px,amp) in enumerate(fp):
            expected=-amp*4*(torch.cos(4*y+py)+.5*torch.cos(4*x+px))
            expected+=sum(act[j,i]*torch.sin((i+1)*x+2*y) for i in range(8))
            torch.testing.assert_close(f.physical(w[j]),expected,atol=6.e-14,rtol=1.e-13)
        assert not w[...,~f.keep].count_nonzero()
    with pytest.raises(ValueError):
        FourierFlow(96,32,100.,.01)
    with pytest.raises(ValueError):
        embed(project(shapes),63)


def test_against_direct_full_complex_convolution_and_enstrophy_balance():
    torch.manual_seed(90231)
    k,n=5,16
    f=FourierFlow(n,k,100.,.01)
    initial=torch.randn(3,n,n,dtype=torch.double)
    z=embed(project(initial,k),n)
    w=torch.fft.fft2(initial,norm="forward")
    adv=f.nonlinear(z)
    direct=torch.zeros_like(adv)
    modes=[(y,x) for y in range(-k,k+1) for x in range(-k,k+1) if x or y]
    for y,x in modes:
        for a,b in modes:
            m,r=y+a,x+b
            if abs(m)<=k and 0<=r<=k and (m or r):
                direct[:,m,r]+=((y*b-x*a)/(x*x+y*y))*w[:,y,x]*w[:,a,b]
    torch.testing.assert_close(adv,direct,atol=2.e-15,rtol=1.e-12)
    field=f.physical(z)
    assert (field*f.physical(adv)).mean((-1,-2)).abs().max()<1.e-14
    torch.testing.assert_close(f.energy(z)[0],.5*field.square().mean((-1,-2)))
    assert not f.energy(z)[1].count_nonzero()
    assert z[...,~f.keep].count_nonzero()==0


def test_fourth_order_on_interacting_modes_and_high_frequency_accounting():
    n=32
    y,x=periodic(n)
    z=embed(project((2*torch.sin(x+2*y)+torch.cos(3*x))[None],10),n)
    def terminal(r):
        f=FourierFlow(n,10,100.,.08/r)
        q=z
        for _ in range(r):
            q=f.step(q,torch.zeros_like(q))
        return q
    a,b,c=(terminal(i) for i in (2,4,8))
    ratio=torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b-c)
    assert 14.<ratio<18.
    y,x=periodic(128)
    w=embed(project((torch.cos(x)+torch.cos(24*y))[None],42),128)
    e,tail=FourierFlow(128,42,1000.,.00125).energy(w)
    assert abs(e.item()-.5)<1.e-14 and abs(tail.item()-.25)<1.e-14
