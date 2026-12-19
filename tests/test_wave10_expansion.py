"""Fourier algebra, phase shifts, residual cancellation and the numerical plant."""
import pytest
import numpy as np
from fractions import Fraction as F
from copy import deepcopy
import torch

from paper.wave10.review import expansion as proof
from scripts import check_wave10_expansion as check
from pde_wm import wave10_galerkin as spectral


def test_exact():
    x=proof.check()
    assert [v["slope"] for v in x]==["13/40","3/10"]
    assert all(float(F(v["projection_tail"]))<.011 for v in x)
    assert proof.translate(proof.LOAD)==proof.LOAD
    assert proof.translate(proof.GAP)==proof.total((-1,proof.GAP))
    assert proof.dot(proof.GAP,proof.advect(proof.GAP,proof.GAP))==0
    assert proof.dot(proof.BACK,proof.advect(proof.GAP,proof.GAP))==F(-3,8)


def test_substitution_rejects_perturbation():
    p,_,_=proof.coefficients()
    p=deepcopy(p)
    p[2,0,0][1,0]=p[2,0,0].get((1,0),0)+F(1,1000000000)
    with pytest.raises(ValueError):
        proof.residual(p)


@pytest.mark.parametrize("env,grid,sample",[(0,0,1),(0,1,3),(1,0,2),(1,2,0)])
def test_same_charge_across_forms(env,grid,sample):
    name,nu,t,count=check.RATES[env]
    scheme,n,k,m=check.GRIDS[grid]
    amp,px,py=check.EXAMPLES[sample]
    f,base=check.example(n,amp,px,py)
    r=check.exercise(name,nu,t,count,scheme,n,k,m,[(amp,px,py)])[0]
    size=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        op=spectral.FourierFlow(n,k,1/nu,t/(count*m))
        state=torch.fft.rfft2(torch.tensor(f),norm="forward")*op.keep
        force=spectral.linear_combination(spectral.selectors(torch.tensor([[py,px,amp]],dtype=torch.float64)),
                                          spectral.spatial_map(spectral.forcing_basis(),n,"cpu"),n)
        np.testing.assert_allclose(op.physical(force)[0],base,atol=3e-13)
        for i in range(count*m):
            state=op.step(state,force)
        d=float((2*op.energy(state[0]-state[1])[0]).sqrt())
        assert abs(d-r["distance"])<1.e-13 and d>r["lower"]>1
        assert abs(float(op.energy(state[0])[0])-r["state_energy"])<1.e-13
    finally:
        torch.set_num_threads(size)
