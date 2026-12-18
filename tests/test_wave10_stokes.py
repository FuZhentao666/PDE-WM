"""Independent checks of finite-time control costs after removing advection."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from scripts import verify_wave10_stokes as stokes


def test_multiple_renewals_by_enumerating_all_waiting_times():
    h = 42
    # At most four renewals (fifth earliest at 7+4*9=43).
    count = []
    for seq in itertools.product(range(7,13),*(range(9,15),)*3):
        boundaries = np.cumsum(seq)
        count.append(np.searchsorted(boundaries,np.arange(h),side="right"))
    count = np.asarray(count)
    truth = np.zeros((h,h))
    for i in range(h):
        n = abs(count[:,i,None]-count)
        val = np.where(n==0,1.,(1.05**2/stokes.ph.AMP_SECOND)*(-np.sinc(.4))**n)
        truth[i] = val.mean(0)
    np.testing.assert_allclose(stokes.all_correlations(h),truth,atol=3.e-13,rtol=0.)


def test_accumulate_preserves_ordered_cross_moments():
    rng = np.random.default_rng(718)
    n = 20
    a,b = np.array([1.,.7,.01,-.55]),np.array([.1,.8,1.,.3])
    cross = rng.standard_normal((n,n,2,2))
    actual = stokes.accumulate(cross,a,b)
    for i in range(len(a)):
        for t in range(n):
            impulse = b[i]*a[i]**np.arange(t,-1,-1)
            want = np.einsum("i,j,ijxy->xy",impulse,impulse,cross[:t+1,:t+1])
            np.testing.assert_allclose(actual[i,t],want,atol=1.e-12)


def test_sensor_covariance_is_consistent_with_explicit_impulses():
    h = 13
    # A fixed nonsymmetric two-lag response, using fewer taps at startup.
    rng = np.random.default_rng(223)
    kernel = {m:(rng.normal(size=(m,2,2)),rng.normal(size=(m+1,3,2))) for m in (1,2)}
    noise_n = 3*h
    y_n = 2*h
    eye = np.eye(noise_n+y_n)
    y = math.sqrt(stokes.ph.VAR)*eye[:,:y_n].reshape(-1,h,2)
    v = eye[:,y_n:].reshape(-1,h,3)
    out = np.zeros_like(y)
    for t in range(1,h):
        m = min(t,2)
        w,n = kernel[m]
        out[:,t] = (np.einsum("ntd,tda->na",y[:,t-m:t],w)
                    +np.einsum("ntd,tda->na",v[:,t-m:t+1],n))
    yq,qq = stokes.covariances(np.eye(h),kernel)
    np.testing.assert_allclose(yq,np.einsum("nia,njb->ijab",y,out),atol=1.e-12)
    np.testing.assert_allclose(qq,np.einsum("nia,njb->ijab",out,out),atol=1.e-12)


@pytest.mark.parametrize("env",["jets","turb"])
def test_forced_stokes_formula_against_direct_spectral_steps(env):
    # A deterministic history is a rank-one second moment. Compare with the
    # substep recursion over the entire grid, including initial-zero startup.
    rng = np.random.default_rng(49)
    n = 19
    pde = stokes.environment(stokes.ph.metadata(env),2)
    basis = .05*rng.normal(size=(2,8))
    q = rng.normal(size=(n,2))
    q[0] = 0.
    y = rng.normal(size=(n,2))
    u = q@basis
    k = np.fft.fftfreq(64,d=1./64)
    decay = (k[:,None]**2+k[None,:]**2)/pde.reynolds
    a = 1.-pde.dt*decay/2.
    b = 1.+pde.dt*decay/2.
    for j in (0,4):
        curls,f = stokes.geometry(stokes.lag.DEFAULT,env,j)
        values = stokes.components(np.einsum("ia,jb->ijab",y,q),np.einsum("ia,jb->ijab",q,q),
                                   basis,j,curls,f,pde,True)
        for d in (0,3):
            angle = d*math.pi/8
            estimate = values@np.array([-1.,-1.,math.cos(angle),math.sin(angle)])
            force = y@stokes.ph.measured_components(j+d).numpy()@f.reshape(4,-1)
            ctrl = u@curls.reshape(8,-1)
            inputs = np.fft.fft2(np.stack((force,force-ctrl),1).reshape(n,2,64,64))
            state = np.zeros(inputs.shape[1:],complex)
            expected = []
            for t in range(n):
                for _ in range(pde.substeps):
                    state = (a*state+pde.dt*inputs[t])/b
                cost = .5*(np.fft.ifft2(state).real**2).mean((1,2))
                expected.append(cost[0]-cost[1]-.01*(u[t]**2).mean())
            np.testing.assert_allclose(estimate,expected,atol=2.e-12,rtol=1.e-11)

@pytest.mark.parametrize("env",["jets","turb"])
def test_observed_replay_against_direct_nonzero_initial_field(env):
    from scripts import wave10_stokes_replay as replay
    c = np.random.default_rng(664)
    n,h = 3,11
    pde = stokes.environment(stokes.ph.metadata(env),2)
    curls,f = stokes.geometry(stokes.lag.DEFAULT,env,4)
    op = replay.operator(pde,curls,h)
    x0 = c.normal(size=(n,1,64,64))
    theta = c.normal(size=(n,h,4))
    u = .1*c.normal(size=(n,h,8))
    value = replay.parts(op,replay.drivers(op,x0,theta),u)
    expected = value @ np.array([1.,1.,-1.,-1.])
    ff = np.fft.fftfreq(64,1./64.)
    k = ff[:,None]**2+ff[None,:]**2
    half = .5*pde.dt*k/pde.reynolds
    cost = np.zeros((n,2))
    state = np.fft.fft2(x0)
    for t in range(h):
        force = theta[:,t]@f.reshape(4,-1)
        ctrl = u[:,t]@curls.reshape(8,-1)
        source = np.fft.fft2(np.stack((force,force-ctrl),1).reshape(n,2,64,64))
        for _ in range(pde.substeps):
            state = ((1.-half)*state+pde.dt*source)/(1.+half)
        cost += .5*(np.fft.ifft2(state).real**2).mean((-2,-1))
        cost[:,1] += .01*(u[:,t]**2).mean(1)
    np.testing.assert_allclose(expected,(cost[:,0]-cost[:,1])/h,atol=1.e-12,rtol=3.e-11)
    assert np.all(value[:,2:]>=0)


def test_zero_mode_temporal_sum_and_psd():
    from scripts import wave10_stokes_replay as replay
    a = np.array([1.,.9,.6])
    y = replay.sums(a,30)
    np.testing.assert_allclose(y[::2],np.array([sum((a**(2*j) for j in range(i)),start=np.zeros(3))
                                                for i in range(15)]))
    assert np.linalg.eigvalsh(stokes.all_correlations(500)).min()>-1.e-11
