"""Checks against independent delay-line, PDE and frequency-domain calculations."""
import numpy as np
import pytest
import torch

from pde_wm import wave10_loop_theory as theory
from pde_wm import wave10_poles as study
from scripts import run_wave10_poles as runner


@pytest.mark.parametrize("lags",[1,3,6])
@pytest.mark.parametrize("dim",[(2,3,1),(7,4,3),(3,2,2)])
def test_delay_line_characteristic(dim,lags):
    n,m,u = dim
    rng = np.random.default_rng(8*lags+n)
    A,B,C,R,W = [rng.standard_normal(shape)*.3 for shape in ((n,n),(n,u),(m,n),(u,m),(lags*m,u))]
    q = np.linalg.qr(rng.standard_normal((u,u)))[0][:,:2]
    P = q @ q.T
    J = theory.augmented(A,B,C,R,W,P)
    M = study.lag_matrices(R,W,P)
    direct = np.linalg.det(np.eye(len(J))-J)
    assert direct == pytest.approx(np.linalg.det(np.eye(n)-A)*np.linalg.det(np.eye(u)-M.sum(0)),abs=1.e-10)
    for z in (1.,1.1+.13j,-1.,-.3+.8j):
        assert np.linalg.det(z*np.eye(len(J))-J)==pytest.approx(theory.characteristic(z,A,B,C,R,W,P),abs=1.e-9)
    # Holding sensor history fixed must agree with a column-vector companion.
    a = rng.standard_normal((lags,u))
    rows = np.stack([R @ W.reshape(m,lags,u)[:,j] @ P for j in range(lags)])
    expected = sum(v@L for v,L in zip(a,rows))
    np.testing.assert_allclose((study.companion(M)@a[::-1].ravel())[:u],expected,atol=1.e-10)


def test_unit_eigenvalue_is_one_sided_and_rate_depends_on_plant():
    a = lambda x: np.array([[float(x)]])
    A,B,C,R,W,P = map(a,(.9,.2,1.,1.,1.,1.))
    def jac(g):
        return theory.augmented(A,B,C,R,g*W,P)
    assert abs(np.linalg.det(np.eye(3)-jac(1.)))<1.e-12
    assert np.linalg.eigvals(jac(1.01)).real.max()>1.
    derivative = theory.derivative(a(2),R,W,P,1.)
    assert derivative == pytest.approx(1./3.)
    numeric = (np.linalg.eigvals(jac(1.+1.e-6)).real.max()-1)/1.e-6
    assert numeric==pytest.approx(derivative,rel=1.e-5)
    # Return factor strictly positive, small recurrence radius, unstable negative root.
    A,B,C,R,W = map(a,(0.,3.,1.,0.,1.))
    assert abs(study.companion(study.lag_matrices(R,W,P))).max()==0.
    assert np.linalg.eigvals(jac(1.)).real.min() < -1.


def test_dominant_and_sham_interventions():
    D = torch.diag(torch.tensor([.8,.4,0.,0.]))
    # Nonnormal left and right eigenvectors differ.
    D[1,0] = .3
    P = torch.diag(torch.tensor([1.,1.,0.,0.]))
    w = torch.zeros(4,6,4)
    w[:,-1] = D
    cases,facts = study.design(torch.eye(4),w.flatten(0,1),P)
    f = facts["cases"]
    assert len(cases)==len(f)==22
    assert facts["threshold"]==pytest.approx(1.25)
    for k,v in (("lead",.8),("perp",1.2),("low_out_high_return",1.2),("high_out_low_return",.8)):
        assert f[k]["rho"]==pytest.approx(v)
    assert f["lead"]["response_change"]==pytest.approx(f["perp"]["response_change"])
    assert f["lead"]["weight"]==f["perp"]["weight"]==f["g120"]["weight"]
    assert f["lead"]["determinant"]>0>f["perp"]["determinant"]
    for scale in (0.,.1,.2):
        a = scale*np.asarray(facts["leading"])
        r,W = cases["g100"]
        np.testing.assert_allclose(theory.command_map(a,r.numpy(),W.numpy(),P.numpy()),a,atol=1.e-7)
    with pytest.raises(ValueError):
        study.first_mode(np.array([np.eye(2)]),np.eye(2))


@pytest.mark.parametrize("t",[1,2,4,9,150])
def test_deployed_policy_and_balance_with_clipping(t):
    g = torch.Generator().manual_seed(6)
    n, m = 4,3
    y = torch.randn(t,2,n,m,generator=g,dtype=torch.double)
    r = torch.randn(2,8,m,generator=g,dtype=torch.double)
    W = torch.randn(2,m*6,8,generator=g,dtype=torch.double)*2
    q = torch.linalg.qr(torch.randn(8,2,generator=g,dtype=torch.double))[0]
    P = q @ q.T
    memory = None
    actions = []
    prev = torch.zeros(2,n,8,dtype=torch.double)
    for i in range(t):
        prev,raw,memory = study.control_step(i,y[i],prev,memory,r,W,P)
        assert prev.abs().max()<=1.2+1.e-10
        actions.append(prev.clone())
    actions = torch.stack(actions)
    for j in range(2):
        for k in range(n):
            x,a = y[:,j,k].numpy(),actions[:,j,k].numpy()
            l,b,d = theory.balances(x,a,r[j].numpy(),W[j].numpy(),P.numpy())
            np.testing.assert_allclose(l,b+d.sum(0),atol=1.e-9)
            # Check the order of clipping and projection separately.
            for i in range(1,t):
                hist = np.zeros((m,6))
                for lag in range(min(i,6)):
                    hist[:,-1-lag] = x[i-lag]-x[i-lag-1]-a[i-lag-1]@r[j].numpy()
                v = -np.clip(hist.ravel()@W[j].numpy(),-1.2,1.2)@P.numpy()
                np.testing.assert_allclose(a[i],v/max(1.,max(abs(v))/1.2),atol=1.e-12)


@pytest.mark.parametrize("env",["jets","turb"])
def test_physical_frequency_response_at_rest(env):
    pde,ops,_ = study.phase.operators(env,0,2)
    pde = pde.double()
    pts = ops["arrays"][0]["coords"]
    system = theory.ViscousResponse(pde,pts)
    a = torch.linspace(-.5,.5,8,dtype=torch.double)
    z = 1.03
    V = np.fft.ifft2(system.B/(z-system.A)).real
    v = torch.tensor(a.numpy()@V.reshape(8,-1)).reshape(1,1,64,64)
    # Project out the neutral mean as in the analytic comparison.
    def act(sign):
        x = pde.step(sign*v,sign*a[None,:])
        return x-x.mean()
    def difference(h):
        return (act(h)-act(-h))/(2*h)
    coarse = (difference(1.e-4)-z*v).norm()
    medium = (difference(1.e-5)-z*v).norm()
    assert coarse > 70*medium
    approx = difference(1.e-7)
    torch.testing.assert_close(approx,z*v,rtol=2.e-9,atol=2.e-10)
    np.testing.assert_allclose(a.numpy()@system.transfer(z),v[0,0,pts[:,0],pts[:,1]].numpy(),atol=2.e-10)


def test_restricted_development_registry():
    tasks = list(runner.recipe())
    assert len({x["experiment_id"] for x in tasks})==len(tasks)==16
    assert {x["ds"] for x in tasks}=={42,202709}
    assert all(x["horizon"]==500 and x["n"]==64 and x["device"]=="cuda" for x in tasks)
