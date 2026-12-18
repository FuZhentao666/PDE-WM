"""Independent checks of the phase calculation using development inputs only."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from scripts import verify_wave10_phase_law as lag, verify_wave10_frozen_phase as frozen


def test_renewal_is_not_a_stationary_coin():
    # Enumerate the first two waiting times. A third renewal requires t>=25.
    exact = np.zeros(25)
    for first in range(7,13):
        for length in range(9,15):
            exact[first] += 1/36
            if first+length < 25:
                exact[first+length] += 1/36
    assert lag.renewals(25) == pytest.approx(exact)
    assert lag.renewals(500).sum() == pytest.approx(43.11972274754)
    with pytest.raises(ValueError):
        lag.renewals(1)
    r = frozen.correlations(25)
    for t in range(1,25):
        for i in range(7):
            for j in range(7):
                x = r[t-1,i,j]
                if max(i,j) > t:
                    assert x.isnan()
                else:
                    p = exact[t-max(i,j)+1:t-min(i,j)+1].sum()
                    assert float(x) == pytest.approx((1-p)+p*lag.GAMMA_AT_JUMP)


def test_constraints_must_be_justified():
    with pytest.raises(ValueError,match="Linear rule"):
        lag.margin(dict(native=torch.eye(2),forcing_span=torch.eye(2)))
    with pytest.raises(ValueError,match="Linear rule"):
        lag.margin(dict(native=.6*torch.eye(2),forcing_span=2.*torch.eye(2)))


def test_rule_matches_direct_integration(tmp_path):
    evidence = lag.verify(tmp_path)
    assert evidence["max_error"] < 1.e-12
    assert len(evidence["cases"]) == 20
    for r in evidence["cases"]:
        assert 2 < r["positive_root"] < 3
        assert abs(lag.saving(r,r["positive_root"])) < 1.e-15
        assert lag.saving(r,0) + lag.saving(r,8) == pytest.approx(-2*r["k"])
        assert lag.saving(r,16) == pytest.approx(lag.saving(r,0))
        if r["horizon"] == 500:
            assert 2.395 < r["positive_root"] < 2.397

@pytest.mark.parametrize("env",["jets","turb"])
def test_kernel_with_masked_startup_and_nonzero_actions(env):
    # Independently synthesize observations with arbitrary baseline, actual
    # previous actions and correlated increments from i.i.d. frame noise.
    net = frozen.load_weights(frozen.DEFAULT,env)
    rng = torch.Generator().manual_seed(19488)
    def draw(*shape):
        return torch.randn(*shape,generator=rng,dtype=torch.double)
    for l in range(1,7):
        sigma = .017
        a = draw(3,l+1,8)
        y0, signal = draw(3,1,net.sensors),draw(3,l,net.sensors)
        eps = draw(3,l+1,net.sensors)
        y = torch.cat((y0,y0+(signal+a[:,1:]@net.response).cumsum(1)),1)+sigma*eps
        mem = None
        for t in range(l+1):
            obs = y[:,t:t+1]
            _,q,mem = net(obs,None,torch.ones_like(obs),None,a[:,t:t+1],mem)
        kernel = frozen.kernel(net,l)
        target = signal.flatten(1)@kernel.flatten(0,1)+eps.flatten(1)@frozen.noise_map(kernel,sigma)
        torch.testing.assert_close(q[:,0],target,rtol=1.e-11,atol=1.e-11)


@pytest.mark.parametrize("jet",[0,4])
def test_kernel_phase_against_independent_window_enumeration(jet):
    # At t=10 only the first jump matters. Integrate phases, sign, amplitudes
    # and times directly. Integrate frame noise using a symmetric cubature.
    # The identity checks chronological order, current vs previous forcing,
    # nonzero sensor noise, H, the phase rotations and the temporal coefficients.
    env = "jets"
    ops = lag.geometry(frozen.DEFAULT,env,jet)
    model = frozen.load_weights(frozen.DEFAULT,env)
    g = jet+3
    kernel = frozen.kernel(model,6)
    z, proj, metric = ops["design"],ops["forcing_span"],ops["H"]
    signal = (z.T @ kernel).flip(0)
    std = .02
    noise = frozen.noise_map(kernel,std)
    p = frozen.harmonic_parts(signal@proj,noise@proj,frozen.correlations(11)[-1],jet,metric,ops["full"])
    prediction = -p[0]+p[1]*math.cos(3*math.pi/8)+p[2]*math.sin(3*math.pi/8)
    # A half turn plus/minus the same arccosine integrates the first moment
    # of the phase change after averaging over independent uniform phases.
    phi = torch.arange(4,dtype=torch.double)*math.pi/2
    amp = 1.05+torch.tensor([-1.,1.],dtype=torch.double)*.25/math.sqrt(3)
    step = torch.tensor([-1.,1.],dtype=torch.double)*math.acos(-math.sin(.4*math.pi)/(.4*math.pi))
    change = torch.arange(7,13,dtype=torch.double)
    y,x,a,b,i,j,t = torch.cartesian_prod(phi,phi,amp,amp,step,step,change).T
    old = lag.coefficients(torch.stack((y,x,a),1))
    new = lag.coefficients(torch.stack((y+i,x+j,b),1))
    theta = torch.where((torch.arange(4,11)>=t[:,None])[:,:,None],new[:,None],old[:,None])
    values = theta[:,:-1]@lag.ph.measured_components(g).T@z.T
    q = values.flatten(1)@kernel.flatten(0,1)@proj
    target = theta[:,-1]@ops["full"]
    stages = ((q@metric)*(2.*target-q)).sum(1)
    dim = 7*model.sensors
    cubature = std*math.sqrt(dim)*torch.eye(dim,dtype=torch.double).view(dim,7,-1)
    err = cubature.diff(dim=1).flatten(1)@kernel.flatten(0,1)@proj
    actual = stages.mean()-((err@metric)*err).sum(1).mean()
    assert float(actual) == pytest.approx(prediction,abs=2.e-13)


def test_frozen_crossings_and_exception_bound(tmp_path):
    r = frozen.verify(tmp_path)
    assert len(r["uniform_bounds"]) == 24
    assert max(row["log10_proxy"] for row in r["uniform_bounds"]) < -100
    for row in r["cases"]:
        if row["horizon"] == 500:
            assert 0 < row["noise_share"] < .01
            if row["environment"] == "jets":
                assert 2.94 < row["positive_root"] < 2.95
            else:
                assert 3.16 < row["positive_root"] < 3.17


def test_weight_identity_cannot_silently_change(tmp_path):
    with np.load(frozen.DEFAULT/"jets_frozen.npz") as f:
        state = dict(f)
    state["weight"][0,0] *= -1.
    np.savez(tmp_path/"jets_frozen.npz",**state)
    with pytest.raises(ValueError,match="predeclared ID"):
        frozen.load_weights(tmp_path,"jets")
