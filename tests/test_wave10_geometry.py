"""Independent controls for the rank, observability and pulse constructions."""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.wave10 import geometry_check as g
from pde_wm.wave10.forcing import coefficients, feedback, geometry
from pde_wm.wave10.physical import maps


@pytest.fixture(params=("ns2d_jets_switch","ns2d_turb_switch"))
def task(request):
    p = build_env(request.param)
    return p,(36 if request.param=="ns2d_jets_switch" else 16)


def test_certified_overlap_signs_and_ratio():
    bounds = {k:tuple(map(Fraction,v)) for k,v in g.certified_overlaps().items()}
    assert 0 < bounds["transverse"][0] < bounds["transverse"][1] < bounds["axial"][0]
    assert all(0 < hi-lo <= Fraction(2,10**10) for lo,hi in bounds.values())
    _,_,raw = g.ideal_arrays()
    y,x = g.grid()
    ratio = float((raw*(4*x).cos()).mean()/(raw*(4*y).cos()).mean())
    assert float(bounds["ratio"][0]) < ratio < float(bounds["ratio"][1])


def test_coupling_from_fourier_signs_and_null_directions(task):
    p,_ = task
    d = g.arrays(p)
    # An independent quadrature construction from the physical phase convention.
    fp = torch.tensor([[.93,2.01,.98],[5.34,-.45,1.17]],dtype=g.F64)
    theta = coefficients(fp)
    y,x = g.grid()
    analytic = -4*fp[:,2,None,None]*(
        (4*y+fp[:,0,None,None]).cos()+.5*(4*x+fp[:,1,None,None]).cos())
    torch.testing.assert_close(theta @ d["f"].T,analytic.flatten(1),atol=1.e-12,rtol=0)
    b = float(d["transverse"]/d["axial"])
    kernel = torch.tensor([[0,0,0,1],[b/2,-.5/b,1,0]],dtype=g.F64)
    torch.testing.assert_close(kernel @ d["m"],torch.zeros((2,8),dtype=g.F64),atol=1.e-12,rtol=0)
    assert int(torch.linalg.matrix_rank(d["m"],rtol=1.e-10))==2
    report = g.verify_geometry(p)
    assert report["physical_jet_rank"]==8
    assert report["parity_distance"]<1.e-5
    assert report["production_relative"][2]<1.e-5<report["production_relative"][1]
    assert .92<report["field_principal_cosines"][0]<.94


def test_group_average_and_metric_are_the_same_only_with_symmetry(task):
    p,_ = task
    d = g.arrays(p)
    frame = g.parity_basis()
    avg = frame @ frame.T
    torch.testing.assert_close(g.metric_projector(frame,d["h"]),avg,atol=1.e-12,rtol=0)
    # A metric that weights a single jet differently breaks the equality.
    broken = d["h"].clone()
    broken[0,0] += broken[0,0]
    assert g.spectral_norm(g.metric_projector(frame,broken)-avg)>.1
    data = torch.randn((7,64,64),dtype=g.F64,generator=torch.Generator().manual_seed(752))
    a = data.flatten(1) @ d["q"]
    b = g.field_average(data).flatten(1) @ d["q"]
    torch.testing.assert_close(a @ avg,b,atol=1.e-12,rtol=0)
    z = 4*torch.tensor([[1.,-.4,.4,-.9,-.4,-.4,.9,.9]])
    op,_ = geometry(p,"cpu")
    actual = feedback(z,"forcing_span",op)
    ideal = z.clamp(-1.2,1.2).reshape(4,2).mean(0).repeat(4)
    torch.testing.assert_close(actual[0],ideal,atol=1.e-5,rtol=0)
    assert not torch.allclose(actual[0],(z[0] @ avg.float()).clamp(-1.2,1.2))


def test_projection_proxy_and_mismatch(task):
    p,_ = task
    d = g.arrays(p)
    # Explicit field-space losses, independent of the proxy expansion.
    gen = torch.Generator().manual_seed(712)
    w = torch.randn(9,4096,dtype=g.F64,generator=gen)
    c = torch.randn(9,8,dtype=g.F64,generator=gen).clamp(-1.2,1.2)
    s = .25
    e = g.parity_basis()
    part = c @ e @ e.T
    other = c-part
    def cost(u):
        return .5*(w-s*u @ d["u"]).square().mean(-1) + .01*(s*u).square().mean(-1)
    p0 = w @ d["q"]
    expected = ((other @ d["h"])*(s*s*other-2*s*p0)).sum(-1)
    torch.testing.assert_close(cost(c)-cost(part),expected,atol=1.e-13,rtol=0)


def test_nonclosure_of_field_average(task):
    p,_ = task
    item = g.advection_witness(p)
    assert item["initial_average_max"]<1.e-12
    assert abs(item["axial_amplitude"]-.8)<1.e-5
    assert item["projected_next_state_rms"]>.03


def test_registered_layout_rank_and_visibility(task):
    p,m = task
    d = g.arrays(p)
    loc = g.sensors(m)
    reports = {key:g.visibility(d,val) for key,val in loc.items()}
    assert reports["default"]["rank"]==4
    assert reports["shifted"]["rank"]==(1 if m==16 else 4)
    assert reports["cosine_grid"]["rank"]==reports["sine_grid"]["rank"]==2
    assert reports["sufficient_grid"]["rank"]==3
    assert reports["sufficient_grid"]["unidentified_load_rank"]==0
    assert reports["sine_grid"]["unidentified_load_rank"]==2
    assert reports["cosine_grid"]["unidentified_load_rank"]==1
    assert .99984 < reports["cosine_grid"]["explained"] < .99985
    assert abs(reports["cosine_grid"]["explained"]+reports["sine_grid"]["explained"]-1)<1.e-13
    for key in ("cosine_grid","sine_grid","sufficient_grid"):
        coords = loc[key]
        assert len(torch.unique(coords,dim=0))==m
        shifted = (coords+torch.tensor([16,-16]))%64
        assert set(map(tuple,coords.tolist()))==set(map(tuple,shifted.tolist()))
    # Recover the load for arbitrary coefficients, including ones off the phase manifold.
    f = g.sample(d["f"],loc["sufficient_grid"])
    decoder = torch.linalg.pinv(f,rtol=1.e-10).T @ d["m"]
    torch.testing.assert_close(f.T @ decoder,d["m"],atol=1.e-12,rtol=0)


def test_passive_sampling_with_known_drift_and_fixed_phases():
    p = build_env("ns2d_turb_switch")
    loc = g.sensors(16)["shifted"]
    cond = []
    for v in (.5,1.,1.5,2.):
        op = g.history_map(p,loc,v,4)
        assert g.projections(op)[0]==4
        cond.append(float(torch.linalg.cond(op)))
        assert g.projections(op[:3*16])[0]==3
    assert all(a>b for a,b in zip(cond,cond[1:]))
    assert g.projections(g.history_map(p,loc,0.,8))[0]==1
    # Check transition indexing and the signed x drift at a nontrivial speed.
    fp = g.phase_pair()
    theta = g.phase_coefficients(fp)
    rate = torch.tensor([.25,-.2,0.],dtype=g.F64)
    torch.testing.assert_close(g.phase_coefficients(fp+rate),theta @ g.drift_matrix(1.).T)
    test = g.blind_history(p,16,.03,speed=1.,horizon=2)
    assert max(x["max_solver_error"] for x in test["sensors"].values())<1.e-4
    blind = g.blind_history(p,16,.03,horizon=2)
    assert blind["sensors"]["shifted"]["ideal_l2"]<1.e-12
    assert blind["sensors"]["shifted"]["bayes_sign_error"]>.49
    assert blind["sensors"]["shifted"]["readout_risk_lower"]>.015
    assert blind["sensors"]["default"]["observed_l2"]>1.


def test_pulse_same_input_opposite_order(task):
    p,m = task
    fields,obs,_ = g.witness_fields(p,m)
    assert torch.equal(obs[0],obs[1])
    assert torch.equal(torch.roll(fields[0],(16,-16),(-2,-1)),fields[1])
    a,t = g.first_actions(p,fields,.25)
    assert torch.equal(t[0],(fields.flatten(1) @ maps(p)[0])[0])
    assert float((a[2].norm()-a[3].norm()).abs())<1.e-6
    out = g.pulse_experiment(p,m,horizon=1)
    assert out["scenarios"]["constant_plus"]["full_minus_projected"][0]<0
    assert out["scenarios"]["constant_minus"]["full_minus_projected"][0]>0


def test_coupled_low_mode_sharp_bound_from_fft(task):
    p,_ = task
    report = g.leakage(p)
    low,high = report["ideal_extreme_ratios"]
    assert .00467 < low < .00468
    assert .11484 < high < .11486
    rnd = torch.randn(24,8,dtype=g.F64,generator=torch.Generator().manual_seed(1060))
    avg = g.parity_basis() @ g.parity_basis().T
    # Last two rows have almost no group-constant component. No relative bound
    # in floating point is claimed when the ideal denominator vanishes.
    controls = torch.cat((rnd,rnd[:2] @ (torch.eye(8,dtype=g.F64)-avg)))
    ideal = g.arrays(p)["jets"]
    for jets in (ideal,p.ctrl_curls.double().flatten(1)):
        curl = (controls @ jets).view(-1,64,64)
        coeff = torch.fft.fft2(curl,norm="forward")
        slow = (2*coeff[:,1,1].abs().square()).sqrt()
        fast = (2*(coeff[:,4,0].abs().square()+coeff[:,0,4].abs().square())).sqrt()
        if jets is ideal:
            assert bool((slow[:24].square()/fast[:24].square()>=low).all())
            assert bool((slow[:24].square()/fast[:24].square()<=high).all())
        else:
            dev = report["error_rms_operator"]*controls.norm(dim=1)
            assert bool((slow>=low**.5*fast-(1+low**.5)*dev).all())
            assert bool((slow<=high**.5*fast+(1+high**.5)*dev).all())
    assert max(report["low_dropped_relative"],report["high_dropped_relative"])<1.e-5


def test_sufficient_only_on_pure_forcing(task):
    p,m = task
    result = g.mixed_aliases(p,m)
    assert result["max_noninvariant"]<1.e-12
    assert result["max_point_error"]<1.e-12
    assert result["production_singular"][1]>1.
    # Averaging an orbit of noisy, mixed measurements recovers exactly the
    # samples of the invariant component in the noiseless case.
    x = torch.randn(64,64,dtype=g.F64,generator=torch.Generator().manual_seed(135))
    for name in ("sufficient_grid","sine_grid","cosine_grid"):
        sites = g.sensors(m)[name]
        y = g.sample(x.reshape(-1,1),sites).reshape(-1,4)
        expected = g.sample(g.field_average(x).reshape(-1,1),sites[::4])[:,0]
        torch.testing.assert_close(y.mean(1),expected)
