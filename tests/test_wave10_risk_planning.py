"""Independent checks on affine values, constrained plans and differentiable branches."""
from itertools import product
import json
import math

import numpy as np
import pytest
import torch

from pde_wm.wave10_risk_planning import LQPlan, optimize_true


def affine(timing="post", limit=5., fixed=False):
    A = np.array([[.8, .31], [-.1, .63]])
    B = np.array([[.7], [.2]])
    f = np.array([[.4, -.05], [.3, .1], [.15, .2], [-.7, .1]])
    return LQPlan(A, B, f[0] if fixed else f, horizon=4, timing=timing,
                  action_weight=.12, state_weight=.5, limit=limit)


def reference(plan, x, h, pulse=False, bounded=False):
    """Build a least-squares problem from actual impulse responses.

    When bounded, enumerate every box face and solve only in free coordinates.
    This check uses neither Riccati recursion nor the planner's condensation.
    """
    a = plan.adim
    d = a if pulse else a*h

    def residual(variables):
        u = np.zeros(h*a)
        u[:d] = variables
        state, terms = np.array(x, dtype=float), []
        for j, act in enumerate(u.reshape(h,a)):
            bias = plan.f[-h+j] if plan.scheduled else plan.f
            nxt = plan.A.numpy() @ state + plan.B.numpy() @ act + bias.numpy()
            terms.extend((math.sqrt(plan.state_weight)*(nxt if plan.timing=="post" else state),
                          math.sqrt(plan.action_weight/a)*act))
            state = nxt
        return np.concatenate(terms)

    offset = residual(np.zeros(d))
    mat = np.column_stack([residual(e)-offset for e in np.eye(d)])
    faces = product((-1,0,1),repeat=d) if bounded else [(0,)*d]
    best, val = None, math.inf
    for face in faces:
        u = np.asarray(face, dtype=float)*plan.limit
        free = u == 0
        u[free] = np.linalg.lstsq(mat[:, free],-offset-mat @ u,rcond=None)[0]
        if bounded and abs(u).max()>plan.limit+1.e-12:
            continue
        cost = np.linalg.norm(residual(u))**2
        if cost < val:
            best, val = u, cost
    return best, val


@pytest.mark.parametrize("timing",["post","pre"])
@pytest.mark.parametrize("fixed",[True,False])
def test_riccati_matches_explicit_least_squares_with_bias(timing,fixed):
    p = affine(timing, fixed=fixed)
    x = torch.tensor([[-.3,.51],[.22,.72],[0.,0.]],dtype=torch.float64)
    assert (p.value(x,0)==0).all()
    for h in range(1,5):
        best = [reference(p,z.numpy(),h) for z in x]
        actions = np.stack([b[0] for b in best])
        costs = np.array([b[1] for b in best])
        np.testing.assert_allclose(p.value(x,h),costs,atol=1.e-12)
        np.testing.assert_allclose(p.action(x,h),actions[:,:1],atol=1.e-12)
        for length in (1,2,10):
            r = p.joint(x,h,window=length,terminal="riccati",steps=0)
            np.testing.assert_allclose(r.cost,costs,atol=1.e-12)
            np.testing.assert_allclose(r.actions[...,0],actions[:,:length],atol=1.e-12)
            assert r.valid.all() and (r.first_bad==-1).all() and (r.gap<1.e-10).all()
        assert torch.allclose(p.score(x,p.action(x,h)[:,None],h)[:,0],p.value(x,h),atol=1.e-12)
    # A drift has a value even at zero state, and a term linear in state.
    assert p.value(x[-1],4)>0 and not torch.allclose(p.value(x,4),p.value(-x,4))
    if timing=="pre":
        assert (p.action(x,1)==0).all()


@pytest.mark.parametrize("timing",["post","pre"])
@pytest.mark.parametrize("pulse",[False,True])
def test_joint_and_pulse_match_independent_box_enumeration(timing,pulse):
    p = affine(timing,limit=.24)
    x = torch.tensor([[[.3,.45],[-.3,.7]],[[.1,.12],[-.7,.1]]],dtype=torch.float64)
    opt = [reference(p,z.numpy(),4,pulse,True) for z in x.flatten(0,1)]
    costs = np.array([v for _,v in opt]).reshape(2,2)
    u = np.stack([u for u,_ in opt]).reshape(2,2,-1)
    for steps in (0,1,32):
        r = p.joint(x,4,window=4,pulse=pulse,steps=steps)
        error = r.cost.numpy()-costs
        assert (error>=-1.e-12).all() and (error<=r.gap.numpy()+1.e-12).all()
        assert (r.initial>=r.cost).all() and (r.actions.abs()<=p.limit).all()
        assert r.valid.all() and r.steps==steps
    np.testing.assert_allclose(r.cost,costs,atol=1.e-10)
    np.testing.assert_allclose(r.actions[...,:u.shape[-1],0],u,atol=3.e-6)
    if pulse:
        assert (r.actions[...,1:,:]==0).all()
        scores = p.score(x,r.actions[...,:1,:],4,window=4,terminal="zero")
        torch.testing.assert_close(scores[...,0],r.cost)


def test_timing_and_truncated_terminal_are_charged_once():
    p = affine()
    x = torch.tensor([[.3,-.4]],dtype=torch.float64)
    menu = torch.tensor([[[.0],[.24],[-.1]]],dtype=torch.float64)
    y = x @ p.A.T + p.f[1] + menu[0] @ p.B.T
    z = y @ p.A.T + p.f[2]
    two = p.state_weight*(y.square()+z.square()).sum(-1)+p.r*menu[0,:,0].square()
    assert torch.allclose(p.score(x,menu,3,2,"zero"),two[None])
    assert torch.allclose(p.score(x,menu,3,2),two[None]+p.value(z,1)[None])

    def learned(state,h):
        assert h==1
        return state.square().sum(-1)+5.

    assert torch.allclose(p.score(x,menu,3,2,learned),two[None]+learned(z,1)[None])
    assert torch.equal(p.score(x,menu,2,16,learned),p.score(x,menu,2,2,"zero"))
    assert p.joint(x,2,16).actions.shape==(1,2,1)
    with pytest.raises(ValueError,match="remaining"):
        p.joint(x,0)
    with pytest.raises(ValueError,match="outside"):
        p.action(x,5)


def test_anchor_coordinates_physical_caps_and_native_price():
    from pde_wm.wave10.observer import Causal, Observer
    D = torch.tensor([[1.,1.],[1.,-1.],[1.,-1.],[1.,1.]])
    anchor = dict(a_lin=torch.eye(2),b_lin=torch.eye(2),f_lin=torch.zeros(2),pod_basis=D)
    p = LQPlan.from_anchor(dict(anchor=anchor),env="turb",horizon=2)
    with torch.random.fork_rng(devices=[]):
        model = Observer(2,2,2,8)
    with torch.no_grad():
        model.direction.copy_(torch.eye(2))
        model.head.weight.zero_()
        model.head.bias.fill_(3.)
        model.skip.weight.zero_()
    reader = Causal(model)
    y = torch.zeros(2,2)
    state,work = reader.update(0,y,torch.ones_like(y),y)
    memory = reader.memory.clone()
    z,menu = p.menu(state,work)
    assert torch.equal(memory,reader.memory) and menu.shape==(2,5,2)
    assert torch.all(menu[:,-1]==float(np.float32(-.3)))
    c = p.score(z,menu,1)
    fields = (z[:,None]+menu) @ D.double().T
    torch.testing.assert_close(c,.5*fields.square().mean(-1)+.01*menu.square().mean(-1))
    with pytest.raises(ValueError,match="direct"):
        p.menu(state,work,source="direct")
    external = LQPlan.from_anchor(anchor,"cg_ks",horizon=2,native=True)
    assert external.limit==.6
    actual = external.score(z,menu,1)
    torch.testing.assert_close(actual,(z @ D.double().T).square().sum(-1,keepdim=True)+menu.square().sum(-1))
    assert (external.action(z,1)==0).all()
    with pytest.raises(ValueError,match="native"):
        LQPlan.from_anchor(anchor,"cg_ks")
    with pytest.raises(ValueError,match="POD"):
        LQPlan.from_anchor({**anchor,"pod_basis":D/2},"turb")


def test_rank_and_stability_are_distinct():
    p = LQPlan([[1.1]],[[0.,0.]],[.01],horizon=6)
    assert p.diagnostics["feedback_radius_max"]>1.
    json.dumps(p.diagnostics,allow_nan=False)
    assert p.value(torch.ones(1),6)>0.
    assert (p.action(torch.ones(1),6)==0).all()
    with pytest.raises(ValueError,match="positive"):
        LQPlan([[1.]],[[0.]],[0.],action_weight=0)
    with pytest.raises(ValueError,match="Nonfinite"):
        LQPlan([[float("nan")]],[[0.]],[0.])
    with pytest.raises(FloatingPointError,match="ill-conditioned"):
        LQPlan([[1.]],[[1.,0.]],[0.],action_weight=1.e-16)
    with pytest.raises(FloatingPointError):
        LQPlan([[1.e50]],[[0.]],[0.],horizon=8)


def test_invalid_rows_are_flagged_not_optimized_away():
    p = affine(limit=.3)
    z = torch.ones(3,2)
    u = torch.zeros(3,5,1)
    u[0,2] = torch.nan
    u[1,3] = .301
    scores = p.score(z,u,2)
    assert scores[:2].isnan().all() and scores[2].isfinite().all()
    z[0,0] = torch.inf
    r = p.joint(z,2,steps=1)
    assert r.valid.tolist()==[False,True,True]
    assert r.first_bad.tolist()==[0,-1,-1]
    assert r.cost[0].isnan() and not r.actions[0].any()
    assert p.action(z,2)[0].isnan().all()


@pytest.mark.parametrize("pulse",[True,False])
def test_true_planning_records_budget_and_feasible_incumbent(pulse):
    calls=[]
    initial = torch.zeros(2,4,2)
    target = torch.ones_like(initial)
    target[1] *= -1

    def objective(actions):
        calls.append(actions.detach().clone())
        return (actions-target).square().sum((-1,-2))

    with torch.no_grad():
        r = optimize_true(objective,initial,.25,steps=5,lr=.1,pulse=pulse)
    assert len(calls)==6 and r.gap is None and r.valid.all()
    assert (r.actions.abs()<=.25).all() and (r.residual==0).all()
    assert torch.equal(r.cost,objective(r.actions)) and (r.cost<r.initial).all()
    if pulse:
        assert all(not u[:,1:].any() for u in calls)
    else:
        assert (r.actions.abs()==.25).all()


def test_true_gradient_and_objective_failures_keep_their_indices():
    x = torch.zeros(3,2,1)
    x[1,0] = torch.nan

    def objective(u):
        v = u.flatten(1).sum(-1)
        return torch.stack((v[0].sqrt(),v[1],v[2]-1))

    r = optimize_true(objective,x,.2,steps=2)
    assert r.first_bad.tolist()==[0,0,-1]
    assert r.valid.tolist()==[False,False,True]
    assert (r.cost[:2].isnan()).all() and r.initial[0]==0.
    with pytest.raises(ValueError,match="one cost"):
        optimize_true(lambda u:u.sum(),x,.2)


def test_exact_viscous_shear_and_true_solver_gradient():
    """Exact single-mode solution vs the independently stepped full field."""
    from pde_wm.wave10_galerkin import FourierFlow
    # sqrt(2) cos(y) has unit mean square. Parallel fields have zero advection.
    mode = torch.zeros((8,5),dtype=torch.complex128)
    mode[1,0]=mode[-1,0]=1/math.sqrt(2.)
    op = FourierFlow(8,1,re=5.,dt=.125)
    decay = math.exp(-.5/5)
    b = 5.*(1-decay)
    forcing = [.2,-.1,.05]
    x = torch.tensor([[.12],[-.3]],dtype=torch.float64)
    p = LQPlan([[decay]],[[b]],np.array(forcing)[:,None]*b,horizon=3,limit=.3)
    u = torch.tensor([[[.1],[-.03],[.05]], [[-.07],[.12],[.09]]],
                     dtype=torch.float64,requires_grad=True)

    def numerical(actions):
        w = x[:,:,None]*mode
        cost = 0.
        for j, a in enumerate(actions.unbind(1)):
            for _ in range(4):
                w = op.step(w,(forcing[j]+a[:,:,None])*mode)
            cost = cost+op.energy(w)[0]+.01*a.square().mean(-1)
        return cost

    t = x
    exact = 0.
    for j, a in enumerate(u.unbind(1)):
        t = decay*t + b*(forcing[j]+a)
        exact = exact+.5*t.square().sum(-1)+.01*a.square().mean(-1)
    scores = numerical(u)
    torch.testing.assert_close(scores,exact,atol=1.e-9,rtol=1.e-8)
    g = torch.autograd.grad(scores.sum(),u)[0]
    expected = torch.autograd.grad(exact.sum(),u)[0]
    torch.testing.assert_close(g,expected,atol=2.e-9,rtol=1.e-8)
    ref = p.joint(x,3,window=3,steps=64)
    torch.testing.assert_close(numerical(ref.actions),ref.cost,atol=1.e-9,rtol=1.e-8)
    true = optimize_true(numerical,torch.zeros_like(u),.3,steps=2)
    assert true.valid.all() and (true.cost<true.initial).all()
    assert (true.cost>=ref.cost-2.e-9).all()


def test_shear_reference_matches_exact_active_face_enumeration():
    from pde_wm.wave10_forced import LOAD, BOX, R, Q, run
    from pde_wm.wave10_risk_planning import shear_check
    study = shear_check(4, windows=(1,2,4), steps=80, reference_steps=128)
    p = LQPlan([[float(Q)]], [[1.]], np.resize(np.array(LOAD,float),4)[:,None],
               horizon=4, limit=float(BOX), action_weight=float(R))
    _, optimum = reference(p,np.zeros(1),4,bounded=True)
    assert optimum <= study["reference_cost"]+1.e-12
    assert optimum >= study["reference_cost"]-study["reference_gap"]-1.e-12
    assert study["reference_gap"]<1.e-9
    checked = {(v["mode"],v["window"],v["terminal"]):v for v in study["policies"]}
    assert checked["menu",1,"zero"]["gain"]==pytest.approx(run("greedy",4)[-1]["gain"])
    assert checked["joint",4,"zero"]["cost"]==pytest.approx(optimum)
    assert checked["joint",4,"riccati"]["cost"]==pytest.approx(optimum)
    assert len(checked)==16


def test_multi_action_value_agrees_with_existing_unconstrained_feedback():
    from pde_wm.wave10.external import _affine_lqr
    A = torch.tensor([[.8,.15],[-.05,.97]])
    B = torch.tensor([[.21,.13,-.07],[.17,-.1,.12]])
    f = torch.tensor([-.32,.03])
    p = LQPlan(A,B,f,horizon=9,limit=100.,state_weight=1.)
    for h in (1,3,9):
        gain,bias = _affine_lqr(A,B,f,h)
        torch.testing.assert_close(p.K[h,:,:-1],gain,atol=1.e-11,rtol=1.e-11)
        torch.testing.assert_close(p.K[h,:,-1],bias,atol=1.e-11,rtol=1.e-11)
        x = torch.tensor([.2,-.13],dtype=torch.float64)
        _, best = reference(p,x.numpy(),h)
        assert p.value(x,h).item()==pytest.approx(best,abs=1.e-12)
