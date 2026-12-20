"""Fresh synthetic training inputs and fresh physical starts. No published outcomes."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pde_wm import wave10_risk_history as q, wave10_risk_panels as panels
from pde_wm.wave10 import filters, observer, planning, training
from pde_wm.wave10_risk_summary import endpoints


def test_paired_assignments():
    for source, group, n, h, count in (("planningtrial", "histtrial", 16, 20, 2),
                                        ("planning", "history", 64, 500, 6)):
        spec = q.config(group)
        assert len(spec) == count
        for c, match in zip(spec, q.control.config(source), strict=True):
            assert c["stage"] == "history" and c["n"] == n and c["horizon"] == h
            for k in ("env", "n", "horizon", "initial", "noise", "fit", "scheme", "variant", "random"):
                assert c[k] == match[k]
            assert c["limit"] == .3 and c["steps"] == 20 and c["window"] == 6
    with pytest.raises(ValueError):
        q.config("other")


@pytest.fixture(scope="module")
def example():
    return _example("jets")


def _example(env):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(98157007)
        sensors, noise = (36,.02) if env == "jets" else (16,.03)
        meta = dict(env=f"ns2d_{env}_switch", num_sensors=sensors, noise_std=noise,
                    spatial_dim=2, spatial_shape=(64,64))
        pde = training.environment(meta)
        raw, command = torch.randn(8, 17, 1, 64, 64), torch.randn(8, 16, 8)
        train = dict(u=raw, a=command)
        sense = lambda x: pde.observe_sparse(x, sensors, noise_std=0.)[0]
        anchor = training.fit_pod_dmdc_anchor(raw, command, sense, 48, noise)
        dmdc = training._fit_dmdc_lqr_controller(pde, meta["env"], train, meta)
        info = dict(train=q.common.hashes(train), dmdc=q.common.hashes(dmdc), env=env,
                    dataset_seed=panels.v.SOURCES[0][0], pod_seed=20301, classical_seed=20302)
        pack = dict(anchor=anchor, id=q.common.ident(q.common.hashes(anchor)), dmdc=dmdc, info=info)
        w = torch.randn(48, 8)
        teachers = dict(z=torch.randn(20, 15, 48), clean=torch.randn(20, 15, sensors),
                        valid=torch.ones(20, 15, dtype=torch.bool), action=torch.randn(20, 14, 8),
                        work=torch.randn(20, 15, 8))
        nets = {k: observer.Observer(sensors, 48, 8).eval() for k in ("contrast", "state")}
        for model in nets.values():
            model.direction.copy_(w)
        stream = q.common.ident(q.common.hashes(teachers))
    return pack, w, teachers, nets, stream


def fixture(monkeypatch, example, wrong_stream=False):
    pack, w, teachers, nets, stream = example

    def controllers(*args):
        data = {k: observer.Causal(m) for k, m in nets.items()}
        ids = {k: dict(stream_id=stream, state_id=q.common.ident(q.common.hashes(m.state_dict())))
               for k, m in nets.items()}
        return data, ids

    def labels(env, dataset, coverage, sensors):
        task = pack["info"]["env"]
        assert (env, dataset, coverage, sensors) == (task, panels.v.SOURCES[0][0], "extended", "default")
        return teachers, w, None, "different" if wrong_stream else stream, pack["id"], .02 if task=="jets" else .03

    monkeypatch.setattr(panels, "load", lambda path: pack)
    monkeypatch.setattr(q.common, "load", lambda path: pack)
    monkeypatch.setattr(q.common, "sha", lambda path: "cache")
    monkeypatch.setattr(panels.v, "controllers", controllers)
    monkeypatch.setattr(q.observer, "labels", labels)


def job(h=2, n=2):
    return dict(q.config("histtrial")[1], initial=973180331, noise=973180533, n=n, horizon=h)


@pytest.mark.parametrize("mode", ["adaptive", "fixed"])
def test_anchor_filter_matches_original_history(example, mode):
    anchor = example[0]["anchor"]
    f = q.NeuralKalmanBeliefFilter(36, 48, 8, pod_anchored=True)
    f.set_linear_anchor(anchor)

    def dynamics(z, previous, return_aux=False):
        return z@f.a_lin.T + previous@f.b_lin.T + f.f_lin, {}

    net = SimpleNamespace(use_disturbance_port=False, obs_pred_head=None, pod_anchored=True,
                          belief_filter=f, dynamics=SimpleNamespace(forward_step=dynamics))
    ref = filters.FrozenFilter(net, mode=mode)
    gain = q._anchor_gains(anchor, 7)[int(mode == "fixed")]
    mats = (f.a_lin, f.b_lin, f.f_lin, f.c_site, f.mu0_prior, gain)
    state = None
    g = torch.Generator().manual_seed(201883)
    for t in range(7):
        y = torch.randn(3, 36, generator=g)
        u = .3*torch.randn(3, 8, generator=g)
        state = q._update(t, y, u, state, mats)
        target, _ = ref.update(t, y, torch.ones_like(y), u)
        torch.testing.assert_close(state, target, atol=3.e-6, rtol=3.e-6)


def test_classical_history_and_affine_lqr_match_original(example):
    data = example[0]["dmdc"]
    tables = q._classical_tables(data, 8)
    ref = filters.ClassicalFilter(data)
    state = None
    mats = (*(data[k] for k in ("A", "B", "f", "C", "init_mean")), tables["gain"])
    g = torch.Generator().manual_seed(99381)
    for t in range(8):
        y = torch.randn(5, 36, generator=g)
        prev = torch.randn(5, 8, generator=g)*.1
        actual = q._update(t, y, prev, state, mats)
        u, aux = ref.update(t, y, torch.ones_like(y), prev)
        torch.testing.assert_close(actual, aux["posterior"], atol=1.e-10, rtol=1.e-10)
        candidate = -(actual@tables["policy"][-1].T+tables["bias"][-1])
        torch.testing.assert_close(candidate.clamp(-1.2, 1.2).float(), u)
        state = actual
    # Last-step stage charges only physical POD energy. Drift coordinates have no weight.
    a, b, f = data["A"][:48], data["B"][:48], data["f"][:48]
    system = .5*b.T@b + (.01/8)*torch.eye(8, dtype=b.dtype)
    exact = torch.linalg.solve(system, .5*b.T@(state@a.T+f).T).T
    torch.testing.assert_close(state@tables["policy"][0].T+tables["bias"][0], exact)
    with pytest.raises(ValueError):
        q._classical_tables(dict(data, bias0=data["bias0"]+.001), 1)


@pytest.mark.parametrize("length", [1, 2, 6])
@pytest.mark.parametrize("extra", [0., .05])
def test_condensed_optimizer_matches_original_direct_autograd(monkeypatch, length, extra):
    rng = torch.Generator().manual_seed(7019)
    a = .7*torch.eye(5, dtype=torch.float64)
    b = torch.randn(5, 8, dtype=torch.float64, generator=rng)*.2
    f = torch.randn(5, dtype=torch.float64, generator=rng)*.05
    z = torch.randn(9, 5, dtype=torch.float64, generator=rng)
    previous = z.new_zeros(9,8)
    warm = torch.randn(9, 6, 8, dtype=z.dtype, generator=rng)*.11
    model = q.LQPlan(a, b, f, horizon=6)
    solver = q.AdamMPC(model, extra=extra)

    def rollout(x, actions):
        states = []
        for command in actions.unbind(1):
            x = x@a.T+command@b.T+f
            states.append(x)
        return torch.stack(states, dim=1)

    # Same historical code, with only the new physical box changed for this test.
    monkeypatch.setattr(planning, "BOUND", .3)
    net = SimpleNamespace(rollout_latent=rollout, spatial_shape=(64,64))
    target, aux, _ = planning.optimize(net, z, previous, warm=warm, length=length,
                                       policy="action" if extra else "original", reg=extra)
    plan, result = solver.solve(z, length, warm)
    torch.testing.assert_close(plan, target, atol=2.e-10, rtol=2.e-9)
    assert not aux["mpc_issue"].any() and not result["solve_bad"].any()
    assert (plan.abs() <= .3).all() and (plan.abs() == .3).any()
    zero = rollout(z, torch.zeros_like(plan))
    initial = .5*zero.square().sum((1, 2))
    torch.testing.assert_close(result["predicted_gain"], initial-length*aux["internal"])
    assert (result["gap"] >= 0.).all() and (result["residual"] >= 0.).all()


def test_invalid_iterate_keeps_other_cases(example):
    solver = q.AdamMPC(q.LQPlan.from_anchor(example[0], "jets", horizon=6))
    z = torch.zeros(2,48)
    z[0,3] = torch.nan
    plan, info = solver.solve(z, 2)
    assert info["solve_bad"].tolist() == [True, False]
    assert info["bad_iter"].tolist() == [0,-1]
    assert not plan[0].any() and torch.isfinite(plan[1]).all()


def test_continuation_rescaling_matches_direct_affine_prediction(example):
    _, w, data, *_ = example
    net, info = q.continuation.fit(data, w, .02, "kf_state")
    assert info["transitions"] == 280
    a, b, f = q._physical_model(net)
    z = data["z"][:, 0].double()
    u = data["action"][:, 0].double()
    standardized = ((z-net.center.double())/net.spread.double())@net.A.double()+u@net.B.double()+net.b.double()
    expected = standardized*net.spread.double()+net.center.double()
    torch.testing.assert_close(z@a.T+u@b.T+f, expected)


def test_reject_wrong_teacher_stream(monkeypatch, example):
    fixture(monkeypatch, example, wrong_stream=True)
    with pytest.raises(ValueError, match="training streams"):
        q.execute(job(), device="cpu")


def test_true_step_pairing_costs_clocks_and_summary(monkeypatch, example):
    fixture(monkeypatch, example)
    c = job(h=3, n=2)
    x, meta = q.execute(c, device="cpu")
    assert x["length"].tolist() == [3,2,1]
    assert meta["period_steps"] == 3*2*(len(q.ARMS)+1)
    assert meta["optimizer"]["gradients_per_mpc_arm"] == 3*2*20
    assert not meta["extra_true"] and not x["bad"].any()
    assert meta["estimates"]["continuation"]["stream_id"] == example[-1]
    assert all(x["elapsed"][name].shape == (3,) for name in q.ARMS)
    json.dumps(meta, allow_nan=False)
    # Compare the shared initial conditions, exogenous streams and local zero trajectory.
    y, parent = q.control.execute(dict(c, stage="control", arms=["raw"], proposal="contrast"), device="cpu")
    comparison = q.check_pair((x,meta), (y,parent))
    assert comparison["first_zero_difference"] == [-1,-1]
    with pytest.raises(ValueError):
        q.check_pair((x,meta), (y,dict(parent, fit=(9,99))))
    # Repeat every real control with separate, unbranched integration.
    p = panels.Panel(c, "cpu")
    for j in range(len(q.ARMS)):
        state = p.init
        for t in range(p.h):
            field = p.op.physical(state).float()
            obs = field[:, p.sites[:,0],p.sites[:,1]] + p.noise[t]
            torch.testing.assert_close(obs, x["y"][t,j], atol=5.e-6, rtol=5.e-6)
            act = x["action"][t,j]
            state = p.advance(state, p.force[t]+p.force_action(act))
            paid = p.op.energy(state)[0] + .01*act.square().mean(-1)
            torch.testing.assert_close(paid, x["cost"][t,j])
    for field in ("cost", "fee", "length"):
        changed = dict(x)
        changed[field] = x[field].clone()
        changed[field].view(-1)[0] += 1
        with pytest.raises((ValueError, AssertionError)):
            q.audit(c, changed)


def test_no_foreknowledge_actual_feedback_and_endpoint_schema(monkeypatch, example):
    fixture(monkeypatch, example)
    c = job(h=20, n=3)
    perturb = {"force": False, "noise": False}

    def factory(job, device):
        # Keep actual sensor geometry and the complete controller pipeline.
        # Replace only the plant to exercise a long history cheaply.
        p = panels.Panel(job, device)
        p.init = torch.tensor([.25, -.2, .5], dtype=torch.float64).reshape(3, 1, 1)
        p.op = SimpleNamespace(physical=lambda x: x.expand(-1, 64, 64),
                               energy=lambda x: (.5*x[:,0,0].square(), None))
        p.initial = p.op.energy(p.init)[0]
        p.force = p.initial.new_zeros((p.h, p.n, 1, 1))
        p.force_action = lambda actions: actions.mean(-1).reshape(-1, 1, 1)
        p.advance = lambda w, force: .8*w+force
        if perturb["force"]:
            p.force[5,0] += 2.
        if perturb["noise"]:
            p.noise[7,1,0] = torch.nan
        return p

    monkeypatch.setattr(q, "Panel", factory)
    raw, summary = q.execute(c, "cpu")
    perturb["force"] = True
    changed, _ = q.execute(c, "cpu")
    # The t=5 load affects the paid successor and only the next measurement.
    assert torch.equal(raw["action"][:6], changed["action"][:6])
    assert not torch.equal(raw["energy"][5,:,0], changed["energy"][5,:,0])
    assert not torch.equal(raw["action"][6,:,0], changed["action"][6,:,0])
    assert torch.equal(raw["action"][:,:,1:], changed["action"][:,:,1:])
    assert raw["length"].tolist() == [6]*15+[5,4,3,2,1]
    names = ("cost", "zero", "action", "physical", "latent", "bad", "reference")
    result = endpoints(*(raw[k].numpy() for k in names))
    assert result["gain"].shape == (1,len(q.ARMS),3)
    for j, name in enumerate(q.ARMS):
        assert summary["results"][name]["gain"] == pytest.approx(np.mean(result["gain"][0,j]))
    perturb["noise"] = True
    invalid, info = q.execute(c, "cpu")
    assert invalid["bad"][7,:,1].all() and not invalid["action"][7,:,1].any()
    for item in info["results"].values():
        assert item["gain"] is None and item["invalid"] == 1 and item["first"]["bad"] == 8
