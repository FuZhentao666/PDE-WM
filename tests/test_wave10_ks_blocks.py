"""Synthetic tests only. Never open a reserved draw."""
from copy import deepcopy

import pytest
import torch

from pde_wm import wave10_ks_blocks as ex
from pde_wm.wave10 import common, internal_study as main, replication as replication
from scripts import run_wave10_ks_blocks as run


def test_ks_plan():
    info = run.pins()
    assert info["jobs"] == 3296
    assert info["phases"] == dict(draw=32, prepare=32, train=288, teach=256, observer=96, fir=32,
                                   derivative=32, feedback=32, eval=2496)
    assert info["streams"] == 65928
    assert len(set(run.BLOCKS)) == 32
    assert not {d for d,t in run.BLOCKS}.intersection({42, 202709, *main.RESERVED})
    assert not {t for d,t in run.BLOCKS}.intersection({101,102,103, *main.SEEDS, *(t for d,t in replication.BLOCKS)})
    assert len(set(ex.controllers())) == 78
    assert len({ex.name(v) for v in ex.controllers()}) == 78
    planned = list(run.tasks("train"))
    assert all((v["seed"],v["epochs"]) == ((42,0) if v["method"] == "linear" else (v["label"],60)) for v in planned)
    for p in run.PHASES:
        assert set(v["device"] for v in run.tasks(p)) == ({"cuda"} if p in ("teach","observer") else {"cpu"})


def test_planner_and_prior_pairs():
    fits = {(c["method"], c["power"]) for c in run.tasks("train")}
    for m, a, v, q, r in ex.controllers():
        if m == "dmdc":
            assert v == "lqr" and q is r is None
            continue
        assert (m,q) in fits and (m,r) in fits
        if q != r:
            assert m == "linear" and r == -4 and v in ("carry", "adaptive")
        if v == "oracle":
            assert q == r == -4 and a in ("contrast","state")
        if q == r == -3:
            assert v in ("whole", "carry", "adaptive")


def test_isolated_alternative_root():
    before = common.ROOT
    train = common.dataset("ks", 42)
    ordinary = common.checkpath("ks", 42, "ph", 4)
    assert ex.fit_path(42, -4) == common.base("ks", 42)/"anchor.pt"
    with pytest.raises(RuntimeError):
        with ex.location(-3):
            assert common.dataset("ks", 42) == train
            assert common.checkpath("ks", 42, "ph", 4) != ordinary
            assert common.base("ks", 42)/"anchor.pt" == ex.fit_path(42, -3)
            raise RuntimeError("simulated training error")
    assert common.ROOT == before and common.checkpath("ks", 42, "ph", 4) == ordinary
    with pytest.raises(ValueError):
        ex.fit_path(42, 0)


def test_collision_gate():
    def inputs(d):
        sizes = dict(train_100=400, val_id=32, test_id=256, test_ood=256)
        starts = {k: [f"{d}_{k}_{j}" for j in range(n)] for k,n in sizes.items()}
        return dict(ds=d, dataset_env=common.ENVS["ks"], sizes=sizes, starts=starts)
    old = {d:inputs(d) for d in (42, 202709, *main.RESERVED)}
    new = {d:inputs(d) for d,_ in run.BLOCKS}
    assert run.validate(old, new) == {common.ENVS["ks"]:944*(len(old)+len(new))}
    damaged = deepcopy(new)
    damaged[run.BLOCKS[1][0]]["starts"]["test_id"][25] = old[42]["starts"]["train_100"][7]
    with pytest.raises(ValueError):
        run.validate(old, damaged)
    with pytest.raises(ValueError):
        run.validate(old, {k:v for k,v in new.items() if k != run.BLOCKS[2][0]})


def test_raw_alarm_before_replacement():
    class Observer:
        direction = torch.eye(2)
        def __call__(self, y, *args):
            z = torch.cat([y, y], -1)
            z[0,0,0] = float("nan")
            memory = torch.zeros(1,len(y),3)
            memory[0,1,0] = 101.
            return z, z, memory
    obs = ex.Observed(Observer(), "whole", None, None)
    obs.update(0, torch.ones(3,1), torch.ones(3,1), torch.zeros(3,2))
    assert obs.flags[0].tolist() == [True,True,False]


def test_sign_cutoffs():
    for size, lim in [(32,25), (187,27)]:
        assert replication.binom_tail(lim,32)*size < .05
        assert replication.binom_tail(lim-1,32)*size > .05


def test_affine_gradient_adjoint():
    from scripts.export_wave10_ks_blocks import linear_gradient
    g = torch.Generator().manual_seed(711)
    a = torch.randn(4,4, generator=g,dtype=torch.double)*.3
    b = torch.randn(4,3, generator=g,dtype=torch.double)
    f = torch.randn(4,generator=g,dtype=torch.double)
    x = torch.randn(11,4,generator=g,dtype=torch.double)
    controls = torch.zeros(11,6,3,dtype=torch.double,requires_grad=True)
    cost = 0.
    z = x
    for u in controls.unbind(1):
        z = z @ a.T + u @ b.T + f
        cost = cost + (z.square().sum() + .01*u.square().sum()/3.)/6
    truth, = torch.autograd.grad(cost,controls)
    actual = linear_gradient(dict(a_lin=a,b_lin=b,f_lin=f),x)
    torch.testing.assert_close(truth.flatten(1),actual,atol=1.e-12,rtol=1.e-12)


def test_physical_gradient_ks():
    from scripts.export_wave10_ks_blocks import physical_gradient
    from pde_wm.wave10_kernel import plan_cost
    meta = dict(env=common.ENVS["ks"],spatial_dim=1)
    pde = common.environment(meta).double()
    g = torch.Generator().manual_seed(715)
    u = torch.randn(3,1,pde.n_grid,generator=g,dtype=torch.double)*.005
    direction = torch.randn(3,6,8,generator=g,dtype=torch.double)
    basis = torch.ones(pde.n_grid,2,dtype=torch.double)
    estimate = physical_gradient(dict(initial=u,meta=meta,param=None),basis)
    predicted = (estimate*direction.flatten(1)).sum(1)
    def value(eps):
        return plan_cost(pde,u,basis,u.new_zeros(3,2),eps*direction,None)
    eps = 1.e-5
    observed = (value(eps)-value(-eps))/(2*eps)
    torch.testing.assert_close(predicted,observed,atol=1.e-9,rtol=1.e-6)


def test_audit_must_match_registry():
    from scripts.export_wave10_ks_blocks import schedule,check,read
    pub = read(run.LOCK)
    assert len(schedule()) == 32 and all(len(group)==103 for group in schedule().values())
    c = next(run.tasks("eval"))
    r = dict(configuration=c,experiment_id=c["experiment_id"],git_commit=pub["git_commit"],
             source_sha256=pub["source_sha256"],device="cpu",card=None,runtime=5.,
             status="complete",exit_code=0,failure_reason=None,earlier_attempts=[],
             validation=dict(steps=128000,plans=1280,readout_residual=0.), gradient=[], directional={})
    check(r,c,pub)
    with pytest.raises(ValueError,match="evidence missing"):
        check({k:v for k,v in r.items() if k!="directional"},c,pub)
    for key,val in (("source_sha256","forged"),("status","running"),("card",0)):
        with pytest.raises(ValueError):
            check(dict(r,**{key:val}),c,pub)
    wrong = deepcopy(r)
    wrong["validation"]["plans"] = 1279
    with pytest.raises(ValueError):
        check(wrong,c,pub)


@pytest.mark.parametrize("phase", ["fir", "observer", "feedback", "eval"])
def test_ks_publication_keeps_counts_and_trajectories(phase):
    import json
    from scripts.export_wave10_ks_blocks import encode_record, unpack
    group = {"n": 2, "raw_cost": [0.5, 1.], "zero_cost": [1., 1.],
             "gain": [50., 0.], "state_cost": [.25, 1.], "action_cost": [.25, 0.]}
    single = {"by_horizon": {"500": group}}
    metrics = dict(rows=1152)
    if phase == "feedback":
        metrics = dict(rows={"example": single})
    elif phase == "eval":
        metrics = single
    original = {"configuration": {"phase": phase}, "metrics": metrics}
    record = json.loads(encode_record(original))
    assert ("trajectory_storage" in record) == (phase in ("feedback", "eval"))
    assert unpack(record) == original
