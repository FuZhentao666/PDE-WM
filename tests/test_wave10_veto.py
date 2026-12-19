"""Small constructed mechanisms only. No reserved inputs or outcomes."""
from copy import deepcopy

import pytest
import torch

from pde_wm import wave10_veto as s
from scripts import run_wave10_veto as jobs


class Read:
    def __init__(self):
        self.received = []

    def update(self, k, y, mask, previous):
        self.received.append(previous.clone())
        self.memory = torch.zeros_like(previous)[None]
        return y, y[:, :8]


@pytest.fixture(scope="module")
def example():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bank, _ = s.inputs("jets", 910027, 260017, 2, 4)
        readers = {k:Read() for k in s.RULES if k!="oracle"}
        trace = s.simulate(bank,"jets","low",readers,"cpu",False)
        yield trace, readers
    finally:
        torch.set_num_threads(old)


def audit(trace):
    return s.audit(trace,ends=(2,4),cuts=((1,1),(1,3),(3,1),(3,3)))


def test_veto_assignments():
    configs = list(jobs.tasks())
    assert len(configs)==len({q["experiment_id"] for q in configs})==192
    assert len({(q["ds"],q["env"]) for q in configs})==64
    assert len(s.LABELS)==15 and all(c["physics"]["substeps"]*c["physics"]["dt"]==
                                         c["physics"]["period"] for c in configs)
    assert set(s.BUDGET)=={"zero","contrast","oracle","contrast_veto","oracle_veto"}


def test_guard_equality_and_failure():
    a = torch.tensor([.5, 1., .99, 1.-1.e-11, 1.1, float("nan")],dtype=torch.double)
    valid = torch.tensor([True, True,False,True,True,False])
    assert s.accept(a,torch.ones_like(a),valid).tolist()==[True,False,False,False,False,False]


def test_executed_actions_and_withdrawals(example):
    data, readers = example
    for j, name in enumerate(s.RULES):
        if name=="oracle":
            continue
        prev = torch.stack(readers[name].received,1).reshape(2,2,4,8)
        assert (prev[:,:,0]==0).all()
        assert torch.equal(prev[:,:,1:],data["action"][2*j:2*j+2,:,:3])
    assert data["selected"][::2].all()
    assert not (data["action"][~data["selected"]]!=0).any()
    assert data["work"][...,3].abs().max()<1e-7


def test_short_cuts_and_detection(monkeypatch):
    # Use the same cut schedule for simulation and audit.
    monkeypatch.setattr(s, "CUTS", ((1,1),(1,3),(3,1),(3,3)))
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bank, _ = s.inputs("jets", 910026, 260019, 2, 4)
        readers = {k:Read() for k in s.RULES if k!="oracle"}
        trace = s.simulate(bank,"jets","low",readers,"cpu",False)
        res = audit(trace)
        from scripts.export_wave10_veto import verify_local
        independent = verify_local(trace)
        assert all(independent[k]["violations"]==[0,0] for k in s.ARMS[1::2])
        assert res["periods"]==120 and res["solver_branches"]==200
        for key in s.ARMS[1::2]:
            assert res["rows"][key]["first_worse"]==[-1,-1]
        for key in ("selected","action","stopped","work"):
            altered = deepcopy(trace)
            if key=="selected":
                altered[key][1,0,0] = ~altered[key][1,0,0]
            else:
                altered[key][(0,)*altered[key].ndim] += .1
            with pytest.raises(ValueError):
                audit(altered)
    finally:
        torch.set_num_threads(old)


def test_work_uses_same_unmodified_integrator():
    flow = s.spectral.FourierFlow(16,4,100.,.005)
    state = torch.randn(3,16,16,dtype=torch.float64,generator=torch.Generator().manual_seed(542))
    w = s.spectral.embed(s.spectral.project(state,4),16)
    f, a = .15*w, -.03*w
    u, work = s.integrate(flow,w,f,a,4,3)
    x = w
    for _ in range(4):
        x = flow.step(x,f+a)
    assert torch.equal(u,x)
    torch.testing.assert_close(work.sum(1),flow.energy(x)[0]-flow.energy(w)[0])
    assert (work[:,2]<0).all() and (work[:,0]>0).all()
    torch.testing.assert_close(work[:,1],-.2*work[:,0])
