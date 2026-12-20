"""Prefix, rank and causality checks without any saved weights or protected family input."""
import pytest
import torch
from pde_wm import wave10_risk_tail as a
from pde_wm.wave10 import observer


def make_case(env):
    p = a.panel.Panel.__new__(a.panel.Panel)
    p.n,p.g = 2,64
    info = a.V.settings(env,"low")
    p.spec = info
    p.op = a.panel.r.Flow(info,"cpu","base")
    bank,_ = a.V.inputs(env,227471699,339786523,2,30)
    p.init = a.panel.s.embed(bank["initial"],64)
    p.initial = p.op.energy(p.init)[0]
    p.maps = a.panel.s.spatial_map(bank["jets"],64,"cpu")
    mapping = a.panel.s.spatial_map(a.panel.s.forcing_basis(),64,"cpu")
    d = bank["drive"].transpose(0,1).contiguous()
    p.force = a.panel.s.linear_combination(d.flatten(0,1),mapping,64).view(30,2,64,33)
    p.sites = bank["sites"]
    p.noise = bank["noise"].transpose(0,1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1449)
        net = observer.Observer(len(p.sites),4,8)
        net.direction.normal_(std=.05)
    p.readers = {"contrast":observer.Causal(net)}
    return p,d,bank["jets"]


@pytest.mark.parametrize("env",["turb","jets"])
def test_history(env):
    p,d,jets = make_case(env)
    y = a.prefix(p,20,d,jets)
    assert a.audit(dict(n=2,prefix=20),y)["periods"]==120
    a0 = p.observe(20,a.panel.s.embed(y["incoming"],64),y["previous"],"contrast")
    z = p.readers["contrast"]
    z.y,z.mask,z.memory = y["y"],y["mask"],y["hidden"].unsqueeze(0)
    b = p.observe(20,a.panel.s.embed(y["incoming"],64),y["previous"],"contrast")
    assert torch.equal(b[3],a0[3])
    y["cost"][0,0] += .1
    with pytest.raises(AssertionError):
        a.audit(dict(n=2,prefix=20),y)


def test_age_and_selection():
    d = torch.ones(20,2,4)
    d[10:,0] *= -1
    d[8:,1] *= -1
    d[19:,1] *= -1
    assert a.age(d).tolist()==[10,1] and a.age(d[:-1]).tolist()==[9,11]
    d[18,1,0] *= -1
    with pytest.raises(AssertionError):
        a.age(d)
    q = a.roster("reach")
    assert len(q)==6 and all(c["prefix"]==492 and c["bank_n"]==64 and c["n"]==16 for c in q)
    with pytest.raises(ValueError):
        a.roster("examine")
