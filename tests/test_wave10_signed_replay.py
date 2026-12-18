"""Only small artificial paths. These tests never draw a reserved start."""
from __future__ import annotations

import pytest
import torch

from scripts import run_wave10_signed_replay as reg, verify_wave10_frozen_phase as pure
from pde_wm import wave10_signed_replay as sig, wave10_parity as parity
from pde_wm.wave10.common import ident


def test_plan():
    configs=list(reg.tasks())
    assert len(configs)==len({c["experiment_id"] for c in configs})==64
    assert len({c['ds'] for c in configs})==32
    assert all(c["arms"]==list(sig.TAGS) and c["refine"]==[2,4] and c["n"]==256 for c in configs)
    assert not set(sig.EVALUATION).intersection(sig.ph.BLOCKS)


def test_rejects_overlapping_fields():
    previous={e:list(range(16384)) for e in sig.ph.TASKS}
    inputs=dict(initial="a",forcing="b",noise="c")
    banks={f"{e}_{ds}":dict(inputs=inputs,input_id=ident(inputs),seed=seed,
                            starts=list(range(16384+256*j,16384+256*(j+1))))
           for e in sig.ph.TASKS for j,(ds,seed) in enumerate(sig.EVALUATION.items())}
    reg.validate(previous,banks)
    next(iter(banks.values()))["starts"][3]=25
    with pytest.raises(ValueError,match="Overlapping"):
        reg.validate(previous,banks)


def test_exact_collective_effort_unequal_pathwise_donor():
    x=torch.arange(32).reshape(4,8).float()
    z,a,b,c,d=sig.assignments(x).chunk(5)
    assert (z==0).all() and torch.equal(a,x) and torch.equal(a,-b)
    assert torch.equal(c,-d) and torch.equal(c,x[[3,0,1,2]])
    assert sig.effort(a).sum().isclose(sig.effort(c).sum())
    assert not torch.equal(sig.effort(a),sig.effort(c))
    with pytest.raises(ValueError):
        sig.assignments(x[:1])


def test_independent_midpoint_identity():
    x=torch.randn((15,1,8,8),dtype=torch.float64)
    z,u,v,y,w=x.chunk(5)
    t=sig.midpoint(x)
    actual=.5*(sig.energy(torch.cat([u,y]))+sig.energy(torch.cat([v,w])))-sig.energy(z).repeat(2)
    torch.testing.assert_close(sum(t.values()),actual)
    d=torch.cat([z,z+u,z-u,z+v,z-v])
    assert sig.midpoint(d)["mid"].max()<1.e-28


@pytest.mark.parametrize("e",["jets","turb"])
def test_generator_never_observes_a_counterfactual(e):
    torch.set_num_threads(1)
    n,h=3,6
    g=torch.Generator().manual_seed(404)
    x=.1*torch.randn((n,1,64,64),generator=g)
    fp=torch.rand((n,h,3),generator=g)
    fp[:,:,2]+=.8
    noise=.02*torch.randn((n,h+1,sig.ph.metadata(e)["num_sensors"]),generator=g)
    net=pure.load_weights(pure.DEFAULT,e).float()
    series,_=sig.simulate(e,x,fp,noise,net,"cpu")
    parent,_,tags,_=parity.simulate(e,0,2,x,fp,noise,net,"cpu",False)
    for name,source in zip(sig.TAGS[:3],("zero","g0","reverse")):
        i,j=sig.TAGS.index(name),tags.index(source)
        for k in ("action","field","cost"):
            torch.testing.assert_close(series[2][k][i*n:i*n+n],parent[k][j*n:j*n+n],rtol=1.e-5,atol=1.e-6)
    assert torch.equal(series[2]["action"],series[4]["action"])
    assert (series[2]["action"]!=0.).any()
    summary=sig.summary(series,e,42,dict(seed=909,input_id="synthetic"))
    assert len(summary["rows"])==10 and len(summary["geometry"])==4
    assert summary["clocks"]["2"]["period"]==summary["clocks"]["4"]["period"]
    assert summary["clocks"]["2"]["dt"]==2*summary["clocks"]["4"]["dt"]
    for ref in sig.SCHEMES:
        row=series[ref]
        z,a,b,c,d=row["field"].chunk(5)
        torch.testing.assert_close(.5*torch.cat([a+b,c+d])-z.repeat(2,1),
                                   row["mid"]+row["odd"]+row["cross"],rtol=5.e-5,atol=5.e-7)
