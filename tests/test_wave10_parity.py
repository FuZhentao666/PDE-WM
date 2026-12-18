"""Counterfactual isolation for the sensor phase experiment."""
import pytest
import torch

from pde_wm import wave10_parity as P
from pde_wm.wave10.load_filter import LoadFilter
from scripts import run_wave10_alignment,run_wave10_parity


def model(m):
    # Keep a simple nonzero response to make sign tests nontrivial.
    a=LoadFilter(m,8)
    a.weight.normal_(0,.01)
    a.directions.normal_(0,.05)
    a.response.normal_(0.,.1)
    return a


@pytest.mark.parametrize("j",(0,4))
@pytest.mark.parametrize("screen",(True,False))
def test_configuration_and_history_arms(j,screen):
    p,ops,ref,arms=P.operators("turb",j,2,"cpu",screen)
    assert len(arms)==len(set(arms))==(33 if screen else 18)
    m=P.ph.metadata("turb")["num_sensors"]
    net=model(m)
    fixed=P.Flow("fixed_cross",j,ops,net)
    crossed=P.Flow(f"g{4-j}",j,ops,net)
    original=P.Flow(f"g{j}",j,ops,net)
    assert torch.equal(fixed.coords,crossed.coords)
    assert torch.equal(fixed.solver.response,original.solver.response)
    assert not torch.equal(original.coords,fixed.coords)
    assert not torch.equal(fixed.solver.response,crossed.solver.response)
    for g in (j,j+8,j+16):
        shifted=ref["arrays"][str(g)]
        assert shifted["displacement"]==g-j
        assert len(shifted["points"])==m
    for k in ("weight","directions","relax","momentum"):
        assert torch.equal(getattr(net,k),getattr(crossed.solver.frozen.observer,k))
    assert not torch.equal(net.response,crossed.solver.frozen.observer.response)


def test_anti_replay_and_phase_independence():
    torch.manual_seed(3003)
    e="jets"
    j=4
    n=2
    m=P.ph.metadata(e)
    x=P.environment(m).sample_initial_state(n,torch.device("cpu"))
    fp=torch.randn(n,3,3)
    net=model(m["num_sensors"])
    noise=torch.randn(n,4,m["num_sensors"])*.02
    def do(f):
        series,ref,arms,proof=P.simulate(e,j,2,x,f,noise,net,screen=False)
        return {name:{k:v[i*n:(i+1)*n] for k,v in series.items()} for i,name in enumerate(arms)},proof
    raw,proof=do(fp)
    altered=fp.clone()
    altered[:,1:]+=1.1
    other,_=do(altered)
    assert P.tensor_id(raw["reverse"]["action"])==proof["negated_source"]
    for k,sign in (("action",-1.),("effort",1.)):
        assert torch.equal(raw["g4"][k],sign*raw["reverse"][k])
    assert raw["g4"]["action"].abs().max()>0
    assert not torch.equal(raw["oracle"]["action"][:,1],other["oracle"]["action"][:,1])
    for key,r in raw.items():
        if key!="oracle":
            assert not r["action"][:,0].any()
            assert torch.equal(r["action"][:,:2],other[key]["action"][:,:2])
    # At t=1 both rules have identical zero-action histories.
    assert torch.equal(raw["g12"]["action"][:,1],-raw["corrected_pi"]["action"][:,1])
    assert torch.equal(raw["g4"]["action"][:,1],-raw["opposed"]["action"][:,1])
    assert torch.equal(raw["g4"]["action"][:,1],2.*raw["half"]["action"][:,1])


def test_only_one_independent_registry(tmp_path,monkeypatch):
    tasks=list(run_wave10_parity.recipe("development"))
    assert len(tasks)==8 and len(set(c["experiment_id"] for c in tasks))==8
    assert not set(c["ds"] for c in tasks).intersection(P.ph.BLOCKS)
    with pytest.raises(ValueError):
        list(run_wave10_alignment.recipe("independent"))
    monkeypatch.setattr(run_wave10_parity,"LOCK",tmp_path/"never")
    with pytest.raises(ValueError):
        list(run_wave10_parity.recipe("independent"))
    monkeypatch.setattr(run_wave10_parity,"PINS",tmp_path/"missing")
    with pytest.raises(ValueError):
        run_wave10_parity.check_pins()
