"""Small synthetic and native-simulator checks for the forcing crossover."""
import pytest
import torch

from pde_wm import wave10_persistence as s
from scripts import run_wave10_persistence as entry


class Stub:
    def update(self,k,y,mask,prev):
        self.memory = y[None]
        return y, (.08*y[:,:8]+.01*prev)*mask[:,:8]


def test_no_treatment_is_visible_before_the_switch():
    bank = s.inputs(12345, 23456, 4, 16)
    x, fp, noise = bank
    draw = s.evidence(x, fp, noise, 23456)
    assert draw == s.evidence(*s.inputs(12345,23456,4,16),23456)
    fixed,phase,amp,joint = s.branches(fp)
    assert torch.equal(phase[:,:,:2],fp[:,:,:2]) and torch.equal(amp[:,:,2],fp[:,:,2])
    assert torch.equal(fixed[:,:,2],phase[:,:,2]) and torch.equal(fixed[:,:,:2],amp[:,:,:2])
    assert torch.equal(joint,fp) and len(set(draw["schedules"].values()))==4
    assert (7<=min(draw["switches"])<=max(draw["switches"])<=12)
    env = s.environment(s.META)
    tr, _ = s.simulate(env,bank,[Stub() for _ in range(5)],device="cpu")
    rows = s.audit(tr,bank,horizons=(16,))
    assert len(rows)==24
    amp_jump = draw["switches"][2]
    assert torch.equal(tr["action"][:,0,2,:amp_jump+1],tr["action"][:,3,2,:amp_jump+1])
    tr["action"][1,1,2,amp_jump,0] += .01
    with pytest.raises(ValueError,match="Diverged"):
        s.audit(tr,bank,horizons=(16,))


def test_native_stationary_step_and_untreated_cost():
    bank = s.inputs(31351,31457,3,20)
    for clock in s.CLOCKS:
        env = s.environment(s.META,clock)
        assert env.dt*env.substeps==.05
        tr,_ = s.simulate(env,bank,[Stub() for _ in range(5)],device="cpu")
        rows = s.audit(tr,bank,(16,20))
        x,fp,noise = bank
        c = torch.zeros(len(x))
        for k in range(20):
            x = env.step(x,torch.zeros(len(x),8),forcing_params=fp[:,0])
            c += s.energy(x)
        assert torch.allclose(torch.tensor(rows["stationary/zero"]["by_horizon"]["20"]["cost"]),
                              c,rtol=2e-5,atol=1e-6)
        for field in ("total","physical","code"):
            bad = {**tr,field:tr[field].clone()}
            bad[field][2,3,0,-1] = 42 if field!="physical" else ~tr[field][2,3,0,-1]
            with pytest.raises(ValueError):
                s.audit(bad,bank,(16,20))


def test_persistence_assignment():
    cells=list(entry.tasks())
    assert len(cells)==len({r["experiment_id"] for r in cells})==96
    assert len({(r["ds"],r["seed"]) for r in cells})==32
    streams = [j for _,_,ds,seed in s.BLOCKS for j in (ds,seed,seed+17)]
    assert len(set(streams))==96
    assert all(r["source"]=="jets" and r["env"]=="legacy" and r["n"]==256 for r in cells)
    assert all(r["cases"]==list(s.CELLS) and r["arms"]==list(s.ARMS) for r in cells)
    assert sum(r["n"]*len(r["cases"])*len(r["arms"])*r["horizon"] for r in cells)==294912000
