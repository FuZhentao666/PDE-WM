"""Guard the historical and corrected inputs before simulating control."""
from copy import deepcopy

import pytest
import torch

from pde_wm.wave10 import feedback,recipes
from scripts import check_wave10_streams as rules,replay_wave10_dev_streams as dev


def test_referenced_development_assignments():
    plan=dev.plan(recipes.recipe)
    assert plan[0]["train"]["experiment_id"]=="feedback_turb_42_101_db70035992be6713"
    assert plan[10]["train"]["coverage"]=="scratch8"
    assert len(plan)==16 and len({s["id"] for s in plan})==16
    for first,second in zip(plan[:8],plan[8:]):
        assert first["panel"]==second["panel"] and first["train"]==second["train"]
        assert (first["rule"],second["rule"])==("drive","sample")


def test_draw_invariance():
    class Fixture:
        @staticmethod
        def sample_forcing_schedule(n,h,device,mode):
            assert str(device)=="cpu" and mode=="multi_jump"
            return torch.rand(n,h),None
    pde=Fixture()
    train={"u":torch.arange(400)[:,None]}
    series={k:[] for k in rules.RULES}
    start=torch.random.get_rng_state()
    for k in range(32):
        old=feedback.example_stream("turb",pde,train,rules.BASE+k,32,64,.03,16)
        for name in series:
            data=dev.inputs(name,k,pde,train,32,64,.03,16)
            if name=="original":
                assert all(torch.equal(a,b) for a,b in zip(old,data))
            series[name].append(dev.fingerprints(data))
    dev.check_batches(series)
    assert torch.equal(start,torch.random.get_rng_state())
    for role,k,field in (("drive",3,"forcing"),("sample",17,"initial"),("sample",21,"noise")):
        broken=deepcopy(series)
        broken[role][k][field]=series["original"][k][field]
        with pytest.raises(ValueError,match="input difference"):
            dev.check_batches(broken)
