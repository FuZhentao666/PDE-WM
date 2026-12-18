"""No reserved simulation draws or outcomes are needed for these tests."""
import numpy as np
import pytest
import torch

from scripts import run_wave10_return as runner
from pde_wm import wave10_return_study as study
from pde_wm.wave10 import observer, fir,replication
from pde_wm.wave10.common import ident


def test_separate_storage_restored_after_failure():
    path = observer.observer_path
    with pytest.raises(RuntimeError):
        with study.separate_output():
            assert observer.observer_path is study.net_file
            assert observer.observer_path("jets",42,101,"direct","forcing",study.SENSOR)!=path(
                "jets",42,101,"direct","forcing",study.SENSOR)
            raise RuntimeError("test")
    assert observer.observer_path is path


def test_disjoint_seed_labels_and_pilot():
    assert [row[:2] for row in study.BLOCKS]==list(replication.BLOCKS)
    new = [v for _,_,d,t in study.BLOCKS for v in (d,t,t+17)]
    old = [v for d,t in study.ph.EVALUATION.items() for v in (d,t,t+17)]
    assert len(set(new+old))==192
    jobs = [c for stage in study.TYPES for c in runner.plan("pilot",stage)]
    assert len({c["experiment_id"] for c in jobs})==len(jobs)==8
    assert all(c.get("ds",42)==c["train_ds"]==42 and "preregistration" not in c for c in jobs)
    with pytest.raises(ValueError):
        study.inputs("jets",42,256,500,"independent")


def test_locked_assignment():
    jobs = [row for stage in study.TYPES for row in runner.plan("independent",stage)]
    assert len(jobs)==len({j["experiment_id"] for j in jobs})==384
    assert sum(row["device"]=="cpu" for row in jobs)==64
    assert {row["preregistration"] for row in jobs}=={runner.prior.align.digest(runner.PROTOCOL)}
    test_seeds=set()
    for env in ("turb","jets"):
        for d,t,x,v in study.BLOCKS:
            cell = [row for row in jobs if row["env"]==env and row["train_ds"]==d]
            assert sorted(j["stage"] for j in cell)==sorted([*study.TYPES,"train"])
            assert {(j["objective"],j["coverage"],j["seed"]) for j in cell
                    if j["stage"]=="train"}=={(*model,t) for model in study.MODELS.values()}
            for row in cell:
                if row["stage"] in study.TYPES[2:]:
                    assert (row["ds"],row["evaluation"],row["n"],row["horizon"])==(x,v,256,500)
                    assert row["arms"]==study.keys(row["stage"])
                    assert row["refine"]==(4 if row["stage"]=="refine" else 2)
                    test_seeds.update((x,v,v+17))
    assert len(test_seeds)==96
    assert not test_seeds.intersection(j for block in replication.BLOCKS for j in block)
    assert min(test_seeds)>max(study.ph.EVALUATION.values())+17
    assert runner.pins()["jobs"]==384


def test_duplicate_gate():
    earlier = {e:["earlier"] for e in ("jets","turb")}
    extra = {}
    for e in earlier:
        for _,_,d,t in study.BLOCKS:
            extra[f"{e}_{d}"]=dict(inputs={},input_id=ident({}),seed=t,starts=[f"{d}_{i}" for i in range(256)])
    runner.validate_new(earlier,extra)
    extra[next(iter(extra))]["starts"][2]="earlier"
    with pytest.raises(ValueError):
        runner.validate_new(earlier,extra)


@pytest.mark.parametrize("stage",study.TYPES[2:])
def test_full_panel_shapes_and_no_forward_leakage(stage):
    n,h = 3,5
    pde,ops,_ = study.ph.operators("jets",0,4 if stage=="refine" else 2)
    r,P = ops["arrays"][0]["response"],ops["forcing_span"]
    m = r.size(1)
    group = torch.tensor([.61,.36,.61,.36,.61,.36,.61,.36])
    W = torch.zeros(m,6,8)
    W[:,-1] = torch.linalg.pinv(r)@torch.diag(group)@P
    F = W.reshape(m*6,8)
    maps,design = study.interventions(stage,{"W":F,"E":.8*F},r,P)
    for key in ("W","E"):
        spec = design[key]["cases"]
        if stage!="utility":
            assert spec[key+"_lead"]["dc_max_real"]==pytest.approx(.8,abs=1.e-4)
            assert spec[key+"_perp"]["dc_max_real"]==pytest.approx(1.2,abs=1.e-4)
    peers = {}
    if stage=="utility":
        nets = dict(F=fir.FIR(m),L=fir.FIR(m),C=observer.Observer(m,48,8),G=observer.Observer(m,8,8))
        peers = {k:observer.Causal(nets[j]) for k,(j,_,_) in study.BASELINES.items()}
    assert list(maps)+list(peers)==study.keys(stage)
    assert len(study.keys(stage))==(27 if stage=="utility" else 17)
    g = torch.Generator().manual_seed(8)
    x = torch.randn(n,1,64,64,generator=g)*.1
    noise = torch.randn(n,h+1,m,generator=g)*.02
    fp = torch.rand(n,h,3,generator=g)
    a = study.execute(pde,ops,stage,x,fp,noise,maps,peers,"cpu")
    fp[:,2:] = 0.
    noise[:,3:] += 2.
    b = study.execute(pde,ops,stage,x,fp,noise,maps,peers,"cpu")
    assert torch.equal(a["action"][:,:3],b["action"][:,:3])
    assert torch.equal(a["field"][:,:2],b["field"][:,:2])
    assert not a["action"][:n].count_nonzero()
    assert a["cost"].isfinite().all() and a["action"].abs().max()<1.20001
