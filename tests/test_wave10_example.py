"""Exercise the anonymous example against the native implementation on fresh data."""
from collections import Counter
import csv
import json
from pathlib import Path
import types
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from pde_wm.models.route_b_ph_wm import fit_pod_dmdc_anchor
from pde_wm.wave10 import common,bank,teaching,observer,fir,panel,physical
from scripts import build_wave10_example as package


@pytest.fixture
def demo(tmp_path,monkeypatch):
    for k in ("ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(k,"")
    monkeypatch.setattr(common,"DATA",tmp_path/"data")
    monkeypatch.setattr(common,"ROOT",tmp_path/"work")
    tmp=types.ModuleType("example")
    exec(package.render(),tmp.__dict__)
    threads=torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            yield tmp
        finally:
            torch.set_num_threads(threads)


def test_standalone(tmp_path):
    z1,z2=tmp_path/"a.zip",tmp_path/"b.zip"
    package.build(z1)
    package.build(z2)
    assert z1.read_bytes()==z2.read_bytes()
    with ZipFile(z1) as f:
        code=f.read("example.py")
        assert b"import pde_wm" not in code and b"from ." not in code
        assert b"from scripts" not in code and b"torch.load" not in code


def test_no_silent_replacement(monkeypatch):
    monkeypatch.setitem(package.PINNED,next(iter(package.PINNED)),"0"*64)
    with pytest.raises(ValueError,match="pinned"):
        package.render()


def test_example_trace_matches_original_implementation(tmp_path,demo,monkeypatch):
    path=tmp_path/"result"
    demo.run("ks",path,replay=True)
    with pytest.raises(FileExistsError):
        demo.run("ks",path)
    record=json.loads((path/"run.json").read_bytes())
    assert record["checks"]["total_local"]==record["checks"]["finite_local"]==1600
    assert record["checks"]["max_absolute_residual"]<1e-12
    assert record["replay"]["equal"]
    for rule in record["replay"]["controllers"].values():
        assert rule["native"]["finite_equal"]==rule["wide"]["jointly_finite"]==400
        assert rule["wide"]["max_abs"]<1e-5
    with (path/"endpoints.csv").open(encoding="ascii") as f:
        assert Counter(r["horizon"] for r in csv.DictReader(f))=={"20":40,"50":40}

    env,ds,label="ks",demo.DATASET,demo.LABEL
    pde,meta,train,settings,state=demo.episodes(env,False)
    pde=common.environment(meta)
    common.atomic(common.dataset(env,ds),dict(meta=meta,train_100=train))
    torch.manual_seed(20301)
    a=fit_pod_dmdc_anchor(train["u"],train["a"],lambda u:pde.observe_sparse(u,8,0.)[0],32,.02)
    basis=a["pod_basis"]
    assert common.tensor_id(basis)==record["basis_id"]
    common.atomic(common.base(env,ds)/"anchor.pt",
                  dict(id="demo",info=dict(meta=meta,train=common.hashes(train)),anchor=a))
    teaching.run(tmp_path,env=env,ds=ds,shard=0,n=8,horizon=32,device="cpu")
    sample=common.load(teaching.file_for(env,ds,0))["fields"]
    data={k:sample[k] for k in ("clean","z","work","action","valid")}
    assert common.ident(common.hashes(data))==record["teacher_id"]
    proj,hess=physical.maps(pde)
    def small(*args):
        return data.copy(),basis.T@proj,hess,"mini","demo",.02
    for source in (observer,fir):
        # The historical on-disk loader requires eight shards. This fixture
        # supplies the single independently regenerated shard by value.
        monkeypatch.setattr(source,"labels",small)
    for k in ("contrast","state","direct"):
        out=observer.train(tmp_path,env=env,ds=ds,seed=label,objective=k,
                           coverage="extended",device="cpu",updates=6)
        assert out["state_id"]==record["models"][k]
    assert fir.train(tmp_path,env=env,ds=ds)["state_id"]==record["models"]["fir"]
    native=demo.evaluation(pde,meta,settings,state,train,8,50)
    assert bank.forcing_id(native)==record["input_id"]
    native["zero"]=torch.zeros(8,50)
    monkeypatch.setattr(panel,"case",lambda *args:native)
    arms=[(k,"extended",.5,"history") for k in ("contrast","state","direct","fir")]
    panel.run(tmp_path,env=env,ds=ds,schedule="unforced",seed=label,n=8,
              horizon=50,arms=arms,device="cpu",work_audit=True)
    with np.load(path/"traces.npz",allow_pickle=False) as z:
        observed=set()
        for source,prefix in (("panel",""),("work","local_")):
            trace=common.load(tmp_path/(source+".pt"))["trace"]
            for k,x in trace.items():
                observed.add(prefix+k)
                np.testing.assert_equal(z[prefix+k],x.numpy())
        assert observed==set(z.files)


def test_marker_and_cost_tampering(demo):
    with pytest.raises(ValueError,match="marker"):
        package.between("here here","here")
    a=torch.zeros((3,2))
    a[0,0]=.25
    with pytest.raises(ValueError,match="charges"):
        demo.verify(dict(cost=a,field=a*0,effort=a*0),{},1)
