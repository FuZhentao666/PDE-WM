"""No test in this module opens a reserved bank."""
from collections import Counter
from pathlib import Path

import pytest
import torch

from pde_wm.wave10 import holdout, internal_study as study
from pde_wm.wave10.recipes import recipe


def test_frozen_registration_and_no_substitution(monkeypatch):
    cfg = next(study.recipes("internal_generate"))
    monkeypatch.setattr(study,"sealed",lambda: True)
    study.validate(cfg)
    for change in [dict(n=64),dict(ds=42),dict(preregistration={}),dict(hypothesis="changed")]:
        with pytest.raises(ValueError):
            study.validate({**cfg,**change})
    with pytest.raises(ValueError):
        study.validate(next(recipe("prepare",("turb",),(study.DATA_SEEDS[0],))))
    monkeypatch.setattr(study,"sealed",lambda: False)
    with pytest.raises(ValueError):
        study.validate(cfg)


def test_full_matrix_dependencies():
    labels, seen, fits, requests, banks, controls, count = set(), set(), set(), set(), set(), set(), Counter()
    for phase in study.PHASES:
        for c in recipe(phase,("legacy",),(42,),(101,)):
            assert c["experiment_id"] not in seen
            assert c["preregistration"]["phase"] == phase
            seen.add(c["experiment_id"])
            e,d,t,k=c["env"],c["ds"],c.get("seed"),c["kind"]
            assert d in study.DATA_SEEDS and e in study.ENVS
            assert t is None or t in (*study.SEEDS,42)
            count[phase]+=1
            if k=="bank":
                banks.add((e,d,c["schedule"],c["cohort"],c["refine"],c["intensity"]))
            if k in ("eval","panel"):
                controls.add((e,d,c["schedule"],c["cohort"],c["refine"],c["intensity"]))
                assert c["n"]==(study.N if c.get("device")=="cuda" else study.SLICE)
            if k in ("fir","observer","load_filter","continuation"):
                name=(e,d,c["objective"],c["coverage"],c["sensors"],t)
                assert name not in fits
                fits.add(name)
            if k=="panel":
                for obj,cov,scale,mode in c["arms"]:
                    assert (obj in ("fir","load_filter","kf_state","kf_joint"))==(t==42)
                    requests.add((e,d,obj,cov,c.get("sensors","default"),t))
                if phase=="internal_gpu_main":
                    labels.add((e,d,t))
                    assert all(a[2]==study.MAIN[e] and a[3]=="history" for a in c["arms"])
            if k=="eval" and "observer_seed" in c:
                requests.add((e,d,c["objective"],c["coverage"],"default",c["observer_seed"]))
    assert requests==fits
    assert controls==banks
    assert len(labels)==len(study.DATA_SEEDS)*len(study.ENVS)*(len(study.SEEDS)+1)
    assert set(count)==set(study.PHASES)


def test_disjointness_requires_unique_starts_per_pde():
    def info(env,d,start):
        return dict(dataset_env=env,ds=d,sizes={"a":1,"b":1},starts={"a":[start],"b":[start+1]})
    rows=[info("ks",1,0),info("ks",2,3),info("jets",1,0)]
    assert holdout.verify_independence(rows)=={"ks":4,"jets":2}
    for bad in [info("ks",1,8),info("ks",3,1),info("ks",4,3)]:
        with pytest.raises(ValueError):
            holdout.verify_independence([*rows,bad])


def test_synthetic_fingerprint_and_physical_shapes(monkeypatch):
    monkeypatch.setitem(holdout.SPECS,"ks",(3,4,2,.1,2))
    meta=dict(env=holdout.ENVS["ks"],num_sensors=2,noise_std=.1,horizon=4,burnin_steps=40,
              num_val_trajs=2,num_100_trajs=3,num_test_trajs=5,action_dim=8)
    data={"meta":meta}
    for i,(n,k) in enumerate(zip((3,2,5,5),("train_100","val_id","test_id","test_ood"))):
        data[k]=dict(u=torch.arange(n*5*8).reshape(n,5,1,8)+i*1000,a=torch.zeros(n,4,8))
    assert holdout.fingerprint("ks",data,5)["n_distinct"]==15
    data["val_id"]["u"][1]=data["train_100"]["u"][1]
    with pytest.raises(ValueError,match="Repeated"):
        holdout.fingerprint("ks",data,5)


def test_no_overwrite_and_lf(tmp_path):
    f=tmp_path/"input"
    g=tmp_path/"out"
    f.write_bytes(b"ABC\r\ndef\n")
    holdout.move_new(f,g)
    with pytest.raises(FileExistsError):
        holdout.move_new(f,g)
    h=tmp_path/"unix"
    h.write_bytes(b"ABC\ndef\n")
    assert study.signature(g)==study.signature(h)


def test_no_crossed_labels_in_secondary_replicates():
    from pde_wm.wave10 import replication as rep
    assert len(rep.BLOCKS)==len(set(d for d,t in rep.BLOCKS))==len(set(t for d,t in rep.BLOCKS))==32
    assert not set(study.DATA_SEEDS).intersection(rep.REPLICA_DATA)
    assert not set(study.SEEDS).intersection(t for d,t in rep.BLOCKS)
    assert sum(len(rep.endpoints(e)) for e in study.ENVS)==rep.FAMILY==53
    assert rep.binom_tail(25,32)*rep.FAMILY>.05>rep.binom_tail(26,32)*rep.FAMILY
    assert rep.lower_bound(25,32)<.5<rep.lower_bound(26,32)
    assert rep.lower_bound(0,32)==0.
    assert rep.lower_bound(32,32)==pytest.approx((.05/rep.FAMILY)**(1./32))
    roots=rep.seed_audit((42,202709,*study.RESERVED),(101,102,103,*study.SEEDS,*(t for d,t in rep.BLOCKS)))
    assert roots>37000
    with pytest.raises(ValueError,match="collision"):
        rep.seed_audit((1,18),())
    for phase in rep.PHASES:
        ids=set()
        for j in recipe(phase):
            assert j["ds"] in rep.REPLICA_DATA
            assert j["experiment_id"] not in ids
            ids.add(j["experiment_id"])
            if j.get("seed") is not None:
                assert j["seed"] in (42,dict(rep.BLOCKS)[j["ds"]])


def test_provenance_before_exclusive_publication(tmp_path,monkeypatch):
    monkeypatch.setattr(study,"sealed",lambda: True)
    monkeypatch.setattr(holdout,"base",lambda e,d: tmp_path/"proof")
    dest=tmp_path/"bank"/"synthetic.pt"
    monkeypatch.setattr(holdout,"dataset",lambda *_:dest)
    monkeypatch.setattr(holdout,"inspect_bank",lambda e,d,n,raw:dict(id=raw.read_text()))
    calls=[]
    def mock_generate(argv,**kw):
        calls.append(argv)
        out=Path(argv[argv.index("--out-dir")+1])
        (out/dest.name).write_text("original")
        (out/"ks1d_burnin_meta.json").write_text("{}")
    monkeypatch.setattr(holdout.subprocess,"run",mock_generate)
    cfg=dict(env="ks",ds=study.DATA_SEEDS[0],n=study.N,protocol=1)
    assert holdout.generate(tmp_path/"attempt_1",**cfg)==dict(id="original")
    assert holdout.generate(tmp_path/"attempt_2",**cfg)==dict(id="original")
    assert len(calls)==1
    dest.write_text("corrupt")
    with pytest.raises(ValueError,match="changed"):
        holdout.generate(tmp_path/"attempt_3",**cfg)
    monkeypatch.setattr(holdout,"base",lambda e,d:tmp_path/"other")
    with pytest.raises(ValueError,match="unregistered"):
        holdout.generate(tmp_path/"attempt_4",**cfg)
