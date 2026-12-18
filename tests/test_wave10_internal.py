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
