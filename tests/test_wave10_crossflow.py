"""The fourth corner of the action-by-dynamics replay is a negative control."""
from __future__ import annotations

import json

import pytest
import torch

from scripts import run_wave10_crossflow as cross, verify_wave10_frozen_phase as frozen
from pde_wm import wave10_phase as ph, wave10_parity as parity
from pde_wm.wave10.common import tensor_id


def test_registered_shapes_include_original_anchors():
    for split,n in (("development",8),("independent",128)):
        jobs = list(cross.recipe(split))
        assert len({c["experiment_id"] for c in jobs}) == n
        assert len({c["parent"] for c in jobs}) == n
        for c in jobs:
            tags = cross.layout(c)
            assert len(tags)==(33 if split=="development" else 18)
            assert tags[0]=="zero" and sum(s.startswith("same") for s in tags)==6
            for d in (0,2,3,8,16):
                assert f"pure{c['jet']+d}" in tags and f"same{c['jet']+d}" in tags


def test_study_gate_requires_every_parent(tmp_path,monkeypatch):
    monkeypatch.setattr(cross,"PARENT",tmp_path)
    with pytest.raises(ValueError,match="Open phase"):
        cross.require_closed("development")
    for job in cross.recipe("development"):
        path = tmp_path/job["parent"]
        path.mkdir()
        (path/"status.json").write_text(json.dumps({"status":"complete"},indent=2))
    cross.require_closed("development")
    (path/"active").mkdir()
    with pytest.raises(ValueError,match="Open phase"):
        cross.require_closed("development")


def test_replay_rolls_out_exact_comparator_and_detects_tamper():
    # Two small synthetic paths with nonzero actions. Every comparator should
    # reproduce the original physical costs even when all other commands change.
    torch.set_num_threads(1)
    c = next(c for c in cross.recipe("development") if c["env"]=="jets" and c["jet"]==4)
    n,h = 2,9
    c.update(n=n,horizon=h)
    gen = torch.Generator().manual_seed(34332)
    fp = torch.rand(n,h,3,generator=gen)
    fp[...,2] += .8
    noise = .02*torch.randn((n,h+1,36),generator=gen)
    x = .1*torch.randn((n,1,64,64),generator=gen)
    net = frozen.load_weights(frozen.DEFAULT,"jets").float()
    series,_,original,_ = parity.simulate("jets",4,2,x,fp,noise,net,device="cpu",screen=True)
    old = dict(trace=series,labels=original)
    headers = {tag:dict(action_sha256=tensor_id(series["action"][i*n:i*n+n])) for i,tag in enumerate(original)}
    pde,ops,_,_ = parity.operators("jets",4,2,"cpu",True)
    a,shared = cross.replay_commands(c,net,fp,noise,pde,ops,old,headers)
    replay = cross.simulate(c,pde,a,x,fp,"cpu")
    flags = cross.compare(replay,cross.layout(c),old,shared,n)
    assert len(flags)==12 and not any(v for row in flags.values() for v in row.values())
    replay["field"][0,0] += .01
    assert cross.compare(replay,cross.layout(c),old,shared,n)["zero"]["field"]==1
    other = fp.clone()
    other[:,3:,0] += 1.5
    changed,_ = cross.replay_commands(c,net,other,noise,pde,ops,old,headers)
    assert torch.equal(a[:,:4],changed[:,:4])
    assert not torch.equal(a[:,4:],changed[:,4:])
    headers["g4"]["action_sha256"] = "bad"
    with pytest.raises(ValueError,match="Comparator action"):
        cross.replay_commands(c,net,fp,noise,pde,ops,old,headers)

def test_interaction_sign_matches_the_two_difference_orders():
    import numpy as np
    from scripts import summarize_wave10_crossflow as s
    lu,lv,nu,nv = np.array([[1.,3.],[2.,5.],[6.,4.],[9.,3.]])
    z = s.effects(lu,lv,nu,nv)
    np.testing.assert_array_equal(z["interaction"],[2.,-3.])
    np.testing.assert_array_equal(z["interaction"],z["plant_at_recorded"]-z["plant_at_pure"])


def test_no_unmatched_cells_or_selective_means():
    from scripts import summarize_wave10_crossflow as s
    first = dict(split="development",horizon=500,dataset=42,interaction=1.)
    last = dict(first,dataset=202709,interaction=None)
    stats = s.average([first,last],("split","horizon"),["interaction"])
    assert stats[0]["mean"] is None and stats[0]["missing_blocks"]==1
    with pytest.raises(ValueError):
        s.average([first],("split","horizon"),["interaction"])
    with pytest.raises(ValueError):
        s.average([first,last,last],("split","horizon"),["interaction"])
