"""Independent checks for the data-to-panel study assembler."""
import json

import numpy as np
import pytest

from pde_wm.wave10 import study
from pde_wm.wave10.recipes import job


def cohort(monkeypatch, *, changed=False, failed=False):
    requests, records = [],[]
    for ds in (61,62):
        for seed in (42,101,102,103):
            method = "linear" if seed==42 else "ph"
            c = job("eval","paired panel",env="ks", ds=ds, seed=seed, method=method, n=2, horizon=20)
            costs = [7.,6.] if seed==42 else [2.,3.]
            if failed and seed==101:
                costs[0]=None
            table = dict(raw_cost=costs,zero_cost=[10.,10.],gain=[100.-10.*a if a else None for a in costs],
                         state_cost=costs,action_cost=[0.,0.])
            m = dict(n=2, horizon=20,anchor_id="bad" if changed and seed==102 else str(ds),
                     checkpoint_state=str(seed), pair_id=str(ds),first_nonfinite=[-1,-1],first_latent=None,
                     first_physical=[-1,-1],by_horizon={"20":table})
            records.append(dict(configuration=c,status="complete",experiment_id=c["experiment_id"],metrics=m))
            requests.append(c)
    monkeypatch.setattr(study,"read_records",lambda *_: records)
    book = study.Book("",[],requests)
    for c in requests:
        book.add(c["method"],c)
    book.align("linear",[20],[61,62],[42])
    book.align("ph",[20],[61,62],[101,102,103])
    book.pair("ph/h20","linear/h20",9)
    return book


def test_fixed_and_bonferroni(monkeypatch,tmp_path):
    b = cohort(monkeypatch)
    result = b.compute(1,2000)
    row = result["contrasts"]["ph/h20 vs linear/h20"]
    assert row["design"]["reference_rows"]==1
    assert row["delta_gain_pp"]["estimate"]==pytest.approx(40.)
    assert row["gain_bonferroni"][0]<=row["delta_gain_pp"]["ci95"][0]
    b.save(tmp_path,result)
    assert len((tmp_path/"by_seed.csv").read_text().splitlines())==9
    assert study.read_gz(tmp_path/"summary.json.gz")==json.loads(json.dumps(result))


def test_no_gain_rescue(monkeypatch):
    b = cohort(monkeypatch,failed=True)
    out = b.compute(1,20)
    assert out["summaries"]["ph/h20"]["mean_gain_pct"]["estimate"] is None
    assert out["contrasts"]["ph/h20 vs linear/h20"]["gain_bonferroni"] is None
    assert out["summaries"]["ph/h20"]["negative_or_nonfinite_rate"]["estimate"]==pytest.approx(2/12)


def test_identity_check_and_missing_dataset(monkeypatch):
    with pytest.raises(ValueError):
        cohort(monkeypatch,changed=True)
    b = cohort(monkeypatch)
    with pytest.raises(ValueError):
        b.align("ph",[20],[61,62,63])
    with pytest.raises(ValueError):
        study.interval(np.ones((3,5,256)),100,0)


@pytest.mark.parametrize("env",["ks1d_burnin","ns2d_turb_switch"])
def test_cpu_solver_keeps_identical_per_controller_batch_shapes(env):
    import torch
    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.wave10.panel import advance
    torch.set_num_threads(1)
    physics = build_env(env)
    g = torch.Generator().manual_seed(446)
    size = (64,1,128) if env.startswith("ks") else (64,1,64,64)
    state = .1*torch.randn(*size,generator=g)
    action = torch.randn(64,8,generator=g)
    force = None if len(size)==3 else torch.rand(64,3,generator=g)
    original = [physics.step(state[i:i+32], action[i:i+32], forcing_params=None if force is None
                             else force[i:i+32]) for i in (0,32)]
    assert torch.equal(torch.cat(original), advance(physics,state,action,force,None,32))
    with pytest.raises(ValueError):
        advance(physics,state,action,force,None,19)
