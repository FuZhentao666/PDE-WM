from copy import deepcopy

import pytest
import torch

from pde_wm import wave10_flux as work,wave10_phase as ph
from pde_wm.wave10_substeps import LocalClock
from scripts.run_wave10_flux import tasks,PHASES


def test_registrations():
    jobs=[c for p in PHASES for c in tasks(p)]
    assert len(jobs)==len({c["experiment_id"] for c in jobs})==172
    assert len({c["source"] for c in jobs})==32
    for row in jobs:
        others=[c["treatment"] for c in jobs if c["source"]==row["source"]]
        expected=work.POLICIES.keys() if row["method"]!="zero" else ["zero"]
        assert sorted(others)==sorted(expected)


def test_rfft_weights():
    g=torch.Generator().manual_seed(15)
    a,b=torch.randn(2,7,1,64,64,dtype=torch.double,generator=g)
    for x in (a,torch.ones_like(a),(-1.)**torch.arange(64)[None,None,None,:]*torch.ones_like(a)):
        v=work.modal_inner(torch.fft.rfft2(x),torch.fft.rfft2(b))
        torch.testing.assert_close(v,work.inner(x,b),atol=3.e-16,rtol=1.e-11)


@pytest.mark.parametrize("env",("jets","turb"))
def test_native_double_agreement_and_budget(env):
    pde,_,_=ph.operators(env,0)
    g=torch.Generator().manual_seed(17)
    x=torch.randn(4,1,64,64,generator=g)
    a=torch.randn(4,8,generator=g)
    f=torch.rand(4,3,generator=g)
    model=deepcopy(pde).double()
    cmd=torch.einsum("ba,ahw->bhw",a.double().clamp(-1.5,1.5),model.ctrl_curls)[:,None]
    total=work.inputs(model,x.double(),a.double(),f.double())
    z,t=work.integrate(model,x.double(),total,cmd)
    assert torch.equal(z,model.step(x.double(),a.double(),forcing_params=f.double()))
    torch.testing.assert_close(t.sum(1),work.energy(z)-work.energy(x.double()),rtol=1.e-11,atol=2.e-13)
    assert (t[:,2]<=0.).all()
    clock=work.WorkClock()
    before=LocalClock("strict")
    y=clock(pde,x,a,f)
    ref=before(pde,x,a,f)
    assert torch.equal(y,ref) and torch.equal(clock.logs["level"][0],before.choices[0])


def test_higher_ceiling_and_telescoping():
    pde,_,_=ph.operators("jets",0)
    x=torch.arange(1,8,dtype=torch.double)[:,None,None,None]*12.*torch.cos(pde.x_grid).double()
    with pytest.raises(ValueError):
        work.resolution(pde.double(),x)
    x=x.expand(-1,-1,64,-1).contiguous()
    levels,capped,old=work.resolution(pde.double(),x)
    assert old.any() and (levels[old]>64).all() and (levels<=1024).all()
    assert not (capped&~old).any()
    g=torch.Generator().manual_seed(15)
    parts={k:torch.rand((16,26),dtype=torch.double,generator=g) for k in (*work.BUDGET,*work.PARTS)}
    delta=sum(parts[k] for k in work.BUDGET)
    initial=torch.ones(16,dtype=torch.double)
    field=delta.cumsum(1)+initial[:,None]
    fee=field*.01
    charge=(field+fee).float().cumsum(1)
    for h in (1,7,26):
        result=work.totals(parts,field,fee,initial,charge,h)
        assert max(result["relative_error"])<1.e-14
        expected=sum(torch.tensor(result[k],dtype=torch.double) for k in (*work.BUDGET,"initial","effort","accumulation"))
        torch.testing.assert_close(expected,charge[:,h-1].double(),atol=1.e-10,rtol=1.e-12)


def test_factor_recovery_and_both_ceiling_bits():
    from scripts.export_wave10_flux import levels,schedule
    p=dict(level=torch.ones(32,500,dtype=torch.int64),cap=torch.zeros(32,500,dtype=torch.bool),
           previous_cap=torch.zeros(32,500,dtype=torch.bool))
    p["level"][0,3]=128
    p["level"][0,9]=1024
    p["previous_cap"][0,3]=p["previous_cap"][0,9]=p["cap"][0,9]=True
    m=dict(hashes=work.hashes(p),steps=p["level"].sum(1).tolist(),max_level=p["level"].amax(1).tolist(),
           first_limit=[10]+[-1]*31,first_previous_limit=[4]+[-1]*31)
    for val,key in zip(levels(schedule(p),m),("level","previous_cap","cap")):
        assert torch.equal(p[key],torch.from_numpy(val))
    with pytest.raises(ValueError):
        levels(schedule(p),dict(m,first_limit=[1]*32))


def test_work_splits_match_paired_gain_and_exclude_no_failure():
    from scripts.summarize_wave10_flux import contribution,TERMS
    def arm(x):
        b={k:[0.,0.] for k in (*TERMS,*work.PARTS)}
        b.update(input=[x,0.],estimated=[x-1,0.],error=[2.,0.],motion=[-1.,0.])
        return dict(m=dict(pair_id="case",initial=[2.,1.],balance={"1":b},
                           by_horizon={"1":dict(raw_cost=[2+x,None],zero_cost=[2.,1.])}))
    t=contribution(arm(1.),arm(0.),1)
    assert t["gain"][0]==-50. and t["input"][0]==-50.
    assert not torch.isfinite(torch.tensor(t["gain"][1]))
    a,b=arm(1.),arm(0.)
    a["m"]["balance"]["1"]["motion"][0]=-2.
    with pytest.raises(ValueError):
        contribution(a,b,1)


def test_path_work_decomposition_and_panel_integrity():
    from itertools import product
    from scripts.audit_wave10_flux_signs import account, METHODS, MODES
    ledger = []
    for e, s, model, h in product(("jets", "turb"), ("drift", "multi_jump"), METHODS, (50, 200, 500)):
        for mode, seed, path in product(("zero",) if model == "zero" else MODES, METHODS[model], range(32)):
            r = dict(env=e, schedule=s, method=model, treatment=mode, seed=seed, path=path, h=h,
                     estimated=0., error=0., motion=0., input=0., drive=0., dissipation=0.,
                     nonlinear=0., rounding=0., accumulation=0., effort=0., gain=0.)
            if model != "zero":
                r.update(estimated=3., error=-1., motion=-4., input=-2., drive=4., gain=2.)
            ledger.append(r)
    summary = account(ledger)
    a = summary["jets", "drift", "ph", "base", 500]
    assert len(summary) == 228 and a["start_positive_integrated_negative"] == 96
    assert a["estimated_positive_start_negative"] == a["gain_negative"] == 0
    assert a["start"] == 2. and a["integrated"] == -2.
    assert summary["turb", "multi_jump", "linear", "fixed", 50]["n"] == 32
    with pytest.raises(ValueError, match="Repeated"):
        account([ledger[0], ledger[0]])
    for changed in ({"error": 0.}, {"gain": 0.}, {"input": float("nan")}):
        with pytest.raises(ValueError, match="does not close"):
            account([{**ledger[0], **changed}])
    with pytest.raises(ValueError, match="Missing"):
        account(ledger[1:])
