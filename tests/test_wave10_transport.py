"""Oracle viscosity intervention tests on synthetic physical states only."""
import json
import math

import pytest
import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.wave10 import transport as tr
from pde_wm.wave10.bank import energy, effort
from pde_wm.wave10.physical import maps


@pytest.fixture(scope="module")
def data():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3418)
        pde = build_env("ns2d_turb_switch")
        x = pde.sample_initial_state(2, torch.device("cpu")) * .5
        f = torch.tensor([[[.5, .8, 1.], [2.4, 3.1, .83]], [[.27, .52, 1.2], [.35, .77, .9]]])
        by_hold = {h:tr.simulate(pde,x,f,100,h) for h in (1,2)}
        return pde, x, f, by_hold


def test_registration():
    cfg = list(tr.recipes("transport",("turb",),(42,202709),(101,103)))
    assert len(cfg)==len({c["experiment_id"] for c in cfg})==16
    assert sorted((c["ds"],c["reynolds"],c["initial_scale"],c["hold"]) for c in cfg)==sorted(
        (d,r,v,h) for d in (42,202709) for r in (100,1000) for v in (.5,1.) for h in (1,2))
    for c in cfg:
        assert c["kind"]=="transport" and c["device"]=="cuda" and c["n"]==64 and c["horizon"]==250
        assert "seed" not in c
    for env, ds in [(["ks"],[42]),(["turb"],[2]),(["turb"],[42,42])]:
        with pytest.raises(ValueError):
            list(tr.recipes("transport",env,ds,()))


def test_guards_precede_data_access():
    job=next(tr.recipes("transport",["turb"],[42],[]))
    cfg={k:v for k,v in job.items() if k not in ("kind","experiment_id","hypothesis")}
    for pair in (dict(ds=11),dict(reynolds=200),dict(initial_scale=2.),dict(hold=3),
                 dict(n=32),dict(horizon=251),dict(device="cpu"),dict(schedule="drift")):
        with pytest.raises(ValueError,match="Unregistered"):
            tr.run(None,**{**cfg,**pair})


@pytest.mark.parametrize("re",[100,1000])
def test_band_identity_is_parseval_and_matches_translation_average(re):
    g=torch.Generator().manual_seed(2)
    x=torch.randn(3,1,64,64,generator=g,dtype=torch.double)
    p=tr.bands(x,tr.frequency_table(64,re))
    torch.testing.assert_close(p[:,:5].sum(1),energy(x),rtol=1e-12,atol=1e-12)
    translated=sum(torch.roll(x,(16*j,-16*j),(-2,-1)) for j in range(4))/4
    torch.testing.assert_close(p[:,:3].sum(1),energy(translated),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(p[:,3:5].sum(1),energy(x-translated),rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize("ky,kx,index",[(4,0,0),(0,4,0),(1,1,1),(2,-2,2),(1,-1,3),(8,3,4)])
def test_axis_side_and_viscosity_weights(ky,kx,index):
    y,x=torch.meshgrid(torch.arange(64,dtype=torch.double)*math.pi/32,
                       torch.arange(64,dtype=torch.double)*math.pi/32,indexing="ij")
    field=torch.cos(ky*y+kx*x)[None,None]
    target=torch.zeros(6,dtype=torch.double)
    target[index]=.25
    target[-1]=.5*(ky*ky+kx*kx)/100.
    torch.testing.assert_close(tr.bands(field,tr.frequency_table(64,100))[0],target,atol=1e-13,rtol=1e-13)


def test_clock_and_frequency_invariant_arms(data):
    pde,x,fp,r=data
    n=len(x)
    fast,hf=r[1]
    slow,hs=r[2]
    assert pde.substeps==40 and hf==hs
    assert torch.equal(fast["action"][:,0],slow["action"][:,0])
    assert torch.equal(slow["action"][:,::2],slow["action"][:,1::2])
    assert not torch.equal(fast["action"][n:2*n,::2],fast["action"][n:2*n,1::2])
    for which in (0,4):
        s=slice(n*which,n*(which+1))
        for key in ("field","action","effort","band","viscous_rate","tick_saving","macro_saving"):
            assert torch.equal(fast[key][s],slow[key][s])
    assert torch.equal(fast["tick_saving"][:,::2],fast["macro_saving"][:,::2])
    assert torch.count_nonzero(fast["tick_saving"][:n])==0
    assert torch.count_nonzero(fast["macro_saving"][:n])==0
    assert (slow["residual_action_sq"][2*n:3*n].max()<1.e-10)
    assert (slow["residual_action_sq"][n:2*n].max()>1.e-7)
    # Equal action lengths at the identical first state. No assertion of
    # equal lengths along two diverging feedback trajectories.
    assert torch.allclose(fast["action"][2*n:3*n,0].norm(dim=1),fast["action"][3*n:4*n,0].norm(dim=1))


@pytest.mark.parametrize("hold",[1,2])
def test_unbatched_control_and_counterfactual_reference(data,hold):
    _,x,f,r=data
    n=len(x)
    pde=build_env("ns2d_turb_switch")
    q=maps(pde)[0]
    pde.substeps=20
    w=x.clone()
    cumulative=torch.zeros(n,dtype=torch.double)
    trace=r[hold][0]
    s=slice(n,2*n)
    for j in range(4):
        if j%hold==0:
            a=-.25*(w.flatten(1)@q).clamp(-1.2,1.2)
            # Independent group-average implementation of the projector.
            span=a.reshape(n,4,2).mean(1).repeat(1,4)
            norm=a*(span.norm(dim=-1,keepdim=True)/a.norm(dim=-1,keepdim=True))
        args=dict(param_override=100,forcing_params=f[:,j//2])
        z=torch.zeros_like(a)
        if j%2==0:
            macro=w
        free=pde.step(w,z,**args)
        macro=pde.step(macro,z,**args)
        actual=pde.step(w,a,**args)
        stage=energy(actual)+effort(a)
        cumulative+=.05*stage.double()
        for name,b in (("span",span),("norm",norm)):
            context=pde.step(w,b,**args)
            torch.testing.assert_close(trace["at_full_"+name][:,j],
                        (stage-energy(context)-effort(b)).double(),atol=1.e-5,rtol=1.e-5)
        torch.testing.assert_close(trace["cumulative"][s,j],cumulative,atol=1.e-5,rtol=1.e-5)
        torch.testing.assert_close(trace["action"][s,j],a,atol=1.e-5,rtol=1.e-5)
        torch.testing.assert_close(trace["tick_saving"][s,j],(energy(free)-stage).double(),atol=1.e-5,rtol=1.e-5)
        torch.testing.assert_close(trace["macro_saving"][s,j],(energy(macro)-stage).double(),atol=1.e-5,rtol=1.e-5)
        w=actual


def test_terminal_summaries_are_complete_and_use_integrated_cost(data):
    _,x,_,r=data
    track=r[2][0]
    rows=tr.summarize_paths(track,dict(input_id="inputs",eval_seed=9),len(x),"pair")
    assert set(rows)==set(tr.ARMS)
    for j,name in enumerate(tr.ARMS):
        row=rows[name]
        t=slice(j*len(x),(j+1)*len(x))
        raw=row["by_horizon"]["4"]
        assert raw["raw_cost"]==track["cumulative"][t,-1].tolist()
        assert raw["zero_cost"]==track["cumulative"][:len(x),-1].tolist()
        assert row["period"]==.05 and row["pde_substeps"]==20 and row["horizon"]==4
        assert ("at_full_span" in row["integrals"])==(name=="full")
        for mode in ("tick","macro"):
            sv=track[mode+"_saving"][t]
            contribution=track[mode+"_change"][t].sum(-1)-track["effort"][t]/tr.TICK
            torch.testing.assert_close(sv,contribution,atol=2.e-6,rtol=1.e-5)
    json.dumps(rows,allow_nan=False)


def test_failed_trajectory_kept_in_ledger(data):
    _,x,_,r=data
    trace={k:v.clone() for k,v in r[1][0].items()}
    i=len(x)
    trace["macro_saving"][i,1]=torch.nan
    trace["macro_bad"][i,1]=True
    trace["physical_flag"][i,2:]=True
    trace["module"][i,3]=7
    trace["cumulative"][i,3]=torch.inf
    rows=tr.summarize_paths(trace,dict(input_id="inputs",eval_seed=9),i,"pair")
    row=rows["full"]
    assert row["first_physical"]==[3,-1] and row["first_nonfinite"]==[4,-1]
    assert row["integrals"]["macro_saving"][0] is None
    assert row["integrals"]["first_macro_branch_bad"]==[2,-1]
    assert row["by_horizon"]["4"]["mean_gain"] is None
    assert row["by_horizon"]["4"]["n_nonfinite"]==1
    json.dumps(rows,allow_nan=False)


def test_factorial_effects_use_signed_differences():
    import numpy as np
    from scripts import summarize_wave10_transport as s
    v={}
    g=np.random.default_rng(132)
    common=g.standard_normal((2,1,64))
    for c in s.CELLS:
        r,a,f=(float(c[j]==i) for j,i in enumerate((1000,1.,1)))
        v[c]=dict(net=common+2*r+3*a+4*f+5*r*a+6*r*a*f)
    out=s.factorial(v)
    for k,expected in (("Re",6.),("strength",7.),("frequency",5.5),
                        ("Re_x_strength",8.),("strength_x_frequency",3.),
                        ("Re_x_strength_x_frequency",6.),("Re_at_sd3_dt0.05",13.)):
        np.testing.assert_allclose(out[k]["net"],expected)
    del v[s.CELLS[0]]
    with pytest.raises(ValueError):
        s.factorial(v)


def test_paired_means_with_missingness():
    import numpy as np
    from scripts import summarize_wave10_transport as s
    g=np.random.default_rng(9876)
    a=g.standard_normal((2,1,64))
    bad=a.copy()
    bad[0,0,2]=np.nan
    r=s.means(dict(a=a,b=-a,bad=bad),B=1000)
    np.testing.assert_allclose(r["a"]["ci95"],-np.array(r["b"]["ci95"])[::-1])
    assert r["bad"]["estimate"] is None and r["bad"]["ci95"] is None
    assert r["bad"]["by_dataset"][0] is None and r["bad"]["by_dataset"][1] is not None
    assert r["bad"]["invalid"]==1


def test_local_contrast_reconstructs_projection_effect():
    import numpy as np
    from scripts import summarize_wave10_transport as s
    from pde_wm.wave10.records import Panel
    def constant(v):
        return np.full((2,1,64),v,dtype=float)
    def panel(v):
        f=constant(0).astype(bool)
        return Panel((42,202709),(0,),("a","b"),constant(v),constant(20.),f,None,f,constant(0),constant(v))
    p={arm:panel(v) for arm,v in (("full",12.),("span",10.),("norm",11.))}
    x={a:dict(tick_saving=constant(1),macro_saving=constant(.5),
              **{"band_"+k:obj.J/5 for k in tr.BANDS}) for a,obj in p.items()}
    x["full"].update(at_full_norm=constant(.5),at_full_span=constant(-1.))
    d=s.decomposition(p,x,"span","full")
    np.testing.assert_allclose(d["net_pp"],10.)
    np.testing.assert_allclose(d["local_at_full_pp"],-5.)
    np.testing.assert_allclose(d["history_pp"],15.)
    np.testing.assert_allclose(d["parseval_residual_pp"],0.,atol=1.e-12)
    v=s.decomposition(p,x,"span","norm")
    np.testing.assert_allclose(v["local_at_full_pp"],-7.5)
    np.testing.assert_allclose(v["history_pp"],12.5)
    p["norm"].J0[1,0,1]=.1
    with pytest.raises(ValueError):
        s.decomposition(p,x,"span","norm")


def analytic_ledger():
    """Minimal in-memory ledger exercising every layout and all 500-tick endpoints."""
    from scripts import summarize_wave10_transport as s
    rows={}
    for cell in s.CELLS:
        re,scale,hold=cell
        for d in tr.DATASETS:
            init=f"start-{d}-1.0"
            forcing=f"force-{d}"
            bank=f"bank-{d}"
            start=f"start-{d}-{scale}"
            geom=s.digest(dict(controller="map",tick=.05,dt=.0025,n=64,duration=25.))
            root=s.digest(dict(input=bank,start=init,forcing=forcing,geometry=geom))
            pair=s.digest(dict(base=root,re=re,initial=start,zero="zero",hold=hold))
            scores={}
            for arm in tr.ARMS:
                value={"zero":10.,"full":8.,"span":6.,"norm":7.,"load":9.}[arm]
                tables={}
                for h in s.TIMES:
                    tables[str(h)]=dict(n=64,raw_cost=[value*h/500]*64,state_cost=[value*h/500]*64,
                                        zero_cost=[10.*h/500]*64,gain=[100.-10*value]*64,action_cost=[0.]*64)
                aux=dict(tick_saving=[.3]*64,macro_saving=[.4]*64,first_tick_branch_bad=[-1]*64,
                         first_macro_branch_bad=[-1]*64,**{"band_"+k:[value/5]*64 for k in tr.BANDS})
                for tag,z in (("tick",.3),("macro",.4)):
                    aux.update({f"{tag}_change_{k}":[z/5]*64 for k in tr.BANDS})
                if arm=="full":
                    aux.update(at_full_span=[-1.]*64,at_full_norm=[-.5]*64,first_at_full_span_bad=[-1]*64,
                               first_at_full_norm_bad=[-1]*64)
                scores[arm]=dict(n=64,offset=0,horizon=500,period=.05,pde_dt=.0025,pde_substeps=20,
                                 input_id=bank,pair_id=pair,evaluation_seed=740000+d,first_module=[0]*64,
                                 first_latent=None,first_physical=[-1]*64,first_nonfinite=[-1]*64,
                                 by_horizon=tables,integrals=aux,action_sha256=arm,action_norm=0.,
                                 action_change=0.,saturation=0.)
            m=dict(duration=25.,score_period=.05,updates=500//hold,evaluation_seed=740000+d,input_id=bank,
                   controller_id="map",geometry_id=geom,unscaled_id=init,forcing_id=forcing,initial_id=start,
                   pair_id=pair,zero_id="zero",base_id=root,rows=scores,device_name="test")
            rows[cell,d]=dict(metrics=m,git_commit="synthetic",source_sha256="synthetic",experiment_id=str((cell,d)),
                              card=hold,node="test",runtime=.1)
    return rows


def test_full_reconstruction_and_tamper_detection(tmp_path):
    from scripts import summarize_wave10_transport as s
    rows=analytic_ledger()
    info,table=s.compute(rows,B=8)
    assert len(table)==80
    assert info["checks"]["matched_frequency_controls"]==16
    assert info["factorial"]["span_vs_full"]["balanced"]["net_pp"]["estimate"]==20.
    assert info["factorial"]["span_vs_full"]["Re"]["net_pp"]["estimate"]==0.
    assert info["factorial"]["span_vs_full"]["frequency"]["net_pp"]["estimate"]==0.
    s.save(tmp_path,info,table)
    assert (tmp_path/"transport.png").stat().st_size>10000
    r=rows[s.CELLS[0],42]["metrics"]
    r["rows"]["load"]["action_sha256"]="changed"
    with pytest.raises(ValueError,match="invariant"):
        s.validate(rows)
    r["rows"]["load"]["action_sha256"]="load"
    r["duration"]=20.
    with pytest.raises(ValueError,match="time"):
        s.validate(rows)


def test_sign_and_untreated_audit():
    from scripts import summarize_wave10_transport as s
    rows=analytic_ledger()
    audit=s.validate(rows)
    assert len(audit["audit_pairs"])==8
    assert sum(audit["invalid_branch_trajectories"].values())==0
    m=rows[s.CELLS[0],42]["metrics"]["rows"]
    g=m["span"]["by_horizon"]["200"]["gain"]
    g[0]*=-1
    with pytest.raises(ValueError,match="sign"):
        s.validate(rows)
    g[0]*=-1
    m["zero"]["action_norm"]=1.
    with pytest.raises(ValueError,match="untreated"):
        s.validate(rows)
    m["span"]["integrals"]["macro_saving"][0]*=-1
    with pytest.raises(ValueError,match="local"):
        s.panel(rows,s.CELLS[0],"span")
