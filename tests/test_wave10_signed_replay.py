"""Only small artificial paths. These tests never draw a reserved start."""
from __future__ import annotations

import pytest
import torch

from scripts import run_wave10_signed_replay as reg, verify_wave10_frozen_phase as pure
from pde_wm import wave10_signed_replay as sig, wave10_parity as parity
from pde_wm.wave10.common import ident


def test_plan():
    configs=list(reg.tasks())
    assert len(configs)==len({c["experiment_id"] for c in configs})==64
    assert len({c['ds'] for c in configs})==32
    assert all(c["arms"]==list(sig.TAGS) and c["refine"]==[2,4] and c["n"]==256 for c in configs)
    assert not set(sig.EVALUATION).intersection(sig.ph.BLOCKS)


def test_rejects_overlapping_fields():
    previous={e:list(range(16384)) for e in sig.ph.TASKS}
    inputs=dict(initial="a",forcing="b",noise="c")
    banks={f"{e}_{ds}":dict(inputs=inputs,input_id=ident(inputs),seed=seed,
                            starts=list(range(16384+256*j,16384+256*(j+1))))
           for e in sig.ph.TASKS for j,(ds,seed) in enumerate(sig.EVALUATION.items())}
    reg.validate(previous,banks)
    next(iter(banks.values()))["starts"][3]=25
    with pytest.raises(ValueError,match="Overlapping"):
        reg.validate(previous,banks)


def test_exact_collective_effort_unequal_pathwise_donor():
    x=torch.arange(32).reshape(4,8).float()
    z,a,b,c,d=sig.assignments(x).chunk(5)
    assert (z==0).all() and torch.equal(a,x) and torch.equal(a,-b)
    assert torch.equal(c,-d) and torch.equal(c,x[[3,0,1,2]])
    assert sig.effort(a).sum().isclose(sig.effort(c).sum())
    assert not torch.equal(sig.effort(a),sig.effort(c))
    with pytest.raises(ValueError):
        sig.assignments(x[:1])


def test_independent_midpoint_identity():
    x=torch.randn((15,1,8,8),dtype=torch.float64)
    z,u,v,y,w=x.chunk(5)
    t=sig.midpoint(x)
    actual=.5*(sig.energy(torch.cat([u,y]))+sig.energy(torch.cat([v,w])))-sig.energy(z).repeat(2)
    torch.testing.assert_close(sum(t.values()),actual)
    d=torch.cat([z,z+u,z-u,z+v,z-v])
    assert sig.midpoint(d)["mid"].max()<1.e-28


@pytest.mark.parametrize("e",["jets","turb"])
def test_generator_never_observes_a_counterfactual(e):
    torch.set_num_threads(1)
    n,h=3,6
    g=torch.Generator().manual_seed(404)
    x=.1*torch.randn((n,1,64,64),generator=g)
    fp=torch.rand((n,h,3),generator=g)
    fp[:,:,2]+=.8
    noise=.02*torch.randn((n,h+1,sig.ph.metadata(e)["num_sensors"]),generator=g)
    net=pure.load_weights(pure.DEFAULT,e).float()
    series,_=sig.simulate(e,x,fp,noise,net,"cpu")
    parent,_,tags,_=parity.simulate(e,0,2,x,fp,noise,net,"cpu",False)
    for name,source in zip(sig.TAGS[:3],("zero","g0","reverse")):
        i,j=sig.TAGS.index(name),tags.index(source)
        for k in ("action","field","cost"):
            torch.testing.assert_close(series[2][k][i*n:i*n+n],parent[k][j*n:j*n+n],rtol=1.e-5,atol=1.e-6)
    assert torch.equal(series[2]["action"],series[4]["action"])
    assert (series[2]["action"]!=0.).any()
    from scripts.export_wave10_signed_replay import validate_trace
    receipt=validate_trace(series,n,h)
    assert receipt["sign_pairs"]==4*n*h and receipt["steps"]==n*10*h
    summary=sig.summary(series,e,42,dict(seed=909,input_id="synthetic"))
    assert len(summary["rows"])==10 and len(summary["geometry"])==4
    assert summary["clocks"]["2"]["period"]==summary["clocks"]["4"]["period"]
    assert summary["clocks"]["2"]["dt"]==2*summary["clocks"]["4"]["dt"]
    for ref in sig.SCHEMES:
        row=series[ref]
        z,a,b,c,d=row["field"].chunk(5)
        torch.testing.assert_close(.5*torch.cat([a+b,c+d])-z.repeat(2,1),
                                   row["mid"]+row["odd"]+row["cross"],rtol=5.e-5,atol=5.e-7)
    series[4]["action"][n,1,2]+=.01
    with pytest.raises(ValueError,match="command"):
        validate_trace(series,n,h)


def test_overlap_and_integer_thresholds():
    import numpy as np
    from scripts.summarize_wave10_signed_replay import together,signs
    x=np.arange(256)<26
    y=(np.arange(256)>=13)&(np.arange(256)<40)
    sizes=together(x,y,np.zeros(256,bool))
    assert sizes["intersection"]==13/256
    assert sizes["half"]==26/256 and sizes["quarter"]==27/256
    assert sum(sizes[k] for k in ("intersection","only_half","only_quarter","neither"))==1.
    votes=[dict(environment=e,source=v,dataset=d,win=int(i<(23 if e=="turb" else 22)),failed=0)
           for e in ("turb","jets") for v in sig.SOURCES for i,d in enumerate(sig.EVALUATION)]
    results=signs(votes)
    assert [r["passes"] for r in results]==[1,1,0,0]
    assert all((r["lower_simultaneous"]>.5)==bool(r["passes"]) for r in results)
    with pytest.raises(ValueError):
        signs(votes[:-1])

def test_integer_margin_has_strict_boundary_and_matches_inversion():
    from scripts.check_wave10_signed_replay import qualifies,tails
    a=100*(2**24-502)
    b=99*(2**24-3*502)
    assert not qualifies(a,b,0.) and qualifies(a,b-1,0.)
    assert not qualifies(a,0.,b) and not qualifies(0.,0.,0.)
    assert not qualifies(1.,.2,None)
    assert next(k for k in range(33) if tails(k)["passes"])==23
    assert next(k for k in range(33) if tails(k)["sensitivity_191"]<.05)==27


def test_artificial_complete_telemetry_and_intersection():
    from scripts import summarize_wave10_signed_replay as report, check_wave10_signed_replay as verify
    from scripts.export_wave10_signed_replay import validate_trace
    from pde_wm.wave10.public_arrays import pack, unpack
    torch.set_num_threads(1)
    # Fabricate quadratic energies and zero commands. This tests aggregation, not a PDE trajectory.
    n,h=sig.N,sig.H
    series={}
    for k in (2,4):
        energy=torch.ones(5*n,h)
        for j in (1,2):
            energy[j*n+(0 if k==2 else 13):j*n+26]=.75
        f=energy.chunk(5)
        st=torch.cat([f[1],f[3]])
        mid=st.sqrt()-1.
        r=dict(field=energy,action=torch.zeros((5*n,h,8)),cost=energy,effort=torch.zeros_like(energy),
               cumulative=energy.cumsum(dim=1),physical_flag=energy<0,module=torch.zeros_like(energy,dtype=torch.long),
               mid=mid.square(),odd=torch.zeros_like(st),cross=2.*mid)
        if k==2:
            r["readout_flag"]=st[:n]<0
        series[k]=r
    proof=validate_trace(series,n,h)
    c=next(reg.tasks())
    e=c["env"]
    _,_,design,_=parity.operators(e,0,2,"cpu",False)
    info=dict(seed=c["evaluation"],input_id="a"*64)
    m=sig.summary(series,e,c["ds"],info)
    m.update(design=design,bank=info,source=dict(rows=1200,state_id=c["checkpoint"],env=e,ds=42,seed=42,
             objective="load_filter",coverage="forcing",sensors="cosine_grid",taps=6,rank=2,
             noise_std=.03,n=2048,horizon=192,stream_id="1"*64))
    proof["trace_sha256"]="0"*64
    data=unpack(pack(dict(configuration=c,metrics=m,trace_validation=proof)))
    tables={k:[] for k in ("policy","paired","mechanism","overlap")}
    votes=[]
    report.process(data,tables,votes)
    assert len(tables["policy"])==50 and len(tables["mechanism"])==20
    assert [r["win"] for r in votes]==[1,0] and [r["successes"] for r in votes]==[13,0]
    assert verify.counts(m)==dict(own=(13,0),swap=(0,0))
    m["first_readout"][112]=125
    assert verify.counts(m)==dict(own=(13,1),swap=(0,1))
    m["rows"]["4_swap_minus"]["by_horizon"]["500"]["action_cost"][24]=.0001
    with pytest.raises(ValueError):
        verify.counts(m)
