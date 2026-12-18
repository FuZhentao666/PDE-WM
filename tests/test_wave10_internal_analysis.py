"""Only synthetic paths and the public recipes are used here."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from pde_wm.wave10 import internal_study as plan
from scripts import summarize_wave10_internal as analysis


def test_complete_census_includes_all_primary_comparisons():
    panels,axes,entries=analysis.catalog()
    assert (len(panels),len(axes),len(entries))==(64,823,31153)
    assert sum(len(analysis.horizons(k)) for k in axes)==2114
    assert len(analysis.primary_keys())==12
    for e,ref,method,comparison in analysis.primary_keys():
        a,b=[x.rsplit("/",1)[0] for x in (method,comparison)]
        assert a.startswith(analysis.primary_key(e)+"/contrast_extended_")
        assert axes[a]==(plan.DATA_SEEDS,plan.SEEDS)
        assert axes[b]==(plan.DATA_SEEDS,(42,) if ref in ("zero","fir") else plan.SEEDS)
        assert (a.split("/")[-1],b.split("/")[-1]) in analysis.core_pairs(e,panels[analysis.primary_key(e)])
    for key in axes:
        if key.endswith("linear_subspace_state"):
            assert axes[key][1]==plan.SEEDS
        if "/cosine_grid/load_filter" in key:
            assert axes[key]==(plan.DATA_SEEDS[:3],(42,))
        if "/drift/r1_x2/" in key:
            assert axes[key][0]==plan.DATA_SEEDS[:3]
        if "/drift/r1_x1/bw/" in key and key.split("/")[4] in ("default","task_grid"):
            assert axes[key][0]==plan.DATA_SEEDS


def test_conditional_intervals_with_missing_costs():
    a=np.broadcast_to(np.arange(5.)[:,None,None],(5,8,256)).copy()
    r=analysis.sensitivity(a)
    assert r["range_leave_one_out"]==[1.5,2.5]
    assert r["conditional_t4"]==pytest.approx([2.-2.7764451051977987/np.sqrt(2),2.+2.7764451051977987/np.sqrt(2)])
    a[1,0,203]=np.nan
    r=analysis.sensitivity(a)
    assert r["range_leave_one_out"]==[None,None] and r["conditional_t4"]==[None,None]
    assert r["leave_one_out"][1]==2.25
    d=analysis.crossed_metrics(dict(all=a,mask=~np.isfinite(a)),101)
    assert d["all"]["invalid"]==1 and d["all"]["estimate"] is None
    assert d["mask"]["estimate"]==1/10240
    with pytest.raises(ValueError,match="complete crossed"):
        analysis.sensitivity(a[:4])


def test_no_latent_alarm_after_withdrawal():
    source=dict(first_nonfinite=[37,-1,-1,101],first_latent=[36,50,51,-1])
    replay=dict(first_nonfinite=[150,51,-1,150],first_latent=None)
    raw=dict(x=dict(configuration=dict(kind="panel"),metrics=dict(rows=dict(c=source))),
             y=dict(configuration=dict(kind="switch",source="x",target="c",n=4,horizon=500),
                    metrics=dict(rows={str(i):deepcopy(replay) for i in (0,50,500)})))
    analysis.prefix_events(raw)
    rows=raw["y"]["metrics"]["rows"]
    assert rows["0"]["first_latent"] is None
    assert rows["50"]["first_latent"]==[36,50,-1,-1]
    assert rows["50"]["first_nonfinite"]==[37,51,-1,150]
    assert rows["500"]["first_nonfinite"]==[37,51,-1,101]
    assert source["first_nonfinite"]==[37,-1,-1,101]


def test_alarm_union_uses_unique_starts():
    gain=np.ones((5,8,256))
    physical=np.zeros_like(gain,dtype=bool)
    numerical=physical.copy()
    gain[1,0,17]=np.nan
    physical[1,:,17]=True
    numerical[1,1,16]=True
    p=SimpleNamespace(gain=gain,latent=None,physical=physical,numerical=numerical)
    assert analysis.failures(p).sum()==9 and analysis.failures(p).any(1).sum()==2
    p.latent=physical.copy()
    p.latent[0,1,16]=True
    assert analysis.failures(p).any(1).sum()==3


def test_calibration_breaks_are_visible():
    cfg=dict(kind="eval",method="ph",env="jets",ds=10,sensors="cosine_grid",offset=0)
    model=dict(sensors="cosine_grid",coordinates="true",training_ds=10,C="c",R="r",K="k",
               noise_id="n",mask_id="m",measurement_std=.02)
    x=dict(configuration=cfg,metrics=dict(input_id="i",measurement_model=model))
    y=deepcopy(x)
    y["configuration"]["method"]="linear"
    assert analysis.calibrated_sites(dict(x=x,y=y))["unique_protocols"]==1
    for key in ("noise_id","mask_id","K","C","R","coordinates","training_ds"):
        wrong=deepcopy(y)
        wrong["metrics"]["measurement_model"][key]="different"
        with pytest.raises(ValueError):
            analysis.calibrated_sites(dict(x=x,y=wrong))
