"""Synthetic algebra and all-assignment integrity for the paired separation audit."""
from copy import deepcopy

import numpy as np
import pytest

from pde_wm import wave10_separation_ledger as s
from scripts import export_wave10_separation as export, summarize_wave10_separation as compute


def trajectory(b=.5,delta=.125,h=6,k=1,n=2):
    y=np.full((k,n,h),1.+b)
    y[...,0]=1.
    z=np.ones((n,h))
    x=y-delta
    B=(y-z)**2/2
    D=(x-z)**2/2
    prev=np.zeros_like(D)
    prev[...,1:]=D[...,:-1]
    return dict(zero=z*z/2,free=y*y/2,paid_field=x*x/2,pulse=(x-y)**2/2,
                after=D,before=B,alignment=z*(y-z),transport=B-prev*.99,viscous=-prev*.01,
                effort=np.full_like(x,.01*delta**2))


def clean(k=1,n=2):
    return {k0:np.zeros((k,n),bool) for k0 in ("numerical","physical","latent")}


def test_nonexpansive_check_fails_at_a_known_time():
    record=s.compute(trajectory(),clean(),6)
    assert (record["first_stage"]==2).all()
    assert (record["first_loss"]==2).all()
    assert (record["first_guard"]==2).all()
    assert (record["periods_guarded"]==5).all()
    assert (record["net"]>0).all() and (record["saving"]>0).all()
    facts=s.events(record,1)
    assert facts["lost"].all() and facts["loss_same"].all()
    assert not facts["aggregate_contracts"].any()
    assert not facts["applicable"].any()


def test_nonzero_residual_guard():
    a=trajectory()
    a["transport"][:]=0.
    r=s.compute(a,clean(),6)
    assert (r["first_guard"]==-1).all() and (r["first_growth"]==2).all()
    f=s.events(r,1)
    assert f["lost_no_guard"].all() and f["loss_alone"].all()


def test_aggregate_and_zero():
    good=s.compute(trajectory(-.125),clean(),6)
    assert s.events(good,1)["applicable"].all()
    assert s.events(good,1)["useful"].all()
    assert not s.events(good,.5)["applicable"].any()
    empty=s.compute(trajectory(0.,0.),clean(),6)
    assert s.bound(empty,1)["coincident"].all()
    assert (s.bound(empty,1)["factor"]==1).all()
    assert np.isnan(s.bound(empty,1)["price"]).all()


def test_bad_trajectories():
    f=clean()
    f["numerical"][0,0]=True
    f["physical"][0,1]=True
    v=trajectory()
    v["free"][0,0,-1]=np.nan
    ledger=s.compute(v,f,6)
    assert ledger["unavailable"].tolist()==[[True,False]]
    events=s.events(ledger,1)
    assert events["lost"].tolist()==[[False,True]]
    assert events["alarm"].all()
    assert np.isnan(ledger["reference"][0,0]) and ledger["first_loss"][0,0]==-2


@pytest.mark.parametrize("key",["distance_error","first_stage","periods_guarded","lost","separation","net"])
def test_tamper(key):
    r=s.compute(trajectory(),clean(),6)
    r[key][0,0] = False if key=="lost" else -111
    with pytest.raises(ValueError):
        s.validate(r,1,2,6)


def test_reference():
    data=s.compute(trajectory(),clean(),6)
    labels=["zero","x"]
    one=dict(physical=[-1,-1],latent=[-1,-1],numerical=[-1,-1],by_horizon={"6":{"cost":[3.,3.]}})
    arm=deepcopy(one)
    a=arm["by_horizon"]["6"]
    for name,key in (("cost","charge"),("instant","saving"),("fee","effort")):
        a[name]=data[key][0].tolist()
    a["base"]=(data["effort"]+data["pulse"])[0].tolist()
    meta=dict(rows=dict(zero=one,x=arm))
    s.validate_parent(data,meta,labels,2,6)
    a["instant"][1] += 1.e-4
    with pytest.raises(ValueError):
        s.validate_parent(data,meta,labels,2,6)


def test_all_starts(tmp_path):
    assert export.worker.version()==export.SOURCE
    x=trajectory(h=500,k=8,n=16)
    one=s.compute(x,clean(8,16))
    data={k:np.broadcast_to(v,(192,*v.shape)) for k,v in one.items()}
    idx={k:np.stack([v[...,:1,:]]*6) for k,v in x.items()}
    p=tmp_path/"events.npz"
    export.write(p,data,idx)
    raw=export.read(p)
    jobs=[dict(configuration=r) for r in export.worker.registry.tasks()]
    info=dict(commit=export.PIN,periods=12288000,jobs=[dict(checks=200000,seconds=1.,method="paired")]*192)
    tables,meta=compute.summary(jobs,raw,info,bootstrap=5)
    assert len(tables["counts"])==48 and meta["exact_checks"]==38400000
    assert all(v["lost"]==512 and v["first_guard_median"]==2 for v in tables["counts"])
    assert all(v["mean"]==1 and v["ci_low"]==1 for v in tables["paired"] if v["metric"]=="lost")
    import json
    from scripts.wave10_report_followups import separation
    folder=tmp_path/"separation"
    folder.mkdir()
    for table,records in tables.items():
        compute.write_csv(folder/(table+".csv"),records)
    (folder/"validation.json").write_text(json.dumps(meta),encoding="ascii")
    assert "38,400,000" in separation(tmp_path)
    from paper.wave10.review import distances
    batch,series=distances.read(p)
    assert distances.examples(batch,series)==48
    check=list(distances.estimates(batch,5))
    distances.compare(folder/"paired.csv",check)
    series["free"][0,0,0,0]+=.25
    with pytest.raises(ValueError):
        distances.examples(batch,series)
    idx["free"][0,0,0,0]+=1.
    with pytest.raises(ValueError):
        export.check_examples(idx,raw)


def test_distance_reader_uses_parent_alarms(tmp_path):
    from paper.wave10.review import distances as review
    from scripts.wave10_review_storage import write_arrays,write_packet
    record=s.compute(trajectory(-.125,h=500,k=8,n=16),clean(8,16))
    summary={k:np.broadcast_to(v,(3,32,2,8,16)).copy() for k,v in record.items()}
    results=review.measures({k:v[0,:,0,2] for k,v in summary.items()},True)
    assert results["useful"].all()
    data={}
    for e in review.TASKS:
        for rule in ("zero",*review.RULES):
            key="margin_"+e+"_"+rule
            paths=np.zeros((32,3,5,16,4))
            paths[:,:,4,:,0]=record["reference" if rule=="zero" else "charge"][0]
            paths[:,:,4,:,1]=record["effort"][0]
            paths[:,:,4,:,2]=record["saving"][0]
            paths[:,:,4,:,3]=(record["effort"]+record["pulse"])[0]
            data[key+"_path"]=paths
            data[key+"_time"]=np.full((32,3,16,3),-1)
    data["margin_turb_zero_time"][2,1,3,2]=133
    src=tmp_path/"observations"
    src.mkdir()
    write_arrays(src/"starts.npz",data)
    path=tmp_path/"interventions.zip"
    write_packet(src,path)
    with pytest.raises(ValueError,match="alarm"):
        review.matched(summary,path)
    summary["latent"][1,2,1,:,3]=True
    assert review.matched(summary,path)==24576
    summary["pulse"][0,0,0,0,0]+=1
    with pytest.raises(ValueError,match="pulse"):
        review.matched(summary,path)


def test_distance_reader_censored_and_missing():
    from paper.wave10.review import distances as review
    flags=clean(1,3)
    flags["numerical"][0,-1]=True
    sample=trajectory(0.,0.,h=500,n=3)
    sample["free"][0,2,-1]=np.nan
    book=s.compute(sample,flags)
    stats=review.measures(book,True)
    assert stats["loss_neither"].tolist()==[[True,True,False]]
    assert stats["unavailable"].tolist()==[[False,False,True]]
    assert np.isnan(stats["net_pct"].mean())
    book["first_guard"][0,2]=-1
    with pytest.raises(ValueError,match="range"):
        review.measures(book,True)
