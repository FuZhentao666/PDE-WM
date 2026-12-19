"""Cross-check independent numerical and ballot handling in the review packet."""
import csv

import numpy as np
import pytest

from paper.wave10.review import seeds as s, audit
from pde_wm.wave10_batch_stats import estimate, path_metrics
from scripts import summarize_wave10_dev_streams as dev


def test_epoch_schedule_and_both_tail_conventions():
    s.verify_schedule()
    a=np.zeros((32,256,10))
    a[...,7:]=-1
    a[...,1]=a[...,3]=100
    a[...,0]=np.random.default_rng(7).uniform(0,140,(32,256))
    a[0,4,7]=8
    a[1,5,8]=32
    a[2,1,9]=15
    a[3,6,4]=1
    a[4,7,0]=np.nan
    costs,base,flags=s.unpack(a)
    m,x=s.evaluate(*costs[0],base,flags)
    for i in range(5):
        v=a[i]
        target=path_metrics(v[:,0],v[:,1],physical=v[:,7]>0,numerical=v[:,8]>0,
                            latent=v[:,9]>0,other=v[:,4]>0)
        for key in m:
            if key=="common":
                assert m[key][i]==int(i!=2)/256
            elif target["metrics"][key] is None:
                assert np.isnan(m[key][i])
            else:
                assert m[key][i]==pytest.approx(target["metrics"][key])
    assert x.shape==(32,256,3)
    a[0,0,8]=0
    with pytest.raises(ValueError,match="time"):
        s.unpack(a)


def test_interval_agreement_and_incomplete_pairs():
    v=np.arange(32,dtype=float)
    u=v**2/100
    for ids in (s.AFFECTED,list(range(32))):
        for name,missing,p,lo,hi in s.resample(v,u,ids):
            a=dict(original=v,revised=u,change=u-v)[name]
            target=estimate(a[ids])
            assert not missing
            assert (p,lo,hi)==pytest.approx([target[k] for k in ("mean","ci_low","ci_high")])
    u[s.AFFECTED[0]]=np.nan
    for name,count,y,_,_ in s.resample(v,u,s.AFFECTED):
        assert count==int(name!="original") and bool(np.isfinite(y))==(name=="original")


def test_development_pair_and_missing_tail():
    z=np.ones((32,5))
    x=np.ones((32,9))
    x[:,5:8]=-1
    x[:,0]=np.linspace(.5,1.2,32)
    x[1,6]=2
    x[3,7]=21
    ix,_=dev.starts(41)
    f,r=s.development_row(x,z[:,0],20,np.vstack((np.arange(32),ix)))
    assert f["alarm"].sum()==1 and f["latent"].sum()==1
    assert r["gain"][0]==pytest.approx(15.)
    assert r["worst10"][0]==pytest.approx(np.sort((1-x[:,0])*100)[:4].mean())
    x[2,0]=np.nan
    f,r=s.development_row(x,z[:,0],20,np.vstack((np.arange(32),ix)))
    assert np.isnan(r["worst10"]).all() and f["failure"].sum()==2


def test_ballot_linkage(tmp_path):
    (tmp_path/"seeds").mkdir()
    def write(changed):
        for key in ("original","block"):
            path="ballots.csv" if key=="block" else "seeds/votes.csv"
            with (tmp_path/path).open("w",newline="",encoding="ascii") as file:
                w=csv.writer(file)
                fields=["family","environment","event_or_left","right"] if key=="block" else ["env","first","second"]
                w.writerow([*fields,*[f"{key}_{j}" for j in range(32)]])
                for i in range(54):
                    before=["cg_blocks"] if key=="block" else []
                    w.writerow([*before,"e",i,"y",*[int(changed and i==1 and j==2 and key=="original")
                                                  for j in range(32)]])
    write(False)
    assert audit.seed_link(tmp_path)==1728
    write(True)
    with pytest.raises(ValueError,match="diverge"):
        audit.seed_link(tmp_path)


def test_actual_epoch_and_development_stream_routing():
    orders=np.empty((3,8,4,60),int)
    for j,t in enumerate(s.CHANGED):
        orders[:,j]=[200000000+t*1000+i for i in range(1,60)]+[110000+t]
    inputs=np.zeros((3,32,3,32),np.uint8)
    inputs[1,:15,1,3]=1
    inputs[2,17:,0,2]=1
    inputs[2,17:,2,0]=2
    s.receipts(orders,inputs)
    inputs[2,20,1,3]=4
    with pytest.raises(ValueError,match="Unintended"):
        s.receipts(orders,inputs)
    orders[2,7,0,59]+=1
    with pytest.raises(ValueError,match="seed"):
        s.receipts(orders,inputs)
