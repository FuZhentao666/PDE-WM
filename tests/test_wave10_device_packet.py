"""Behavior of the offline platform reader on deliberately inconsistent endpoints."""
from itertools import product

import numpy as np
import pytest

from paper.wave10.review import audit,devices as d
from scripts import build_wave10_supplement as bundle


def panel():
    x=np.full((2,32,5,256,4),-1.)
    x[...,0]=11.
    x[:,:,0,:,0]=10.
    x[:,:,1,:,0]=9.
    return x


def tally(x):
    scores=np.ones((2,32,256))
    hashes=np.zeros((2,32,5,32),dtype=np.uint8)
    hashes[1,1,2,19]=8
    samples=np.random.default_rng(19).integers(0,32,size=(50,32))
    return d.tally("ks",x,scores,hashes,samples)


def test_costs_failures_and_votes():
    x=panel()
    x[1,6:,1,0,2]=500
    x[1,6,3,2,0]=np.nan
    x[0,8,2,3,3]=5
    x[1,8,2,3,3]=1
    x[0,:,1,:129,0]=11.
    x[1,:,1,:128,0]=11.
    (blocks,arms,summaries,changes),votes=tally(x)
    assert (len(blocks),len(arms),len(votes))==(160,160,5)
    assert sum(votes[-1][4:])==32 and sum(votes[0][4:])==0
    first,second,third,_,last=summaries
    assert first["cpu_wins"]==0  # Half the starts improve by exactly as much as the rest lose.
    assert second["gpu_wins"]==31 and second["cpu_wins"]==6 and second["threshold_changed"]==1
    assert third["delta"] is None and np.isnan(third["cpu_mean"])
    assert last["cpu_wins"]==0 and last["gpu_only"]==32 and last["sign_changed"]==32
    assert changes[2]["identical_actions"]==31 and changes[2]["first_latent_changed"]==1
    assert changes[2]["first_latent_new"]==changes[2]["first_latent_lost"]==0


@pytest.mark.parametrize("k,value",[(1,0),(2,501),(3,1.5),(0,-1.),(0,np.inf)])
def test_alarm_and_endpoint_encoding(k,value):
    x=panel()
    x[1,0,3,4,k]=value
    with pytest.raises(ValueError):
        tally(x)


def test_no_sign_tolerance():
    p={f"cut_jets_{i}":np.zeros((32,256,4)) for i in (0,10,20,50,100,200,250,500)}
    saved=np.zeros((32,256))
    assert d.check_local(saved,p,"jets")==0.
    saved[0,0]=1.e-18
    with pytest.raises(ValueError,match="savings"):
        d.check_local(saved,p,"jets")


def test_votes_link_and_column_check(tmp_path):
    (tmp_path/"devices").mkdir()
    intro="family,environment,event_or_left,right,"+",".join(f"block_{i}" for i in range(32))+"\n"
    rows=[",".join(row) for e,(u,v) in product(d.ENVS,[("contrast",k) for k in ("zero","state","direct","fir")]+
                                           [("reversal","majority")])
          for row in [("replication",e,u,v,*(["0"]*32))]]
    s=intro+"\n".join(rows)+"\n"
    (tmp_path/"ballots.csv").write_text(s,encoding="ascii")
    p=tmp_path/"devices/original.csv"
    p.write_text(s,encoding="ascii")
    assert audit.device_link(tmp_path)==480
    p.write_text(s.replace("majority,0","majority,1",1),encoding="ascii")
    with pytest.raises(ValueError,match="disagreement"):
        audit.device_link(tmp_path)


def test_match_does_not_round_an_event(tmp_path):
    p=tmp_path/"base.csv"
    p.write_bytes(b"environment,estimate,win,empty\nks,2.00000000001,0,\n")
    table=[dict(environment="ks",estimate=2.,win=0,empty=float("nan"))]
    d.match(table,p,tmp_path/"good.csv")
    table[0]["win"]=1
    with pytest.raises(ValueError,match="Mismatch"):
        d.match(table,p,tmp_path/"bad.csv")


def test_portable_device_sources():
    for filename in ("devices.py","DEVICES.md"):
        bundle.clean_text(filename,(bundle.SOURCE/filename).read_bytes())
