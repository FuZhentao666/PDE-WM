"""Blind, synthetic protocol tests. No observed independent efficacy records."""
import numpy as np
import pytest

from scripts import summarize_wave10_ks_blocks as s
from scripts import check_wave10_ks_signs as audit
from scripts import check_wave10_joint_family as pool
from pde_wm.wave10.public_arrays import pack
from pde_wm.wave10.study import write_csv


def example():
    names = {*s.SIMPLE,*map(s.ex.name,s.CONTROLS)}
    def state(gain,first,history,grad=None):
        return dict(gain=np.full(4,gain,float),failure=np.zeros(4,bool),
                    metrics=dict(first=first,history=history,gradient=grad))
    bank = {k:state(0,0,0) for k in names}
    for model,obs in s.DIRECTIONS:
        for q in (-4,-3):
            bank[s.key(model,obs,"whole",q)] = state(1 if q==-4 else 4,1,1,2 if q==-4 else 1)
            bank[s.key(model,obs,"carry",q)] = state(3,2,2)
        bank[s.key(model,obs,"zero")] = state(3,2,2)
        if model=="linear":
            bank[s.key(model,obs,"carry",-3,-4)] = state(5,2,2)
    for k in (s.ordinary(1),s.ordinary(1,-4)):
        bank[k] = state(2,1,1)
    bank["fir"] = state(8,None,None)
    return bank


def independent(bank):
    gains,errors,gradients = {},{},{}
    for k in ("zero","fir",*s.CONTROLS):
        entry = bank[k if isinstance(k,str) else s.ex.name(k)]
        m = entry["metrics"]
        gains[k] = entry["gain"].tolist(),set(np.flatnonzero(entry["failure"]).tolist())
        errors[k] = (m["first"],m["history"])
        gradients[k] = m["gradient"]
    return audit.recount(gains,errors,gradients)


def compare(bank):
    official = list(s.events(*s.plan.BLOCKS[0],bank))
    independent_result = independent(bank)
    for row in official:
        key = tuple(row[k] for k in s.TAGS)
        alarms,finite,win,margins = independent_result[key]
        assert (alarms,finite,win)==(row["alarms"],row["finite"],row["win"])
        assert margins==tuple(row[f"margin{j+1}"] for j in range(len(margins)))
    return [k for k,(_,_,success,_) in independent_result.items() if not success]


def test_conjunction_ties_and_refit():
    b = example()
    assert compare(b)==[]
    c = b[s.key("ph","contrast","carry")]
    c["metrics"]["first"] = 1.
    assert compare(b)==[("reversal","ph","contrast","carry")]
    c["metrics"]["first"] = 2.
    b[s.key("linear","state","whole",-3)]["metrics"]["gradient"] = None
    assert compare(b)==[("planning","linear","state","only")]
    b[s.key("ph","state","carry",-3)]["gain"][:] = 2.
    assert ("refit","ph","state","joint") in compare(b)
    # A large negative D fails contraction even when the signed change is negative.
    b[s.key("ph","state","carry",-3)]["gain"][:] = -8.
    assert ("refit","ph","state","joint") in compare(b)


def test_veto_is_event_specific_and_zero_is_shared():
    b = example()
    b[s.key("gru","contrast","oracle")]["failure"][2] = True
    assert compare(b)==[("fir","all","contrast","oracle")]
    b["zero"]["failure"][0] = True
    assert len(compare(b))==32
    b = example()
    b[s.key("linear","state","whole")]["gain"][1] = np.nan
    assert set(compare(b))=={("reversal","linear","state","carry"),("reversal","linear","state","zero"),
                            ("planning","linear","state","only"),("refit","linear","state","joint")}


def test_public_reader_and_timing():
    cost = [0.,1.,None,2.]*64
    table = dict(n=256,raw_cost=cost,state_cost=cost,zero_cost=[2.]*256,action_cost=[0.]*256,
                 gain=[100.,50.,None,0.]*64)
    m = dict(pair_id="x",first_physical=[-1]*256,first_latent=[-1]*256,first_nonfinite=[-1]*256,
             by_horizon={"500":table})
    m["first_nonfinite"][0]=500
    record = pack(dict(metrics=m))
    gain,alarms = audit.attributes(record["metrics"],audit.decoder(record),[2.]*256,"x")
    assert gain==table["gain"] and alarms=={0,*range(2,256,4)}
    assert np.isclose(s.result(m,500)["metrics"]["failure"],65/256)
    with pytest.raises(ValueError):
        s.onset([0]+[-1]*255)
    with pytest.raises(ValueError):
        audit.attributes(record["metrics"],audit.decoder(record),[2.]*256,"changed")


@pytest.mark.parametrize("wins",[0,24,25,26,27,32])
def test_both_independent_recounts(tmp_path,wins):
    b = example()
    votes,all_blocks = [],[]
    for j,(d,t) in enumerate(s.plan.BLOCKS):
        b["zero"]["failure"][0] = j>=wins
        votes.extend(s.events(d,t,b))
        all_blocks.append((d,independent(b)))
    tests = list(s.decisions(votes))
    write_csv(tmp_path/"events.csv",votes)
    write_csv(tmp_path/"sign_tests.csv",tests)
    assert all(r["wins"]==wins for r in tests)
    assert audit.tables(tmp_path,all_blocks)==dict(events=1024,tests=32,passed=32*int(wins>=25),retained=32*int(wins>=27))
    assert pool.exact(wins,187)[3]==int(wins>=27)
    votes[0]["win"] = 1-votes[0]["win"]
    write_csv(tmp_path/"events.csv",votes)
    with pytest.raises(ValueError,match="disagrees"):
        audit.tables(tmp_path,all_blocks)
    with pytest.raises(ValueError,match="Missing block"):
        list(s.decisions(votes[:-1]))


def test_contrasts_and_policy_registration():
    keys = {*s.SIMPLE,*map(s.ex.name,s.CONTROLS)}
    pairs = list(s.matches())
    assert len(keys)==83
    assert len(set(frozenset(x) for x in pairs))==len(pairs)
    assert set(x for xy in pairs for x in xy)==keys
    assert all((arm,"zero") in pairs for arm in keys if arm!="zero")
    assert s.release.read(s.plan.LOCK)["config_sha256"]==audit.ASSIGNMENT
    assert s.plan.BLOCKS==tuple(audit.PAIRS.items())


def test_directional_error_checks_both_projections_and_action_cross_terms():
    import torch
    gen = torch.Generator().manual_seed(12)
    rnd = lambda *shape:torch.randn(*shape,dtype=torch.float64,generator=gen)
    sub = torch.linalg.qr(rnd(32,8))[0]
    src = dict(physical=rnd(256,48,32),projection=sub@sub.T,truth=rnd(256,32))
    src["-4"] = rnd(48,32)
    estimates = rnd(256,32)
    values = s.release.directional(estimates,-4,src)
    trial = dict(directional=values,configuration=dict(arm=["linear","state","whole",-4,-4]))
    result = s.directional(1,2,trial)
    diff = (src["physical"]-src["-4"]) @ (estimates-src["truth"]).unsqueeze(-1)
    assert np.isclose(result["full_gap"],diff.square().sum()/256)
    values["inside_gap"][9]+=1.
    with pytest.raises(ValueError,match="polarization"):
        s.directional(1,2,trial)
