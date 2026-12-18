import numpy as np
import pytest
from scripts import summarize_wave10_return as a


def cell(value,excess=0,held=0):
    gain=np.full(256,float(value))
    ix=np.arange(len(gain))
    x=ix<excess
    raw=1.-gain/100.
    flags=dict(ordinary=ix<0,excess=x,any_event=x.copy(),held_before_excess=x&(ix<held))
    return a.Arm(gain,raw,np.ones_like(gain),raw,0.*raw,flags)


def perfect():
    votes={s:{k:cell(0. if k=="zero" else 1.) for k in a.study.keys(s)} for s in a.EVAL}
    votes["utility"]["W_g90"]=cell(2.)
    for s in ("stress","refine"):
        for t in ("W","E"):
            for k in ("g120","perp","low_out_high_return"):
                votes[s][t+"_"+k]=cell(-1.,129,129)
    return votes


def test_no_wins_on_ties_or_partial_conjunctions():
    controls=perfect()
    assert all(a.ballot(controls).values())
    controls["refine"]["W_perp"]=cell(-1,128,128)
    controls["stress"]["E_g120"]=cell(-1,129,128)
    controls["utility"]["F_history_25"]=cell(2.)
    tally=a.ballot(controls)
    assert {k for k,v in tally.items() if not v}=={"leading_direction","boundary_gap","beats_field"}
    controls["refine"]["zero"].flags["ordinary"][42]=True
    controls["utility"]["zero"]=cell(0.,1)
    assert not any(a.ballot(controls).values())


def test_high_gain_failure_and_return_thresholds():
    controls=perfect()
    controls["refine"]["W_g101"]=cell(-1,12)
    controls["utility"]["L_100"].flags["ordinary"][0]=True
    controls["stress"]["E_high_out_low_return"]=cell(0.)
    tally=a.ballot(controls)
    assert tally["boundary_gap"] and not tally["beats_learned_load"] and not tally["crossed_feedback"]
    controls["refine"]["W_g101"]=cell(1.,13)
    assert not a.ballot(controls)["boundary_gap"]
    for i in (24,25,26):
        votes=[dict(env=e,train_ds=d,**{k:int(d<i) for k in a.EVENTS})
               for e in ("jets","turb") for d in range(32)]
        rows=a.tests(votes)
        assert len(rows)==16 and all(r["reject"]==(i>=25) and r["pooled_reject"]==(i>=26) for r in rows)


def test_failure_before_witness_is_not_a_held_event():
    b=dict(raw_cost=[1.,None,.5],zero_cost=[2.,2.,0.],state_cost=[1.,None,.5],action_cost=[0.,0.,0.],
           gain=[50.,None,None],n=3)
    row=dict(by_horizon={"20":b,"500":b},n=3,first_excess=[12,-1,13],first_lock=[12,2,11],
             first_latent=[-1,33,-1],first_readout=[-1]*3,first_physical=[-1]*3,
             first_nonfinite=[-1,5,-1],norm_by_start=[1.,None,1.],leading_mean=[1.,None,1.],
             leading_abs=[None]*3,leading_rms=[1.,None,1.])
    early=a.extract(row,20,True)
    assert early.flags["ordinary"].tolist()==[False,True,True]
    assert early.flags["held_before_excess"].tolist()==[False,False,True]
    assert a.extract(row,500,True).flags["ordinary"].all()
    assert early.stats()["gain"] is None and early.stats()["worst10"] is None


def test_block_intervals_do_not_drop_incomplete_costs():
    rows=[dict(env="jets",train_ds=i,n=256,gain=None if i==4 else 2.,risk=.125) for i in range(32)]
    row=a.estimates(rows,["env"],["gain","risk"],True)[0]
    assert row["gain"] is row["gain_lo"] is row["gain_hi"] is None
    assert row["risk_lo"]==row["risk_hi"]==.125
    with pytest.raises(ValueError):
        a.estimates(rows[:-1],["env"],["risk"],True)
    x,y=cell(2.),cell(1.)
    y.zero[0]=2.
    with pytest.raises(ValueError):
        a.diff(x,y)
