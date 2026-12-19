"""No survivor conditioning and no cross-clock pseudo-replication in Jets transfers."""
from collections import Counter

import numpy as np
import pytest
from scripts import summarize_wave10_persistence as a


def row(fee=0.):
    n=a.s.N
    return dict(first_module=[0]*n,first_nonfinite=[-1]*n,first_physical=[-1]*n,
                first_latent=[-1]*n if fee else None,action_id="f"*64,
                by_horizon={str(h):dict(cost=[1.+fee]*n,state=[1.]*n,effort=[fee]*n) for h in a.s.HORIZONS})


def test_plan_and_public_alarm_accounting():
    e=a.export
    assert [len(g) for g in e.plan(e.read(e.reg.PIN)).values()]==[32]*3
    v=row()
    t=a.validate(v,"zero")
    v["by_horizon"]["500"]["cost"][0]=None
    with pytest.raises(ValueError,match="Unmarked"):
        a.vectors(v,t,500,"zero")
    v["first_nonfinite"][0]=500
    with pytest.raises(ValueError,match="module"):
        a.validate(v,"zero")
    v["first_module"][0]=8
    v["first_physical"][0]=499
    t=a.validate(v,"zero")
    z=a.vectors(v,t,500,"zero")["cost"]
    u=row(.125)
    c=a.vectors(u,a.validate(u,"direct"),500,"direct")
    m=a.score(c,z)["metrics"]
    assert m["invalid_zero"]==1/256 and m["invalid_control"]==m["physical"]==m["numerical"]==0
    assert m["gain"] is m["worst10"] is m["cvar10"] is m["negative"] is None
    assert m["cost"]==1.125 and m["adverse"]==1 and m["negative_lower"]==255/256


def test_intervention_orientation_and_withheld_difference():
    def item(x,g):
        return dict.fromkeys(a.DIFFS,np.array(x,bool)) | {"gain_pp":np.array(g,float)}
    new=item([0,1,1,0],[1,1,0,1])
    old=item([1,0,0,0],[1,0,0,0])
    d=a.compare([new],[old])
    assert d["rescued"]==.25 and d["new_failure"]==.5 and d["numerical"]==.25 and d["gain_pp"]==.5
    old["gain_pp"][0]=np.nan
    d=a.compare([old,old],[new,new])
    assert d["gain_pp"] is d["rescued"] is d["new_failure"] is None
    assert d["numerical"]==-.5


def test_exactly_one_vote_per_batch_and_contrast():
    rows={x+"/"+k:row(.125 if i else 0.) for x in a.s.CELLS for i,k in enumerate(a.s.ARMS)}
    ds=a.LABELS[0]
    ends={ds:{}}
    events=Counter()
    products={"policy":[],"paired":[]}
    for clock in a.s.CLOCKS:
        r=dict(configuration=dict(ds=ds,refine=clock),metrics=dict(rows=rows))
        a.process(r,products,events,ends)
    contrasts=list(a.contrasts(ds,ends[ds]))
    assert sum(events.values())==17*256*12
    assert len(products["policy"])==432 and len(products["paired"])==1080
    assert len(contrasts)==144 and all(item["gain_pp"]==0. for item in contrasts)
    assert products["paired"][0]["gain_pp"]==-12.5
    assert sum(x["change"]=="interaction" for x in contrasts)==18
    with pytest.raises(ValueError,match="repeated"):
        a.process(r,products,events,ends)
