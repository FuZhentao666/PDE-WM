"""Public evidence and H500 trace bridge on artificial histories."""
from collections import Counter

import numpy as np
import pytest
import torch

from pde_wm.wave10.bank import effort
from pde_wm.wave10.common import tensor_id
from pde_wm.wave10.telemetry import summarize
from scripts import audit_wave10_long_traces as audit


def synthetic():
    n,h=4,500
    u=torch.randn((n,h,8),generator=torch.Generator().manual_seed(81))
    fee=effort(u.reshape(-1,8)).reshape(n,h)
    field=torch.ones_like(fee)
    field[1,23:]=1.8
    field[2,67:]=torch.nan
    zero=torch.full_like(fee,1.2)
    cost=field+fee
    cumulative=torch.zeros_like(cost)
    for j in range(h):
        cumulative[:,j]=cost[:,j]+cumulative[:,j-1]
    flags=~field.isfinite()
    latent=torch.zeros_like(flags)
    latent[3,130]=True
    t=dict(field=field,effort=fee,cost=cost,cumulative=cumulative,action=u,
           physical_flag=flags,latent_flag=latent,module=flags.long()*7,
           state_energy=torch.cat((field[:,:1],field[:,:-1]),1))
    b=dict(horizon=h,zero=zero,dt=.01,substeps=10,period=.1,pair_id="pair",input_id="test",
           eval_seed=8141,offset=0,initial=np.ones(n),cap=.2)
    m=summarize(t,b)
    m["action_sha256"]=tensor_id(u)
    return t,m,b,zero


def test_dose_and_charge():
    t,m,b,z=synthetic()
    evidence=audit.inspect(t,m,b,z)
    assert evidence["excess"]==[-1,24,-1,-1]
    assert evidence["finite"]==3*500+67
    assert evidence["repeated"]==1
    assert audit.event_risk(m,evidence["excess"]).tolist()==[4,1,1,1,2,1,1,3]
    assert audit.earlier(m["first_physical"],evidence["excess"])==[-1,24,68,-1]
    assert audit.earlier([1,-1,9,100],[-1,-1,10,99])==[1,-1,9,99]
    with pytest.raises(ValueError):
        audit.earlier([1,2,3],[1,2,501])
    b["cap"]=None
    assert audit.inspect(t,m,b,z)["excess"] is None


@pytest.mark.parametrize("what",["action","effort","cumulative","module","physical_flag",
                                 "state_energy","first_module","gain","zero_cost","latent_flag"])
def test_refuse_corruption(what):
    t,m,b,z=synthetic()
    if what=="first_module":
        m["first_module"][2]+=1
    elif what in ("gain","zero_cost"):
        m["by_horizon"]["50"][what][0]=999.
    else:
        t[what][0,0]=1 if what!="state_energy" else 2
    with pytest.raises(ValueError):
        audit.inspect(t,m,b,z)


def test_coverage_and_release_gate():
    with pytest.raises(ValueError,match="assignment"):
        audit.closed([])
    total,assigned=Counter(),Counter()
    live=[c for c in audit.jobs() if audit.keep(c)]
    for c in live:
        total[c["env"]]+=1
        assigned[c["env"]]+=len(audit.names(c))*c["n"]
    assert len(live)==14709 and sum(assigned.values())==4102144
    assert {k:(total[k],assigned[k]) for k in total}==audit.TARGET
