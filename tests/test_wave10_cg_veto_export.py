"""Audit costs without opening any of the assigned pilot results."""
from copy import deepcopy

import pytest
import torch

from scripts import export_wave10_cg_veto as audit


def example(rule="native"):
    # Equal nonzero actions. The final native action must be zero.
    n,h = 2,100
    post = rule=="project"
    a = torch.zeros(n,h,8,dtype=torch.float32)
    a[:,:,0] = .5
    choose = torch.ones(n,h,dtype=torch.bool)
    if not post:
        choose[:,-1] = False
    valid = torch.ones_like(choose)
    off = ~valid
    paid = torch.ones(n,h,dtype=torch.double)
    free = paid+1./256
    field = torch.where(choose,paid,free)
    pre = torch.cat([2*field[:,:1],field[:,:-1]],1)
    trial = 256*pre+.25
    return dict(pre=pre,proposal=a,action=a*choose[...,None],proposed=paid,free=free,
                paid_native=trial,free_native=256*pre,native=256*pre+.25*choose,
                field=field,monitor=paid.clone(),chose=choose,bad_proposal=off.clone(),bad_free=off.clone(),
                available=valid,physical=off.clone(),latent=off.clone(),module=torch.zeros(n,h,dtype=torch.long),
                sample=field[0,:,None].sqrt().expand(-1,256))


def test_debits_at_both_horizons():
    for name in ("project","native"):
        result = audit.independent(example(name),name,True)
        for h in (20,100):
            row = result["by_horizon"][str(h)]
            terminal = name=="native" and h==100
            assert row["nonzero"]==[h-int(terminal)]*2
            assert row["project_bad"]==[0,0]
            assert row["native_bad"]==[int(not terminal)]*2
            assert row["native_local"]==[(h-1)*.75-(0 if terminal else .25)]*2
            assert row["disagree_end"]==[int(h==100)]*2


@pytest.mark.parametrize("column",["native","pre","field","proposal","sample","monitor","paid_native",
                                   "free_native","action","available","physical","chose","bad_free"])
def test_reject_perturbed_cost_or_rule(column):
    t = example()
    u = t[column].clone()
    if u.dtype==torch.bool:
        u[0,1] = ~u[0,1]
    else:
        u[0,1] += 201.
    t[column] = u
    with pytest.raises(ValueError):
        audit.independent(t,"native",True)


@pytest.mark.parametrize("env",audit.ex.TASKS)
def test_off_roster_official_charges(env):
    pytest.importorskip("controlgym")
    ex = audit.ex
    batch,_ = ex.generate(env,425114,n=2,h=3)
    pack = {"anchor":{"pod_basis":torch.eye(256)[:,:8]*256}}
    for rule in audit.RULES:
        log = ex.rollout(env,batch,pack,torch.eye(8),None,rule)
        row = audit.independent(log,rule,False,(1,3))
        assert row["by_horizon"]["3"]["steps"]==[3,3]


def test_failed_trial_and_finite_alarm_are_not_dropped():
    trace = example()
    k=25
    trace["bad_free"][1,k] = True
    trace["module"][1,k] = 7
    trace["physical"][1,k] = True
    trace["available"][1,k:] = False
    trace["chose"][1,k:] = False
    trace["latent"][0,4] = True
    trace["monitor"][0,4] = 120.
    for key in ("pre","proposal","proposed","paid_native","monitor"):
        trace[key][1,k+1:] = torch.nan
    for key in ("free","free_native","field","action","native"):
        trace[key][1,k:] = torch.nan
    data = audit.independent(trace,"native",True)
    assert data["alarms"]["numerical"]==[-1,k+1]
    assert data["alarms"]["latent"]==[5,-1]
    for key in ("native","project","native_local","project_local"):
        assert data["by_horizon"]["20"][key][1] is not None
        assert data["by_horizon"]["100"][key][1] is None
        assert data["by_horizon"]["100"][key][0] is not None


def test_historical_matches_cannot_be_erased():
    folder = audit.DEST
    if not (folder/"preflight.json.gz").is_file():
        pytest.skip("Archived eligibility record needed")
    receipt = audit.read_gz(folder/"preflight.json.gz")
    roster = audit.check_bank(receipt,folder.parent/"cg_blocks")
    assert len(roster)==96
    altered = deepcopy(receipt)
    altered["study"]["historically_disjoint"] = True
    altered["id"] = audit.ident(altered["study"])
    with pytest.raises(ValueError,match="preflight"):
        audit.check_bank(altered,folder.parent/"cg_blocks")
    assert len(audit.registry()[0]["cg_ks"])==192
