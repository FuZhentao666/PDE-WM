"""Negative controls for the isolated registration and fixed-candidate menu checks."""
import json
from pathlib import Path

import numpy as np
import pytest
from paper.wave10.review import risk_registration as reg
from paper.wave10.review import risk_crossmodel as cross


def test_ties_rejection_and_true_menu_cost():
    a=np.array([[0.,0.,1.,2.,3.],[10.,-1.,2.,4.,5.]])
    b=np.array([[5.,0.,1.,4.,3.],[10.,-1.,2.,4.,5.]])
    assert cross.paired_probe(a,b,b)==dict(n=2,missing=0,changes=1,from_zero=0,to_zero=1,
            first_vs_preview=1,second_vs_preview=0,first_regret=2.5,second_regret=0.)
    b[1,4]=np.nan
    out=cross.paired_probe(a,b,a)
    assert out["missing"]==1 and out["first_regret"] is None and out["second_regret"] is None


def test_no_short_menu():
    with pytest.raises(ValueError):
        cross.choices(np.zeros((2,4)))


def registration():
    p=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"/"registration"
    if not (p/"inputs.json").exists():
        pytest.skip("Actual registration packet unavailable")
    return p


def test_published_registration():
    v=reg.verify(registration())
    assert v["observer"]==256 and v["projected"]==v["starts"]==16384


@pytest.mark.parametrize("change",("start","head","repeated","history","date","order"))
def test_mutations_fail_even_before_hash_lock(change):
    p=registration()
    jobs={g:json.loads((p/(g+".json")).read_bytes())["jobs"] for g in ("deposit","retrain","examine")}
    doc=json.loads((p/"inputs.json").read_bytes())
    q=doc["claims"]
    if change=="start":
        q["refit_jets_00"]["proof"]["starts"][4]=q["refit_jets_01"]["proof"]["starts"][3]
    if change=="head":
        q["refit_turb_01"]["model_files"]["fir"]["seed"]=43
    if change=="repeated":
        jobs["examine"][0]=jobs["examine"][1]
    if change=="history":
        doc["report"]["counts"]["projected"]["shared_with_history"]=1
    if change=="date":
        c=jobs["examine"][0]
        row=q[f"refit_{c['env']}_{c['fit']:02d}"]["expected"]
        old=reg.digest(c)
        c["periods"]=[20,50]
        row[reg.digest(c)]=row.pop(old)
    if change=="order":
        jobs["deposit"].reverse()
    with pytest.raises(ValueError):
        reg.check_claims(jobs,doc)
