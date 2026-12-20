"""A high fraction of covered commands need not imply even one covered trajectory."""
import numpy as np
from pathlib import Path
import pytest
from paper.wave10.review import risk_feedback as fb


def test_single_miss():
    d=np.zeros((500,5))
    u=np.zeros_like(d)
    d[-2,4]=1.
    totals=fb.simultaneous(d,u)
    assert not totals["simultaneous"] and not totals["full_action"]
    assert totals["pointwise"]==pytest.approx(.9996)
    assert totals["nonzero_slots"]==pytest.approx(.9995)
    assert totals["menu_rate"]==pytest.approx(.998)
    times=fb.CHECKS["dates"]
    assert fb.simultaneous(d[times],u[times])["simultaneous"]


def test_invalid_point_counts():
    d=np.zeros((2,5))
    u=np.ones_like(d)
    d[0,3]=np.nan
    u[1,1]=np.inf
    assert fb.simultaneous(d,u)["pointwise"]==.8
    assert not fb.simultaneous(d,u)["simultaneous"]


def test_selection_slack():
    d=np.array([-1.,3.,-2.])
    q=fb.selected(d,np.array([-.5,-1.,-2.]))
    assert q["sum_violation"]==4. and q["violations"]==1
    assert q["limit"]==.5 and q["sum_D"]==0.
    r=fb.selected(np.zeros(3),np.zeros(3))
    assert r["sum_D"]==r["limit"]==0.


def test_unknown_index():
    a=np.zeros((2,5));b=np.array([-1,0])
    with pytest.raises(ValueError):
        fb.take(a,b)


def test_compact_feedback_if_present():
    root=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"
    if not (root/"coverage"/"manifest.json").exists():
        pytest.skip("Optional coverage results absent")
    rows,pairs=fb.calculate(root)
    assert (len(rows),len(pairs))==(54,36)
    assert len(list(fb.summary(rows)))==9
    assert all(not r["full_simultaneous"] or r["dates_simultaneous"] for r in rows)
    assert all(not r["dates_simultaneous"] or r["single_simultaneous"] for r in rows)
