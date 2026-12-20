from fractions import Fraction as F
from pathlib import Path
from itertools import product
import pytest
from paper.wave10.review import risk_last_bit as p


def test_value_against_enumeration():
    # Positive physical price on hold, negative price on renewal.
    for x,y in product(range(1,10),repeat=2):
        h,s=F(x,19),F(y,19)
        rows=p.price([h,h],[s,s],6)
        for label,e in (("exact",0),("quarter",F(1,4))):
            cost=min(h*((1-e)*a+e*b)-s*(e*a+(1-e)*b) for a,b in product((0,1),repeat=2))
            benefit=min(0,h-s)-cost
            assert F(rows[label+"_lo"])<=benefit<=F(rows[label+"_hi"])
        assert F(rows["cost_threshold_lo"])<=min(h,s)/(h+s)<=F(rows["cost_threshold_hi"])
    assert p.price([F(1),F(3)],[F(2),F(4)],6)["cost_threshold_hi"]=="0.500000000000"


def test_display_signed_rounding():
    row={}
    p.pair(row,"r",-F(1,3),F(1,6))
    assert row["r_lo"]=="-0.333333333334" and row["r_hi"]=="0.166666666667"
    with pytest.raises(ValueError):
        p.price([F(-1),F(2)],[F(1),F(2)],6)


@pytest.mark.skipif(not Path("results/wave10_risk/last_pilot").exists(),reason="needs original trial histories")
def test_selected_turb(tmp_path):
    s,b,c=p.review(Path("results/wave10_risk"),tmp_path,True)
    history=[x for x in s if x["start"]==9 and x["local_path"] and x["t"]==493]
    assert len(history)==7 and max(F(q["D_hi"]) for q in history)<-F(4,1000)
    a=next(x for x in b if x["start"]==9 and x["local_path"] and x["t"]==493)
    assert a["total"]==1 and F(a["renew_lo"])>F(94,10000)
    for q in c:
        assert q["quarter_error"]=="1/6" and F(q["quarter_lo"])>F(85,100000)
        assert F(q["cost_threshold_lo"])>F(3,10) and int(q["denominator"])==6
    assert len(c)==2
