"""Exact checks of the family-wise Bernoulli and regret bounds."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import pytest
from paper.wave10.review import risk_reveal_review as a


def test_integer_clopper_pearson():
    for n in range(1,14):
        for k in range(1,n+1):
            x=a.lower(k,n)
            tail=lambda p:sum(comb(n,z)*p**z*(1-p)**(n-z) for z in range(k,n+1))
            assert tail(x)<=F(1,a.LEVEL)<tail(x+F(1,a.DEN))
    assert a.bounds(0,0,2048)==(0,1)
    x,y=a.bounds(1024,1024,2048)
    assert .46<x<.5<y<.54 and x+y==1


def dummy(d=1,e=0):
    return dict(status="complete",shared=58,last=100,steps=840,
                values={"100":dict(poly=[d*a.Z],error=e*a.Z)})


def test_ties_unresolved_and_failures():
    assert a.category(dummy(1,1))==a.category(dummy(-1,1))==0
    assert a.category(dummy(2,1))==1
    assert a.category(dummy(-2,1))==-1
    assert a.interval(dict(status="range"))==(None,None)
    with pytest.raises(ValueError):
        a.bounds(30,21,50)


def test_exact_disagreement_and_regret():
    rows=[]
    for i in range(64):
        sign=1 if i%2 else -1
        book={k:dummy(-sign if j else sign) for j,k in enumerate(a.r.LABELS)}
        rows.append(dict(group=i,inputs="x",runs=book))
    records=list(a.counts(rows))
    raw,table=a.risk_table(records)
    assert table[0]["yes"]==32 and table[1]["yes"]==64
    assert raw["fresh"][1]==F(1,4)
    assert raw["S"][0]>F(1,4)  # This adversarial fixture violates conditional independence.
    loss=a.regret(rows)
    assert F(loss[-1]["optimum_lb"])>0
    assert F(loss[-1]["optimum_lb"])<F(1,2)
    assert loss[-1]["positive"]==0
    for row in rows:
        row["runs"]["fresh"]=dummy(0)
    assert F(a.regret(rows)[-1]["optimum_lb"])==0


def test_decomposition_and_raw_contrasts():
    values={"fresh":.21,"t60":.19,"t70":.18,"t80":.17,"t90":.12,
            "S":.15,"SA":.12,"SP":.05,"SAX":.09,"SAY":.04}
    raw={k:(F(str(x)),F(str(x))) for k,x in values.items()}
    bounds={x["effect"]:F(x["lower"]) for x in a.effects(raw)}
    assert bounds["joint_A_P"]==F(2,100)
    assert bounds["joint_x_y"]==F(1,100)
    assert bounds["phase_minus_amplitude"]==F(7,100)
    assert bounds["y_minus_x"]==F(5,100)


def test_release():
    root=Path("results/wave10_risk")
    if not (root/"reveal"/"manifest.json").exists():
        pytest.skip("future groups not yet released")
    _,rows,ledger=a.panel(root)
    assert len(rows)==2048 and len(ledger)==515
    assert len(list(a.counts(rows)))==20480
