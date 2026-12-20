"""Tests for exact interval quadrature and conditional risks."""
from fractions import Fraction as F
from pathlib import Path
import pytest
from paper.wave10.review import risk_angle_review as r


def test_quartic_cells():
    polynomial=[17,-12,5,119,-23]
    e=8
    for b in (1,7,256):
        for j,(low,high) in enumerate(r.enclosure(polynomial,e,b)):
            for t in (-1,F(1,3),1):
                x=F(2*j+1-b+t,b)
                y=sum(a*x**i for i,a in enumerate(polynomial))
                assert F(low,b**4)<=y-e<=y+e<=F(high,b**4)
    lo,hi=r.average(polynomial,e)
    assert r.Z*(lo+hi)/2==17+F(5,3)-F(23,5)
    assert r.Z*(hi-lo)==2*e
    assert r.decimal(F(-1,3),True)=="-0.333333333"
    assert r.decimal(F(-1,3))=="-0.333333334"


def test_two_outcomes():
    got=r.integrate([(-4,-4),(2,2)],1,(-1,-1))
    for k,value in dict(best_mae=3,best_mse=9,positive_mass=F(1,2),best_sign_error=F(1,2),
                        best_brier=F(1,4),best_regret=1,zero_regret=2,pulse_regret=1).items():
        assert got[k]==(value,value)
    for k in (3,-4):
        got=r.integrate([(k,k)],1,(k,k))
        for name in ("best_regret","best_sign_error","best_brier","best_mae","best_mse"):
            assert got[name]==(0,0)


def test_constant_hidden_and_independent_intervals():
    got=r.integrate([(-2,1)]*8,1,(-2,1))
    assert got["unresolved"]==(1,1) and got["best_mae"][0]==0
    assert got["best_sign_error"]==(0,F(1,2)) and got["best_brier"]==(0,F(1,4))
    lo,hi=r.integrate([(1,4),(-30,-18),(-1,5)],10,(F(-1),F(0)))["best_mae"]
    assert lo==F(19,30)
    assert hi>=F(35,30)
    with pytest.raises(ValueError):
        r.integrate([(4,3)],1,(0,0))


def test_exact_uniform_example():
    d=[dict(cell=-1)]
    for k in range(64):
        # D ranges uniformly from -1 to 1.
        p=[(2*k-63)*(r.Z//64),r.Z//64,0,0,0]
        d.append(dict(cell=k,trace=[dict(poly=p,error=0)]))
    _,table=r.calculate(d,16)
    values={x["metric"]:(F(x["lower"]),F(x["upper"])) for x in table}
    for k,y in dict(best_mae=F(1,2),best_mse=F(1,3),best_brier=F(1,4),positive_mass=F(1,2),
                    mean_D=0,zero_regret=F(1,4),best_regret=F(1,4)).items():
        assert values[k][0]<=y<=values[k][1] and values[k][1]-values[k][0]<F(1,100)
    with pytest.raises(ValueError):
        r.calculate(d[1:])


def test_full_release():
    root=Path("results/wave10_risk")
    if not (root/"angle"/"manifest.json").is_file():
        pytest.skip("integer experiment in progress")
    _,traces,items=r.study(root)
    blocks,metrics=r.calculate(traces)
    assert len(blocks)==64 and len(items)==65 and len(metrics)==11
    assert sum(x["steps"] for x in items)==1150+360*64
    assert sum(x["positive"]+x["negative"] for x in blocks)<=64*256
    for t in traces[1:]:
        t["trace"][-1]["error"]=-1
        with pytest.raises(ValueError):
            r.a.check(t,t["cell"])
