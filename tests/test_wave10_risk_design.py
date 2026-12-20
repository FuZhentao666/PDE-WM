"""Exact comparisons and adversarial clusters for the hypothetical design check."""
from fractions import Fraction
from itertools import product
from math import prod

import pytest

from paper.wave10.review import refits
from scripts import check_wave10_risk_design as d


def test_declared_scenarios():
    assert refits.design_check()
    cert=d.calculate()
    assert cert["observations_used"]==0
    assert (cert["first_change_concentrated"],cert["first_change_spread"])==(51,57)
    assert cert["pairs"]["4"]["active"]==316 and cert["pairs"]["5"]["active"]==5
    assert cert["pairs"]["one_cluster"]["lower"]==95*d.SCALE//100
    assert cert["example"]["clean_lower"]>d.SCALE//20
    for i in range(58):
        assert d.passes(i,True)==refits.bound([1]*i+[0]*(320-i))["below_one_percent"]
        assert d.passes(i,False)==refits.bound([i]+[0]*319)["below_one_percent"]


def test_rational_solutions_with_caps():
    for sizes in product(range(1,5),repeat=4):
        for t in (Fraction(1,3),Fraction(1),Fraction(7,4),Fraction(2),Fraction(8,3)):
            if max(sizes)<=t:
                continue
            alpha=prod(min(1,t/k) for k in sizes)
            risk=1-sum(min(t,Fraction(s)) for s in sizes)/sum(sizes)
            record=d.all_clean(reversed(sizes),alpha)
            assert record["lower"]<=risk*d.SCALE<record["upper"]
            assert record["active"]==sum(s>t for s in sizes)
            assert record["active_blocks"]==sum(s for s in sizes if s>t)


def test_bound_dominates_feasible_grid():
    sizes=[1,2,3]
    q=[Fraction(i,10) for i in range(1,11)]
    alpha=Fraction(1,8)
    record=d.all_clean(sizes,alpha)
    for a,b,c in product(q,repeat=3):
        if a*b*c>=alpha:
            assert (1-(a+2*b+3*c)/6)*d.SCALE<record["upper"]


@pytest.mark.parametrize("sizes",[[],[0],[-2,3],[1.,2],[True,1]])
def test_bad_clusters(sizes):
    with pytest.raises(ValueError):
        d.all_clean(sizes)
