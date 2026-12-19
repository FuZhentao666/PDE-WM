"""Quadratic orders at fixed horizons, including singular and repeated spectra."""
from fractions import Fraction as F
import random
import pytest

from paper.wave10.review import horizons as h


def test_analytic_boundary_includes_a_singular_matrix_at_equality():
    a=[F(3,4),F(1,4)]
    for r,want in ((F(5,6)-F(1,10**20),(2,0,0)),(F(5,6),(1,0,1)),(F(5,6)+F(1,10**20),(1,1,0))):
        assert h.verify(a,[1,1],r,2)==want


@pytest.mark.parametrize("n",range(1,9))
def test_irregular_rational_spectra_and_mixed_input_signs(n):
    rng=random.Random(431+n)
    a=[F(k,101) for k in rng.sample(range(1,101),n)]
    b=[F(rng.choice((-1,1))*rng.randint(1,4),rng.randint(1,3)) for _ in a]
    for horizon in (1,2,6):
        p,q,z=h.verify(a,b,F(n,7),horizon)
        if n>=3 and horizon>=2:
            assert p>=2 and q>=1
        if n>=2*horizon-1:
            assert (p,q,z)==(horizon,horizon-1,n-2*horizon+1)


def test_repeated_modes_and_inactive_coordinates_have_no_effect():
    a=[F(7,8),F(7,8),F(1,2),F(4,5),F(1,4)]
    b=[F(3),F(-4),F(-3),F(0),F(2)]
    for horizon in (2,4,10):
        # The two repeated entries give a single projection, the unactuated mode none.
        assert h.inertia(h.direct(a,b,F(1,2),horizon))==(2,1,2)
        with pytest.raises(ArithmeticError):
            h.moment_form(a,b,F(1,2),horizon)


def test_elimination_can_handle_a_zero_diagonal():
    assert h.inertia([[F(0),F(-1)],[F(-1),F(0)]])==(1,1,0)


def test_integer_replay_never_uses_a_tolerance_to_classify_a_late_loss():
    x=[F(31,131072),F(-255,131072),F(224,131072)]
    a=[F(1,2),F(1,16),F(1,512)]
    initial=[(1-j*j)*w/j for j,w in zip(a,x)]
    difference=h.twice_savings(a,[F(1)]*3,F(1,100),100,initial)
    assert -F(1,10**60)<difference<0
