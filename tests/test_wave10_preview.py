"""Independent planning, costs, interval arithmetic and uniform bounds on the steady shear."""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts import check_wave10_preview as study
from paper.wave10.review import preview as proof


@pytest.mark.parametrize("h",[4,5,11,64,500])
def test_single_step_and_lyapunov_cost(h):
    A,z=study.coefficients(h)
    n=h-2
    B=A[:2,:2]
    assert np.allclose(B.T@B,(1-4/h**2)*np.eye(2),rtol=0,atol=1.e-15)
    assert (np.eye(2)-B)@z[:2]==pytest.approx(A[:2,2])
    C=np.stack([B[0],B[0]@B])/np.sqrt(1-4/h**2)
    assert np.linalg.det(C)==pytest.approx(-B[1,0])
    rows,cert=proof.greedy(h)
    assert len(rows)==h and cert["strict_steps"]==h
    assert 0<cert["min_abs_command"]<=cert["max_abs_command"]<1 and cert["min_local"]>0
    assert cert["ratio"]>=((h//2)/h)*(h-2)**2/(h-1)*(1-3/51)**2*(1-np.exp(-1))**2
    a=np.array(rows)
    cos,sin=a[:,5],-a[:,6]/np.sqrt(n)
    assert np.cumsum(.5*(cos*cos+sin*sin)+.01*a[:,4]**2)==pytest.approx(a[:,1])
    assert a[:,1]-a[:,2]==pytest.approx(a[:,8]-a[:,9])
    if h==500:
        assert cert["first_loss"]==20 and 182<F(cert["low"])<F(cert["high"])<183
        for target,d in zip([180,99],cert["robust"]):
            assert F(d["ratio_lower"])>target and F(d["command_upper"])<1


@pytest.mark.parametrize("H,m",[(4,1),(5,2),(20,8),(500,43),(500,50)])
def test_dense_planning_and_independent_exact_recurrence(H,m):
    A,z=study.coefficients(H)
    _,g,P=list(study.feedback(A,m))[-1]
    _,law,best=list(proof.plans(H,m))[-1]
    assert g==pytest.approx([float(law[0]),-float(law[1])*np.sqrt(H-2),float(law[2])],abs=1.e-12)
    assert z@P@z/2==pytest.approx(float(best))
    plan=study.direct(A,m)
    assert g==pytest.approx(plan[0],abs=1.e-12)
    rng=np.random.default_rng(H+m)
    x=np.r_[rng.standard_normal(2),1.]
    def cost(actions):
        y=x.copy()
        total=0.
        for u in actions:
            y=A@y
            y[0]+=u
            total+=.5*y[:2]@y[:2]+.01*u*u
        return total
    nominal=cost(plan@x)
    assert nominal==pytest.approx(x@P@x/2)
    assert nominal<cost(plan@x+.001*rng.standard_normal(m))
    lo,hi,peak=proof.closed(H,law)
    assert hi-lo<F(1,10**50) and peak<1
    assert study.powered(H,g)==pytest.approx(float(lo),abs=1.e-9)
    if H<=20:
        r=F(H-2,H)
        p=q=F(1,3)
        total=F(0)
        for _ in range(H):
            u=law[0]*p+law[1]*q+law[2]
            p,q=r*p+F(2,H)*q+u,r*q-2*r*p+F(2*(H-1),3*H)
            total+=(p*p+q*q/(H-2))/2+u*u/100
            assert abs(u)<=peak
        assert lo<=total/F(H*(H-1),18*(H-2))<=hi


def test_interval_arithmetic_both_signs():
    den=10**6
    vals=[F(-1,3),F(1,7),F(4,5),F(-2),F(0)]
    bounded={v:proof.interval(v,den) for v in vals}
    for a,b,c,x,y in product(vals,repeat=5):
        l,u=proof.linear([bounded[v] for v in (a,b,c)],bounded[x],bounded[y],den)
        assert F(l,den)<=a*x+b*y+c<=F(u,den)
        assert F(proof.outward(a))<=a<=F(proof.outward(a,up=True))
    assert proof.square((-6,4))==(0,36) and proof.square((-7,-4))==(16,49)


def test_complete_horizon_check_and_envelope():
    receipt,_,rows=proof.certify(500)
    assert receipt["best"]==50 and receipt["first_below"]==43
    assert F(receipt["planned_upper"])<1
    assert receipt["execute_entire_plan"]<.98
    assert 0<1-F(rows[-1][2])<F(1,10**19)
    assert float(rows[-1][1])==1.  # Double precision loses this sign.
    for m,lo,hi,peak in rows:
        assert m<=500 and F(lo)<=F(hi) and F(peak)<1
        assert (F(lo)>1 if m<=42 else F(hi)<1)
    file=Path(__file__).resolve().parents[1]/"results/wave10_archive/theory/preview.csv"
    with file.open(encoding="utf8") as f:
        assert [(int(r["lookahead"]),r["ratio_lower"],r["ratio_upper"],r["executed_upper"])
                for r in csv.DictReader(f)]==rows


def test_terminal_cost_identity_nonstationary_initial():
    rng=np.random.default_rng(395011)
    A,z=study.coefficients(81)
    x=np.r_[rng.standard_normal(2),1.]
    c=A[:2,:2].T@np.linalg.solve(np.eye(2)-A[:2,:2].T,z[:2])
    d0=(x-z)[:2]
    raw=tracking=0.
    for u in rng.standard_normal(310):
        x=A@x
        x[0]+=u
        d=(x-z)[:2]
        raw+=.5*(x[:2]@x[:2]-z[:2]@z[:2])+.01*u*u
        tracking+=.5*d@d+.01*u*u
        assert raw==pytest.approx(tracking+c@(d0-d),rel=1.e-12,abs=1.e-11)
    P=np.zeros_like(A)
    P[2,:2]=P[:2,2]=c
    assert all(abs(g@z)<1.e-12 for _,g,_ in study.feedback(A,81,P))


def test_grid_readout_and_step_convergence():
    exact=np.array(proof.greedy(50)[0])[:,[4,2,1,7]]
    err=[]
    for k in (4,8,16):
        v=study.spatial(50,16,k)
        err.append(np.max(np.abs(v-exact)))
    assert err[0]>12*err[1]>144*err[2]
    with pytest.raises(ValueError):
        study.spatial(50,3,2)


def test_two_different_asymptotic_regimes():
    assert study.limit(1)==pytest.approx(.36540268,abs=1.e-6)
    H=1000000
    A,_=study.coefficients(H)
    gains={m:g for m,g,_ in study.feedback(A,1000) if m in (1,4,32,500,1000)}
    for m in (1,4):
        assert study.powered(H,gains[m])/H==pytest.approx(study.limit(m),rel=.001)
    assert study.powered(H,gains[32])==pytest.approx(H/(4*32**2),rel=.03)
    for m in (500,1000):
        assert study.powered(H,gains[m])==pytest.approx(1/np.tanh(2*m/np.sqrt(H))**2,rel=.001)


def test_decimal_large_matrix_power_matches_exact_and_is_stable():
    from decimal import Decimal
    selected={1,2,43,50,100,500}
    H=500
    predicted=proof.precise(H,selected,precision=60)
    with (Path(__file__).resolve().parents[1]/"results/wave10_archive/theory/preview.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            m=int(r["lookahead"])
            if m in selected:
                assert Decimal(r["ratio_lower"])<=predicted[m]<=Decimal(r["ratio_upper"])
    low=proof.precise(100000000,selected)
    high=proof.precise(100000000,selected,precision=90)
    for m in selected:
        assert abs(low[m]-high[m])<Decimal("1.e-40")*high[m]
    with pytest.raises(ValueError):
        proof.precise(500,{1},precision=12)
